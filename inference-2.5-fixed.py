import itertools
import os
import numpy as np
import onnxruntime

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor, GenerationConfig


# ──────────────────────────────────────────────────────────────────────────────
# Position-ID helpers (M-RoPE)
# ──────────────────────────────────────────────────────────────────────────────
def get_vision_position_ids(start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1, time_interval=1):
    llm_grid_t = grid_thw[0] // temp_merge_size
    llm_grid_h = grid_thw[1] // spatial_merge_size
    llm_grid_w = grid_thw[2] // spatial_merge_size

    image_seq_length = llm_grid_h * llm_grid_w * llm_grid_t
    position_width = np.tile(np.arange(start_position, start_position + llm_grid_w), llm_grid_h * llm_grid_t)
    position_height = np.repeat(np.arange(start_position, start_position + llm_grid_h), llm_grid_w * llm_grid_t)
    position_temporal = np.full(image_seq_length, start_position, dtype=np.int64) * time_interval
    return np.stack([position_temporal, position_height, position_width], axis=0)


def get_rope_index(input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None,
                   second_per_grid_ts=None, attention_mask=None, spatial_merge_size=2, tokens_per_second=25):
    batch_size, seq_len = input_ids.shape
    position_ids = np.zeros((3, batch_size, seq_len), dtype=np.int64)
    mrope_position_deltas = []

    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    second_per_grid_ts_iter = iter(second_per_grid_ts) if second_per_grid_ts is not None else iter([1] * seq_len)

    for batch_idx in range(batch_size):
        current_input_ids = input_ids[batch_idx]
        input_token_type = mm_token_type_ids[batch_idx]

        if attention_mask is not None:
            mask = attention_mask[batch_idx].astype(bool)
            current_input_ids = current_input_ids[mask]
            input_token_type = input_token_type[mask]

        input_type_groups = []
        for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
            group = list(group)
            input_type_groups.append((key, group[0][0], group[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_groups:
            if modality_type == 0:  # text
                text_len = end_idx - start_idx
                text_pos = np.arange(current_pos, current_pos + text_len, dtype=np.int64)
                llm_pos_ids_list.append(np.tile(text_pos, (3, 1)))
                current_pos += text_len
            else:  # image (1) or video (2)
                grid_thw = next(grid_iters[modality_type])
                time_interval = tokens_per_second * int(next(second_per_grid_ts_iter))
                vision_pos = get_vision_position_ids(current_pos, grid_thw, 1, spatial_merge_size, time_interval)
                llm_pos_ids_list.append(vision_pos)
                current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1)  # (3, total_tokens)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].astype(bool)] = llm_positions
        else:
            position_ids[:, batch_idx] = llm_positions

        mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

    mrope_position_deltas = np.array(mrope_position_deltas, dtype=np.int64).reshape(-1, 1)
    return position_ids, mrope_position_deltas


# ──────────────────────────────────────────────────────────────────────────────
# Logits processing — breaks degenerate repetition loops (works with greedy)
# ──────────────────────────────────────────────────────────────────────────────
def filter_logits(next_token_logits, context_ids,
                  repetition_penalty=1.3, no_repeat_ngram_size=3):
    """
    next_token_logits: (vocab,) float array for batch=1.
    context_ids:       1D int array = prompt tokens + tokens generated so far.

    Returns a filtered (vocab,) logits array. Apply argmax (or sample) on it.
    """
    logits = next_token_logits.astype(np.float32).copy()

    # 1) Repetition penalty (Keskar et al., CTRL): demote already-seen tokens.
    #    Positive logits are divided, negative logits multiplied, so the penalty
    #    always pushes the score *down* regardless of sign.
    if repetition_penalty != 1.0 and context_ids.size:
        seen = np.unique(context_ids)
        pos = logits[seen] > 0
        logits[seen[pos]] /= repetition_penalty
        logits[seen[~pos]] *= repetition_penalty

    # 2) No-repeat n-gram: hard-ban any token that would complete an n-gram
    #    that has already appeared in the context.
    n = no_repeat_ngram_size
    if n and context_ids.size >= n - 1:
        prefix = tuple(context_ids[-(n - 1):])
        for i in range(context_ids.size - n + 1):
            if tuple(context_ids[i:i + n - 1]) == prefix:
                logits[int(context_ids[i + n - 1])] = -np.inf

    return logits


def sample_from_logits(logits, temperature=0.7, top_p=0.9):
    """Optional nucleus sampling. Pass filtered logits (vocab,). Returns an int token id."""
    logits = logits.astype(np.float32).copy() / max(temperature, 1e-5)

    order = np.argsort(logits)[::-1]
    sorted_logits = logits[order]
    probs = np.exp(sorted_logits - sorted_logits.max())
    probs /= probs.sum()
    cutoff = np.cumsum(probs) > top_p
    cutoff[0] = False  # always keep the top token
    sorted_logits[cutoff] = -np.inf
    logits[order] = sorted_logits

    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return int(np.random.choice(len(probs), p=probs))


# ──────────────────────────────────────────────────────────────────────────────
# GPU / Execution-Provider setup
# ──────────────────────────────────────────────────────────────────────────────
def get_providers():
    available = set(onnxruntime.get_available_providers())
    print(f"Available ORT providers: {available}")

    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append(("CUDAExecutionProvider", {
            "device_id": 0,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "gpu_mem_limit": 8 * 1024 ** 3,        # 8 GB — tune to your VRAM
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": True,
        }))
        print("→ Using CUDA GPU")
    elif "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
        print("→ Using CoreML (Apple Silicon)")

    providers.append("CPUExecutionProvider")       # always keep as fallback
    return providers


PROVIDERS = get_providers()


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load models
# ──────────────────────────────────────────────────────────────────────────────
model_id = "onnx-community/Qwen2.5-VL-3B-Instruct-ONNX"

config = AutoConfig.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)
generation_config = GenerationConfig.from_pretrained(model_id)

vision_encoder_path = "vision_encoder.onnx"
embed_tokens_path = "embed_tokens.onnx"
decoder_model_path = "decoder_model_merged_q4.onnx"

print("Downloading ONNX models...")
onnx_dir = snapshot_download(
    repo_id=model_id,
    allow_patterns=[
        f"onnx/{vision_encoder_path}*",
        f"onnx/{embed_tokens_path}*",
        f"onnx/{decoder_model_path}*",
    ],
)

sess_options = onnxruntime.SessionOptions()
sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

vision_session = onnxruntime.InferenceSession(
    os.path.join(onnx_dir, "onnx", vision_encoder_path),
    sess_options=sess_options, providers=PROVIDERS)
embed_session = onnxruntime.InferenceSession(
    os.path.join(onnx_dir, "onnx", embed_tokens_path),
    sess_options=sess_options, providers=PROVIDERS)
decoder_session = onnxruntime.InferenceSession(
    os.path.join(onnx_dir, "onnx", decoder_model_path),
    sess_options=sess_options, providers=PROVIDERS)

for name, sess in [("vision", vision_session), ("embed", embed_session), ("decoder", decoder_session)]:
    print(f"{name} session → {sess.get_providers()}")

text_config = config.text_config
num_key_value_heads = text_config.num_key_value_heads
head_dim = text_config.hidden_size // text_config.num_attention_heads
image_token_id = config.image_token_id
eos_token_id = generation_config.eos_token_id
spatial_merge_size = config.vision_config.spatial_merge_size
tokens_per_second = config.vision_config.tokens_per_second


# ──────────────────────────────────────────────────────────────────────────────
# 2. Prepare inputs
# ──────────────────────────────────────────────────────────────────────────────
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/home/pushkar/Desktop/instant-pot-dal-rice-recipe-500x375.jpg"},
            {"type": "text", "text": "Identify only the indian food items that are present in the image"},
        ],
    },
]

pt_inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)
inputs = {k: v.cpu().numpy() for k, v in pt_inputs.items()}

position_ids, rope_deltas = get_rope_index(
    input_ids=inputs["input_ids"],
    mm_token_type_ids=inputs.get("mm_token_type_ids"),
    image_grid_thw=inputs.get("image_grid_thw"),
    attention_mask=inputs["attention_mask"],
    spatial_merge_size=spatial_merge_size,
    tokens_per_second=tokens_per_second,
)

batch_size = inputs["input_ids"].shape[0]
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]

past_key_values = {
    inp.name: np.zeros(
        [batch_size, num_key_value_heads, 0, head_dim],
        dtype=np.float16 if "float16" in inp.type else np.float32,
    )
    for inp in decoder_session.get_inputs()
    if inp.name.startswith("past_key_values")
}


# ──────────────────────────────────────────────────────────────────────────────
# 3. Generation loop  (greedy + repetition penalty + no-repeat-ngram)
# ──────────────────────────────────────────────────────────────────────────────
max_new_tokens = 512
prompt_ids = inputs["input_ids"][0].astype(np.int64)   # for repetition context
generated_tokens = np.array([[]], dtype=np.int64)
image_features = None

# Decoding controls
DO_SAMPLE = False              # set True for nucleus sampling instead of greedy
REPETITION_PENALTY = 1.3
NO_REPEAT_NGRAM_SIZE = 3
TEMPERATURE = 0.7
TOP_P = 0.9

print("Generating...")
for step in range(max_new_tokens):
    inputs_embeds = embed_session.run(None, {"input_ids": input_ids})[0]

    # Inject vision features only on the first step
    if image_features is None and "pixel_values" in inputs:
        vision_inputs = {"pixel_values": inputs["pixel_values"]}
        vision_input_names = {inp.name for inp in vision_session.get_inputs()}
        for opt in ["pixel_attention_mask", "spatial_shapes", "image_sizes", "image_grid_thw"]:
            if opt in vision_input_names and opt in inputs:
                vision_inputs[opt] = inputs[opt]
        image_features = vision_session.run(None, vision_inputs)[0]
        inputs_embeds[input_ids == image_token_id] = image_features.reshape(-1, image_features.shape[-1])

    outputs = decoder_session.run(None, dict(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        **past_key_values,
    ))
    logits, present_key_values = outputs[0], outputs[1:]

    # --- token selection with loop-breaking filters ---
    context_ids = np.concatenate([prompt_ids, generated_tokens[0].astype(np.int64)])
    filtered = filter_logits(
        logits[0, -1], context_ids,
        repetition_penalty=REPETITION_PENALTY,
        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
    )
    if DO_SAMPLE:
        next_id = sample_from_logits(filtered, temperature=TEMPERATURE, top_p=TOP_P)
        next_token = np.array([[next_id]], dtype=np.int64)
    else:
        next_token = filtered.argmax(-1, keepdims=True)[None, :]   # (1, 1)

    input_ids = next_token
    attention_mask = np.concatenate(
        [attention_mask, np.ones((batch_size, 1), dtype=attention_mask.dtype)], axis=-1)

    # Re-compute position ids for the next (single) generated token
    text_positions = np.cumsum(attention_mask, axis=-1, dtype=np.int64) - 1
    text_positions = np.clip(text_positions, 0, None)[:, -1:]
    position_ids = np.broadcast_to(text_positions[None, ...], (3,) + text_positions.shape) + rope_deltas[None, ...]

    for j, key in enumerate(past_key_values):
        past_key_values[key] = present_key_values[j]

    generated_tokens = np.concatenate([generated_tokens, input_ids], axis=-1)

    print(processor.decode(input_ids[0]), end="", flush=True)

    if np.isin(input_ids, eos_token_id).all():
        break
print()


# ──────────────────────────────────────────────────────────────────────────────
# 4. Output
# ──────────────────────────────────────────────────────────────────────────────
print("\n--- Final Decoded Output ---")
print(processor.decode(generated_tokens[0], skip_special_tokens=True))