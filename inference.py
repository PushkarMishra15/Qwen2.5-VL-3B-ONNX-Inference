#!/usr/bin/env python3
"""
Qwen3-VL-2B-Instruct ONNX (int4 / q4) inference with onnxruntime.

Three ONNX graphs (standard transformers.js VL export layout):
  1. embed_tokens         : input_ids                         -> inputs_embeds
  2. vision_encoder       : pixel_values, grid_thw             -> image_embeds (+ maybe deepstack feats)
  3. decoder_model_merged : inputs_embeds, attention_mask,
                            position_ids (3D MRoPE), past_kv.* -> logits, present.*

Image preprocessing and the 3D MRoPE position ids are taken from HF transformers
so they match the trained model byte-for-byte. ONNX runs only the (int4) forward
passes. Greedy decoding; swap in sampling if you want.

    pip install -U onnxruntime transformers huggingface_hub pillow numpy torch

Run Step 0 (download + the inspection snippet from the chat) BEFORE this, and
confirm the decoder's input names match what is fed below.
"""
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl import modeling_qwen3_vl

# ----------------------------- config ---------------------------------------
MODEL_DIR = "Qwen3-VL-2B-Instruct-ONNX"
ONNX_DIR  = f"{MODEL_DIR}/onnx"
DTYPE_TAG = "q4"              # int4 weights, fp32 activations. Use "q4f16" for fp16 activations.
NP_IO     = np.float32        # set to np.float16 if DTYPE_TAG == "q4f16"
MAX_NEW   = 256
PROVIDERS = ["CUDAExecutionProvider"]   # e.g. ["CUDAExecutionProvider", "CPUExecutionProvider"]

IMAGE = "/home/pushkar/Desktop/instant-pot-dal-rice-recipe-500x375.jpg"  # url or local path
PROMPT = "Identify the only the indian food items that are present in the image"

# ----------------------------- load -----------------------------------------
config = AutoConfig.from_pretrained(MODEL_DIR)
txt    = getattr(config, "text_config", config)          # Qwen3-VL nests the LLM config
processor = AutoProcessor.from_pretrained(MODEL_DIR)

num_layers   = txt.num_hidden_layers
num_kv_heads = txt.num_key_value_heads
head_dim     = getattr(txt, "head_dim", txt.hidden_size // txt.num_attention_heads)
image_token_id = config.image_token_id

eos_ids = getattr(txt, "eos_token_id", None) or getattr(config, "eos_token_id", None)
eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else ([eos_ids] if eos_ids is not None else [])
eos_ids = set(eos_ids) | {processor.tokenizer.eos_token_id}
eos_ids.discard(None)

def make_session(name):
    return ort.InferenceSession(f"{ONNX_DIR}/{name}_{DTYPE_TAG}.onnx", providers=PROVIDERS)

embed_sess  = make_session("embed_tokens")
vision_sess = make_session("vision_encoder")
dec_sess    = make_session("decoder_model_merged")

dec_in_names  = [i.name for i in dec_sess.get_inputs()]
dec_out_names = [o.name for o in dec_sess.get_outputs()]

def expected_dtype(session, input_name, default=NP_IO):
    t = {i.name: i.type for i in session.get_inputs()}.get(input_name)
    return {"tensor(float)": np.float32, "tensor(float16)": np.float16}.get(t, default)

# ----------------------------- build inputs ---------------------------------
messages = [{
    "role": "user",
    "content": [{"type": "image", "image": IMAGE}, {"type": "text", "text": PROMPT}],
}]
enc = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
)
input_ids      = enc["input_ids"]            # (1, L)  int64
attention_mask = enc["attention_mask"]       # (1, L)
pixel_values   = enc["pixel_values"]         # (num_patches, feat)
image_grid_thw = enc["image_grid_thw"]       # (num_images, 3)

# ----------------------------- 3D MRoPE position ids -------------------------
# get_rope_index only reads self.config, so bind it to a thin shim (no weights).
class _RopeShim:
    # get_rope_index only reads self.config and calls self.get_vision_position_ids,
    # so bind that method too (it uses no other instance state).
    get_vision_position_ids = modeling_qwen3_vl.Qwen3VLModel.get_vision_position_ids
    def __init__(self, cfg): self.config = cfg

# Newer transformers require mm_token_type_ids (text=0, image=1, video=2),
# normally returned by the processor. Derive it if the processor didn't.
mm_token_type_ids = enc.get("mm_token_type_ids")
if mm_token_type_ids is None:
    mm_token_type_ids = torch.zeros_like(input_ids)
    mm_token_type_ids[input_ids == config.image_token_id] = 1
    vid = getattr(config, "video_token_id", None)
    if vid is not None:
        mm_token_type_ids[input_ids == vid] = 2

position_ids, _ = modeling_qwen3_vl.Qwen3VLModel.get_rope_index(
    _RopeShim(config), input_ids, mm_token_type_ids,
    image_grid_thw=image_grid_thw, video_grid_thw=None,
    attention_mask=attention_mask,
)                                            # (3, 1, L)
# NOTE: get_rope_index's signature shifts between transformers versions. If this
# raises, `pip install -U transformers` and check the arg names for your version.

# ----------------------------- text + vision embeddings ----------------------
inputs_embeds = embed_sess.run(None, {"input_ids": input_ids.numpy().astype(np.int64)})[0]
inputs_embeds = inputs_embeds.astype(NP_IO)

# Map feeds by inspecting the vision encoder's actual input names.
vfeed = {}
for i in vision_sess.get_inputs():
    if "pixel" in i.name:
        vfeed[i.name] = pixel_values.numpy().astype(expected_dtype(vision_sess, i.name))
    elif "grid" in i.name:
        vfeed[i.name] = image_grid_thw.numpy().astype(np.int64)
vision_out = vision_sess.run(None, vfeed)
image_embeds = vision_out[0].astype(NP_IO)   # (num_image_tokens, hidden)

# >>> DEEPSTACK: if vision_out has extra tensors AND dec_in_names lists extra
# >>> inputs (e.g. "deepstack_image_embeds"), feed them through. Inspect to map.
deepstack_feed = {}
# Example once you know the names:
# deepstack_feed["deepstack_image_embeds"] = vision_out[1].astype(NP_IO)

# ----------------------------- scatter image embeds --------------------------
ids = input_ids.numpy()[0]
img_pos = np.where(ids == image_token_id)[0]
assert len(img_pos) == image_embeds.shape[0], \
    f"image-token count {len(img_pos)} != vision embeds {image_embeds.shape[0]}"
inputs_embeds[0, img_pos, :] = image_embeds

# ----------------------------- autoregressive decode -------------------------
pos  = position_ids.numpy().astype(np.int64)             # (3,1,L) -> (3,1,1) after prefill
attn = attention_mask.numpy().astype(np.int64)
past = {f"past_key_values.{i}.{kv}": np.zeros((1, num_kv_heads, 0, head_dim), NP_IO)
        for i in range(num_layers) for kv in ("key", "value")}

emb = inputs_embeds
generated = []
for _ in range(MAX_NEW):
    feed = {"inputs_embeds": emb, "attention_mask": attn, "position_ids": pos,
            **past, **deepstack_feed}
    feed = {k: v for k, v in feed.items() if k in dec_in_names}  # drop anything not expected
    out = dec_sess.run(None, feed)

    logits = out[dec_out_names.index("logits")]
    next_id = int(logits[0, -1].argmax())                # greedy
    if next_id in eos_ids:
        break
    generated.append(next_id)

    # roll KV cache: present.* -> past_key_values.*
    past = {f"past_key_values.{i}.{kv}": out[dec_out_names.index(f"present.{i}.{kv}")]
            for i in range(num_layers) for kv in ("key", "value")}
    # next-token embedding
    emb  = embed_sess.run(None, {"input_ids": np.array([[next_id]], np.int64)})[0].astype(NP_IO)
    attn = np.concatenate([attn, np.ones((1, 1), np.int64)], axis=1)
    # advance MRoPE: for plain text continuation all 3 dims share the next index
    pos  = np.full((3, 1, 1), int(pos.max()) + 1, np.int64)
    deepstack_feed = {}  # only relevant during prefill

print(processor.batch_decode([generated], skip_special_tokens=True)[0])