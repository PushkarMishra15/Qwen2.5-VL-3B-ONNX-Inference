from huggingface_hub import snapshot_download
snapshot_download(
    "onnx-community/Qwen3-VL-2B-Instruct-ONNX",
    local_dir="Qwen3-VL-2B-Instruct-ONNX",
    allow_patterns=["*.json", "*.txt", "*.jinja", "tokenizer*", "*q4*"],  # *q4* grabs q4 + q4f16 (+ .onnx_data sidecars)
)