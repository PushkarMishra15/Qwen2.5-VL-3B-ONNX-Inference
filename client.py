"""
CLI client for the Qwen2.5-VL FastAPI server.

Usage examples
──────────────
# Text-only
python client.py --prompt "What is the capital of France?"

# Image + text
python client.py --prompt "Identify the Indian food items." --image /path/to/food.jpg

# Custom server / token limit
python client.py --prompt "Describe this image." --image photo.png \
                 --server http://192.168.1.10:8000 --max-tokens 256
"""

import argparse
import base64
import sys
import json

import requests


DEFAULT_SERVER  = "http://localhost:8000"

INDIAN_FOOD_QUERY = """Analyze the image and identify only Indian food items.

    Return ONLY a JSON object with no additional text Output Format:

    {
        "Item 1": "<dish_name> (<short description>)",
        "Item 2": "<dish_name> (<short description>)",
        "Item 3": "<dish_name> (<short description>)"
    }

    """


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call_generate(server: str, prompt: str, image_path: str | None,
                  max_new_tokens: int) -> str:
    payload: dict = {"prompt": prompt, "max_new_tokens": max_new_tokens}
    if image_path:
        payload["image_b64"] = encode_image(image_path)

    url = f"{server.rstrip('/')}/generate"
    try:
        resp = requests.post(url, json=payload, timeout=300)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit(f"[error] Cannot connect to server at {url}")
    except requests.exceptions.HTTPError as e:
        sys.exit(f"[error] Server returned {resp.status_code}: {resp.text}")

    return resp.json()["text"]


def health_check(server: str) -> bool:
    try:
        r = requests.get(f"{server.rstrip('/')}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL inference client")
    parser.add_argument("--prompt",     default=None,           help="Text prompt (omit to use built-in Indian food query)")
    parser.add_argument("--image",      default=None,           help="Path to image file (optional)")
    parser.add_argument("--server",     default=DEFAULT_SERVER, help="Server base URL")
    parser.add_argument("--max-tokens", default=512, type=int,  help="Max new tokens")
    parser.add_argument("--no-health",  action="store_true",    help="Skip health check")
    args = parser.parse_args()

    # ── Resolve prompt & image ───────────────────────────────────────────────
    # If no --prompt is given, fall back to the built-in Indian food query.
    # The default image matches the original script's hard-coded path but can
    # be overridden with --image.
    DEFAULT_IMAGE = "/home/pushkar/Desktop/Pav-Bhaji-Recipe-Pav-Bhaji-Masala-5.jpg"

    prompt     = args.prompt or INDIAN_FOOD_QUERY
    image_path = args.image  or (DEFAULT_IMAGE if not args.prompt else None)

    # If using the built-in query and no explicit image was supplied, warn if
    # the default path doesn't exist rather than crashing inside requests.
    if image_path and not args.image and not args.prompt:
        import os
        if not os.path.exists(image_path):
            print(f"[warn] Default image not found: {image_path}")
            print("       Pass --image <path> to supply your own image.")
            image_path = None

    if not args.no_health:
        if not health_check(args.server):
            sys.exit(f"[error] Server not reachable at {args.server}")
        print(f"[✓] Server up at {args.server}")

    mode = "image+text" if image_path else "text-only"
    print(f"[→] Sending {mode} request …\n")

    result = call_generate(args.server, prompt, image_path, args.max_tokens)

    print("── Response " + "─" * 50)
    # Pretty-print if the model returned JSON
    try:
        parsed = json.loads(result)
        print(json.dumps(parsed, indent=2, ensure_ascii=False))
    except (json.JSONDecodeError, ValueError):
        print(result)
    print("─" * 62)


if __name__ == "__main__":
    main()