#!/usr/bin/env python3
"""
VLM Server Manager
Starts the Qwen2.5-VL-7B-Instruct vLLM server, waits until it's ready,
then provides a simple prompting interface.
"""

import subprocess
import time
import sys
import os
import requests
import socket
import base64
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────────
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
PORT  = 8000

def get_host_ip() -> str:
    """Return the primary LAN IP (same logic as `hostname -I | awk '{print $1}'`)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()

HOST     = get_host_ip()
BASE_URL = f"http://{HOST}:{PORT}"
HEALTH   = f"{BASE_URL}/health"
CHAT     = f"{BASE_URL}/v1/chat/completions"

VLLM_CMD = [
    "vllm", "serve", MODEL,
    "--port", str(PORT),
    "--max-model-len", "2048",
    "--gpu-memory-utilization", "0.85",
    "--quantization", "bitsandbytes",
    "--load-format", "bitsandbytes",
    "--mm-processor-kwargs", '{"max_pixels": 360448}',
    "--limit-mm-per-prompt", '{"image": 1, "video": 0}',
    "--max-num-seqs", "4",
]

ENV = {**os.environ, "PYTORCH_ALLOC_CONF": "expandable_segments:True"}


# ── Server lifecycle ───────────────────────────────────────────────────────────
def is_server_up() -> bool:
    try:
        r = requests.get(HEALTH, timeout=2)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def start_server() -> subprocess.Popen:
    print(f"[*] Starting vLLM server for {MODEL} on {BASE_URL} ...")
    proc = subprocess.Popen(
        VLLM_CMD,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc


def wait_for_server(proc: subprocess.Popen, timeout: int = 300) -> bool:
    """Poll /health until the server is up or timeout is reached."""
    deadline = time.time() + timeout
    dots = 0
    while time.time() < deadline:
        if proc.poll() is not None:
            print("\n[!] Server process exited unexpectedly.")
            return False
        if is_server_up():
            print("\n[+] Server is ready!")
            return True
        print(".", end="", flush=True)
        dots += 1
        if dots % 40 == 0:
            print()
        time.sleep(3)
    print("\n[!] Timed out waiting for server.")
    return False


# ── Inference helpers ──────────────────────────────────────────────────────────
def chat(messages: list, max_tokens: int = 512) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    r = requests.post(CHAT, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_image_message(prompt: str, image_path: str) -> dict:
    ext = Path(image_path).suffix.lower().lstrip(".")
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
            "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")
    return {
        "role": "user",
        "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:{mime};base64,{encode_image(image_path)}"}},
            {"type": "text", "text": prompt},
        ],
    }


# ── Interactive loop ───────────────────────────────────────────────────────────
def interactive_loop():
    print("\n" + "="*60)
    print(" VLM Interactive Prompt")
    print(" Commands:")
    print("   :image <path> <prompt>  — send an image + text prompt")
    print("   :reset                  — clear conversation history")
    print("   :quit / Ctrl-C          — exit")
    print("="*60 + "\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[*] Exiting.")
            break

        if not user_input:
            continue

        if user_input.lower() in (":quit", ":exit", "exit", "quit"):
            print("[*] Exiting.")
            break

        if user_input.lower() == ":reset":
            history = []
            print("[*] Conversation history cleared.")
            continue

        if user_input.lower().startswith(":image "):
            # :image /path/to/img.jpg Describe this image
            parts = user_input[7:].split(" ", 1)
            if len(parts) < 2:
                print("[!] Usage: :image <path> <prompt>")
                continue
            img_path, prompt = parts
            if not os.path.isfile(img_path):
                print(f"[!] File not found: {img_path}")
                continue
            msg = build_image_message(prompt, img_path)
            history = [msg]          # vision turns work best standalone
        else:
            history.append({"role": "user", "content": user_input})

        try:
            reply = chat(history)
        except Exception as e:
            print(f"[!] Request failed: {e}")
            continue

        print(f"\nAssistant: {reply}\n")
        history.append({"role": "assistant", "content": reply})


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    proc = None

    # If server is already running, skip startup
    if is_server_up():
        print(f"[*] Server already running at {BASE_URL}.")
    else:
        proc = start_server()
        if not wait_for_server(proc):
            if proc:
                proc.terminate()
            sys.exit(1)

    try:
        interactive_loop()
    finally:
        if proc is not None:
            print("[*] Shutting down vLLM server...")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            print("[*] Server stopped.")


if __name__ == "__main__":
    main()