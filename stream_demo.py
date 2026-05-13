"""
Interactive streaming demo for MedGemma 27B-it on a dedicated Vertex AI endpoint.

Usage:
    python stream_demo.py
    python stream_demo.py --image test_images/Infection.jpg
    python stream_demo.py --prompt "What causes pleural effusion?"

Reads endpoint info from endpoint.json (created by deploy.py).
Uses :streamRawPredict on dedicated endpoints for true token-by-token
SSE streaming.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time

import google.auth
import google.auth.transport.requests
import requests

ENDPOINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "endpoint.json")


def load_endpoint_info():
    if os.path.exists(ENDPOINT_FILE):
        with open(ENDPOINT_FILE) as f:
            return json.load(f)
    return None


def spinner(stop_event, start_time):
    frames = ["⣷", "⣯", "⣟", "⢿", "⡿", "⣾", "⣽", "⣻"]
    i = 0
    while not stop_event.is_set():
        elapsed = time.time() - start_time
        sys.stderr.write(f"\r  {frames[i % len(frames)]}  Waiting for first token... {elapsed:.1f}s  ")
        sys.stderr.flush()
        i += 1
        time.sleep(0.08)
    sys.stderr.write("\r" + " " * 60 + "\r")
    sys.stderr.flush()


def get_endpoint_info(project, region, endpoint_id):
    credentials, _ = google.auth.default()
    credentials.refresh(google.auth.transport.requests.Request())

    result = subprocess.run(
        ["gcloud", "projects", "describe", project, "--format=value(projectNumber)"],
        capture_output=True, text=True,
    )
    project_num = result.stdout.strip() if result.returncode == 0 else project

    ep_url = (
        f"https://{region}-aiplatform.googleapis.com/v1/"
        f"projects/{project}/locations/{region}/endpoints/{endpoint_id}"
    )
    resp = requests.get(ep_url, headers={"Authorization": f"Bearer {credentials.token}"})
    ep_data = resp.json() if resp.status_code == 200 else {}

    dedicated_dns = ep_data.get("dedicatedEndpointDns", "")
    is_dedicated = ep_data.get("dedicatedEndpointEnabled", False)

    if is_dedicated and dedicated_dns:
        url = (
            f"https://{dedicated_dns}/v1/"
            f"projects/{project_num}/locations/{region}/"
            f"endpoints/{endpoint_id}:streamRawPredict"
        )
        method = "streamRawPredict (dedicated, true SSE)"
    else:
        url = (
            f"https://{region}-aiplatform.googleapis.com/v1/"
            f"projects/{project_num}/locations/{region}/"
            f"endpoints/{endpoint_id}:rawPredict"
        )
        method = "rawPredict (shared, buffered)"

    return credentials.token, url, method


def stream(url, token, payload):
    payload["stream"] = True

    stop_spin = threading.Event()
    start = time.time()

    spin_thread = threading.Thread(target=spinner, args=(stop_spin, start), daemon=True)
    spin_thread.start()

    ttft = None
    token_count = 0

    resp = requests.post(url, json=payload, headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }, stream=True)

    if resp.status_code != 200:
        stop_spin.set()
        spin_thread.join()
        sys.stderr.write(f"\n  ERROR {resp.status_code}: {resp.text[:300]}\n")
        return

    for line in resp.iter_lines():
        if not line:
            continue
        decoded = line.decode("utf-8")
        if not decoded.startswith("data: "):
            continue
        data = decoded[6:]
        if data == "[DONE]":
            break

        chunk = json.loads(data)
        delta = chunk["choices"][0].get("delta", {})
        content = delta.get("content", "")

        if content and ttft is None:
            ttft = time.time() - start
            stop_spin.set()
            spin_thread.join()
            sys.stdout.write(f"\n  TTFT: {ttft*1000:.0f}ms\n\n")
            sys.stdout.flush()

        if content:
            token_count += 1
            sys.stdout.write(content)
            sys.stdout.flush()

    full_time = time.time() - start

    if ttft is None:
        stop_spin.set()
        spin_thread.join()
        sys.stdout.write("\n  No tokens received.\n")
        return

    gen_time = full_time - ttft
    sys.stdout.write(f"\n\n")
    sys.stdout.write(f"  ----------------------------------------\n")
    sys.stdout.write(f"  TTFT:            {ttft*1000:.0f} ms\n")
    sys.stdout.write(f"  Generation:      {gen_time:.2f}s ({token_count} tokens)\n")
    sys.stdout.write(f"  Decode speed:    {token_count/gen_time:.1f} tok/s\n")
    sys.stdout.write(f"  Total:           {full_time:.2f}s\n")
    sys.stdout.write(f"  ----------------------------------------\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="MedGemma streaming demo")
    parser.add_argument("--endpoint-id", help="Vertex AI endpoint ID (default: from endpoint.json)")
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "wz-medgemma"))
    parser.add_argument("--region", help="GCP region (default: from endpoint.json)")
    parser.add_argument("--image", help="Path to medical image (jpg/png)")
    parser.add_argument("--prompt", help="Custom prompt")
    args = parser.parse_args()

    ep_info = load_endpoint_info()
    endpoint_id = args.endpoint_id or (ep_info and ep_info.get("endpoint_id"))
    region = args.region or (ep_info and ep_info.get("region")) or os.environ.get("GCP_REGION", "us-central1")

    if not endpoint_id:
        print("ERROR: No endpoint. Run deploy.py first, or pass --endpoint-id", file=sys.stderr)
        sys.exit(1)

    token, url, method = get_endpoint_info(args.project, region, endpoint_id)

    sys.stdout.write(f"\n")
    sys.stdout.write(f"  MedGemma 27B-it Streaming Demo\n")
    sys.stdout.write(f"  {'=' * 40}\n")
    sys.stdout.write(f"  Endpoint: {endpoint_id}\n")
    sys.stdout.write(f"  Region:   {region}\n")
    sys.stdout.write(f"  Method:   {method}\n")
    sys.stdout.flush()

    if args.image:
        with open(args.image, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = args.image.rsplit(".", 1)[-1].lower()
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
        sys.stdout.write(f"  Image:    {os.path.basename(args.image)}\n")
        sys.stdout.flush()

        prompt_text = args.prompt or "Describe the findings in this medical image. Provide FINDINGS and IMPRESSION."
        payload = {
            "model": "google/medgemma-27b-it",
            "messages": [
                {"role": "system", "content": "You are an expert radiologist. Provide a structured report with FINDINGS and IMPRESSION."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": prompt_text},
                ]},
            ],
            "max_tokens": 500,
        }
    else:
        sys.stdout.write(f"  Mode:     text-only (pass --image for multimodal)\n")
        sys.stdout.flush()

        prompt_text = args.prompt or "What are the diagnostic criteria for diabetic retinopathy on fundoscopy?"
        payload = {
            "model": "google/medgemma-27b-it",
            "messages": [
                {"role": "system", "content": "You are an expert physician."},
                {"role": "user", "content": prompt_text},
            ],
            "max_tokens": 400,
        }

    stream(url, token, payload)
    sys.stdout.write(f"\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
