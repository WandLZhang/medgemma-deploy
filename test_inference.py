"""
Test MedGemma 27B-it deployed on Vertex AI.

Usage:
    python test_inference.py
    python test_inference.py --endpoint-id ENDPOINT_ID --region us-west1

All tests stream responses token-by-token to terminal.
Reads endpoint info from endpoint.json (created by deploy.py).
Test images from Google's rad_explain demo (google/rad_explain HF Space).
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time

import google.auth
import google.auth.transport.requests
import requests

ENDPOINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "endpoint.json")

TESTS = {
    "CT-Tumor.jpg": "Axial contrast CT — 33x25mm enhancing central right middle lobe mass, endobronchial invasion, favors carcinoid",
    "Effusion2.jpg": "PA chest X-ray — small-to-medium right pleural effusion with basilar atelectasis",
    "Infection.jpg": "PA chest X-ray — bilateral heterogeneous opacities, right-predominant, consistent with infection",
    "Lymphadenopathy2.jpg": "PA chest X-ray — aortopulmonary window soft tissue bulge, calcified mediastinal lymph nodes",
    "Nodule3.jpg": "PA chest X-ray — 1.5cm nodule in lateral upper/mid left lung",
    "Nodule5.jpg": "PA chest X-ray — 2cm well-circumscribed round nodule in medial mid right lung",
}


def load_endpoint_info():
    if os.path.exists(ENDPOINT_FILE):
        with open(ENDPOINT_FILE) as f:
            return json.load(f)
    return None


def get_url_and_token(project, region, endpoint_id):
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
    else:
        url = (
            f"https://{region}-aiplatform.googleapis.com/v1/"
            f"projects/{project_num}/locations/{region}/"
            f"endpoints/{endpoint_id}:rawPredict"
        )

    return credentials.token, url


def stream_request(url, token, payload):
    payload["stream"] = True

    start = time.time()
    ttft = None
    token_count = 0

    resp = requests.post(url, json=payload, headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }, stream=True)

    if resp.status_code != 200:
        print(f"  ERROR {resp.status_code}: {resp.text[:300]}", flush=True)
        return False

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

        if content:
            token_count += 1
            sys.stdout.write(content)
            sys.stdout.flush()

    elapsed = time.time() - start
    gen_time = elapsed - (ttft or elapsed)
    sys.stdout.write("\n")
    if ttft and gen_time > 0:
        sys.stdout.write(f"  [{token_count} tokens | TTFT {ttft*1000:.0f}ms | {token_count/gen_time:.1f} tok/s | total {elapsed:.1f}s]\n")
    sys.stdout.flush()
    print()
    return resp.status_code == 200


def test_text(url, token):
    print("=" * 60)
    print("TEST 1: Text — bacterial vs viral pneumonia")
    print("=" * 60)
    print()

    return stream_request(url, token, {
        "model": "google/medgemma-27b-it",
        "messages": [
            {"role": "system", "content": "You are an expert physician."},
            {"role": "user", "content": "What are the key clinical and lab findings that differentiate bacterial from viral pneumonia?"},
        ],
        "max_tokens": 300,
    })


def test_multimodal(url, token, image_path, description):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    ext = image_path.rsplit(".", 1)[-1].lower()
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"

    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Ground truth: {description}")
    print()

    return stream_request(url, token, {
        "model": "google/medgemma-27b-it",
        "messages": [
            {"role": "system", "content": "You are an expert radiologist. Provide a structured report with FINDINGS and IMPRESSION."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": "Describe the findings in this medical image."},
            ]},
        ],
        "max_tokens": 400,
    })


def main():
    parser = argparse.ArgumentParser(description="Test MedGemma 27B-it on Vertex AI")
    parser.add_argument("--endpoint-id", help="Vertex AI endpoint ID (default: from endpoint.json)")
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "wz-medgemma"))
    parser.add_argument("--region", help="GCP region (default: from endpoint.json)")
    args = parser.parse_args()

    ep_info = load_endpoint_info()
    endpoint_id = args.endpoint_id or (ep_info and ep_info.get("endpoint_id"))
    region = args.region or (ep_info and ep_info.get("region")) or os.environ.get("GCP_REGION", "us-central1")

    if not endpoint_id:
        print("ERROR: No endpoint. Run deploy.py first, or pass --endpoint-id", file=sys.stderr)
        sys.exit(1)

    print(f"Project:  {args.project}")
    print(f"Region:   {region}")
    print(f"Endpoint: {endpoint_id}")
    print()

    token, url = get_url_and_token(args.project, region, endpoint_id)

    passed = 0
    total = 0

    total += 1
    if test_text(url, token):
        passed += 1

    img_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_images")
    for img_name, description in TESTS.items():
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            print(f"  SKIP {img_name}: not found")
            continue

        print("=" * 60)
        print(f"TEST {total + 1}: Multimodal — {img_name}")
        print("=" * 60)

        total += 1
        if test_multimodal(url, token, img_path, description):
            passed += 1

    print("=" * 60)
    print(f"  {passed}/{total} TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
