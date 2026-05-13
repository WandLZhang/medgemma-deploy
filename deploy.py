"""
Deploy MedGemma 27B-it on Vertex AI with H100.

Usage:
    export GCP_PROJECT_ID=wz-medgemma
    export HF_TOKEN=hf_xxx
    source .venv/bin/activate && python deploy.py

    # Force a specific region:
    GCP_REGION=us-west1 python deploy.py

Deploys medgemma-27b-it on a dedicated Vertex AI endpoint with true
SSE streaming via :streamRawPredict. Tries multiple regions if capacity
is unavailable. Saves endpoint info to endpoint.json for other scripts.

References:
    - https://developers.google.com/health-ai-developer-foundations/medgemma/serving-api
    - https://github.com/Google-Health/medgemma
"""

import json
import os
import subprocess
import sys
import time

import google.auth
import google.auth.transport.requests
import requests as http_requests
from google.cloud import aiplatform

PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "wz-medgemma")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

MODEL_ID = "google/medgemma-27b-it"
DISPLAY_NAME = "medgemma-27b-it"

SERVE_IMAGE = (
    "us-docker.pkg.dev/vertex-ai/vertex-vision-model-garden-dockers/"
    "pytorch-vllm-serve:20250430_0916_RC00_maas"
)

# 1x H100 with FP8 KV cache for extended context (~65K tokens)
# Full 128K requires multi-GPU (a3-highgpu-4g) — needs quota increase:
#   Console > Quotas > filter: CustomModelServingH100GPUsPerProjectPerRegion
#   Request increase to 4+ GPUs
#   Then: MACHINE_TYPE=a3-highgpu-4g, ACCELERATOR_COUNT=4, TP=2, max-model-len=131072
MACHINE_TYPE = "a3-highgpu-1g"
ACCELERATOR_TYPE = "NVIDIA_H100_80GB"
ACCELERATOR_COUNT = 1

# Regions to try, ordered by Vertex AI pooled H100 availability
REGIONS = os.environ.get("GCP_REGION", "").split(",") if os.environ.get("GCP_REGION") else [
    "us-west1",
    "us-central1",
    "europe-west4",
    "asia-southeast1",
    "us-east5",
]

ENDPOINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "endpoint.json")


def get_project_number(project_id):
    result = subprocess.run(
        ["gcloud", "projects", "describe", project_id, "--format=value(projectNumber)"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else project_id


def get_credentials():
    credentials, _ = google.auth.default()
    credentials.refresh(google.auth.transport.requests.Request())
    return credentials


def create_dedicated_endpoint(project_id, region, display_name, credentials):
    url = f"https://{region}-aiplatform.googleapis.com/v1/projects/{project_id}/locations/{region}/endpoints"
    resp = http_requests.post(url, json={
        "displayName": display_name,
        "dedicatedEndpointEnabled": True,
    }, headers={
        "Authorization": f"Bearer {credentials.token}",
        "Content-Type": "application/json",
    })

    if resp.status_code != 200:
        return None, None, f"HTTP {resp.status_code}: {resp.text[:200]}"

    operation = resp.json()
    op_name = operation.get("name", "")

    for _ in range(60):
        op_resp = http_requests.get(
            f"https://{region}-aiplatform.googleapis.com/v1/{op_name}",
            headers={"Authorization": f"Bearer {credentials.token}"},
        )
        op_data = op_resp.json()
        if op_data.get("done"):
            if "error" in op_data:
                return None, None, str(op_data["error"])
            endpoint_name = op_data.get("response", {}).get("name", "")
            endpoint_id = endpoint_name.split("/")[-1]

            ep_resp = http_requests.get(
                f"https://{region}-aiplatform.googleapis.com/v1/{endpoint_name}",
                headers={"Authorization": f"Bearer {credentials.token}"},
            )
            dedicated_dns = ep_resp.json().get("dedicatedEndpointDns", "") if ep_resp.status_code == 200 else ""
            return endpoint_id, dedicated_dns, None
        time.sleep(5)

    return None, None, "Timed out"


def save_endpoint_info(endpoint_id, region, dedicated_dns, project_id, project_number):
    info = {
        "endpoint_id": endpoint_id,
        "region": region,
        "dedicated_dns": dedicated_dns,
        "project_id": project_id,
        "project_number": project_number,
        "model": MODEL_ID,
        "machine_type": MACHINE_TYPE,
        "accelerator": f"{ACCELERATOR_COUNT}x {ACCELERATOR_TYPE}",
        "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(ENDPOINT_FILE, "w") as f:
        json.dump(info, f, indent=2)
    print(f"  Saved to: {ENDPOINT_FILE}")


def load_endpoint_info():
    if os.path.exists(ENDPOINT_FILE):
        with open(ENDPOINT_FILE) as f:
            return json.load(f)
    return None


def upload_model(region):
    aiplatform.init(project=PROJECT_ID, location=region)

    return aiplatform.Model.upload(
        display_name=DISPLAY_NAME,
        serving_container_image_uri=SERVE_IMAGE,
        serving_container_environment_variables={
            "MODEL_ID": MODEL_ID,
            "DEPLOY_SOURCE": "notebook",
            "HUGGING_FACE_HUB_TOKEN": HF_TOKEN,
        },
        serving_container_args=[
            "python", "-m", "vllm.entrypoints.openai.api_server",
            f"--model={MODEL_ID}",
            "--host=0.0.0.0",
            "--port=7080",
            f"--tensor-parallel-size={ACCELERATOR_COUNT}",
            "--max-model-len=65536",
            "--kv-cache-dtype=fp8_e4m3",
            "--gpu-memory-utilization=0.95",
            "--dtype=bfloat16",
            "--trust-remote-code",
        ],
        serving_container_ports=[7080],
        serving_container_predict_route="/v1/chat/completions",
        serving_container_health_route="/health",
    )


def main():
    if not HF_TOKEN:
        print("ERROR: Set HF_TOKEN environment variable", file=sys.stderr)
        sys.exit(1)

    project_number = get_project_number(PROJECT_ID)
    credentials = get_credentials()

    print(f"Project:  {PROJECT_ID} ({project_number})")
    print(f"Model:    {MODEL_ID}")
    print(f"Machine:  {MACHINE_TYPE} + {ACCELERATOR_COUNT}x {ACCELERATOR_TYPE}")
    print(f"Regions:  {', '.join(REGIONS)}")
    print()

    for region in REGIONS:
        print(f"{'='*60}")
        print(f"  Trying region: {region}")
        print(f"{'='*60}")

        try:
            print(f"  [1/3] Uploading model to {region}...")
            model = upload_model(region)
            print(f"    Model: {model.resource_name}")

            print(f"  [2/3] Creating dedicated endpoint in {region}...")
            endpoint_id, dedicated_dns, err = create_dedicated_endpoint(
                PROJECT_ID, region, f"{DISPLAY_NAME}-endpoint", credentials
            )
            if err:
                print(f"    Failed: {err}")
                print(f"    Cleaning up model...")
                model.delete()
                continue

            print(f"    Endpoint ID:  {endpoint_id}")
            print(f"    Dedicated DNS: {dedicated_dns or '(provisioning...)'}")

            print(f"  [3/3] Deploying model in {region} (15-30 min)...")
            aiplatform.init(project=PROJECT_ID, location=region)
            endpoint = aiplatform.Endpoint(endpoint_name=endpoint_id)

            model.deploy(
                endpoint=endpoint,
                machine_type=MACHINE_TYPE,
                accelerator_type=ACCELERATOR_TYPE,
                accelerator_count=ACCELERATOR_COUNT,
                min_replica_count=1,
                max_replica_count=4,
                deploy_request_timeout=3600,
            )

            # Re-fetch dedicated DNS (may have been provisioned during deploy)
            ep_resp = http_requests.get(
                f"https://{region}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{region}/endpoints/{endpoint_id}",
                headers={"Authorization": f"Bearer {credentials.token}"},
            )
            if ep_resp.status_code == 200:
                dedicated_dns = ep_resp.json().get("dedicatedEndpointDns", dedicated_dns)

            save_endpoint_info(endpoint_id, region, dedicated_dns, PROJECT_ID, project_number)

            print()
            print("=" * 60)
            print("  DEPLOYMENT COMPLETE")
            print("=" * 60)
            print(f"  Endpoint ID:     {endpoint_id}")
            print(f"  Region:          {region}")
            print(f"  Dedicated DNS:   {dedicated_dns or 'N/A'}")
            print(f"  Machine:         {MACHINE_TYPE} + {ACCELERATOR_COUNT}x {ACCELERATOR_TYPE}")
            print(f"  Replicas:        min=1, max=4")
            print(f"  Streaming:       {'Yes (:streamRawPredict)' if dedicated_dns else 'Buffered (:rawPredict)'}")
            print()
            print(f"  Demo:")
            print(f"    python stream_demo.py --endpoint-id {endpoint_id} --region {region}")
            print(f"    python stream_demo.py --endpoint-id {endpoint_id} --region {region} --image test_images/Infection.jpg")
            print()
            print(f"  Tests:")
            print(f"    python test_inference.py --endpoint-id {endpoint_id} --region {region}")
            print("=" * 60)
            return

        except Exception as e:
            err_str = str(e)
            if "503" in err_str or "unavailable" in err_str.lower():
                print(f"    H100 unavailable in {region}, trying next...")
                # Clean up model (endpoint may already be deleted or not created)
                try:
                    model.delete()
                except:
                    pass
                try:
                    aiplatform.init(project=PROJECT_ID, location=region)
                    for ep in aiplatform.Endpoint.list():
                        if DISPLAY_NAME in ep.display_name:
                            ep.delete(force=True)
                except:
                    pass
                continue
            elif "org policy" in err_str.lower() or "resourceLocations" in err_str:
                print(f"    Org policy blocks {region}, trying next...")
                try:
                    model.delete()
                except:
                    pass
                continue
            else:
                print(f"    Unexpected error: {err_str[:200]}")
                raise

    print()
    print("ERROR: All regions exhausted. No H100 capacity available.")
    print("  Try again later or request quota increase.")
    sys.exit(1)


if __name__ == "__main__":
    main()
