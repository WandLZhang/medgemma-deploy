# MedGemma 27B-it on Vertex AI

Deploy [MedGemma 27B-it](https://huggingface.co/google/medgemma-27b-it) on a dedicated Vertex AI endpoint with H100 GPU using vLLM. Supports text, multimodal (medical image + text), and true token-by-token streaming.

MedGemma is Google's medical multimodal model built on Gemma 3 with a SigLIP vision encoder pre-trained on medical imagery (radiology, dermatology, ophthalmology, histopathology).

## Quick start

```bash
export GCP_PROJECT_ID=your-project-id
export HF_TOKEN=your-huggingface-token

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python deploy.py
```

Deployment tries multiple regions automatically (us-west1 → us-central1 → europe-west4 → asia-southeast1 → us-east5) and saves endpoint info to `endpoint.json`. Takes ~20-30 min.

Once deployed, try the streaming demo:

```bash
# Text streaming
python stream_demo.py

# Multimodal streaming with chest X-ray
python stream_demo.py --image test_images/Infection.jpg

# Custom prompt
python stream_demo.py --prompt "What causes pleural effusion?"
```

Run the full test suite:

```bash
python test_inference.py
```

All scripts auto-read `endpoint.json` — no need to pass endpoint IDs after deploy.

## What gets deployed

| Setting | Value |
|---------|-------|
| Model | `google/medgemma-27b-it` (27B params, ~54GB BF16) |
| GPU | 1x NVIDIA H100 80GB via Vertex AI pooled accelerators |
| Serving | vLLM with `/v1/chat/completions` (OpenAI-compatible) |
| Endpoint | Dedicated (supports `:streamRawPredict` for true SSE) |
| KV cache | FP8 (`fp8_e4m3`) for extended context (~65K tokens) |
| Scaling | min=1 (always warm), max=4 (autoscale on traffic) |
| Streaming | True token-by-token SSE via dedicated endpoint |
| Multimodal | Yes — base64-encoded images in chat messages |

## Extending context to 128K

The default deployment uses 1x H100 with FP8 KV cache (~65K context). For the full native 128K context window:

1. **Request quota increase**: Go to [Quotas page](https://console.cloud.google.com/iam-admin/quotas), filter for `CustomModelServingH100GPUsPerProjectPerRegion`, request increase to 4+ GPUs
2. **Update deploy.py**: Change `MACHINE_TYPE` to `a3-highgpu-4g`, `ACCELERATOR_COUNT` to `4`, `tensor-parallel-size` to `2`, `max-model-len` to `131072`
3. **Redeploy**: `python deploy.py`

## Access requirements

MedGemma is gated. Before deploying:

1. Accept the [Health AI Developer Foundations Terms](https://developers.google.com/health-ai-developer-foundations/terms)
2. Request access on [HuggingFace](https://huggingface.co/google/medgemma-27b-it) (instant approval)
3. Create a [HuggingFace access token](https://huggingface.co/docs/hub/security-tokens) with read access

## Calling the endpoint

### Text query

```python
from google.cloud import aiplatform
import json

aiplatform.init(project="your-project", location="us-west1")
endpoint = aiplatform.Endpoint("ENDPOINT_ID")

response = endpoint.raw_predict(
    body=json.dumps({
        "model": "google/medgemma-27b-it",
        "messages": [
            {"role": "system", "content": "You are an expert physician."},
            {"role": "user", "content": "What are the diagnostic criteria for diabetic retinopathy?"},
        ],
        "max_tokens": 300,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(response.text)["choices"][0]["message"]["content"])
```

### Multimodal (medical image + text)

Images must be base64-encoded (the vLLM container cannot fetch external URLs):

```python
import base64

with open("test_images/Infection.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

response = endpoint.raw_predict(
    body=json.dumps({
        "model": "google/medgemma-27b-it",
        "messages": [
            {"role": "system", "content": "You are an expert radiologist."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "Describe the findings in this chest X-ray."},
            ]},
        ],
        "max_tokens": 400,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
```

### Streaming

Dedicated endpoints support true token-by-token SSE via `:streamRawPredict`. See `stream_demo.py` for a complete example with spinner, TTFT measurement, and decode speed stats.

```python
import requests, google.auth, google.auth.transport.requests

credentials, _ = google.auth.default()
credentials.refresh(google.auth.transport.requests.Request())

resp = requests.post(
    "https://DEDICATED_DNS/v1/projects/PROJECT_NUM/locations/REGION/endpoints/ENDPOINT_ID:streamRawPredict",
    json={
        "model": "google/medgemma-27b-it",
        "messages": [{"role": "user", "content": "What causes pneumonia?"}],
        "max_tokens": 300,
        "stream": True,
    },
    headers={"Authorization": f"Bearer {credentials.token}", "Content-Type": "application/json"},
    stream=True,
)
for line in resp.iter_lines():
    if line and line.decode().startswith("data: ") and line.decode()[6:] != "[DONE]":
        token = json.loads(line.decode()[6:])["choices"][0].get("delta", {}).get("content", "")
        if token:
            print(token, end="", flush=True)
```

**Note:** Shared endpoints (`:rawPredict`) buffer the entire response — you get all tokens at once. Dedicated endpoints (`:streamRawPredict`) stream token by token. `deploy.py` creates dedicated endpoints by default.

## Test images

Included test images from [Google's rad_explain demo](https://huggingface.co/spaces/google/rad_explain) with reference radiology reports:

| Image | Modality | Key Finding |
|-------|----------|-------------|
| `CT-Tumor.jpg` | Axial contrast CT | 33x25mm enhancing central right middle lobe mass, endobronchial invasion, favors carcinoid |
| `Effusion2.jpg` | PA chest X-ray | Small-to-medium right pleural effusion with basilar atelectasis |
| `Infection.jpg` | PA chest X-ray | Bilateral heterogeneous opacities in mid/lower lungs, right-predominant, consistent with infection |
| `Lymphadenopathy2.jpg` | PA chest X-ray | Aortopulmonary window soft tissue bulge, calcified enlarged mediastinal lymph nodes |
| `Nodule3.jpg` | PA chest X-ray | 1.5cm nodule in lateral upper/mid left lung, malignancy needs exclusion |
| `Nodule5.jpg` | PA chest X-ray | 2cm well-circumscribed round nodule in medial mid right lung, malignancy needs exclusion |

## Performance

Measured on 1x H100 80GB via Vertex AI dedicated endpoint:

| Metric | Value |
|--------|-------|
| Text speed | ~27-38 tok/s |
| TTFT (streaming) | ~5s |
| Multimodal speed | ~38 tok/s (with base64 image) |
| Deploy time | ~20-30 min |
| Cold start | N/A (min_replica=1, always warm) |

## Cleanup

```bash
python -c "
from google.cloud import aiplatform
aiplatform.init(project='your-project', location='us-west1')
aiplatform.Endpoint('ENDPOINT_ID').delete(force=True)
"
```

## References

- [MedGemma developer hub](https://developers.google.com/health-ai-developer-foundations/medgemma)
- [MedGemma serving API](https://developers.google.com/health-ai-developer-foundations/medgemma/serving-api)
- [Official notebooks](https://github.com/Google-Health/medgemma)
- [rad_explain demo](https://huggingface.co/spaces/google/rad_explain)
- [HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms)
- [Vertex AI dedicated endpoints](https://docs.cloud.google.com/vertex-ai/docs/predictions/get-online-predictions#dedicated-endpoint)
- [Vertex AI streaming](https://docs.cloud.google.com/vertex-ai/docs/predictions/get-online-predictions)
