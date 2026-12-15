# fahrstuhlmusik

## Deployment

1. Clone the repository and deploy the frontend through GitHub Pages Actions.
2. Create a [Vast.ai account](https://cloud.vast.ai/?ref_id=912077&creator_id=912077&name=fdm) and a custom template using the backend image:

```text
Image Path:Tag
ghcr.io/biffjezos/fahrstuhlmusik-backend:latest

Environment Variables
PORT: 8080
DATA_DIR: /app/data
API_TOKEN: <YOUR TOKEN>
CLOUDFLARE_TUNNEL: quick
ALLOWED_ORIGIN: <your GitHub Pages origin, e.g. https://biffjezos.github.io>
```

3. Select a CUDA-capable GPU instance and start it with the template. The backend currently requires CUDA device 0 at startup; CPU-only server startup is not supported.
4. Copy the Cloudflare URL from the instance log and verify that `GET /health` responds.
5. Open the GitHub Pages app and enter the backend URL and API token.
6. Upload the initial Spectral Analysis model, then load, preprocess, and upload audio before training.

The backend image packages the Rust server, Python worker scripts, and the EnCodec/Safetensors Python requirements. PyTorch/torchaudio compatibility with the host's CUDA runtime should be verified when building and running the image on the target GPU environment. Full-Song training remains a transitional Python reference workflow; the Burn-native trainer is not yet wired into the production job lifecycle.

## Current model execution capabilities

The backend currently registers one executable model runtime: **Spectral Analysis**. It trains spectral mean and sampled frame-transition statistics using CUDA kernels and generates short WAV clips from those statistics, also using CUDA. The runtime registry separates HTTP orchestration from each model family's weight validation, training, and generation implementation so future model families can be added behind the same contract.

**This is an experimental statistical baseline, not a neural music generator or a studio-quality song generator.** Full-Song is not currently executable for inference. External pretrained checkpoints are accepted only when their model type and weight format are implemented and registered by this backend; arbitrary PyTorch, ONNX, or other checkpoint files are not currently supported.
