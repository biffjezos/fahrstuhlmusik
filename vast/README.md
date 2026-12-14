# Vast.ai deployment template

1. Build/push the backend image from `backend/` to a container registry.
2. In Vast.ai, create a template using that image.
3. Select a CUDA-capable GPU instance and enable the NVIDIA runtime.
4. Expose TCP port `8080`.
5. Set `PORT=8080`, `DATA_DIR=/app/data`, and a strong random `API_TOKEN`.
6. Mount persistent volume storage at `/app/data`.
7. Set instance to `public`
7. Start the instance and use its HTTPS reverse proxy or put a TLS reverse proxy in front of port 8080.

The app's browser field expects the backend URL and the **application API token**. Do not put a Vast.ai account API token in the browser. A Vast.ai account token is a control-plane credential and should remain server-side.

This is a reproducible deployment recipe, not a pre-created Vast.ai template ID. The image must first be built and published to a registry you control.
