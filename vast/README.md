# Vast.ai GPU deployment

1. Build and publish the backend image from `backend/Dockerfile`. Use the image tag from the successful GitHub Actions image-build run.
2. Create a Vast.ai template using the published image.
3. Select an NVIDIA CUDA-capable GPU and enable the NVIDIA runtime.
4. Expose TCP port `8080`.
5. Mount persistent storage at `/app/data`.
6. Copy every setting from `template.env` into the Vast.ai template. Replace:
   - `API_TOKEN` with a random application secret of at least 32 characters. The server does not start without it.
   - `ALLOWED_ORIGIN` with the exact GitHub Pages origin (scheme + host only, no path or trailing slash).
7. Keep `CODEC_DEVICE=cuda`. CPU fallback is not supported.
8. With `CLOUDFLARE_TUNNEL=quick`, the entrypoint starts a temporary Cloudflare tunnel and prints the public HTTPS URL in the instance log. If you use your own HTTPS reverse proxy, set `CLOUDFLARE_TUNNEL` to an empty value and configure the proxy to reach port 8080.
9. Without Cloudflare: set `CLOUDFLARE_TUNNEL` to an empty value and forward the port over SSH from your computer, `ssh -p <ssh-port> -L 8080:localhost:8080 root@<instance-host>`, then use `http://localhost:8080` as the backend URL. The browser may ask to allow local network access; Safari blocks it. If you use Vast's SSH launch mode, it replaces the image entrypoint, so add `bash /usr/local/bin/docker-entrypoint.sh` as the on-start script.
10. Rent a host whose maximum CUDA version is 12.9 or newer. PyTorch in the image is built for CUDA 12.6 so that Pascal cards (GTX 10-series, Titan Xp) work.
11. Start the instance. Enter the printed backend URL and the same application `API_TOKEN` in the frontend.

## Environment variables

- `PORT`: HTTP port (8080).
- `DATA_DIR`: persistent application data path (/app/data).
- `API_TOKEN`: application bearer token; not your Vast.ai account API key.
- `ALLOWED_ORIGIN`: exact browser frontend origin; required by the backend CORS configuration.
- `CLOUDFLARE_TUNNEL`: `quick` for a temporary Cloudflare URL, or empty when using your own HTTPS proxy.
- `CODEC_DEVICE`: must be `cuda`.
- `CODEC_PYTHON`: Python interpreter installed in the image (/opt/venv/bin/python).

The backend image packages the Rust CUDA server and the EnCodec/Full-Song Python workers. The image build validates imports and Python syntax, but deployment still needs a real Vast.ai GPU smoke test. Keep `/app/data` persistent so datasets, model artifacts and training checkpoints survive instance restarts.
