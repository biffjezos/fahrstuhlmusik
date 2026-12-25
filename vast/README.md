# Vast.ai GPU deployment

1. Build and publish the backend image from `backend/Dockerfile`. Use the tag `build-<short commit ID>` of the successful "Build and publish" run; the app and `/health` show the same ID.
2. Create a Vast.ai template using the published image.
3. Select an NVIDIA GPU and enable the NVIDIA runtime.
4. Map no port: the server listens on `127.0.0.1` only and is reached through the tunnel (step 8) or SSH (step 9).
5. Mount persistent storage at `/app/data`.
6. Copy every setting from `template.env` into the Vast.ai template. Replace:
   - `API_TOKEN` with a random application secret of at least 32 characters. The server does not start without it.
   - `ALLOWED_ORIGINS` with the GitHub Pages origin (scheme + host). Several origins are separated by commas.
7. Under **Settings** in the app, choose what trains and generates. Nothing falls back to another backend.
8. With `CLOUDFLARE_TUNNEL=quick`, the entrypoint starts a temporary Cloudflare tunnel and prints `Server address: https://...` in the instance log. If no tunnel can be made, the server keeps running; restart the instance to ask again. If you use your own HTTPS reverse proxy, set `CLOUDFLARE_TUNNEL` to an empty value. A proxy on the same machine reaches `127.0.0.1:8080`; a platform that terminates TLS from outside also needs `BIND_ADDRESS=0.0.0.0`.
9. Without Cloudflare: set `CLOUDFLARE_TUNNEL` to an empty value and forward the port over SSH from your computer, `ssh -p <ssh-port> -L 8080:localhost:8080 root@<instance-host>`, then use `http://localhost:8080` as the backend URL. The browser may ask to allow local network access; Safari blocks it. If you use Vast's SSH launch mode, it replaces the image entrypoint, so add `bash /usr/local/bin/docker-entrypoint.sh` as the on-start script.
10. Rent a host whose maximum CUDA version is 12.9 or newer.
11. Start the instance. Enter the printed backend URL and the same application `API_TOKEN` in the frontend.

## Environment variables

- `PORT`: HTTP port (8080).
- `TRUSTED_PROXY_HOPS`: how many proxies in front of the server add the client address to `X-Forwarded-For`. Default 0; the quick tunnel sets 1 itself. Set it only if the server cannot be reached around those proxies. After 20 wrong tokens in 5 minutes an address has to wait.
- `BIND_ADDRESS`: where the server listens. Default `127.0.0.1`; set `0.0.0.0` only behind something that terminates TLS, without the quick tunnel.
- `DATA_DIR`: persistent application data path (/app/data).
- `API_TOKEN`: application bearer token; not your Vast.ai account API key.
- `ENABLE_CPU`: `1` also offers the server's CPU.
- `ALLOWED_ORIGINS`: the frontend's origins, separated by commas, required by the backend CORS configuration. A page address is cut to scheme, host and port; a wildcard is refused.
- `CLOUDFLARE_TUNNEL`: `quick` for a temporary Cloudflare URL, or empty when using your own HTTPS proxy.

The image holds the Rust server and the EnCodec weights. Deployment still needs a real Vast.ai GPU smoke test. Keep `/app/data` persistent so datasets, model artifacts and training checkpoints survive instance restarts.
