# fahrsthulmusik

1) Clone repository and deploy on Github Pages (from Actions)
2) Create a [vast.ai account](https://cloud.vast.ai/?ref_id=912077&creator_id=912077&name=fdm)
3) Create a custom template. Fill the fields
```
Template name
fsm <arbitrary name>

Image Path:Tag
ghcr.io/biffjezos/fahrstuhlmusik-backend:latest

Environment Variables
PORT: 8080
DATA_DIR: /app/data
API_TOKEN: <YOUR TOKEN>
CLOUDFLARE_TUNNEL: quick
ALLOWED_ORIGIN: <Your github domain eg. https://biffjezos.github.io> no /app_path>
```
5) Select the template (Templates -> My Templates -> fsm or Instances -> Select Template).
6) Find the best suiting machine an GPU backend for your needs and click rent
7) Copy Cloudflare url from the log (eg. FAHRSTUHL ADDRESS: https://biff-is-the-greatest.trycloudflare.com)
8) Try connecting to the backend using the GET ```/health``` route
9) Load your app at github.io
10) Enter the Cloudflare URL and API_TOKEN into the form
11) Download the untrained model fromhttps://github.com/<YOUR GITHUB USER>/fahrstuhlmusik/blob/main/model/initial-model.json
12) Upload Model
13) Load Music, Hit Preprocess and Upload and train when done



## Current model execution capabilities

The backend currently registers one executable model runtime: **Spectral Analysis**. It trains the spectral mean and sampled frame-transition statistics using CUDA kernels and generates short WAV clips from those statistics, also using CUDA. The runtime registry separates HTTP orchestration from each model family's weight validation, training and generation implementation so future model families can be added behind the same contract.

**This is an experimental statistical baseline, not a neural music generator and not a studio-quality song generator.** Full-Song is not currently executable. External pretrained checkpoints are accepted only when their model type and weight format are implemented and registered by this backend; arbitrary PyTorch, ONNX or other checkpoint files are not currently supported.
