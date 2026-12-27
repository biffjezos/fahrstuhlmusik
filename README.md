# fahrstuhlmusik

Fahrstuhlmusik is a music-model workspace: a web page and a server. Train a model on your own recordings and generate music with it, on a server with CUDA, Vulkan or its CPU, or in the browser on your own computer: training with WebGPU, generating with WebGPU or the CPU. Training in the browser runs while the page is open and keeps each checkpoint as the model; it has no resume, so **Train** again continues from the last checkpoint with a new optimizer state.

## User guide

- **[Training quickguide](frontend/quickguide.html)** — deploy the backend, connect the app, load recordings, prepare a dataset and train a model.
- [Detailed training quickguide](docs/QUICKGUIDE_TRAINING.md)

## Vast.ai deployment

1. Deploy the frontend through the repository's GitHub Pages workflow.
2. Build and publish the backend image from `backend/Dockerfile`. Use the tag `build-<short commit ID>` of the successful "Build and publish" run; the app and `/health` show the same ID.
3. Create a Vast.ai template using that image. Copy the variables from `vast/template.env`.
4. Attach persistent storage mounted at `/app/data`.
5. Select an NVIDIA GPU. The server offers CUDA and, where the host passes its driver into the container, Vulkan; `ENABLE_CPU=1` also offers the CPU. It does not start with none of them.
6. Start the instance. With `CLOUDFLARE_TUNNEL=quick`, copy the temporary HTTPS URL printed in the instance log.
7. Open the frontend and, under **Settings**, enter that URL and the configured `API_TOKEN`. The app saves them and tests the connection by itself.

`ALLOWED_ORIGINS` lists the frontend's origins, separated by commas; a wildcard is refused. `API_TOKEN` is an application secret of at least 32 characters (the server does not start without it), not the Vast.ai account API key. Keep `/app/data` on persistent storage.

The server speaks plain HTTP and listens on `127.0.0.1` only. The image reaches it through its Cloudflare quick tunnel (`CLOUDFLARE_TUNNEL=quick`, the default), so mapping port 8080 does not reach it, and if the tunnel fails it is unreachable from outside until a restart. Behind a platform that terminates TLS, set `CLOUDFLARE_TUNNEL=` (empty) and `BIND_ADDRESS=0.0.0.0`. The server refuses to start with the tunnel and another `BIND_ADDRESS`. After 20 wrong tokens in 5 minutes a client address has to wait; behind your own proxy set `TRUSTED_PROXY_HOPS` to the number of proxies, or every client counts as one address.

## Training and generation servers

**Settings → Servers** is the list of your servers: add as many as you like, test each one, change or remove it. A name and address are kept; an API token only until the tab is closed. On the Recordings, Train and Generate pages every step has its own **Where** (this browser or one of the servers) and **Backend** (only what that machine reports), so the steps can use different machines; a choice with one option is made for you. Recordings processed on one server can train on another: the page passes the tokens or frames on, never the audio. Every server needs the app's address in `ALLOWED_ORIGINS`. Under **Libraries** choose a server, and **Send to …** copies a model to the other one through your browser. 

**Generate** with **Where: This browser** generates with either model type on this computer's CPU or through WebGPU, whichever you select, from a model on the training server or a model file (no server needed for a file). WebGPU is offered only where the browser has a hardware GPU; otherwise the list says why. A Transformer song downloads the EnCodec weights (76 MB) from their publisher once. The CPU is slow: on a 4-core test machine a 7 M parameter Transformer made audio at a third of real time and a 129 M parameter one at a twentieth.

## Graphics cards

**Backend** offers what the chosen machine computes on: CUDA, Vulkan and CPU on a server, with why one is not available, CPU and WebGPU in the browser. With several cards, choose among them (several CUDA cards for the Transformer: in training each takes one chunk of a step, in tokenizing one recording; otherwise one card). Nothing is chosen for you unless there is a single usable choice, and no backend stands in for another. Each card does one thing at a time, so training and generation can run together on different cards. Generating on a device that is training is allowed too: training pauses until the song has ended or is stopped, a continuous one included; Vulkan's card may be any of the CUDA ones, so it is not used while one of them is. One song is generated at a time, and two jobs never write the same model, job or dataset: the second is refused with 409 at once. The GPU check and deleting a model wait until nothing computes. A model must fit on every card that trains it; the Train and Generate pages say so as soon as the model and the cards are chosen. A new Transformer model holds its weights in the format those cards compute in (bfloat16, fp16 or fp32; bfloat16 on Vulkan, fp32 on the CPU); a card without it computes in fp32. API: `GET /capabilities` lists the backends and cards; creating a Transformer model and training take `backend` and `cards` (numbers), generation and Spectral training `backend` and `card`. There is no default.

## Kernels and benchmarks

Every NVIDIA card class, from Pascal on, runs matrix, attention and loss kernels written for it. The app picks the fastest one for the card, and **Check GPUs** (under **Advanced** of a server in Settings) benchmarks them side by side.

## GPU check

**Settings → Servers → Advanced → Check GPUs** runs `hmmly-ml`'s CUDA and Vulkan checks on that server's cards and shows a log to copy. Where cuBLAS is installed (the server image has it), the log lists the result and speed of each way to compute the matrix products; tokenizing, training and generation use the one `hmmly-ml` expects to be fastest on the card (`Matmul::best`), cuBLAS included. It holds every card while it runs, so training and generation are refused until it ends or is cancelled. The API is `POST`/`GET /diagnostics/gpu-check` and `POST /diagnostics/gpu-check/cancel`, with the same bearer token as every other call.

## Tokenizing

When two steps are set to one device of one server, their pages say what will happen: who waits and what pauses. **Train → Stop if no connection for N minutes** (0, the default, keeps training) stops a job as **Stop training** does once no request with the server token arrived for that long, so it can be resumed. A hidden browser tab may ask only once a minute, so use at least 2. A server processes one recording on each processor core, or one on each chosen CUDA card. **Process** makes what the selected model type learns from: tokens for the Transformer, frames for the Spectral model (for the FFT size in Settings, always computed on the processor). **Train** only trains. Under **Libraries → Recordings**, **Where** and **Backend** say where tokens are made, and **Decoding** where the files are decoded: a server takes your original files or the audio decoded in the browser; this browser, on the CPU or through WebGPU, sends only the token files (`PUT /datasets/<dataset>/items/<item>/tokens`). In the browser it downloads the EnCodec weights (76 MB) once, and the CPU is slow. Server and browser read WAV, FLAC, MP3, Ogg Vorbis and AAC (`.aac`, M4A, MP4) with the same decoder. What it refuses, or may read without its high band (HE-AAC, Opus), is decoded by the browser's own decoder. Frames are made where the same choice says, by the same function; from the browser only the frames are sent (`PUT /datasets/<dataset>/items/<item>/frames/<fft>`).

## Processing recordings

Under **Libraries → Recordings** choose where to process, add recordings and press **Process**: one recording at a time goes to its result: in the browser it is decoded and tokenized; **your original files** go to the server as they are and are tokenized there; of a video only its AAC track is copied out, undecoded, and sent (a file the server cannot read, AAC that may be HE-AAC, or a video whose audio is not such a track, is decoded here and sent decoded); **decoded audio** is decoded here, sent and tokenized there. The server queues what it was sent, tokenizes it on the device chosen for training and goes on when the page is closed. Decoded audio is not stored. The server holds a recording's audio only until its tokens or frames are made (one that failed keeps it, to be tried again). At its start it also removes stored audio whose tokens exist. Nothing starts by itself. **Stop** ends the work and keeps what is done. A recording that cannot be processed says why and is tried again only when asked. A removed recording is not worked on or sent. **Train** does not process.

## Recording libraries

**Libraries → Recordings** lists the recordings in this browser and what each connected server holds of them; **Delete** there removes a recording from the server and its datasets (API: `GET /recordings`, `DELETE /recordings/<sha256>`). There are as many libraries as you make. **Libraries → Training Manifests** keeps manifests, made from the processed recordings of one or several libraries or loaded from a `.json` file, and lists those on each server (API: `GET /datasets`, `GET`/`DELETE /datasets/<dataset>`). On **Train**, **Training data** is the recording library shown under Recordings or one of these manifests. A library saves to a library file (`.hmlib`, `hmmly-library`): their tokens and descriptions, not their audio. Saving needs the recordings processed in this browser. Loading one adds its recordings to the library of its name; a file that is already there, told by the SHA-256 of its bytes, is skipped, when loading and when adding files. A library holds tokens, so the Spectral model leaves its recordings out.

## Model size

Both model types train as a job (`POST /models/train`) with status, stop and resume; the model decides which step loop runs. **Train** shows a new or existing Transformer's parameter count and estimated memory to train and to generate once a backend is chosen. **Libraries → Models → New model** creates an untrained model without training it, on the listed server with the fastest backend it has, else in this browser.

## Transformer generation

**Generate** produces from the chosen model. With the Transformer it makes a fixed length, or continuously until stopped. A continuous song is made about a minute ahead of what plays, **Save audio** holds its last hour, and it stops by itself if the page has fetched nothing for ten minutes. The GPU samples the frames with `hmmly-ml`; its EnCodec decoder turns them into 48 kHz stereo audio on the same GPU, one WAV segment at a time. The server keeps every song with an end until it is deleted, listed with those of the browser under **Libraries → Generated Music** (API: `GET /songs`, `GET`/`DELETE /songs/<name>`); of a continuous one only the newest is held. Every song also goes into the browser's library by itself, a long one while it is made. API: `POST /models/transformer/generate`, `GET`/`POST` (cancel) `/models/transformer/generation-jobs/<job>`, `GET …/segments/<n>`. The image holds the `facebook/encodec_48khz` weights (`ENCODEC_WEIGHTS`), which carry their publisher's licence.

## Server API and jobs

Every route but `GET /health` needs `Authorization: Bearer <API_TOKEN>`. `/health` also reports the build.

Training and generation runs are jobs of `hmmly-ml`'s session store, in `DATA_DIR/jobs.db`. Besides the app's own routes, `GET /v1/jobs/<job>` and `GET /v1/sessions/<session>/events` show a job and its progress; the session is `train.<job id>` or `song.<job id>`, a job `<session>.<run number>`. These two routes only read.

Models, checkpoints and optimizer states are artifacts of the same store (`DATA_DIR/artifacts`), one version for each time they were written: a model under its name, a job's under `ckpt.<job id>` and `opt.<job id>` with the step as version. `GET /v1/artifacts`, `GET /v1/artifacts/<name>` (the newest version), `GET /v1/artifacts/<name>/<version>` (the file) and `DELETE /v1/artifacts/<name>` are the store's own routes. A model is written only by the app, which checks it first: `POST /models` (import), `POST /models/<name>/copy` and its jobs. A job that a server restart cut off shows as interrupted once the app has asked for its status.

## Code layout

- `backend/`: the server and its image (`backend/Dockerfile`, built from the repository root).
- `crates/song/`: song rendering shared by the server and the browser.
- `frontend/`: the web page; `frontend/wasm/` holds its Rust parts.

## Trainers

The app shows one trainer at a time, chosen in the top bar, with only that trainer's settings, panels and models. `frontend/trainers.js` defines each one and its properties; a new trainer adds an entry there and marks its parts of the pages with `data-trainer="<id>"`.

## Dataset and training workflow

1. Select multiple audio/video files in the Datasets workspace.
2. Choose where to process and press **Process** (see above). For video files, only the audio track is used.
3. The app creates an editable manifest automatically. Review provenance, rights declarations, metadata and splits.
4. **Train** validates the manifest and sends the tokens made in the browser, or ties the dataset to the audio already on the server. The backend verifies SHA-256 digests.
5. Initialize a model in a size the GPU can hold and start training. Tokenizing and packing run as part of the job.
6. Watch progress, change checkpoint and sample settings while it runs, and download the model. See `docs/QUICKGUIDE_TRAINING.md`.

You do not need to create a manifest file manually. The app generates it from the loaded files; you can edit the manifest JSON in the workspace before validation. Filenames in the form `Artist - Track.ext` are parsed automatically; edit `metadata.artist_id` for files whose artist is not clear from the filename.

## Requirements and notes

- The server starts with a usable CUDA or Vulkan card, or with `ENABLE_CPU=1`.
- Tokenizing (EnCodec), training and generation run on the backend you choose, with `hmmly-ml`.
- Run **Check GPUs** (Settings, **Advanced** of the server) and a short training run before a long experiment.
- HE-AAC and Opus can only be read if the browser's own decoder reads them; the page says if a high band may be missing.
- Published models live in `models/`. The app lists none until you enter a library address (an `index.json`) in **Settings → Published models**.

## Third-party notices

The server and the page decode audio with [Symphonia](https://github.com/pdeljanov/Symphonia), licensed under the [Mozilla Public License 2.0](https://www.mozilla.org/MPL/2.0/). Its source code is at that address, unchanged.
