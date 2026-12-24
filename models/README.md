# Model library

The app lists every model in this folder; the index it reads is written from the
folder at each deploy.

- `<id>.safetensors`: a Transformer model. Above GitHub's 100 MB limit per file it
  is split into `<id>.safetensors.part00`, `part01`, …
- `<id>.json`: a Spectral model.

The server writes a downloaded Transformer model here, split where needed:

```bash
fahrstuhlmusik-backend add-model <model.safetensors>
```
