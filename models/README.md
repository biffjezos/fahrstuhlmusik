# Model library

The app lists every model in this folder; the index it reads is written from the
folder at each deploy.

- `<id>.safetensors`: a Full-Song model. Above GitHub's 100 MB limit per file it
  is split into `<id>.safetensors.part00`, `part01`, …
- `<id>.json`: a Spectral Analysis model.

The server writes a downloaded Full-Song model here, split where needed:

```bash
trip-hop-backend add-model <model.safetensors>
```
