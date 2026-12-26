# Model library

The app lists every model in this folder; the index it reads is written from the
folder at each deploy.

- `<id>.safetensors`: a model of either type. Above GitHub's 100 MB limit per file
  it is split into `<id>.safetensors.part00`, `part01`, …

The server writes a downloaded Transformer model here, split where needed:

```bash
fahrstuhlmusik-backend add-model <model.safetensors>
```
