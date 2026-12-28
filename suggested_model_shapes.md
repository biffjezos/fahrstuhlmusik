# Models

The following table suggest model shapes for experimentation. At the moment (commit <100) I experiment with a very small (~34 hours) corpus of the closely related (electronic) training corpora (trip-hop, dub and downtempo, + ambient, dub, chillout> for the micro sized model.

Released models will be named ```biff_<model size_class>_<parameter_count>_<optional details>.safetensors```. Example ```biff_micro_59M.safetensors```.

| Parameter | Micro | Mini | Small | Medium | Large | Very large |
|---|---:|---:|---:|---:|---:|---:|
| Target parameters | ~60M | 125M | 300M | 800M | 1.8B | 3.5B |
| Layers | 12 | 18 | 24 | 32 | 40 | 48 |
| Hidden size | 512 | 768 | 1,024 | 1,280 | 1,536 | 2,048 |
| Attention heads | 8 | 12 | 16 | 20 | 24 | 32 |
| Head dimension | 64 | 64 | 64 | 64 | 64 | 64 |
| Feed-forward size | 2,048 | 3,072 | 4,096 | 5,120 | 6,144 | 8,192 |
| Context (frames) | 2,048 (8,192) | 3,072 | 4,096 | 8,192 | 16,384 | 32,768 |
| Chunk (frames) | 512 (2,048) | 768 | 1,024 | 2,048 | 2,048 | 4,096 |
| Memory tokens | 32 (12) | 48 | 64 | 128 | 256 | 512 |
| Suggested Corpus size (hours) | **750** | **2,000** | **4,500** | **9,000** | **18,000** | **35,000** |
| Size on file | ~112 MB (..) | | | | | |

# The untrained models

```fahrstuhlmusik``` uses the neural ```ÈnCodec 48.8``` (decoder) to process audio files of various formats into tokens. Generating sounds on an untrained model of any size will sound slighty more structured rather than random rustle/noise.

# Expriments

## Models 

### biff.micro.59M

.. 

#### Generated music

..

### biff.micro.optimized.<**M>

Instead of trying to train a larger model to produce a better output, I am experimenting with tweaking the context, chunk and memory tokens for the micro-model for my specific genre-mix which shows short repetitive patterns over 4, 8, 16 or even 32 bars/measures.

The above model shape table shows optimized values ound brackets .(..)```.

#### Rationale

The optimized values were selected based on the musical characteristics of the genre-mix where grooves frequently repeat over 4–32 bars with relatively subtle variations.

- At **150 EnCodec frames per second**, increasing the **context** from 2,048 **to 8,192 frames** expands the available musical history from approximately **13.7 to 54.6 seconds**, allowing the model to observe multiple repetitions and their transitions.
- Increasing the **chunk size** from 512 **to 2,048 frames** (about 3.4 to 13.7 seconds) provides longer training sequences, exposing the model to more complete musical phrases.
- Increasing **memory tokens** from 32 **to 128** is intended to improve information retention across chunks. The model's **12 layers and 512 hidden dimensions** remain unchanged, preserving its roughly 60M parameter capacity while giving it more temporal context to learn the repetitive structures characteristic of the genre.

#### Generated music

..




## Practical starting point for a ~60M genre model

The 60M shape is 12 layers, hidden size 512, 8 attention heads and feed-forward size 2,048. For a small, tightly curated corpus (around the currently documented 34 hours), begin with **context 2,048, chunk 512 and 32 memory tokens**. This gives about 13.7 seconds of context and 3.4 seconds of new audio per training example. If validation loss remains healthy and the corpus contains enough repeated examples, try context 4,096 and chunk 1,024. The 8,192 / 2,048 / 128 setting is an ambitious long-context experiment, better suited to a much larger corpus (the table's 750-hour suggestion) and a GPU that passes the live training-memory estimate. Keep the EnCodec rate at 150 frames/second; it is not a tunable model hyperparameter.
