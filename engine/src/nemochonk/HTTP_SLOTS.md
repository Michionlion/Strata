# Two GGUF HTTP slots

Start the native server with a fixed per-slot context and a shared prompt chunk.

```sh
strata-nemochonk --model "$GGUF" --port 8198 --served-model-name nemochonk-nano-95b-a7b \
  --gpus 2 --parallel 2 --ctx 131072 --kv q8_0 --chunk 2048 --cpu-threads 8
```

The default is one slot. Two slots require static KV, a chunk of at least two,
and no CUDA graphs, MTP or lookup drafting. Budget for two sets of recurrent
state, KV and checkpoints. Both workers share one model and one execution lock.
A combined forward pass shares dense and expert work while each sequence keeps
its own attention, recurrence, prefix cache and sampling settings.

An idle worker allows 25 ms for another request to arrive. When a second
prompt arrives during decode, it gives the active reply up to 600 ms to finish
a short tool call. Longer replies share the engine with prompt slices of at
most 64 tokens. Image encoding can stall the other stream. Both workers can be
occupied, so health checks and new arrivals may queue behind long streams.

With the server idle, run `python engine/src/nemochonk/test_http_slots.py`
with Python requests installed. Set `NC_TEST_PORT` and `NC_TEST_MODEL` for
a different loopback port or model name. The live checks require a model
that can follow short recall instructions and at least 3K context per slot.
