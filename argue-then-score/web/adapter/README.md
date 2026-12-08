# Adapter folder

Put the LoRA adapter files here (they are not stored in git: `adapter_model.safetensors` is ~120 MB,
above GitHub's 100 MB file limit):

```
adapter/
  adapter_config.json
  adapter_model.safetensors
```

The app detects this folder automatically. With the adapter present, the server uses the real model
(Qwen2.5-3B-Instruct + LoRA T1b, seed 43). Without it, the server runs the heuristic demo engine.

Use another folder with `ARGUE_ADAPTER=/path/to/adapter`; force the demo engine with `ARGUE_MOCK=1`.
