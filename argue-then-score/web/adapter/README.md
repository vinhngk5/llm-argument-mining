# Adapter folder

Put the LoRA adapter files here (they are not stored in git: `adapter_model.safetensors` is ~120 MB,
above GitHub's 100 MB file limit):

```
adapter/
  adapter_config.json
  adapter_model.safetensors
```

The app loads Qwen2.5-3B-Instruct (4-bit) with this adapter (LoRA T1b, seed 43). Without the adapter the server
does not start: there is no demo or rule-based engine.

To use another folder, set `ARGUE_ADAPTER=/path/to/adapter`.
