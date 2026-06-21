# Paste your trained adaptation model here

This folder is the **only manual step** in the whole pipeline. Everything else is
already wired up.

## How to fill it

1. Open `training/train_adapter.ipynb` in Google Colab (or Kaggle) and run all cells.
   - It generates distilled training data from the HuggingFace API (the "teacher"),
     fine-tunes a small FLAN-T5 model, evaluates it, and at the end **downloads
     `adapter_model.zip`**.
2. **Unzip `adapter_model.zip`** and copy its *contents* directly into this folder, so
   that the files sit here (NOT inside a nested `adapter_model/` subfolder):

   ```
   backend/models/adapter/
   ├── config.json
   ├── generation_config.json
   ├── model.safetensors
   ├── tokenizer_config.json
   ├── tokenizer.json        (or spiece.model / special_tokens_map.json)
   └── ...
   ```

3. Start the app as usual. As soon as `config.json` is present here, the backend
   automatically uses **your** model for LinkedIn / X / Reddit adaptation instead of
   the HuggingFace API. No code changes needed.

## Switching back and forth

Controlled by the `USE_LOCAL_ADAPTER` environment variable (read in
`backend/model_adapter.py`):

| Value          | Behaviour                                              |
| -------------- | ------------------------------------------------------ |
| `auto` (default) | Use this local model if present, otherwise the API.  |
| `1` / `true`   | Force the local model (warns if missing).              |
| `0` / `false`  | Always use the HuggingFace API (ignore this folder).   |

> The model weight files are git-ignored on purpose (they are large). This README and
> the `.gitkeep` file keep the empty folder in version control.
