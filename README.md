# Multi-Platform Content Generator and Adaptation

Generate a social-media post from a topic/tone/audience, then automatically adapt it for
**LinkedIn**, **X (Twitter)**, and **Reddit**. The base post is written by a large language
model; the platform adaptation is done by a **small FLAN-T5 model we trained ourselves**
via knowledge distillation, with an automatic fallback to the LLM.

> Full write-up: see **`PROJECT_REPORT.md`** (architecture, training, evaluation, and the
> advanced-AI techniques used) and **`CONVERSION_MODEL_PLAN.md`** (design rationale).

## 1. Architecture at a glance

```
User input ─▶ LLM (base post) ─▶ spaCy (keywords) ─▶ fine-tuned FLAN-T5 (LinkedIn/X/Reddit)
              hf_api | lmstudio                        └─ falls back to the LLM if absent
```

* **Frontend:** Streamlit (`frontend/app.py`)
* **Backend:** FastAPI (`backend/main.py`, endpoint `/generate`)
* **Generation:** `backend/ai_module.py` — HuggingFace API **or** local LM Studio
* **NLP:** `backend/nlp_module.py` — spaCy keyword extraction
* **Adaptation model:** `backend/model_adapter.py` — fine-tuned FLAN-T5 (`model.generate`)
* **Training:** `training/train_adapter.ipynb` — distillation → fine-tune → evaluate → export

## 2. Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> **GPU note:** the default `pip install torch` is CPU-only on Windows. For an NVIDIA GPU,
> install a CUDA build, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu124`.

### Configuration

Copy `.env.example` to `.env` and pick a generation backend:

```env
# Offline, no API credits (recommended): run a chat model in LM Studio, Start Server
GEN_BACKEND=lmstudio
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=local-model

# OR the HuggingFace Inference API (needs credits)
# GEN_BACKEND=hf_api
# HUGGINGFACE_API_TOKEN=your_token_here

USE_LOCAL_ADAPTER=auto   # auto | 1 (force local) | 0 (always LLM)
```

## 3. The adaptation model

The fine-tuned model lives in `backend/models/adapter/` (`config.json`,
`model.safetensors`, tokenizer files). Model weights are **git-ignored** (large), so:

* If you received the project folder directly, the model is already in place — nothing to do.
* If you cloned from git, **train it** with `training/train_adapter.ipynb` and unzip the
  resulting `adapter_model.zip` into `backend/models/adapter/` (see the README there).

When `backend/models/adapter/config.json` is present, the app uses your model
automatically; otherwise it transparently falls back to the LLM.

## 4. Run

```powershell
.\run_app.ps1
```

This activates the venv, starts the FastAPI backend on `:8000` and the Streamlit UI on
`:8501`. Open **http://localhost:8501**. (If using `GEN_BACKEND=lmstudio`, keep LM Studio's
server running — it produces the base post.)

Manual start (two terminals) if you prefer:

```powershell
# Backend
& ".\venv\Scripts\Activate.ps1"; $env:PYTHONPATH="."
uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Frontend
& ".\venv\Scripts\Activate.ps1"
streamlit run frontend/app.py --server.port 8501
```

## 5. Tests

```powershell
$env:PYTHONPATH="."
python -m unittest discover -s tests -v
```

The tests are network-free (the LLM and the local adapter are mocked), covering keyword
extraction, the generation/adaptation control flow with LLM fallback, and the adapter's
input format and safety guards.

## 6. Project structure

```
backend/
  ai_module.py       # base-post generation (HF API / LM Studio) + adaptation routing
  nlp_module.py      # spaCy keyword extraction
  model_adapter.py   # fine-tuned FLAN-T5 loader + generation + output cleanup
  main.py            # FastAPI app (/generate)
  models/adapter/    # trained model goes here (weights git-ignored)
frontend/app.py      # Streamlit UI
training/
  train_adapter.ipynb      # distillation + fine-tuning + evaluation + export
  distilled_sample.jsonl   # small committed sample of the training data
tests/                     # unit tests
PROJECT_REPORT.md          # full report
CONVERSION_MODEL_PLAN.md   # design + dataset plan
.env.example               # configuration template
```

## 7. Evaluation summary

Quantitative ROUGE/BLEU vs held-out teacher outputs, X length compliance, content
preservation (embedding similarity), and human ratings. See `PROJECT_REPORT.md` for the
methodology and results, including the honest limitations of a small distilled model.
