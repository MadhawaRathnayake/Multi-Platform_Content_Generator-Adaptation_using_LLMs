# Multi-Platform Content Generator and Adaptation using LLMs and a Custom Fine-Tuned Model

## 1. Executive Summary

This project is an AI-powered system that generates social media content and adapts it for
multiple platforms. A user supplies high-level instructions (topic, tone, audience); the
system first **generates a base post** with a large language model (LLM), then **adapts**
that post into platform-specific versions for **LinkedIn**, **X (Twitter)**, and
**Reddit**.

The distinctive part of the project is the **adaptation stage**. Instead of calling a
large hosted model for the rewriting, the system uses a **small encoder-decoder model
(FLAN-T5) that we trained ourselves** through **knowledge distillation**: a large
"teacher" LLM produced a parallel corpus of (base post -> platform post) examples, and a
compact "student" model was fine-tuned to reproduce that behaviour offline. This turns a
prompt-engineering task into a genuine applied-machine-learning project covering
transformers, transfer learning, distillation, multi-task learning, and model evaluation.

## 2. Problem Statement & Motivation

Writing content for several platforms is repetitive and error-prone: LinkedIn expects a
professional tone, X demands concision under 280 characters, and Reddit rewards a
conversational, discussion-first style. Manually rewriting one message three ways is slow
and inconsistent. The project automates both content creation and platform adaptation,
and—by training a dedicated adaptation model—removes the per-request dependency on a paid
LLM API for the rewriting step.

## 3. Objectives

* Generate a high-quality base post from structured user input.
* Adapt the base post into three platform-specific variants automatically.
* Replace the API-based adaptation step with a **self-trained** model.
* Apply and demonstrate multiple advanced AI techniques.
* Evaluate output quality quantitatively and qualitatively.

## 4. Scope

In scope: structured input (topic/tone/audience); base-post generation; keyword
extraction; adaptation for LinkedIn / X / Reddit; a trained adaptation model with an
automatic LLM fallback; evaluation. Optional/extension: more platforms, larger student
models, parameter-efficient fine-tuning (LoRA), reinforcement from style classifiers.

## 5. Methodology

### 5.1 Two-stage pipeline

1. **Content generation** — an LLM writes the base post from the user's prompt.
2. **Content adaptation** — keywords are extracted with NLP, then the fine-tuned FLAN-T5
   model rewrites the base post for each platform.

### 5.2 Generation backend (base post)

The base post is produced by a chat LLM through one of two interchangeable backends,
selected by the `GEN_BACKEND` environment variable:

* `hf_api` — HuggingFace Inference API (e.g. `Qwen/Qwen2.5-7B-Instruct`).
* `lmstudio` — a local **LM Studio** OpenAI-compatible server running a model such as
  **Gemma 4 E4B** on the developer's own GPU (fully offline, no API credits).

### 5.3 Adaptation model (the trained component)

* **Architecture:** `google/flan-t5-small`, an encoder-decoder (sequence-to-sequence)
  transformer — the natural choice for text-to-text rewriting.
* **Knowledge distillation:** the teacher LLM generated ~490 (base -> platform) examples
  that became the training set; no public dataset contains the same post rewritten per
  platform, so the data is *manufactured* by distillation.
* **Multi-task formatting:** one model serves all three platforms via a task prefix,
  e.g. `adapt to linkedin | keywords: ... | post: ...`.
* **Inference:** beam search with anti-repetition controls plus light post-processing,
  and an automatic fallback to the LLM if the model is missing or fails.

### 5.4 Techniques used

Transformer encoder-decoder models; transfer learning / fine-tuning; sequence-level
knowledge distillation; multi-task learning via task prefixes; prompt engineering (for the
teacher); classical NLP (spaCy keyword extraction); decoding strategies (beam search,
`no_repeat_ngram_size`, repetition penalty); mixed-precision (bf16) training; and a
quantitative + qualitative evaluation methodology.

## 6. System Architecture

**Components**

* **Frontend** — Streamlit UI collecting topic, tone, audience and showing results.
* **Backend** — FastAPI service exposing `/generate`.
* **AI module** (`backend/ai_module.py`) — base-post generation via the configured LLM
  backend; routes adaptation to the local model with LLM fallback.
* **NLP module** (`backend/nlp_module.py`) — spaCy keyword extraction.
* **Adaptation model** (`backend/model_adapter.py`) — loads and runs the fine-tuned
  FLAN-T5 with `model.generate()` and cleans the output.
* **Training notebook** (`training/train_adapter.ipynb`) — distillation, fine-tuning,
  evaluation, export.

**Workflow**

User input -> LLM (base post) -> spaCy (keywords) -> fine-tuned FLAN-T5 (3 adaptations,
LLM fallback) -> JSON response -> UI.

## 7. Implementation

* **Language/Frameworks:** Python, FastAPI, Streamlit.
* **ML/NLP:** HuggingFace Transformers, PyTorch (CUDA / bf16), spaCy; OpenAI client for
  LM Studio; `huggingface_hub` for the API.
* **Training:** HuggingFace `Seq2SeqTrainer`, ROUGE via `evaluate`.

### Data sources

* **Primary (distilled):** `training/distilled.jsonl` — teacher-generated (base ->
  platform) pairs.
* **Optional public proxies:** GYAFC formality pairs (via `RUCAIBox/Style-Transfer`),
  `webis/tldr-17` (Reddit register / compression), `google-research-datasets/paws`
  (paraphrase).

## 8. Evaluation

* **Quantitative:** ROUGE-1/2/L and BLEU against held-out teacher outputs; response time.
* **Format/style checks:** X length compliance (<=280 chars), hashtag presence.
* **Content preservation:** embedding similarity between base and adaptation.
* **Qualitative:** human rating of readability, relevance, platform suitability.
* **Ablation:** untrained base model vs fine-tuned student vs teacher (upper bound).

## 9. Limitations

A 60-80M-parameter student trained on ~490 distilled examples is bounded by the teacher
and is weaker than a multi-billion-parameter LLM; outputs can be generic and platform
voices are only partly differentiated. These are inherent compression trade-offs and are
documented honestly; mitigations (more/cleaner data, `flan-t5-base`, LoRA, more epochs)
are listed as future work.

## 10. Conclusion & Future Work

The system demonstrates an end-to-end applied-AI pipeline that combines LLM prompting with
a self-trained, distilled adaptation model. Future work: scale the dataset and student
model, add LoRA fine-tuning, incorporate style-classifier feedback, and support more
platforms.

## 11. Deliverables

* Runnable application (FastAPI + Streamlit).
* Training notebook and distilled dataset (with a committed sample).
* Trained adaptation model (loaded from `backend/models/adapter/`).
* Documentation: `README.md`, `CONVERSION_MODEL_PLAN.md`, and the full `PROJECT_REPORT.md`.
