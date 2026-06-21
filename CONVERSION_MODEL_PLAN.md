# Plan: Replacing the API Adaptation Step with Your Own Trained Model

**Project:** Multi-Platform Content Generator and Adaptation
**Goal of this change:** Keep using the HuggingFace API to *generate* the base post, but *adapt* it into LinkedIn / X / Reddit versions with a small AI model that **you** train on public + distilled data.

**Decisions locked in (from our discussion):**

- **Compute:** Free Colab / Kaggle GPU (T4/P100, ~16 GB) — enough for the models below.
- **Approach:** Fine-tune a small pretrained seq2seq transformer (not from scratch).
- **Priority:** Demonstrate advanced AI techniques for a grade.
- **Training data:** Knowledge distillation from the HF model (Qwen) + public proxy datasets.

---

## 1. Short answers to your questions

**Is this possible?** Yes, and it fits your setup well. The "conversion" step is a *conditioned text-rewriting / style-transfer* task. A small encoder–decoder model (T5/BART, 60–250M params) can be fine-tuned for it on a free GPU in a few hours.

**Is it a good practical application of advanced AI?** Yes — strongly, for a graded course project. In one feature you get to demonstrate: transformer (encoder–decoder) architecture, **transfer learning / fine-tuning**, **knowledge distillation** (teacher→student), **multi-task learning** (one model, three platform "tasks" via prefixes), and proper NLP **evaluation** (BLEU/ROUGE + style classifiers + human eval). That is a richer techniques list than calling an API and prompt-engineering alone.

**Honest caveat (put this in your report — it shows maturity):** a 60–250M local model will *not* beat the 7B API model on raw quality. There is also **no public dataset of the same post rewritten for LinkedIn vs X vs Reddit**, which is why distillation is the right move — we manufacture that dataset from the big model. Your student model is therefore bounded by the teacher's quality, and teacher mistakes can propagate. This is a normal, well-understood trade-off (model compression), and naming it earns credit rather than losing it.

**Better suggestion (what I recommend you actually build):** **One** multi-task FLAN-T5 model that handles all three platforms via a task prefix, trained on a **hybrid** dataset = distilled (base→platform) examples *plus* public style-transfer/paraphrase data. This is cleaner than three separate models, demonstrates more techniques, and is more robust. Details below.

---

## 2. Why an encoder–decoder (and not BERT or GPT)

| Architecture | Example | Can it rewrite text? | Fit here |
|---|---|---|---|
| Encoder-only | BERT, RoBERTa | No — produces embeddings/labels, cannot generate text | Use only for *evaluation* (e.g. formality classifier) |
| Decoder-only | GPT-style | Yes, but larger and trained for open-ended generation | Overkill / heavier to train small |
| **Encoder–decoder (seq2seq)** | **T5, FLAN-T5, BART** | **Yes — built for "input text → output text"** | **Best fit: rewriting = text-to-text** |

**Recommended model:** `google/flan-t5-small` (80M) to start; scale to `google/flan-t5-base` (250M) if the GPU/time allows. FLAN-T5 is instruction-tuned, so it already understands "rewrite this for…", giving you a better starting point and faster convergence. `t5-small` or `facebook/bart-base` are valid alternatives to mention in the report.

---

## 3. Target architecture (what changes in your code)

Your current flow:

```
User input → [HF API] generate base post → SpaCy keywords → [HF API] adapt ×3 → output
```

New flow:

```
User input → [HF API] generate base post → SpaCy keywords → [YOUR LOCAL MODEL] adapt ×3 → output
                                                              (FLAN-T5 fine-tuned, runs offline)
```

**One model, three tasks** using a text-to-text prompt (T5 framing). Example input string fed to the model:

```
adapt to linkedin | keywords: AI, productivity | post: <base post text>
```

…and the model outputs the LinkedIn version. Swap `linkedin` for `x` or `reddit`. This keeps `generate_base_post()` exactly as it is (still the API) and only replaces `adapt_post()`.

**Files (proposed):**

```
backend/
  ai_module.py            # generate_base_post() unchanged; adapt_post() -> local model
  model_adapter.py        # NEW: loads fine-tuned model, runs inference, API fallback
  models/adapter/         # NEW: saved fine-tuned model weights (git-ignored, or HF Hub)
training/                 # NEW (run on Colab/Kaggle, not in the app)
  1_generate_data.py      # distillation: call API -> build (base, platform, target) pairs
  2_prepare_datasets.py   # merge distilled + public datasets -> train/val/test JSONL
  3_train.py              # Seq2SeqTrainer fine-tuning
  4_evaluate.py           # BLEU/ROUGE + style accuracy + content preservation
```

---

## 4. Datasets

### 4.1 Primary: distilled data (you generate this)

Use your existing `InferenceClient` (Qwen2.5-7B-Instruct) as the **teacher**. Generate a parallel corpus:

1. Build a list of ~1,000–3,000 diverse `(topic, tone, audience)` triples (vary topics across tech, health, finance, travel, etc.; vary tone: professional/casual/witty; vary audience).
2. For each, call `generate_base_post()` to get a base post.
3. For each base post, call the existing `adapt_post()` prompts to get LinkedIn / X / Reddit versions.
4. Save rows: `{base, keywords, platform, target}` → ~3,000–9,000 training examples.

**Quality filters:** drop rows containing the `"Error generating text"` string; dedupe; enforce X targets ≤ 280 chars; require non-empty outputs; optionally keep only outputs where a formality/length check passes. Budget for API rate limits — generate in batches and cache to JSONL so you never re-pay for the same row.

This is **sequence-level knowledge distillation** (Kim & Rush, 2016) — a legitimately advanced, citable technique.

### 4.2 Supporting: public datasets (teach general rewriting skill)

Mix a portion of these in so the model learns robust paraphrasing/formality beyond the teacher's style. All are on the HuggingFace Hub.

| Dataset | HF identifier | What it teaches | Notes / license |
|---|---|---|---|
| Style-Transfer bundle (incl. GYAFC) | `RUCAIBox/Style-Transfer` (subsets `gyafc_em`, `gyafc_fr`) | Informal ↔ **formal** rewriting → maps to "make it LinkedIn-professional" | Convenient bundle of GYAFC E&M + F&R, ~110K formal/informal pairs |
| Reddit TL;DR (Webis-TLDR-17) | `webis/tldr-17` | **Reddit register** + long→short **compression** (useful for X & Reddit tone) | 3.8M posts, **CC-BY 4.0** |
| PAWS | `google-research-datasets/paws` (config `labeled_final`) | Faithful **paraphrase** (meaning preservation) | Free; ~49K train pairs |
| Quora Question Pairs | `quora` | Paraphrase pairs (casual question rewrites) | Free |
| TaPaCo | `tapaco` (English) | Large paraphrase set, varied phrasings | Free |
| MRPC (paraphrase) | `glue`, config `mrpc` | Small clean paraphrase pairs | Free |

**Access note on GYAFC:** the *original* GYAFC requires requesting the Yahoo L6 corpus, but the `RUCAIBox/Style-Transfer` bundle gives you the same E&M/F&R style pairs directly on the Hub — use that to avoid the gated request. Cite GYAFC's paper regardless.

**Recommended mix:** ~60–70% distilled (it's the only data that actually matches the platform task) + ~30–40% public (formality + paraphrase + a Reddit slice) to regularize and improve generalization.

---

## 5. Step-by-step build guide

### Step 0 — Environment (Colab/Kaggle notebook)

```bash
pip install -U transformers datasets accelerate evaluate sacrebleu rouge_score sentence-transformers peft
# in the app repo, add to requirements.txt: torch, transformers, datasets, evaluate, sacrebleu, sentence-transformers
```

### Step 1 — Generate distilled data (`training/1_generate_data.py`)

Reuse your `backend/ai_module.py` functions. Pseudocode:

```python
import json, itertools, time
from backend.ai_module import generate_base_post, adapt_post
from backend.nlp_module import extract_keywords

topics   = [...]          # 100+ topics across domains
tones    = ["professional", "casual", "witty", "inspirational"]
audiences= ["developers", "founders", "students", "general public"]

with open("distilled.jsonl", "w", encoding="utf-8") as f:
    for topic, tone, aud in sample_combos(topics, tones, audiences, n=2000):
        base = generate_base_post(topic, tone, aud)
        if "Error generating text" in base:
            continue
        kws = extract_keywords(base)
        for platform in ["linkedin", "x", "reddit"]:
            target = adapt_post(platform, base, kws)
            if "Error generating text" in target:
                continue
            if platform == "x" and len(target) > 280:
                continue
            f.write(json.dumps({"base": base, "keywords": kws,
                                "platform": platform, "target": target}) + "\n")
        time.sleep(0.2)   # respect rate limits
```

Run this once; it produces your gold dataset. Save `distilled.jsonl` to Google Drive so you don't regenerate it.

### Step 2 — Prepare datasets (`training/2_prepare_datasets.py`)

- Load `distilled.jsonl`.
- Optionally load slices of the public datasets and reframe them as the same `input → target` format:
  - GYAFC informal→formal → `input: "adapt to linkedin | post: <informal>"`, `target: <formal>` (proxy for professional rewriting).
  - A Reddit TL;DR slice → conversational/compression examples mapped to `reddit`/`x`.
- Build the unified input string per row:

```python
def to_input(row):
    kw = ", ".join(row.get("keywords", []))
    return f"adapt to {row['platform']} | keywords: {kw} | post: {row['base']}"
```

- Shuffle and split **80/10/10** into `train/val/test`. Keep the test set **distilled-only** so your metrics reflect the real task.

### Step 3 — Fine-tune (`training/3_train.py`)

```python
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer,
                          DataCollatorForSeq2Seq)
import evaluate, numpy as np

model_name = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def preprocess(batch):
    x = tok(batch["input"], max_length=256, truncation=True)
    y = tok(text_target=batch["target"], max_length=256, truncation=True)
    x["labels"] = y["input_ids"]
    return x

rouge = evaluate.load("rouge")
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.where(preds != -100, preds, tok.pad_token_id)
    labels = np.where(labels != -100, labels, tok.pad_token_id)
    dp = tok.batch_decode(preds, skip_special_tokens=True)
    dl = tok.batch_decode(labels, skip_special_tokens=True)
    return rouge.compute(predictions=dp, references=dl, use_stemmer=True)

args = Seq2SeqTrainingArguments(
    output_dir="models/adapter",
    learning_rate=3e-4,                 # T5 likes higher LR
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    num_train_epochs=4,
    predict_with_generate=True,
    fp16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
)

trainer = Seq2SeqTrainer(
    model=model, args=args,
    train_dataset=ds["train"], eval_dataset=ds["val"],
    tokenizer=tok, data_collator=DataCollatorForSeq2Seq(tok, model=model),
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.save_model("models/adapter")
tok.save_pretrained("models/adapter")
```

**If you want `flan-t5-base` on a free GPU:** add **LoRA** via `peft` (trains <1% of params, fits easily, and is itself an "advanced technique" worth a paragraph in the report).

### Step 4 — Evaluate (`training/4_evaluate.py`)

Report three dimensions and compare three systems (baseline FLAN-T5 with no training → your fine-tuned model → the API teacher = upper bound). This ablation is excellent report material.

- **Fluency/overlap:** ROUGE-1/2/L and sacreBLEU vs held-out teacher outputs.
- **Style/platform accuracy:**
  - LinkedIn → run a formality classifier (e.g. `s-nlp/roberta-base-formality-ranker`, license CC-BY-NC-SA-4.0 — fine for coursework); higher = better.
  - X → % of outputs ≤ 280 chars and containing ≥1 hashtag.
  - Reddit → conversational/question heuristic (ends with `?`, no hard-sell phrasing).
- **Content preservation:** cosine similarity between base and adaptation using `sentence-transformers` (e.g. `all-MiniLM-L6-v2`) — catches "rewrote nicely but lost the meaning."
- **Human eval (matches your proposal):** 20–30 samples scored 1–5 on readability, relevance, platform suitability.

### Step 5 — Integrate into the app (`backend/model_adapter.py`)

```python
from transformers import pipeline
import os

_MODEL_DIR = os.getenv("ADAPTER_MODEL_DIR", "backend/models/adapter")
_pipe = None

def _get_pipe():
    global _pipe
    if _pipe is None:
        _pipe = pipeline("text2text-generation", model=_MODEL_DIR, device_map="auto")
    return _pipe

def adapt_post_local(platform, base_content, keywords):
    kw = ", ".join(keywords)
    prompt = f"adapt to {platform} | keywords: {kw} | post: {base_content}"
    out = _get_pipe()(prompt, max_new_tokens=256, num_beams=4)[0]["generated_text"]
    return out.strip()
```

Then in `ai_module.py`, point `adapt_post()` at `adapt_post_local()`, keeping the old API call as a **fallback** (env flag `USE_LOCAL_ADAPTER=1`). `generate_base_post()` stays on the API. Add the model dir to `.gitignore` (or push weights to your own HF Hub repo and load by name).

---

## 6. Suggested timeline (course-friendly)

| Phase | Work | Output |
|---|---|---|
| Week 1 | Generate distilled data + assemble public sets + split | `train/val/test` JSONL |
| Week 2 | Fine-tune FLAN-T5-small (then base/LoRA), iterate | trained model in `models/adapter` |
| Week 3 | Evaluation (3-system comparison) + integrate into app | metrics tables + working app |
| Week 4 | Write report, ablations, demo video | final deliverables |

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Student model weaker than API | Frame as compression/distillation study; report the gap honestly; keep API fallback |
| Teacher errors copied | Quality-filter distilled data; mix in clean public paraphrase data |
| No true platform-labeled data | Distillation manufactures it; supplement with formality/Reddit proxies |
| API rate limits during generation | Batch + cache to JSONL; generate over a few sessions |
| Free GPU time limits | FLAN-T5-small first; LoRA for base; checkpoint to Drive |
| X length / hashtag rule violations | Post-process + enforce in filtering and in eval metric |

---

## 8. How this maps to "advanced AI techniques" (for the grade)

1. Transformer **encoder–decoder** architecture (T5/BART).
2. **Transfer learning / fine-tuning** of a pretrained model.
3. **Knowledge distillation** (teacher–student, sequence-level).
4. **Multi-task learning** via task prefixes (one model, three platforms).
5. *(Optional)* **Parameter-efficient fine-tuning (LoRA/PEFT)**.
6. **Evaluation methodology**: BLEU/ROUGE + classifier-based style accuracy + embedding-based content preservation + human eval.

Plus you keep the existing NLP (SpaCy keyword extraction) and prompt-engineering (for the distillation teacher) — so nothing from the original proposal is lost; you're *adding* depth.

---

## 9. Decision: build it as one multi-task model

Recommended over three separate models because it: trains faster, shares knowledge across platforms, is one artifact to ship, and demonstrates multi-task learning. If a platform underperforms, you can still fine-tune a per-platform variant later — but start with the single model.
