import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Text-generation backend selection.
#   GEN_BACKEND=hf_api    -> HuggingFace Inference API (default; original behaviour)
#   GEN_BACKEND=lmstudio  -> local LM Studio server (OpenAI-compatible, runs offline)
# Switch to LM Studio when the HF API is unavailable (e.g. 402 / quota depleted) by
# putting GEN_BACKEND=lmstudio in your .env. Load a chat model in LM Studio (e.g.
# Gemma 4 E4B), start its local server, and base-post generation runs on your own GPU.
# ---------------------------------------------------------------------------
GEN_BACKEND = os.getenv("GEN_BACKEND", "hf_api").lower()

# HuggingFace Inference API
MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)  # used by the hf_api backend

# LM Studio (local, OpenAI-compatible). The api_key is ignored by LM Studio but the
# OpenAI SDK requires a non-empty string. LMSTUDIO_MODEL can be "local-model" -- LM Studio
# serves whatever model is currently loaded.
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL", "local-model")
_lm_client = None


def _get_lm_client():
    global _lm_client
    if _lm_client is None:
        from openai import OpenAI
        _lm_client = OpenAI(base_url=LMSTUDIO_BASE_URL, api_key="lm-studio")
    return _lm_client


PROMPT_TEMPLATES = {
    "base": """Generate a high-quality social media post about the following topic.
Topic: {topic}
Tone: {tone}
Audience: {audience}

The post should be engaging and provide value to the reader. Return ONLY the post text.""",

    "linkedin": """Rewrite the following social media post for LinkedIn.
LinkedIn is a professional platform. Use a professional, authoritative, yet engaging tone.
Structure it with clear points if necessary. Add 2-3 relevant professional hashtags.

Base Post: {base_content}
Keywords to include: {keywords}

Adapted LinkedIn Post:""",

    "x": """Rewrite the following social media post for X (formerly Twitter).
X requires concise, punchy, and engaging content.
Keep it under 280 characters. Use hashtags and emojis effectively.

Base Post: {base_content}
Keywords to include: {keywords}

Adapted X Post:""",

    "reddit": """Rewrite the following social media post for Reddit.
Reddit is conversational and community-driven. Focus on starting a discussion or asking a question.
Avoid sounding overly promotional. Mention relevant subreddits where this could be posted.

Base Post: {base_content}
Keywords to include: {keywords}

Adapted Reddit Post:"""
}


def generate_text(prompt: str, max_new_tokens: int = 500):
    """
    Generate text via the configured backend (HuggingFace API or local LM Studio).
    Both backends return the same OpenAI-style chat-completion response shape.
    """
    try:
        messages = [{"role": "user", "content": prompt}]
        if GEN_BACKEND == "lmstudio":
            response = _get_lm_client().chat.completions.create(
                model=LMSTUDIO_MODEL,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
            )
        else:
            response = client.chat_completion(
                messages,
                max_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
            )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating text: {str(e)}"


def generate_base_post(topic: str, tone: str, audience: str):
    prompt = PROMPT_TEMPLATES["base"].format(topic=topic, tone=tone, audience=audience)
    return generate_text(prompt)


def adapt_post(platform: str, base_content: str, keywords: list):
    if platform not in PROMPT_TEMPLATES:
        return "Invalid platform"

    # 1) Try the local fine-tuned model first (runs offline, no API call).
    #    Returns None if it is disabled, not trained yet, or fails -> we fall back below.
    #    Imported lazily so the heavy ML stack is only touched when a local model exists.
    from backend.model_adapter import try_adapt_local
    local_result = try_adapt_local(platform, base_content, keywords)
    if local_result is not None:
        return local_result

    # 2) Fallback: generate via the configured backend (HF API or LM Studio).
    keywords_str = ", ".join(keywords)
    prompt = PROMPT_TEMPLATES[platform].format(base_content=base_content, keywords=keywords_str)
    return generate_text(prompt)
