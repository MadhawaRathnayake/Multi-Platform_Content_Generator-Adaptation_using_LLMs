import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

# Using a highly stable and capable model natively hosted on Hugging Face
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
HF_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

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
    Calls the HuggingFace Inference API using the Chat Completion task.
    """
    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat_completion(
            messages,
            max_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9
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
    
    keywords_str = ", ".join(keywords)
    prompt = PROMPT_TEMPLATES[platform].format(base_content=base_content, keywords=keywords_str)
    return generate_text(prompt)
