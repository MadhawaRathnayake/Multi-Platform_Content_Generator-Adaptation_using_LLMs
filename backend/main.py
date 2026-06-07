from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import uvicorn

from backend.ai_module import generate_base_post, adapt_post
from backend.nlp_module import extract_keywords

app = FastAPI(title="Multi-Platform Content Generator API")

class GenerateRequest(BaseModel):
    topic: str
    tone: str
    audience: str

class AdaptationResponse(BaseModel):
    platform: str
    content: str

class GenerateResponse(BaseModel):
    base_post: str
    keywords: List[str]
    adaptations: List[AdaptationResponse]

@app.post("/generate", response_model=GenerateResponse)
async def generate_content(request: GenerateRequest):
    # 1. Generate Base Post
    base_post = generate_base_post(request.topic, request.tone, request.audience)
    if "Error generating text" in base_post:
        raise HTTPException(status_code=500, detail=base_post)
    
    # 2. Extract Keywords
    keywords = extract_keywords(base_post)
    
    # 3. Adapt for Platforms
    platforms = ["linkedin", "x", "reddit"]
    adaptations = []
    
    for platform in platforms:
        adapted_content = adapt_post(platform, base_post, keywords)
        adaptations.append(AdaptationResponse(platform=platform, content=adapted_content))
        
    return GenerateResponse(
        base_post=base_post,
        keywords=keywords,
        adaptations=adaptations
    )

@app.get("/")
async def root():
    return {"message": "Welcome to the Multi-Platform Content Generator API"}

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
