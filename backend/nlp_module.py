import spacy

# Load SpaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # Fallback if the model wasn't downloaded correctly in the previous step
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

def extract_keywords(text: str, limit: int = 5):
    """
    Extracts keywords from the text using SpaCy's noun chunks and entities.
    """
    doc = nlp(text)
    
    # Extract noun chunks and named entities as keywords
    keywords = set()
    
    # Add named entities (ORGs, GPEs, PERSONs, etc.)
    for ent in doc.ents:
        keywords.add(ent.text)
        
    # Add noun chunks (excluding stop words)
    for chunk in doc.noun_chunks:
        if not nlp.vocab[chunk.root.text].is_stop:
            keywords.add(chunk.text)
            
    # Sort by length or just return a limited set
    return list(keywords)[:limit]

def analyze_sentiment(text: str):
    """
    Placeholder for sentiment analysis if needed later.
    For now, returns a simple structure.
    """
    return {"label": "neutral", "score": 0.5}
