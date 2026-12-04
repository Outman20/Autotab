import ollama

DEFAULT_MODEL = 'llama3.2'

PROMPT = """You are a data scientist. Below is an automatic report of a 
machine learning analysis. Write a short summary (max 5 sentences) for a 
non-technical reader: what the data is, which model works best and which 
features matter most. Do not invent numbers. Feature importance values
are mean absolute SHAP values in the same units as the target, not 
percentages..

{report}"""

def summarize_report(report: str, model: str = DEFAULT_MODEL) -> str | None:
    """ Ask a local Ollama model to summarize the report. None if
unavailable"""
    try:
        response = ollama.chat(
            model=model,
            messages=[{'role': 'user', 'content': 
PROMPT.format(report=report)}],        
        )
    except(ConnectionError, ollama.ResponseError):
        return None
    return response.message.content
    