import os
import time

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError

from src.agent import MODEL

MAX_RETRIES=5
_client=None

def get_client():
    global _client
    if _client is None:
        load_dotenv()
        key=os.getenv("GROQ_API_KEY")
        if not key:
            raise SystemExit("GROQ_API_KEY not found. Put it in a .env file in the project folder.")
        _client = Groq(api_key=key, timeout=20, max_retries=0)
    return _client


def ask_llm(messages, max_tokens=1500, on_token=None):
    for attempt in range(MAX_RETRIES):
        text = ""
        try:
            response = get_client().chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=max_tokens,
                stream=on_token is not None)
            if on_token is None:
                return response.choices[0].message.content or ""
            for chunk in response:
                piece = chunk.choices[0].delta.content if chunk.choices else None
                if piece:
                    text += piece
                    on_token(piece)
            return text
        except (APITimeoutError, APIConnectionError, RateLimitError) as e:
            print(f"  [retry {attempt + 1}] {type(e).__name__}")
            if attempt == MAX_RETRIES - 1 or text or "per day" in str(e):
                raise
            time.sleep(2 ** (attempt + 1))