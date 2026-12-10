import os
import time

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError

from src.agent import MODEL

MAX_RETRIES=3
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


def ask_llm(messages, max_tokens=1500):
    for attempt in range(MAX_RETRIES):
        try:
            response=get_client().chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=max_tokens)
            return response.choices[0].message.content or ""
        except (APITimeoutError, APIConnectionError, RateLimitError) as e:
            error=e
            print(f"  [retry {attempt+1}] {type(e).__name__}")
            time.sleep(2**attempt)
    raise error