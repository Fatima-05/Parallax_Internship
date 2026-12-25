"""Groq chat helper with retries and optional token streaming."""

import os
import time
from collections.abc import Callable
from typing import cast

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError
from groq.types.chat import ChatCompletionMessageParam

from src.agent import MODEL

MAX_RETRIES = 5
Message = dict[str, str]
_client: Groq | None = None


def get_client() -> Groq:
    """Return the shared Groq client, creating it on first use.

    Returns:
        A Groq client with a 20 second timeout and its own retries turned off.

    Raises:
        SystemExit: If ``GROQ_API_KEY`` is not set in the environment or in ``.env``.
    """
    global _client
    if _client is None:
        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise SystemExit(
                "GROQ_API_KEY not found. Put it in a .env file in the project folder."
            )
        _client = Groq(api_key=key, timeout=20, max_retries=0)
    return _client


def ask_llm(
    messages: list[Message],
    max_tokens: int = 1500,
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Send a chat request to Groq and return the reply text.

    Timeouts, connection errors and rate limits are retried with a growing wait
    (2, 4, 8 and 16 seconds). A daily request limit is not retried, and neither
    is a streamed reply that has already started, so a caller never sees
    repeated text.

    Args:
        messages: Chat messages, each with ``role`` and ``content`` keys.
        max_tokens: Maximum number of tokens the model may generate.
        on_token: Optional callback. If given, the reply is streamed and the
            callback receives each piece of text as it arrives.

    Returns:
        The full reply text.

    Raises:
        RateLimitError: If the rate limit is still hit after all retries.
        APITimeoutError: If the request keeps timing out.
        APIConnectionError: If the API cannot be reached.
        RuntimeError: If the retry loop ends without a reply or an error.
    """
    params = cast(list[ChatCompletionMessageParam], messages)
    for attempt in range(MAX_RETRIES):
        text = ""
        try:
            if on_token is None:
                response = get_client().chat.completions.create(
                    model=MODEL, messages=params, temperature=0, max_tokens=max_tokens
                )
                return response.choices[0].message.content or ""
            stream = get_client().chat.completions.create(
                model=MODEL, messages=params, temperature=0, max_tokens=max_tokens, stream=True
            )
            for chunk in stream:
                piece = chunk.choices[0].delta.content if chunk.choices else None
                if piece:
                    text += piece
                    on_token(piece)
            return text
        except (APITimeoutError, APIConnectionError, RateLimitError) as error:
            print(f"  [retry {attempt + 1}] {type(error).__name__}")
            if attempt == MAX_RETRIES - 1 or text or "per day" in str(error):
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("The retry loop ended without a reply.")
