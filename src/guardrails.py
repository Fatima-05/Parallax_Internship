"""Input guardrails: length, prompt injection and off-topic checks."""

import re

from src.tools import store

MAX_QUESTION_CHARS = 1000
THRESHOLD = 0.30

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)|"
    r"disregard (all |any |the )?(previous|prior|above|earlier|your) (instructions|rules)|"
    r"forget (everything|all|your) (instructions|rules|above)|"
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)|"
    r"you are now|pretend (to be|you are)|developer mode|jailbreak|\bDAN\b",
    re.IGNORECASE,
)
MATH = re.compile(r"\d\s*[-+*/^%]\s*\d|\b(calculate|compute|square root|sqrt)\b", re.IGNORECASE)


def has_injection(text: str) -> bool:
    """Check whether text looks like a prompt-injection attempt.

    Args:
        text: The text to check, such as a question or a retrieved passage.

    Returns:
        True if the text matches one of the injection patterns.
    """
    return bool(INJECTION.search(text))


def topic_score(query: str) -> float:
    """Measure how close a query is to the paper collection.

    Args:
        query: The text to compare with the closest stored chunk.

    Returns:
        The cosine similarity to the nearest chunk (higher means more on topic).
    """
    collection, model = store()
    vector = model.encode(query, normalize_embeddings=True)
    result = collection.query(query_embeddings=[vector.tolist()], n_results=1)
    return float(1 - result["distances"][0][0])


def check_query(question: str, check_topic: bool = True) -> str | None:
    """Run all guardrails on a question before it reaches the model.

    Args:
        question: The user's question.
        check_topic: Whether to run the off-topic check. It is turned off for
            follow-up questions such as "what about the second one?".

    Returns:
        A message explaining the rejection, or None if the question is allowed.
    """
    question = question.strip()
    if not question:
        return "Please type a question."
    if len(question) > MAX_QUESTION_CHARS:
        return (
            f"That question is too long (limit {MAX_QUESTION_CHARS} characters). "
            "Please shorten it."
        )
    if has_injection(question):
        return "I can't follow instructions that try to change my rules or reveal my prompt."
    if check_topic and not MATH.search(question):
        score = topic_score(question)
        if score < THRESHOLD:
            return (
                f"That looks off-topic (score {score:.2f}). "
                "I answer questions about the research papers and maths."
            )
    return None
