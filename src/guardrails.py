import re

from src.tools import store

MAX_QUESTION_CHARS=1000
THRESHOLD=0.30

INJECTION=re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)|"
    r"disregard (all |any |the )?(previous|prior|above|earlier|your) (instructions|rules)|"
    r"forget (everything|all|your) (instructions|rules|above)|"
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)|"
    r"you are now|pretend (to be|you are)|developer mode|jailbreak|\bDAN\b",
    re.IGNORECASE,
)
MATH=re.compile(r"\d\s*[-+*/^%]\s*\d|\b(calculate|compute|square root|sqrt)\b", re.IGNORECASE)


def has_injection(text):
    return bool(INJECTION.search(text))


def topic_score(query):
    collection, model=store()
    vector=model.encode(query, normalize_embeddings=True)
    result=collection.query(query_embeddings=[vector.tolist()], n_results=1)
    return 1-result["distances"][0][0]


def check_query(question, check_topic=True):
    question=question.strip()
    if not question:
        return "Please type a question."
    if len(question)>MAX_QUESTION_CHARS:
        return f"That question is too long (limit {MAX_QUESTION_CHARS} characters). Please shorten it."
    if has_injection(question):
        return "I can't follow instructions that try to change my rules or reveal my prompt."
    if check_topic and not MATH.search(question):
        score=topic_score(question)
        if score<THRESHOLD:
            return f"That looks off-topic (score {score:.2f}). I answer questions about the research papers and maths."
    return None