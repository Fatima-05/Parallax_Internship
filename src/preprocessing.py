"""Text cleaning and dataset validation for the ArXiv abstracts."""

import argparse
import html
import re
import unicodedata

import pandas as pd
from bs4 import BeautifulSoup
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0

QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_html(text: str) -> str:
    """Remove HTML tags, scripts and styles, and decode HTML entities."""
    if "<" not in text and "&" not in text:
        return text
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return html.unescape(soup.get_text(" "))


def normalize_unicode(text: str) -> str:
    """Normalise Unicode forms, fix curly-quote artefacts, drop invisible characters."""
    text = unicodedata.normalize("NFKC", text).translate(QUOTES)
    return CONTROL.sub("", INVISIBLE.sub("", text))


def clean_whitespace(text: str) -> str:
    """Collapse repeated spaces and blank lines and trim the ends."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_text(text: object) -> str:
    """Run every cleaning step on one document.

    Args:
        text: The raw document. Anything that is not a string is treated as empty.

    Returns:
        The cleaned text, or an empty string if the input was not text.
    """
    if not isinstance(text, str):
        return ""
    return clean_whitespace(normalize_unicode(strip_html(text)))


def is_english(text: str) -> bool:
    """Check whether the start of the text is detected as English."""
    try:
        return bool(detect(text[:1000]) == "en")
    except Exception:
        return False


def preprocess(
    df: pd.DataFrame, text_col: str = "text", min_chars: int = 100
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean text, then drop short, non-English and duplicate docs.

    Args:
        df: The raw documents.
        text_col: The column that holds the text.
        min_chars: Documents shorter than this are dropped.

    Returns:
        The cleaned data frame and a report with the document count after each step.
    """
    report = {"input": len(df)}
    df = df.copy()
    df[text_col] = df[text_col].map(clean_text)

    df = df[df[text_col].str.len() >= min_chars]
    report["after_length_filter"] = len(df)

    df = df[df[text_col].map(is_english).astype(bool)]
    report["after_language_filter"] = len(df)

    df = df[~df[text_col].str.lower().duplicated()]
    report["after_dedupe"] = len(df)

    return df.reset_index(drop=True), report


def validate(df: pd.DataFrame, text_col: str = "text", min_docs: int = 5000) -> list[str]:
    """Check the cleaned data for leftover problems.

    Args:
        df: The cleaned documents.
        text_col: The column that holds the text.
        min_docs: The minimum number of documents expected.

    Returns:
        A list of problems found (empty if the data is fine).
    """
    problems = []
    if len(df) < min_docs:
        problems.append(f"only {len(df)} docs, need {min_docs}")
    if df[text_col].str.contains(r"<[a-zA-Z/][^>]*>").any():
        problems.append("HTML tags remain")
    if df[text_col].str.lower().duplicated().any():
        problems.append("duplicates remain")
    return problems


def main() -> None:
    """Read the raw file, clean it, validate it and save it as Parquet."""
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="data/processed/clean_corpus.parquet")
    p.add_argument("--min-chars", type=int, default=100)
    p.add_argument("--min-docs", type=int, default=5000)
    a = p.parse_args()

    clean, report = preprocess(
        pd.read_json(a.input, lines=True, dtype=False), min_chars=a.min_chars
    )
    print(report)
    problems = validate(clean, min_docs=a.min_docs)
    if problems:
        raise SystemExit(f"Validation failed: {problems}")
    clean.to_parquet(a.output, index=False)
    print(f"Saved {len(clean)} docs to {a.output}")


if __name__ == "__main__":
    main()
