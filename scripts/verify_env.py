"""Check that the main libraries and the GPU work."""

from collections.abc import Callable
import sys

allow_cpu = "--allow-cpu" in sys.argv
ok = True


def check(name: str, fn: Callable[[], object]) -> None:
    """Run one check and print OK or FAIL."""
    global ok
    try:
        print(f"[ OK ] {name}: {fn()}")
    except Exception as e:
        ok = False
        print(f"[FAIL] {name}: {e}")


def gpu() -> str:
    """Return the GPU name, or raise if CUDA is not available."""
    import torch

    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
    if allow_cpu:
        return "no GPU, continuing on CPU"
    raise RuntimeError("CUDA not available")


def pandas_check() -> str:
    """Return the pandas version after a small sum test."""
    import pandas as pd

    assert pd.DataFrame({"a": [1, 2]})["a"].sum() == 3
    version: str = pd.__version__
    return version


def st_check() -> str:
    """Return the sentence-transformers version."""
    import sentence_transformers

    version: str = sentence_transformers.__version__
    return version


def chroma_check() -> str:
    """Return the ChromaDB version after opening an in-memory client."""
    import chromadb

    chromadb.EphemeralClient()
    version: str = chromadb.__version__
    return version


def spacy_check() -> str:
    """Return the spaCy version after loading a blank English pipeline."""
    import spacy

    spacy.blank("en")("test")
    version: str = spacy.__version__
    return version


check("python", lambda: sys.version.split()[0])
check("torch / GPU", gpu)
check("pandas", pandas_check)
check("sentence-transformers", st_check)
check("chromadb", chroma_check)
check("spacy", spacy_check)

print("\nAll checks passed." if ok else "\nSome checks failed.")
sys.exit(0 if ok else 1)
