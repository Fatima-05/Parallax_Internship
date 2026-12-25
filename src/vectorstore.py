"""ChromaDB client, embedding model and similarity search."""

from typing import Any

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

DB_PATH = "chroma_db"
COLLECTION = "arxiv_chunks"
MODEL_NAME = "all-MiniLM-L6-v2"


def get_client() -> Any:
    """Open the persistent ChromaDB client with telemetry turned off."""
    return chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))


def get_model() -> SentenceTransformer:
    """Load the sentence-embedding model."""
    return SentenceTransformer(MODEL_NAME)


def check_model(collection: Any) -> None:
    """Stop with a clear message if the collection used a different embedding model.

    Args:
        collection: The ChromaDB collection to check.

    Raises:
        SystemExit: If the saved model name differs from ``MODEL_NAME``.
    """
    saved = collection.metadata.get("model")
    if saved != MODEL_NAME:
        raise SystemExit(
            f"Collection was built with {saved}, not {MODEL_NAME}. Rebuild with --reset."
        )


def open_collection(client: Any) -> Any:
    """Open the paper collection and make sure it is usable.

    Args:
        client: The ChromaDB client.

    Returns:
        The collection.

    Raises:
        SystemExit: If the collection is missing, empty, or built with another model.
    """
    try:
        collection = client.get_collection(COLLECTION)
    except Exception:
        raise SystemExit("Collection not found. Run: python -m scripts.build_index")
    check_model(collection)
    if collection.count() == 0:
        raise SystemExit("Collection is empty. Run: python -m scripts.build_index --reset")
    return collection


def search(collection: Any, model: Any, query: str, k: int = 5) -> Any:
    """Embed the query and return the k nearest chunks.

    Args:
        collection: The ChromaDB collection.
        model: The embedding model.
        query: The search text.
        k: How many chunks to return (capped at the collection size).

    Returns:
        The raw ChromaDB query result (a dictionary of lists).
    """
    vector = model.encode(query, normalize_embeddings=True)
    return collection.query(
        query_embeddings=[vector.tolist()], n_results=min(k, collection.count())
    )
