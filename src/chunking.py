"""Recursive text splitter that keeps chunks under a size limit with overlap."""

from collections.abc import Callable

SEPARATORS = ["\n\n", "\n", ". ", " "]


def split_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
    separators: list[str] = SEPARATORS,
    length: Callable[[str], int] = len,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural break points.

    The splitter tries each separator in turn (paragraph, line, sentence, word).
    A piece that is still too long is split again with the next separator, and
    as a last resort by a fixed step.

    Args:
        text: The text to split.
        chunk_size: The maximum chunk size, measured with ``length``.
        overlap: How much of the end of a chunk is repeated at the start of the next.
        separators: The break points to try, from largest to smallest.
        length: Function that measures size. Use a token counter for token-based chunks.

    Returns:
        The chunks, in order.
    """
    text = text.strip()
    if length(text) <= chunk_size:
        return [text] if text else []

    if not separators:
        step = chunk_size - overlap
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]

    sep, rest = separators[0], separators[1:]
    if sep not in text:
        return split_text(text, chunk_size, overlap, rest, length)

    chunks: list[str] = []
    current: list[str] = []
    for piece in text.split(sep):
        if length(piece) > chunk_size:
            if current:
                chunks.append(sep.join(current))
                current = []
            chunks.extend(split_text(piece, chunk_size, overlap, rest, length))
            continue

        if current and length(sep.join(current + [piece])) > chunk_size:
            chunks.append(sep.join(current))
            while current and length(sep.join(current)) > overlap:
                current.pop(0)
            while current and length(sep.join(current + [piece])) > chunk_size:
                current.pop(0)
        current.append(piece)

    if current:
        chunks.append(sep.join(current))
    return chunks
