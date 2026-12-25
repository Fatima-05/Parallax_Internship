"""Tools the agent can call: paper search, calculator and Wikipedia search."""

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_TOOL_CHARS = 2500
_store: dict[str, Any] = {}


class SearchPapersArgs(BaseModel):
    """Arguments for the paper search tool."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(
        min_length=3, max_length=300, description="What to look for, in plain English"
    )
    k: int = Field(default=3, ge=1, le=5, description="How many papers to return")


class CalculatorArgs(BaseModel):
    """Arguments for the calculator tool."""

    model_config = ConfigDict(extra="forbid")
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic expression, for example (12.5 * 4) / 3",
    )


class WebSearchArgs(BaseModel):
    """Arguments for the web search tool."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=200, description="Search terms")


def store() -> tuple[Any, Any]:
    """Load the ChromaDB collection and embedding model once, then reuse them.

    Returns:
        The collection and the embedding model.
    """
    if not _store:
        from src.vectorstore import get_client, get_model, open_collection

        _store["collection"] = open_collection(get_client())
        _store["model"] = get_model()
    return _store["collection"], _store["model"]


def search_papers(args: SearchPapersArgs) -> str:
    """Search the paper abstracts by meaning.

    Args:
        args: The validated query and the number of papers wanted.

    Returns:
        A text list of different papers with similarity score, arXiv ID and a snippet.
    """
    collection, model = store()
    vector = model.encode(args.query, normalize_embeddings=True)
    result = collection.query(query_embeddings=[vector.tolist()], n_results=args.k * 10)
    lines: list[str] = []
    seen: set[str] = set()
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        title = " ".join(meta["title"].split())
        if title.lower() in seen:
            continue
        seen.add(title.lower())
        lines.append(f"[{1 - dist:.2f}] {title} (arXiv {meta['doc_id']}): {doc[:200]}")
        if len(lines) == args.k:
            break
    if not lines:
        return "No results."
    return f"Found {len(lines)} different papers:\n" + "\n".join(lines)


OPERATORS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}


def evaluate(node: ast.AST) -> float:
    """Evaluate a parsed arithmetic expression without using ``eval``.

    Only numbers, the operators in ``OPERATORS``, unary minus and the functions
    in ``FUNCTIONS`` are allowed.

    Args:
        node: A node of the parsed expression.

    Returns:
        The numeric result.

    Raises:
        ValueError: If the expression is unsupported or the exponent is too large.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -evaluate(node.operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
    ):
        return FUNCTIONS[node.func.id](*[evaluate(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(args: CalculatorArgs) -> float:
    """Evaluate an arithmetic expression.

    Args:
        args: The validated expression.

    Returns:
        The numeric result.
    """
    return evaluate(ast.parse(args.expression, mode="eval").body)


def web_search(args: WebSearchArgs) -> str:
    """Search Wikipedia and return the top three titles with snippets.

    Args:
        args: The validated search terms.

    Returns:
        One line per hit, or "No results.".
    """
    params: dict[str, str | int] = {
        "action": "query",
        "list": "search",
        "srsearch": args.query,
        "srlimit": 3,
        "format": "json",
    }
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        headers={"User-Agent": "semantic-search-internship/1.0"},
        timeout=10,
    )
    response.raise_for_status()
    hits = response.json()["query"]["search"]
    return (
        "\n".join(f"{h['title']}: {re.sub(r'<[^>]+>', '', h['snippet'])}" for h in hits)
        or "No results."
    )


TOOLS: dict[str, tuple[type[BaseModel], Callable[[Any], Any], str]] = {
    "search_papers": (
        SearchPapersArgs,
        search_papers,
        "Search the ArXiv paper abstracts by meaning. "
        "Use for any question about research papers or topics.",
    ),
    "calculator": (
        CalculatorArgs,
        calculator,
        "Evaluate an arithmetic expression. "
        "Supports + - * / // % ** and sqrt, log, sin, cos, tan.",
    ),
    "web_search": (
        WebSearchArgs,
        web_search,
        "Search Wikipedia. Only use this when search_papers has no useful answer.",
    ),
}


def tool_specs() -> list[dict[str, Any]]:
    """Return the tool definitions in the format the model API expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema.model_json_schema(),
            },
        }
        for name, (schema, _, description) in TOOLS.items()
    ]


def run_tool(name: str, raw_args: str) -> str:
    """Validate the arguments and run one tool.

    Errors are returned as text so the model can read them and try again.

    Args:
        name: The tool name chosen by the model.
        raw_args: The tool arguments as a JSON string.

    Returns:
        The tool result, cut to ``MAX_TOOL_CHARS``, or an error message.
    """
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOLS)}"
    schema, function, _ = TOOLS[name]
    try:
        args = schema.model_validate_json(raw_args or "{}")
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
        )
        return f"Error: invalid arguments for {name} ({problems}). Fix them and try again."
    try:
        return str(function(args))[:MAX_TOOL_CHARS]
    except Exception as e:
        return f"Error: {name} failed ({e})"
