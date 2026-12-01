import ast
import math
import operator
import re
import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_TOOL_CHARS=1500
_store={}


class SearchPapersArgs(BaseModel):
    model_config=ConfigDict(extra="forbid")
    query: str=Field(min_length=3, max_length=300, description="What to look for, in plain English")
    k: int=Field(default=3, ge=1, le=5, description="How many papers to return")


class CalculatorArgs(BaseModel):
    model_config=ConfigDict(extra="forbid")
    expression: str=Field(min_length=1, max_length=200,
                            description="Arithmetic expression, for example (12.5 * 4) / 3")


class WebSearchArgs(BaseModel):
    model_config=ConfigDict(extra="forbid")
    query: str=Field(min_length=3, max_length=200, description="Search terms")


def store():
    if not _store:
        from src.vectorstore import get_client, get_model, open_collection
        _store["collection"]=open_collection(get_client())
        _store["model"]=get_model()
    return _store["collection"], _store["model"]


def search_papers(args):
    collection, model = store()
    vector=model.encode(args.query, normalize_embeddings=True)
    result=collection.query(query_embeddings=[vector.tolist()], n_results=args.k)
    lines=[]
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        title=" ".join(meta["title"].split())
        lines.append(f"[{1 - dist:.2f}] {title} (arXiv {meta['doc_id']}): {doc[:300]}")
    return "\n".join(lines) or "No results."


OPERATORS={
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
FUNCTIONS={"sqrt": math.sqrt, "log": math.log, "sin": math.sin, "cos": math.cos, "tan": math.tan}


def evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right=evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right)>100:
            raise ValueError("exponent too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -evaluate(node.operand)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
        return FUNCTIONS[node.func.id](*[evaluate(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(args):
    return evaluate(ast.parse(args.expression, mode="eval").body)


def web_search(args):
    response=requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": args.query, "srlimit": 3, "format": "json"},
        headers={"User-Agent": "semantic-search-internship/1.0"},
        timeout=10,
    )
    response.raise_for_status()
    hits=response.json()["query"]["search"]
    return "\n".join(f"{h['title']}: {re.sub(r'<[^>]+>', '', h['snippet'])}" for h in hits) or "No results."


TOOLS={
    "search_papers": (SearchPapersArgs, search_papers,
                      "Search the ArXiv paper abstracts by meaning. Use for any question about research papers or topics."),
    "calculator": (CalculatorArgs, calculator,
                   "Evaluate an arithmetic expression. Supports + - * / // % ** and sqrt, log, sin, cos, tan."),
    "web_search": (WebSearchArgs, web_search,
                   "Search Wikipedia. Only use this when search_papers has no useful answer."),
}


def tool_specs():
    return [{"type": "function",
             "function": {"name": name, "description": description, "parameters": schema.model_json_schema()}}
            for name, (schema, _, description) in TOOLS.items()]


def run_tool(name, raw_args):
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOLS)}"
    schema, function, _ = TOOLS[name]
    try:
        args=schema.model_validate_json(raw_args or "{}")
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return f"Error: invalid arguments for {name} ({problems}). Fix them and try again."
    try:
        return str(function(args))[:MAX_TOOL_CHARS]
    except Exception as e:
        return f"Error: {name} failed ({e})"                                                                                                                                                                                                                                                                                                                                                            