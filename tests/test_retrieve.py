import numpy

import src.tools as tools
from src.graph import retrieve


class FakeCollection:
    def __init__(self):
        self.get_calls = []
        self.query_calls = 0

    def get(self, where, include):
        self.get_calls.append(where)
        if "0705.1518" in where["doc_id"]["$in"]:
            return {
                "documents": ["chunk one", "chunk two"],
                "metadatas": [
                    {
                        "title": "Topological  deformation\nof isolated horizons",
                        "doc_id": "0705.1518",
                    }
                ]
                * 2,
            }
        return {"documents": [], "metadatas": []}

    def query(self, query_embeddings, n_results):
        self.query_calls += 1
        meta = {"title": "Other paper", "doc_id": "0000.0001"}
        return {"documents": [["text"]], "metadatas": [[meta]], "distances": [[0.2]]}


class FakeModel:
    def encode(self, text, normalize_embeddings=True):
        return numpy.array([0.1, 0.2])


def use_store(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(tools, "store", lambda: (collection, FakeModel()))
    return collection


def test_arxiv_id_in_query_looks_the_paper_up_directly(monkeypatch):
    collection = use_store(monkeypatch)
    docs = retrieve("Topological deformation of isolated horizons arXiv:0705.1518 abstract")
    assert [d["arxiv"] for d in docs] == ["0705.1518"]
    assert docs[0]["title"] == "Topological deformation of isolated horizons"
    assert collection.query_calls == 0


def test_unknown_id_falls_back_to_similarity_search(monkeypatch):
    collection = use_store(monkeypatch)
    docs = retrieve("something arXiv:9999.9999")
    assert docs[0]["arxiv"] == "0000.0001"
    assert collection.query_calls == 1


def test_query_without_id_uses_similarity_search_only(monkeypatch):
    collection = use_store(monkeypatch)
    retrieve("black hole entropy")
    assert collection.get_calls == []
    assert collection.query_calls == 1
