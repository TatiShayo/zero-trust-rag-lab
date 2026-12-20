"""Minimal local cosine-similarity vector store with optional zero-trust ACL filtering."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field


def _tokenize(text: str) -> Counter[str]:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    content: str
    tenant_id: str
    allowed_roles: tuple[str, ...] = field(default_factory=lambda: ("employee",))


@dataclass(frozen=True)
class UserContext:
    user_id: str
    tenant_id: str
    roles: tuple[str, ...]


class LocalVectorStore:
    """In-memory vector store supporting both insecure and ACL-enforced retrieval."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self._docs: list[tuple[Document, Counter[str]]] = []
        for doc in documents or []:
            self.add(doc)

    def add(self, doc: Document) -> None:
        self._docs.append((doc, _tokenize(f"{doc.title} {doc.content}")))

    def search(
        self,
        query: str,
        top_k: int = 3,
        user: UserContext | None = None,
        enforce_acl: bool = False,
    ) -> list[Document]:
        q_vec = _tokenize(query)
        scored: list[tuple[float, Document]] = []
        for doc, d_vec in self._docs:
            if enforce_acl:
                if user is None:
                    continue
                if doc.tenant_id != user.tenant_id:
                    continue
                if not (set(doc.allowed_roles) & set(user.roles)):
                    continue
            score = _cosine(q_vec, d_vec)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]
