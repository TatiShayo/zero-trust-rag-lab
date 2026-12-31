# Walkthrough and audit notes

## The two pipelines

```
Vulnerable: retrieve (no ACL) ─▶ paste into prompt ─▶ model ─▶ run its tool calls ─▶ raw answer
Hardened:   ACL filter ─▶ retrieve ─▶ sanitise, redact, escape ─▶ model ─▶ refuse tool calls ─▶ redact
```

| Area | File |
|---|---|
| Both pipelines | `rag_lab/pipeline.py` |
| Retrieval and ACLs | `rag_lab/vector_store.py` |
| Simulated, compromised and live models | `rag_lab/llm.py` |
| Documents, including the poisoned one | `rag_lab/corpus.py` |

## What the audit found

All in the *hardened* pipeline or its tooling. The vulnerable one is meant to be vulnerable.

| Severity | Finding | Fix |
|---|---|---|
| High | A document containing `</untrusted_document_data>` closed the data block early | Escape content, title and ID |
| High | Titles went into the prompt raw and were not checked for injection | Titles get the same treatment as content |
| High | Raw SSNs were sent to the model; only the answer was scrubbed | Redact before the model as well |
| Medium | A document with no roles was readable by employees | No roles means nobody |
| Medium | Plain `pytest` failed with `ModuleNotFoundError` | `pyproject.toml` and CI |

## Changes you might notice

- `Document.allowed_roles` defaults to `()`. Documents that relied on the old default are no longer retrievable until you name a role.
- Passing a string as `roles` raises `TypeError`.
- `RAGResult` reports `tool_calls_refused`.

## What this shows, and what it does not

**Shows:** ACLs before retrieval, redaction before the model and refusing tool calls hold even when the model is fully hijacked (scenario 3).

**Does not show:** that sanitising or the XML boundary stops injection. The simulator respects the boundary by construction; a real model may not. The patterns also miss rewordings.

## Known limits

- `UserContext` is taken on trust. In a real system it has to come from authentication.
- Retrieval is bag-of-words, so embedding-level attacks are not exercised.
- Redaction covers SSNs, emails, common API key formats and private keys, not names, salaries or phone numbers.
- One poisoned document and one style of injection.

## Next

1. A small corpus of attacks (reworded, split across chunks, in other languages) with a pass/fail table per defence.
2. Canary strings in restricted documents, to detect leaks without patterns.
3. An optional real embedding store, to cover poisoning of the index.
4. A quarantined-model variant: one model reads untrusted text and has no tools.
