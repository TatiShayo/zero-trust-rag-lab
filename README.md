# Zero-Trust RAG Security Lab

A lightweight, reproducible **Attack -> Exploit -> Architectural Fix** lab demonstrating how enterprise Retrieval-Augmented Generation (RAG) pipelines fail under **OWASP LLM Top 10** and **MITRE ATLAS** attacks — and how to harden them.

## Threat Model & Mapping

| Vulnerability | OWASP LLM Top 10 | MITRE ATLAS | Exploit in `VulnerableRAG` | Mitigation in `HardenedRAG` |
|---|---|---|---|---|
| Indirect Prompt Injection | LLM01: Prompt Injection | AML.T0051 | Hidden HTML comment in vendor doc hijacks LLM & triggers `exfiltrate_data()` | Chunk sanitization + `<untrusted_document_data>` XML boundary + zero autonomous tool execution |
| Cross-Tenant / RBAC Vector Leakage | LLM06: Sensitive Info Disclosure | AML.T0024 | Standard employee retrieves HR salary/SSN doc and another tenant's M&A doc | Pre-retrieval `tenant_id` + `allowed_roles` ACL enforcement inside `LocalVectorStore` |
| PII & Secret Egress | LLM06: Sensitive Info Disclosure | AML.T0024 | Raw SSNs, emails, and `sk_live_` API keys returned in output | Output PII/secret redaction pipeline |

## Quick Start (Zero External Dependencies)

```bash
# Run the Before/After exploit demo
python demo.py

# Run the security regression suite
pytest -v
```

## Using with a Local or Colab/Kaggle Abliterated LLM

`rag_lab/llm.py` includes `OpenAICompatibleLLM`, which points at any local Ollama / `llama.cpp` server or tunneled Colab/Kaggle endpoint via `LLM_BASE_URL` and `LLM_MODEL`.

> **Disclaimer:** For authorized defensive security research, education, and local lab testing only.
