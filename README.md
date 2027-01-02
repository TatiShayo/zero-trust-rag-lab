# Zero-Trust RAG Security Lab

The same retrieval-augmented app twice: one deliberately vulnerable, one hardened. Run both against the same attacks. No model, API key or dependencies needed.

```bash
python demo.py
pip install pytest && pytest -v
```

## Threats and mitigations

| Attack | OWASP LLM 2026 | MITRE ATLAS | `VulnerableRAG` | `HardenedRAG` |
|---|---|---|---|---|
| Indirect prompt injection | LLM01 | `AML.T0051.001` | A hidden comment in a vendor document hijacks the model and calls `exfiltrate_data()` | Sanitises and escapes retrieved text; executes no tool calls |
| Cross-tenant and cross-role retrieval | LLM09, LLM02 | `AML.T0057` | An employee retrieves HR records and another tenant's acquisition notes | Tenant and role ACLs applied before scoring |
| PII and secret leakage | LLM02 | `AML.T0057` | SSNs, emails and API keys reach the model and the answer | Redacted before the model and again on output |

Scenario 3 of the demo assumes the injection **worked** and checks which controls still hold.

## With a real model

```bash
LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=<model> python demo.py --live
```

`--live` works with any OpenAI-compatible endpoint, with `LLM_API_KEY` if it needs one and `LLM_TIMEOUT` (seconds, default `30`) for slower local models. Point it at [`promptwall`](https://github.com/TatiShayo/promptwall) (`http://127.0.0.1:8080/v1`) to add a firewall in front: it refuses the vulnerable pipeline's requests and passes the hardened ones.

See [WALKTHROUGH.md](WALKTHROUGH.md).

> For authorised security research, education and local lab testing only.
