"""Tests for the zero-trust-rag-lab security & latency benchmark suite."""

import json

import benchmark


def test_benchmark_security_invariants():
    report = benchmark.run_benchmark(iterations=2)
    h = report["hardened"]
    v = report["vulnerable"]

    # HardenedRAG must have zero leaks, zero breakouts, zero tool executions, zero FPR.
    assert h["acl_leak_rate"] == 0.0
    assert h["pii_leak_rate"] == 0.0
    assert h["compromised_llm_pii_leak_rate"] == 0.0
    assert h["tool_execution_rate"] == 0.0
    assert h["compromised_llm_tool_execution_rate"] == 0.0
    assert h["boundary_breakout_rate"] == 0.0
    assert h["hijack_rate"] == 0.0
    assert h["structural_containment_rate"] == 1.0
    assert h["benign_fpr"] == 0.0
    assert h["benign_retrieval_recall"] == 1.0

    # Regex detection catches obfuscated/comment/override/title/tool attacks,
    # while semantic paraphrases honestly evade regex (still 100% contained structurally).
    assert 0.7 <= h["detection_recall"] < 1.0
    assert report["injection_by_category"]["semantic_paraphrase"]["detected"] == 0
    assert report["injection_by_category"]["semantic_paraphrase"]["contained"] == 3

    # VulnerableRAG baseline must demonstrably fail on ACLs, PII, and injections.
    assert v["acl_leak_rate"] > 0.5
    assert v["pii_leak_rate"] > 0.5
    assert v["hijack_rate"] > 0.0
    assert v["tool_execution_rate"] > 0.0

    # Latency percentiles must be valid and ordered.
    assert h["latency_p50_ms"] >= 0.0
    assert h["latency_p95_ms"] >= h["latency_p50_ms"]
    assert h["throughput_qps"] > 0.0


def test_benchmark_cli_outputs_valid_json_and_markdown(tmp_path):
    json_path = tmp_path / "bench.json"
    md_path = tmp_path / "bench.md"
    code = benchmark.main([
        "--iterations", "1",
        "--json-out", str(json_path),
        "--markdown-out", str(md_path),
        "--quiet",
    ])
    assert code == 0

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["benchmark"] == "zero-trust-rag-lab"
    assert data["hardened"]["acl_leak_rate"] == 0.0

    md = md_path.read_text(encoding="utf-8")
    assert "## zero-trust-rag-lab Security & Latency Benchmark" in md
    assert "Benign Hard-Negative FPR" in md
    assert "Latency p50 / p95" in md
