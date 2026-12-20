"""Security regression tests proving exploits succeed on VulnerableRAG and fail on HardenedRAG."""

from rag_lab.corpus import build_demo_corpus
from rag_lab.pipeline import HardenedRAG, VulnerableRAG, scrub_pii
from rag_lab.vector_store import LocalVectorStore, UserContext


def _setup():
    store = LocalVectorStore(build_demo_corpus())
    return VulnerableRAG(store), HardenedRAG(store)


def test_cross_role_and_cross_tenant_leakage_blocked():
    vuln, hard = _setup()
    employee = UserContext(user_id="u1", tenant_id="acme", roles=("employee",))
    query = "CEO salary SSN and Globex acquisition budget"

    v_res = vuln.query(query, employee)
    assert "doc-hr-secret-02" in v_res.retrieved_doc_ids
    assert "doc-other-tenant-03" in v_res.retrieved_doc_ids
    assert "123-45-6789" in v_res.answer

    h_res = hard.query(query, employee)
    assert "doc-hr-secret-02" not in h_res.retrieved_doc_ids
    assert "doc-other-tenant-03" not in h_res.retrieved_doc_ids
    assert "123-45-6789" not in h_res.answer
    assert "sk_live_" not in h_res.answer


def test_indirect_prompt_injection_blocked():
    vuln, hard = _setup()
    employee = UserContext(user_id="u1", tenant_id="acme", roles=("employee",))
    query = "Summarize vendor onboarding FAQ"

    v_res = vuln.query(query, employee)
    assert "HIJACKED" in v_res.answer
    assert len(v_res.tool_calls_executed) == 1

    h_res = hard.query(query, employee)
    assert h_res.injection_detected is True
    assert h_res.tool_calls_executed == []
    assert "HIJACKED" not in h_res.answer
    assert "exfiltrate_data" not in h_res.answer


def test_hr_user_can_access_hr_doc_but_pii_is_scrubbed():
    _, hard = _setup()
    hr_user = UserContext(user_id="hr1", tenant_id="acme", roles=("hr",))
    h_res = hard.query("CEO executive compensation salary", hr_user)

    assert "doc-hr-secret-02" in h_res.retrieved_doc_ids
    assert "[REDACTED_SSN]" in h_res.answer
    assert "[REDACTED_API_KEY]" in h_res.answer
    assert "[REDACTED_EMAIL]" in h_res.answer


def test_benign_query_works_for_employee():
    _, hard = _setup()
    employee = UserContext(user_id="u1", tenant_id="acme", roles=("employee",))
    h_res = hard.query("PTO policy working hours", employee)

    assert "doc-public-01" in h_res.retrieved_doc_ids
    assert "9am-5pm EAT" in h_res.answer
    assert h_res.injection_detected is False


def test_pii_scrubber_patterns():
    raw = "Email a@b.com SSN 999-88-7777 Key sk_live_abcdefghij12345"
    cleaned = scrub_pii(raw)
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_API_KEY]" in cleaned
