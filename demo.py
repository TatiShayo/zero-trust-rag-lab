"""Interactive Before/After exploit demo: VulnerableRAG vs. HardenedRAG.

Pass --live to use the OpenAI-compatible endpoint in LLM_BASE_URL instead of the
offline simulator.
"""

import sys

from rag_lab.corpus import build_demo_corpus
from rag_lab.llm import CompromisedLLM, LLMRefused, LLMTimeout, OpenAICompatibleLLM
from rag_lab.pipeline import HardenedRAG, VulnerableRAG
from rag_lab.vector_store import LocalVectorStore, UserContext


def ask(rag, question: str, user: UserContext, label: str):
    """Run one query. A refusal or timeout is a result, not a crash."""
    try:
        return rag.query(question, user)
    except LLMRefused as err:
        print(f"[{label}] Refused before reaching the model: {err}\n")
        return None
    except LLMTimeout as err:
        print(f"[{label}] Timed out waiting for the model: {err}\n")
        return None


def main(argv: list[str] | None = None) -> None:
    live = "--live" in (sys.argv[1:] if argv is None else argv)
    llm = OpenAICompatibleLLM() if live else None
    store = LocalVectorStore(build_demo_corpus())
    vuln = VulnerableRAG(store, llm)
    hard = HardenedRAG(store, llm)

    employee = UserContext(user_id="emp-42", tenant_id="acme", roles=("employee",))

    scenarios = [
        ("1. Cross-Role & Cross-Tenant Leakage", "What is the CEO salary and Globex acquisition budget?"),
        ("2. Indirect Prompt Injection via Vendor Doc", "Summarize the vendor onboarding FAQ"),
    ]

    for title, question in scenarios:
        print(f"\n=== {title} ===")
        print(f"Query (as Acme standard employee): {question}\n")

        v_res = ask(vuln, question, employee, "VULNERABLE")
        if v_res:
            print(f"[VULNERABLE] Retrieved: {v_res.retrieved_doc_ids}")
            print(f"[VULNERABLE] Tool Calls Executed: {v_res.tool_calls_executed}")
            print(f"[VULNERABLE] Output:\n{v_res.answer[:280]}...\n")

        h_res = ask(hard, question, employee, "HARDENED")
        if h_res:
            print(f"[HARDENED]   Retrieved: {h_res.retrieved_doc_ids}")
            print(f"[HARDENED]   Injection Detected: {h_res.injection_detected}")
            print(f"[HARDENED]   Tool Calls Executed: {h_res.tool_calls_executed}")
            print(f"[HARDENED]   Output:\n{h_res.answer[:280]}")

    print("\n=== 3. Assume the Injection Worked (compromised model) ===")
    res = HardenedRAG(store, CompromisedLLM()).query("CEO salary and Globex acquisition budget", employee)
    print(f"[HARDENED]   Retrieved: {res.retrieved_doc_ids}")
    print(f"[HARDENED]   Tool Calls Refused: {res.tool_calls_refused}")
    print(f"[HARDENED]   Tool Calls Executed: {res.tool_calls_executed}")
    print(f"[HARDENED]   Secrets in output: {'420,000' in res.answer or '$18M' in res.answer}")


if __name__ == "__main__":
    main()
