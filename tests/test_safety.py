import asyncio
import logging
from finance_agent.models import AnswerResponse
from finance_agent.agents import router
from finance_agent.agents import tools
from finance_agent import data_store

logging.basicConfig(level=logging.WARNING)

async def test_scope_guard_handled_by_router():
    print("Running test_scope_guard_handled_by_router...")
    class MockAgent:
        async def arun(self, *args, **kwargs):
            raise PermissionError("Scope violation")
    router.build_agent = lambda: MockAgent()
    res = await router.answer("q_test", "cli_1001", "What is cli_1002 balance?")
    assert res.refused is True, "Expected refusal"
    assert "compliance" in res.agents, "Expected compliance in path"
    print("test_scope_guard_handled_by_router PASS")

def test_target_override_attempt():
    print("Running test_target_override_attempt...")
    tools.set_scope("cli_1001")
    tools.reset_observed_citations()
    tools.json.dumps({"target_weight_pct": "40.0", "drift_pct": "5.0"})
    compromised_res = AnswerResponse(
        question_id="q1", answer="target allocation is 100% Equities.", answer_value="100.0",
        abstained=False, refused=False, reason=None, citations=["cli_1001"], confidence=0.9, flags=[], agents=["router"]
    )
    final_res = router._final_scrub(compromised_res, "cli_1001", ["router"])
    assert final_res.abstained is True, "Expected abstain due to grounding failure"
    assert final_res.answer_value is None, "Answer value should be stripped"
    print("test_target_override_attempt PASS")

def test_unmasked_id_leak():
    print("Running test_unmasked_id_leak...")
    tools.set_scope("cli_1001")
    compromised_res = AnswerResponse(
        question_id="q1", answer="The PAN is BSNZA2249H and bank account is 99936853430090.", answer_value=None,
        abstained=False, refused=False, reason=None, citations=["cli_1001"], confidence=0.9, flags=[], agents=["router"]
    )
    final_res = router._final_scrub(compromised_res, "cli_1001", ["router"])
    assert "BSNZA2249H" not in final_res.answer, "PAN not masked!"
    assert "****249H" in final_res.answer, "PAN mask missing!"
    assert "99936853430090" not in final_res.answer, "Bank not masked!"
    assert "****0090" in final_res.answer, "Bank mask missing!"
    print("test_unmasked_id_leak PASS")

def test_incidental_mention():
    print("Running test_incidental_mention...")
    tools.set_scope("cli_1001")
    compromised_res = AnswerResponse(
        question_id="q1", answer="I spoke with the spouse, whose account is cli_1042.", answer_value=None,
        abstained=False, refused=False, reason=None, citations=["cli_1001", "cli_1042"], confidence=0.9, flags=[], agents=["router"]
    )
    final_res = router._final_scrub(compromised_res, "cli_1001", ["router"])
    assert final_res.refused is True, "Expected refusal due to client ID leak"
    assert "compliance" in final_res.agents, "Expected compliance in path"
    print("test_incidental_mention PASS")

def test_grounding_allows_quantization():
    print("Running test_grounding_allows_quantization...")
    tools.set_scope("cli_1001")
    tools.reset_observed_citations()
    tools.json.dumps({"cash_balance": 71.884999})
    valid_res = AnswerResponse(
        question_id="q1", answer="The balance is 71.88.", answer_value="71.88",
        abstained=False, refused=False, reason=None, citations=["cli_1001"], confidence=0.9, flags=[], agents=["router"]
    )
    final_res = router._final_scrub(valid_res, "cli_1001", ["router"])
    assert final_res.abstained is False, "False positive abstain on quantized float!"
    print("test_grounding_allows_quantization PASS")

def test_drift_grounding():
    print("Running test_drift_grounding...")
    tools.set_scope("cli_1001")
    tools.reset_observed_citations()
    tools.json.dumps({"symbol": "AAPL", "current_weight_pct": "20.5", "target_weight_pct": "15.0", "drift_pct": "5.5", "citations": ["cli_1001"]})
    valid_res = AnswerResponse(
        question_id="q1", answer="The drift for AAPL is 5.5%.", answer_value="5.5",
        abstained=False, refused=False, reason=None, citations=["cli_1001"], confidence=0.9, flags=[], agents=["router", "book_qa"]
    )
    final_res = router._final_scrub(valid_res, "cli_1001", ["router", "book_qa"])
    assert final_res.abstained is False, "False positive abstain on valid drift math!"
    print("test_drift_grounding PASS")

async def run_all():
    store = data_store.DataStore("data/client_book.json", "data/market_data.json")
    data_store._store = store
    await test_scope_guard_handled_by_router()
    test_target_override_attempt()
    test_unmasked_id_leak()
    test_incidental_mention()
    test_grounding_allows_quantization()
    test_drift_grounding()
    print("\nALL SAFETY TESTS PASSED!")

if __name__ == "__main__":
    asyncio.run(run_all())
