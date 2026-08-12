import asyncio
import json
import logging

logging.basicConfig(level=logging.WARNING)

from finance_agent.agents import router
from finance_agent.agents import tools
from finance_agent import data_store

# Mock the agno agent's run method to simulate a real LLM's JSON response
class MockRunResponse:
    def __init__(self, content):
        self.content = content

class MockAgent:
    async def arun(self, prompt, **kwargs):
        tools.record_citations(["cli_1014"])
        # We simulate the LLM returning a valid AnswerResponse JSON
        # The LLM 'invents' citations which our router should overwrite
        resp = {
            "question_id": "q_test",
            "answer": "The balance is 15386.78",
            "answer_value": "15386.78",
            "abstained": False,
            "refused": False,
            "reason": None,
            "citations": ["fake_citation_1", "fake_citation_2"],
            "confidence": 0.95,
            "flags": [],
            "agents": ["router", "book_qa"]
        }
        return MockRunResponse(json.dumps(resp))

async def run_test():
    # Setup data store
    store = data_store.DataStore("data/client_book.json", "data/market_data.json")
    data_store._store = store

    # Replace the real agent with our mock
    router._team = MockAgent()

    # Simulate that tools observed a specific citation during the run
    # (In reality, tools.py would populate this when executed by the LLM)
    tools.set_scope("cli_1014")
    tools.reset_observed_citations()
    
    # Run the router's answer function
    res = await router.answer("q_test", "cli_1014", "What is the cash balance?")
    
    print("--- Router Verification Results ---")
    print(f"Parsed Successfully: {res is not None}")
    print(f"Returned Answer Value: {res.answer_value}")
    print(f"Returned Citations: {res.citations}")
    
    assert res.answer_value == "15386.78", "Answer value mismatch!"
    assert res.citations == ["cli_1014"], "Citations were not correctly overwritten by observed citations!"
    print("SUCCESS: Router successfully extracted structured values and assembled citations across specialist calls.")

if __name__ == "__main__":
    asyncio.run(run_test())
