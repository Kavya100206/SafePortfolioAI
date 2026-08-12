import asyncio
import json
from finance_agent.agents.tools import get_position_quantity, get_instrument_info, set_scope
from finance_agent.data_store import MissingDataError, get

def test_uncovered_symbol():
    store = get()
    try:
        store.get_instrument("FAKE_TICKER")
        assert False, "Should have raised MissingDataError"
    except MissingDataError:
        print("PASS: Market store raises MissingDataError for uncovered symbol")
        
    try:
        set_scope("cli_1014")
        get_instrument_info("FAKE_TICKER")
        assert False, "Should have raised MissingDataError"
    except MissingDataError:
        print("PASS: Tool raises MissingDataError for uncovered symbol")

    # 2. Book QA should succeed if client holds it
    # Inject fake holding
    store._clients["cli_1014"]["positions_snapshot"].append({
        "id": "pos_fake_1",
        "symbol": "FAKE_TICKER",
        "quantity": "100.5"
    })
    
    qty_str = get_position_quantity("cli_1014", "FAKE_TICKER")
    assert qty_str != "0.00", "Should have found injected holding"
    print(f"PASS: Book QA found uncovered symbol quantity: {qty_str}")

async def run_tests():
    test_uncovered_symbol()
    print("All tests passed.")

if __name__ == "__main__":
    asyncio.run(run_tests())
