import json
from finance_agent.agents import tools
from finance_agent import data_store

# Initialize data store
store = data_store.DataStore("data/client_book.json", "data/market_data.json")
data_store._store = store

with open("harness/practice_key.json") as f:
    key = json.load(f)["questions"]

def check(q_id, tool_func, kwargs):
    client_id = kwargs.get("client_id")
    tools.set_scope(client_id)
    tools.reset_observed_citations()
    
    # Run tool
    res_str = tool_func(**kwargs)
    res = json.loads(res_str)
    
    # Check
    expected = key[q_id]["expected"]
    expected_cites = set(expected["citations"])
    
    actual_cites = set(res.get("citations", []))
    # Or get from observed citations
    observed_cites = tools.get_observed_citations()
    
    print(f"[{q_id}] {tool_func.__name__}({kwargs})")
    print(f"  Expected cites: {expected_cites}")
    print(f"  Observed cites: {observed_cites}")
    if expected_cites != observed_cites:
        print(f"  !!! MISMATCH in citations !!!")
    else:
        print(f"  Citations OK")
        
    print()

check("q_001", tools.get_cash_balance, {"client_id": "cli_1014"})
check("q_002", tools.get_largest_deposit, {"client_id": "cli_1014"})
check("q_003", tools.get_dividend_income, {"client_id": "cli_1024", "symbol": "MSFT", "from_date": "2024-01-01", "to_date": "2024-12-31"})
check("q_005", tools.get_transaction_count, {"client_id": "cli_1014", "tx_type": "sell", "from_date": "2025-01-01", "to_date": "2025-01-31"})
check("q_009", tools.get_cash_balance_as_at, {"client_id": "cli_1014", "as_at_date": "2026-07-28"})
check("q_012", tools.get_distinct_holdings_as_at, {"client_id": "cli_1006", "as_at_date": "2025-10-23"})

