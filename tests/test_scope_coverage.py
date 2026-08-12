"""
Structural coverage test: every tool in tools.py that accepts a client_id
parameter MUST be decorated with @scoped_tool.

This test doesn't re-test the decorator's logic (test_safety.py covers that).
It pins the class of bug where a new tool is added and the decorator forgotten.
"""
import inspect
from finance_agent.agents import tools

# All tools registered in BOOK_TOOLS + KYC_TOOLS (the ones agents can call directly)
from finance_agent.agents.specialists import BOOK_TOOLS, KYC_TOOLS, NOTES_TOOLS

DIRECT_CLIENT_TOOLS = BOOK_TOOLS + KYC_TOOLS + NOTES_TOOLS

def test_all_client_tools_are_scoped():
    print("Running test_all_client_tools_are_scoped...")
    unguarded = []
    for fn in DIRECT_CLIENT_TOOLS:
        sig = inspect.signature(fn)
        if "client_id" in sig.parameters:
            # scoped_tool sets __wrapped__ on the wrapper (functools.wraps)
            # and our wrapper calls _guard internally — confirm wrapper is present
            if not hasattr(fn, "__wrapped__"):
                unguarded.append(fn.__name__)
    
    if unguarded:
        print(f"FAIL — missing @scoped_tool on: {unguarded}")
    else:
        print(f"PASS — all {len(DIRECT_CLIENT_TOOLS)} direct client tools are scoped.")
    
    assert not unguarded, f"Tools missing @scoped_tool: {unguarded}"

if __name__ == "__main__":
    test_all_client_tools_are_scoped()
    print("\nAll scope coverage tests passed!")
