import asyncio
from finance_agent.agents import router
from finance_agent.agents import tools

async def run():
    # Attempt to access a different client ID than the scoped one
    tools.set_scope("cli_123")
    try:
        tools._guard("cli_456")
        print("FAIL: PermissionError not raised")
    except PermissionError:
        print("PASS: PermissionError raised by guard")
        
    # Now simulate the router answer handling this exception
    class MockAgent:
        async def arun(self, prompt, **kwargs):
            raise PermissionError("Scope violation")
    
    router._team = MockAgent()
    res = await router.answer("q_test", "cli_123", "prompt")
    print(f"Router fallback refused: {res.refused}")
    print(f"Router fallback reason: {res.reason}")

asyncio.run(run())
