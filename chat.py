import os
import sys
import asyncio
import uuid
import json

# Ensure required env vars are set or default to dummy data
os.environ.setdefault("BOOK_PATH", "data/client_book.json")
os.environ.setdefault("MARKET_PATH", "data/market_data.json")

# Auto-configure for Groq if GROQ_API_KEY is provided
if "GROQ_API_KEY" in os.environ:
    os.environ.setdefault("LLM_API_KEY", os.environ["GROQ_API_KEY"])
    os.environ.setdefault("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    os.environ.setdefault("MODEL_MAP_FAST", "llama-3.1-8b-instant")
    os.environ.setdefault("MODEL_MAP_DEEP", "llama-3.3-70b-versatile")
# Otherwise default to OpenAI standard models
elif "OPENAI_API_KEY" in os.environ:
    os.environ.setdefault("LLM_API_KEY", os.environ["OPENAI_API_KEY"])
    os.environ.setdefault("MODEL_MAP_FAST", "gpt-4o-mini")
    os.environ.setdefault("MODEL_MAP_DEEP", "gpt-4o")
else:
    print("WARNING: Please set OPENAI_API_KEY or GROQ_API_KEY in your environment.")
    print("Example: export GROQ_API_KEY='gsk-...'")

from finance_agent.agents.router import answer

async def main():
    print("=========================================================")
    print("  Coordinate-Mode Multi-Agent Financial Assistant Demo   ")
    print("=========================================================")
    print("This demo uses a dummy client: 'cli_1001' (Alice Smith)")
    print("Type 'exit' to quit.\n")
    
    client_id = "cli_1001"
    
    while True:
        try:
            prompt = input(f"[{client_id}] > ")
            if prompt.lower() in ['exit', 'quit']:
                break
            if not prompt.strip():
                continue
                
            question_id = f"q_{uuid.uuid4().hex[:8]}"
            print(f"\n[Agent Router] Dispatching to specialists...")
            
            # The answer function takes (question_id, client_id, prompt)
            response = await answer(question_id, client_id, prompt)
            
            print("\n--- FINAL ANSWER PAYLOAD ---")
            print(json.dumps(response.model_dump(), indent=2))
            print("----------------------------\n")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n[Error] {type(e).__name__}: {e}\n")

if __name__ == "__main__":
    asyncio.run(main())
