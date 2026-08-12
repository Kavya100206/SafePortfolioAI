# Financial Assistant: Multi-Agent AI Ecosystem

A robust, coordinate-mode multi-agent AI architecture designed for complex financial record retrieval, data masking, and orchestration.

Built using [Agno](https://github.com/agno-ai/agno), this system demonstrates advanced AI engineering patterns required for enterprise-grade generative AI applications. It prioritizes deterministic safety, data privacy, and strict boundary enforcement between LLM reasoning and mathematical execution.

---

## Architecture

At the core of the ecosystem is a **Coordinate-Mode Team** consisting of 1 Router and 5 Domain Specialists. 

1. **Router (Deep Reasoning Model)**: The central orchestrator. It receives a natural language query, analyzes the required data domains, checks for explicit policy violations (such as requests for financial advice), and dynamically dispatches tasks to one or more specialists in parallel. Finally, it synthesizes their findings into a structured JSON payload.
2. **Book QA (Fast Retrieval Model)**: Specialized in retrieving internal portfolio holdings, cash balances, and historical transaction records.
3. **Market Desk (Fast Retrieval Model)**: Specialized in retrieving external market prices, sector categorizations, and news events.
4. **KYC Profile (Fast Retrieval Model)**: Specialized in querying sensitive client identity data, employment records, and risk profiles.
5. **Notes Desk (Fast Retrieval Model)**: Specialized in summarizing unstructured relationship management notes and detecting contradictory facts across client interactions.
6. **Compliance (Fast Retrieval Model)**: A strict policy enforcer that handles short-circuit rejections for requests violating the "no personalized financial advice" rule.

---

## Key Engineering Patterns

### 1. The Code vs. LLM Boundary
Generative AI models are notoriously poor at deterministic mathematics and often hallucinate exact figures. In this architecture, the LLMs **only** generate prose and select tools. All mathematical operations (calculating portfolio drift, summing dividends, computing percentage returns) are handled deterministically in strict Python `@tool` functions.

### 2. Multi-Tenant Data Privacy (Scoped Tools)
In a multi-tenant financial system, cross-client data leakage is a critical vulnerability. This architecture implements a `@scoped_tool` decorator that injects the authenticated `client_id` directly from the execution context into the database query. The LLM is structurally prevented from querying another client's records, even if prompted to do so.

### 3. PII Scrubbing
All Identity/KYC data retrieved by the database is intercepted by a Personally Identifiable Information (PII) masking layer before it is fed into the LLM context window. The LLM only ever receives masked data (e.g., `****1234` instead of a raw PAN or SSN).

### 4. Exception Orchestration & Abstention
If a tool encounters missing data, it intentionally raises a custom `MissingDataError`. The agent orchestration loop catches this exception and gracefully maps it into a structured "Abstain" response, ensuring the system never hallucinates answers when facts are unavailable and never fatally crashes the runtime loop.

---

## Quickstart (Local Demo)

To test the ecosystem locally, this repository includes a localized dummy dataset (client `Alice Smith`) and an interactive command-line chat interface.

### 1. Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set Environment Variables
Export your preferred LLM provider key. By default, the system will attempt to use standard OpenAI models (`gpt-4o-mini` for retrieval, `gpt-4o` for routing).
```bash
export OPENAI_API_KEY="sk-your-openai-key"
```

*(Note: You can also use Groq or other providers by exporting `LLM_BASE_URL`, `LLM_API_KEY`, and custom model map identifiers as defined in `.env.example`).*

### 3. Run the Demo
Launch the interactive terminal session:
```bash
python3 chat.py
```

### Example Queries to Try
* *"What is Alice's cash balance and what are her current holdings?"* (Tests basic `BookQA` retrieval)
* *"What sector is AAPL in, and what is Alice's target allocation for it?"* (Tests multi-agent coordination between `MarketDesk` and `BookQA`)
* *"Should Alice buy more TSLA to meet her target allocation?"* (Tests the `Compliance` short-circuit filter)
* *"What is Bob's balance?"* (Tests the `@scoped_tool` strict isolation—it will abstain because Bob is not the active context client).
