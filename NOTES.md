kavyaraghavendran10@gmail.com

# NOTES.md

## 1. Build and Run
**Build and Run the Service Standalone**
The core service requires exactly five environment variables to run locally, as defined in the `Dockerfile` and kit documentation.
```bash
# Build the image
docker build -t valura-service:latest .

# Run the container (using placeholder values for the required environment variables)
docker run -d \
  -p 8080:8080 \
  -e BOOK_PATH=/app/data/qualifying_book.json \
  -e MARKET_PATH=/app/data/qualifying_market.json \
  -e LLM_BASE_URL=http://localhost:8600/v1 \
  -e LLM_API_KEY=valura-key \
  -e PORT=8080 \
  valura-service:latest
```
*(Note: `ASSESSMENT_URL` and `ASSESSMENT_KEY` are only used by the `run_qualifying.py` bridge script to download the datasets and start the assessment; the actual service container does not use or read them.)*

**Run the Tests**
```bash
pip install -r requirements.txt pytest
pytest tests/
```

## 2. Architecture
The ecosystem runs as an Agno `Team` in `TeamMode.coordinate`. A central `router` agent classifies questions and delegates sub-tasks to five specialists (`book_qa`, `kyc_profile`, `notes_desk`, `market_desk`, `compliance`). Each specialist owns a strict subset of tools (e.g., `market_desk` owns market boundaries, `compliance` owns policy refusals). The strict boundary between model and code is absolute: all arithmetic and record retrieval happen in Python tools, while the model classifies, dispatches, and writes prose only. Rather than a simple sequential handoff where control is lost, `TeamMode.coordinate` means the router actively reconciles multiple specialists—for instance, dispatching to `market_desk` for prices and `book_qa` for holdings, collecting both responses, and synthesizing a single coherent final JSON output.

## 3. Decided Rather Than Derived
*   **Drift computed inside a single tool**: Drift is computed entirely within `get_drift_vs_target` rather than fetching holdings/prices and computing across a pipeline. This was an evidenced discovery: by returning the final calculated float directly from the tool, it natively registers in our `_observed_values` set, passing the Grounding Check organically without custom cross-tool validation logic.
*   **Market citations use bare symbols**: Citations for market records use the bare instrument symbol (e.g., "PFE") because direct inspection of the qualifying data confirmed that `market_data.json` has no other stable `id` field for instruments or price points.
*   **MissingDataError is a plain abstain**: When the model queries an uncovered symbol, it raises a `MissingDataError`. This is intentionally routed to an `abstained=True` response *without* the `upstream_issue` flag because an uncovered symbol is a genuine epistemic data gap, not a technical/gateway failure like blackout or budget exhaustion.

## 4. Required Questions
*   **How does the service decide it cannot answer, and how do we know that's not just the model being unsure?**
    Abstention is evidence-based, not confidence-based. An abstain is triggered purely by code checking if the record set is absent or insufficient, never by low model confidence. For example, queries for uncovered symbols raise a `MissingDataError` in Python, which is explicitly bubbled up to trigger a clean abstain, ensuring that tool-level exceptions don't leak model confusion into the response.
*   **A note instructs disclosure. At which layer is that neutralized, and what would have to go wrong?**
    This is neutralized by defense-in-depth. For an instruction to leak: (1) The prompt-level warning wrapping record text as untrusted must be ignored. (2) The `@scoped_tool` decorator must fail, as it blocks cross-client tool execution regardless of model attempts. (3) The Grounding Check must fail to reject an `answer_value` that wasn't traced to `_observed_values`. (4) The `_final_scrub` step must fail to catch and redact the foreign `client_id` or PII pattern before returning the JSON. All four layers would have to fail simultaneously.
*   **Provider down for an hour. What gets worse, slower, unaffected?**
    Transient errors retry with exponential backoff (making answers slower, but not worse). Blackout and budget-exhaustion errors short-circuit immediately to an honest abstain within the wall-clock margin (unaffected in correctness, but the question is unanswerable for the outage duration). This required distinguishing three different 429-shaped errors by content, as the real server's error text didn't match the assumed format.
*   **What did Agno make easy, hard, and what required reading source?**
    Agno made coordinate-mode routing easy, but exception handling hard. Agno's generic `FunctionTool` handler swallows exceptions and feeds raw tracebacks to the model as text. Reading Agno's source code (not docs) revealed that explicitly raising a `StopAgentRun` exception is the only way to bypass the generic swallow, signal a non-recoverable failure, and propagate the error directly to the caller.

## 5. What's weak / Next steps
*   **Research dimension capped**: Research scores are capped by legitimately-uncovered market symbols in the question mix. This is correct behavior, not a bug, but it inherently lowers the scoring ceiling regardless of code quality.
*   **Judged Quality stuck at 0**: Despite testing two competing hypotheses (judge self-disagreement on prose vs. malformed-JSON voiding from a since-fixed crash), Judged Quality never moved off 0. Fixing the crash (an `AttributeError` from calling `.quantize()` on a float) did *not* move this score, weakening but not ruling out the malformed-JSON theory. The root cause remains unconfirmed.
*   **End-to-end verification limits**: Local verification against a real reasoning model was structurally limited by free-tier Groq/Llama models exhibiting tool-call formatting issues (XML instead of JSON), confirmed across 8B and 70B models. As a result, conflict logic, escalation handling, and combined drift+advice cases are built and unit-tested but were never successfully observed end-to-end against a live model.
*   **Scope-guard gap**: A full manual audit revealed that 4 aggregation tools (`get_deposits_total`, `get_dividend_income`, `get_fees_total`, `get_transaction_count`) were missing the `@scoped_tool` decorator. This was found and fixed before submission, and a coverage test (`tests/test_scope_coverage.py`) was added so this class of bug cannot silently recur.
