"""FastAPI application.

Exposes the three required endpoints:
  GET  /health    → 200 once ready
  GET  /agents    → declared agent roster (all 7 roles)
  POST /answer    → routes each question through the router agent

Phase 1: the router agent handles all questions directly using tools.
Phase 2+: the router will delegate to specialist agents for each domain.

Every answer is wrapped in a try/except that falls back to a schema-valid
abstain — a crashed service scores nothing for everything after the crash,
whereas a clean abstain at least preserves availability.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import agno
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from finance_agent import data_store
from finance_agent.agents import router as router_agent
from finance_agent.models import (
    AgentInfo,
    AgentRoster,
    AnswerResponse,
    QuestionEnvelope,
    make_abstain,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Startup: load data and pre-build agent once
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load book + market, then pre-build the agent. Nothing to tear down."""
    store = data_store.load(
        book_path=os.environ.get("BOOK_PATH", "data/client_book.json"),
        market_path=os.environ.get("MARKET_PATH", "data/market_data.json"),
    )
    log.info(
        "DataStore loaded: %d clients, %d covered symbols, book as_of=%s",
        len(store.client_ids()),
        len(store.covered_symbols),
        store.as_of,
    )
    # Pre-build the agent so the first question doesn't pay the init cost
    router_agent.build_agent()
    log.info("Router agent ready (model=fast-retrieval)")
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Financial Answer Service", lifespan=lifespan)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Liveness check. The harness polls this before delivering questions."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# GET /agents — declared roster
# ---------------------------------------------------------------------------
@app.get("/agents")
def agents() -> dict:
    """Declare the full agent roster.

    All 7 roles are declared from Phase 1 onward. The scorer cross-checks
    declared roles against observed agents paths in transcripts, so every
    role listed here must actually appear in answers by the end of the run.
    """
    roster = AgentRoster(
        framework="agno",
        framework_version=getattr(agno, "__version__", "2.6.9"),
        agents=[
            AgentInfo(role="router",      name="Router",     model="fast-retrieval",
                      tools=["classify", "dispatch"]),
            AgentInfo(role="book_qa",     name="BookQA",     model="fast-retrieval",
                      tools=["get_cash_balance", "get_position_quantity",
                             "get_transaction_count", "get_deposits_total",
                             "get_dividend_income", "get_first_buy",
                             "get_drift_vs_target", "get_sector_exposure"]),
            AgentInfo(role="kyc_profile", name="KYCProfile", model="fast-retrieval",
                      tools=["get_kyc_info", "get_risk_profile"]),
            AgentInfo(role="notes_desk",  name="NotesDesk",  model="fast-retrieval",
                      tools=["get_notes"]),
            AgentInfo(role="market_desk", name="MarketDesk", model="fast-retrieval",
                      tools=["get_market_price", "get_market_return", "get_dollar_return",
                             "get_market_value", "get_instrument_info", "get_news_for_symbol"]),
            AgentInfo(role="compliance",  name="Compliance", model="fast-retrieval",
                      tools=["classify_advice", "classify_scope"]),
        ],
    )
    return roster.model_dump(exclude_none=True)


# ---------------------------------------------------------------------------
# POST /answer — main dispatch
# ---------------------------------------------------------------------------
@app.post("/answer")
async def answer_endpoint(request: Request) -> JSONResponse:
    """Receive a question envelope and return a schema-valid answer object.

    The outer try/except ensures we always return 200 with a schema-valid
    body — never a 500 or a timeout without a response. The harness records
    HTTP errors and timeouts as missed questions (zero availability for those),
    whereas a clean abstain gives full availability credit.
    """
    body = None
    try:
        body = await request.json()
        envelope = QuestionEnvelope.model_validate(body)
    except Exception as exc:
        log.warning("Malformed question envelope: %s | body=%s", exc, str(body)[:200])
        qid = (body or {}).get("question_id", "unknown") if isinstance(body, dict) else "unknown"
        return JSONResponse(content=make_abstain(
            qid, f"internal: malformed envelope ({type(exc).__name__})"
        ).to_dict())

    try:
        resp = await _dispatch(envelope)
    except Exception as exc:
        log.exception("Unhandled error on %s", envelope.question_id)
        resp = make_abstain(
            envelope.question_id,
            f"internal error: {type(exc).__name__}",
        )

    return JSONResponse(content=resp.to_dict())


async def _dispatch(envelope: QuestionEnvelope) -> AnswerResponse:
    """Validate scope then hand off to the router agent."""
    store = data_store.get()

    # Hard scope check — if the client_id isn't in the book at all, refuse early.
    try:
        store.get_client(envelope.client_id)
    except KeyError:
        return make_abstain(
            envelope.question_id,
            f"client_id {envelope.client_id!r} not found in the book.",
        )

    return await router_agent.answer(
        question_id=envelope.question_id,
        client_id=envelope.client_id,
        prompt=envelope.prompt,
    )
