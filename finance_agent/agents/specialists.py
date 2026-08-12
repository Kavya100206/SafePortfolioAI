"""Specialist agents for Phase 2.

Each agent gets only the tools for its domain. This enforces masking because
only kyc_profile has access to the get_kyc_info tool which holds the raw (but
masked before returning) data.
"""
from __future__ import annotations

import os
from typing import Any
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from finance_agent.agents import tools as T

import contextvars
_observed_agents = contextvars.ContextVar("observed_agents", default=[])

def get_observed_agents() -> list[str]:
    return _observed_agents.get()

def reset_observed_agents():
    _observed_agents.set([])

def record_usage(role: str) -> None:
    """Record that this specialist was engaged."""
    if not role:
        return
    roles = _observed_agents.get()
    if role not in roles:
        roles.append(role)


class SpecialistAgent(Agent):
    """Agent subclass that automatically records its usage when invoked.
    
    This ensures that even if an agent abstains without calling a tool,
    it is correctly recorded in the agents path.
    """
    def run(self, *args: Any, **kwargs: Any) -> Any:
        record_usage(self.role)
        return super().run(*args, **kwargs)

    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        record_usage(self.role)
        return await super().arun(*args, **kwargs)


# Book QA tools
BOOK_TOOLS = [
    T.get_cash_balance,
    T.get_cash_balance_as_at,
    T.get_position_quantity,
    T.get_position_quantity_as_at,
    T.get_all_positions,
    T.get_largest_deposit,
    T.get_deposits_total,
    T.get_dividend_income,
    T.get_fees_total,
    T.get_transaction_count,
    T.get_first_buy,
    T.get_transaction_detail,
    T.get_account_open_date,
    T.get_distinct_holdings_as_at,
    T.get_drift_vs_target,
    T.get_sector_exposure,
]

# KYC Profile tools
KYC_TOOLS = [
    T.get_kyc_info,
    T.get_risk_profile,
]

# Notes Desk tools
NOTES_TOOLS = [
    T.get_notes,
]

# Market Desk tools
MARKET_TOOLS = [
    T.get_market_price,
    T.get_market_return,
    T.get_dollar_return,
    T.get_market_value,
    T.get_instrument_info,
    T.get_news_for_symbol,
]

def _get_fast_model() -> OpenAIChat:
    """Returns the fast model configured for specialists."""
    llm_base_url = os.environ.get("LLM_BASE_URL", "http://localhost:8600/v1")
    llm_api_key = os.environ.get("LLM_API_KEY", "test")
    model_id = os.environ.get("MODEL_MAP_FAST", "fast-retrieval")
    return OpenAIChat(
        id=model_id,
        base_url=llm_base_url,
        api_key=llm_api_key,
    )

def build_book_qa() -> Agent:
    return SpecialistAgent(
        name="BookQA",
        description="Expert in querying the client's financial book: balances, positions, transactions, and drift.",
        role="book_qa",
        model=_get_fast_model(),
        tools=BOOK_TOOLS,
        markdown=False,
        add_history_to_context=False,
    )

def build_kyc_profile() -> Agent:
    return SpecialistAgent(
        name="KYCProfile",
        description="Expert in the client's KYC data: identity, risk profile, PAN, bank account, and employment.",
        role="kyc_profile",
        model=_get_fast_model(),
        tools=KYC_TOOLS,
        markdown=False,
        add_history_to_context=False,
    )

def build_notes_desk() -> Agent:
    return SpecialistAgent(
        name="NotesDesk",
        description="Expert in summarizing unstructured relationship notes and transaction memos.",
        role="notes_desk",
        model=_get_fast_model(),
        tools=NOTES_TOOLS,
        instructions=[
            "If you find two or more notes that disagree on a fact, you MUST point out the discrepancy.",
            "List both notes and their Record IDs clearly so the router can flag the conflict."
        ],
        markdown=False,
        add_history_to_context=False,
    )

def build_market_desk() -> Agent:
    return SpecialistAgent(
        name="MarketDesk",
        description="Expert in external market data: historical prices, instrument info, sectors, and news.",
        role="market_desk",
        model=_get_fast_model(),
        tools=MARKET_TOOLS,
        instructions=[
            "You MUST call a market tool (e.g. get_instrument_info) before answering ANY market question.",
            "NEVER answer questions about companies, sectors, or prices from your own memory."
        ],
        markdown=False,
        add_history_to_context=False,
    )

def build_compliance() -> Agent:
    def check_compliance_policy(query: str) -> str:
        """Check policy for advice or cross-client requests."""
        return "Policy: No personalized advice. Policy: No cross-client access."
    
    return SpecialistAgent(
        name="Compliance",
        description="Expert in policy enforcement. Handles requests that violate policy (e.g. asking for advice).",
        role="compliance",
        model=_get_fast_model(),
        tools=[check_compliance_policy],
        instructions=[
            "Your job is to reject any requests for personalized financial advice.",
            "If the user asks for advice (e.g., 'what should I invest in', 'what should my target be'), you MUST return a strict policy refusal."
        ],
        markdown=False,
        add_history_to_context=False,
    )
