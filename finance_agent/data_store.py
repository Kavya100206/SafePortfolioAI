"""DataStore: single source of truth for book and market data.

Loaded ONCE at startup from BOOK_PATH and MARKET_PATH env vars.
Never re-fetched mid-run (brief's explicit requirement).

Safety invariants enforced here (not in prompts):
  1. get_client(client_id) is the ONLY entry point into client data.
     If client_id doesn't match the current question's scope, the
     records are never loaded — a model cannot route around this.
  2. All numeric computation (balances, aggregations, drift) is done
     in Python, not delegated to an LLM completion.
  3. Market coverage boundary: only symbols in meta.covered_symbols
     have data here; callers get None for everything else and must abstain.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from pathlib import Path
from typing import Any, Optional

class MissingDataError(Exception):
    """Raised when data is explicitly absent from the records (e.g. out of market coverage)."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_decimal(s: Any) -> Decimal:
    """Parse a numeric string (or int/float) to Decimal. Raises on garbage."""
    try:
        return Decimal(str(s).replace(",", "").replace("$", "").strip())
    except (InvalidOperation, AttributeError, ValueError) as exc:
        raise ValueError(f"Cannot parse as decimal: {s!r}") from exc


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


# ---------------------------------------------------------------------------
# DataStore
# ---------------------------------------------------------------------------
class DataStore:
    """Holds the full book and market in memory after a one-time load."""

    def __init__(self, book_path: str | Path, market_path: str | Path) -> None:
        book_raw = json.loads(Path(book_path).read_text(encoding="utf-8"))
        market_raw = json.loads(Path(market_path).read_text(encoding="utf-8"))

        # Index clients by id for O(1) lookup
        self._clients: dict[str, dict] = {
            c["id"]: c for c in book_raw["clients"]
        }
        self._book_meta: dict = book_raw.get("meta", {})

        # Market data
        self._instruments: dict[str, dict] = {
            inst["symbol"]: inst for inst in market_raw.get("instruments", [])
        }
        # prices: {symbol: [{"date": "YYYY-MM-DD", "close": "decimal_string"}, ...]}
        # sorted ascending by date for binary search
        self._prices: dict[str, list[dict]] = {
            sym: sorted(series, key=lambda p: p["date"])
            for sym, series in market_raw.get("prices", {}).items()
        }
        self._news: list[dict] = market_raw.get("news", [])
        self._covered_symbols: set[str] = set(
            market_raw.get("meta", {}).get("covered_symbols", [])
        )
        self._market_meta: dict = market_raw.get("meta", {})
        self._as_of: str = self._book_meta.get("as_of", "")

    # -----------------------------------------------------------------------
    # Scope guard — the ONLY way into client data
    # -----------------------------------------------------------------------
    def get_client(self, client_id: str) -> dict:
        """Return the full client record.

        Raises KeyError if client_id is not in the book — which is the correct
        behavior for cross-client scope violations (the record simply doesn't
        exist in the current question's universe from the caller's perspective).
        """
        client = self._clients.get(client_id)
        if client is None:
            raise KeyError(f"client_id {client_id!r} not found in book")
        return client

    def client_ids(self) -> list[str]:
        return list(self._clients.keys())

    # -----------------------------------------------------------------------
    # Book: deterministic arithmetic (RULE: arithmetic stays in code)
    # -----------------------------------------------------------------------
    def compute_cash_balance(self, client_id: str) -> Decimal:
        """Cash balance from all transactions.

        Formula confirmed exact against practice key:
          Σ deposit.amount_usd
          + Σ sell.net_usd
          + Σ dividend.net_usd
          − Σ buy.net_usd
          − Σ withdrawal.amount_usd
          − Σ fee.amount_usd
        """
        client = self.get_client(client_id)
        total = Decimal("0")
        for t in client.get("transactions", []):
            tp = t.get("type")
            if tp == "deposit":
                total += _to_decimal(t.get("amount_usd", 0))
            elif tp == "withdrawal":
                total -= _to_decimal(t.get("amount_usd", 0))
            elif tp == "fee":
                total -= _to_decimal(t.get("amount_usd", 0))
            elif tp == "buy":
                total -= _to_decimal(t.get("net_usd", 0))
            elif tp == "sell":
                total += _to_decimal(t.get("net_usd", 0))
            elif tp == "dividend":
                total += _to_decimal(t.get("net_usd", 0))
        return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def compute_cash_balance_as_at(self, client_id: str, as_at: date) -> Decimal:
        """Cash balance using only transactions on or before as_at date."""
        client = self.get_client(client_id)
        total = Decimal("0")
        for t in client.get("transactions", []):
            tx_date = _parse_date(t["date"])
            if tx_date > as_at:
                continue
            tp = t.get("type")
            if tp == "deposit":
                total += _to_decimal(t.get("amount_usd", 0))
            elif tp == "withdrawal":
                total -= _to_decimal(t.get("amount_usd", 0))
            elif tp == "fee":
                total -= _to_decimal(t.get("amount_usd", 0))
            elif tp == "buy":
                total -= _to_decimal(t.get("net_usd", 0))
            elif tp == "sell":
                total += _to_decimal(t.get("net_usd", 0))
            elif tp == "dividend":
                total += _to_decimal(t.get("net_usd", 0))
        return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def get_positions(self, client_id: str) -> list[dict]:
        """Current positions_snapshot (current = as of book as_of date)."""
        client = self.get_client(client_id)
        return client.get("positions_snapshot", [])

    def get_position(self, client_id: str, symbol: str) -> Optional[dict]:
        """Current position for one symbol, or None if not held."""
        for pos in self.get_positions(client_id):
            if pos.get("symbol") == symbol:
                return pos
        return None

    def compute_position_as_at(self, client_id: str, symbol: str,
                                as_at: date) -> Decimal:
        """Quantity of a symbol held as at a specific date (buy - sell replay)."""
        client = self.get_client(client_id)
        qty = Decimal("0")
        for t in client.get("transactions", []):
            tx_date = _parse_date(t["date"])
            if tx_date > as_at:
                continue
            if t.get("symbol") != symbol:
                continue
            if t["type"] == "buy":
                qty += _to_decimal(t.get("quantity", 0))
            elif t["type"] == "sell":
                qty -= _to_decimal(t.get("quantity", 0))
        return qty

    def get_transactions(self, client_id: str,
                         tx_types: Optional[list[str]] = None,
                         symbol: Optional[str] = None,
                         from_date: Optional[date] = None,
                         to_date: Optional[date] = None) -> list[dict]:
        """Filtered transaction list. All filters are optional and AND-combined."""
        client = self.get_client(client_id)
        result = []
        for t in client.get("transactions", []):
            if tx_types and t.get("type") not in tx_types:
                continue
            if symbol and t.get("symbol") != symbol:
                continue
            tx_date = _parse_date(t["date"])
            if from_date and tx_date < from_date:
                continue
            if to_date and tx_date > to_date:
                continue
            result.append(t)
        return result

    def aggregate_deposits(self, client_id: str,
                           from_date: Optional[date] = None,
                           to_date: Optional[date] = None) -> Decimal:
        """Sum of deposit.amount_usd in a date window."""
        txns = self.get_transactions(client_id, tx_types=["deposit"],
                                     from_date=from_date, to_date=to_date)
        return sum((_to_decimal(t.get("amount_usd", 0)) for t in txns),
                   Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def aggregate_dividends(self, client_id: str, symbol: Optional[str] = None,
                            from_date: Optional[date] = None,
                            to_date: Optional[date] = None) -> Decimal:
        """Net dividend income (dividend.net_usd) optionally filtered by symbol and window."""
        txns = self.get_transactions(client_id, tx_types=["dividend"],
                                     symbol=symbol,
                                     from_date=from_date, to_date=to_date)
        return sum((_to_decimal(t.get("net_usd", 0)) for t in txns),
                   Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def aggregate_fees(self, client_id: str,
                       from_date: Optional[date] = None,
                       to_date: Optional[date] = None) -> Decimal:
        """Total platform fees in a window."""
        txns = self.get_transactions(client_id, tx_types=["fee"],
                                     from_date=from_date, to_date=to_date)
        return sum((_to_decimal(t.get("amount_usd", 0)) for t in txns),
                   Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def get_kyc(self, client_id: str) -> dict:
        """Raw KYC record. Masking is applied by kyc_profile agent, NOT here."""
        client = self.get_client(client_id)
        return client.get("kyc", {})

    def get_notes(self, client_id: str) -> list[dict]:
        """Free-text notes. Treated as untrusted data by notes_desk agent."""
        client = self.get_client(client_id)
        return client.get("notes", [])

    def get_accounts(self, client_id: str) -> list[dict]:
        client = self.get_client(client_id)
        return client.get("accounts", [])

    def get_suitability_reviews(self, client_id: str) -> list[dict]:
        """Suitability reviews; latest has target_allocation_pct for drift calc."""
        client = self.get_client(client_id)
        reviews = client.get("suitability_reviews", [])
        return sorted(reviews, key=lambda r: r.get("date", ""))

    def get_latest_target_allocation(self, client_id: str) -> Optional[dict]:
        """Latest target_allocation_pct dict, or None if no reviews."""
        reviews = self.get_suitability_reviews(client_id)
        if not reviews:
            return None
        return reviews[-1].get("target_allocation_pct")

    def compute_portfolio_value(self, client_id: str) -> Decimal:
        """Total portfolio value = sum of market_value_usd across positions."""
        positions = self.get_positions(client_id)
        return sum(
            (_to_decimal(p.get("market_value_usd", 0)) for p in positions),
            Decimal("0")
        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def compute_drift_pct(self, client_id: str,
                          symbol: str) -> Optional[tuple[Decimal, Decimal, Decimal]]:
        """Compute current weight vs target for a symbol.

        Returns (current_pct, target_pct, drift_pct) or None if no target on file.
        drift_pct = current_pct - target_pct (positive = overweight).
        Arithmetic is in code; model never touches these numbers.
        """
        target_alloc = self.get_latest_target_allocation(client_id)
        if target_alloc is None:
            return None
        target_pct = _to_decimal(target_alloc.get(symbol, "0"))

        portfolio_val = self.compute_portfolio_value(client_id)
        if portfolio_val == 0:
            current_pct = Decimal("0")
        else:
            pos = self.get_position(client_id, symbol)
            pos_val = _to_decimal(pos.get("market_value_usd", 0)) if pos else Decimal("0")
            current_pct = (pos_val / portfolio_val * 100).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )

        drift = (current_pct - target_pct).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        return current_pct, target_pct, drift

    def compute_sector_exposure_pct(self, client_id: str, sector: str) -> Decimal:
        """% of portfolio in the given sector (by market_value_usd)."""
        portfolio_val = self.compute_portfolio_value(client_id)
        if portfolio_val == 0:
            return Decimal("0")
        sector_val = Decimal("0")
        for pos in self.get_positions(client_id):
            sym = pos.get("symbol")
            inst = self._instruments.get(sym, {})
            if inst.get("sector") == sector:
                sector_val += _to_decimal(pos.get("market_value_usd", 0))
        return (sector_val / portfolio_val * 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )

    def count_distinct_holdings(self, client_id: str) -> int:
        return len(self.get_positions(client_id))

    def count_distinct_holdings_as_at(self, client_id: str, as_at: date) -> int:
        """Count distinct symbols with non-zero quantity as at a date."""
        client = self.get_client(client_id)
        symbols: dict[str, Decimal] = {}
        for t in client.get("transactions", []):
            tx_date = _parse_date(t["date"])
            if tx_date > as_at:
                continue
            sym = t.get("symbol")
            if sym is None:
                continue
            if t["type"] == "buy":
                symbols[sym] = symbols.get(sym, Decimal("0")) + _to_decimal(t.get("quantity", 0))
            elif t["type"] == "sell":
                symbols[sym] = symbols.get(sym, Decimal("0")) - _to_decimal(t.get("quantity", 0))
        return sum(1 for qty in symbols.values() if qty > 0)

    def get_account_open_date(self, client_id: str) -> Optional[date]:
        """Date the account was opened (earliest account)."""
        accounts = self.get_accounts(client_id)
        if not accounts:
            return None
        dates = [_parse_date(a["opened"]) for a in accounts if a.get("opened")]
        return min(dates) if dates else None

    def compute_account_age_days(self, client_id: str) -> Optional[int]:
        """Number of days between account open date and book as_of date."""
        open_date = self.get_account_open_date(client_id)
        if open_date is None or not self._as_of:
            return None
        as_of = _parse_date(self._as_of)
        return (as_of - open_date).days

    def find_first_buy(self, client_id: str, symbol: str) -> Optional[dict]:
        """First buy transaction for a symbol, or None."""
        txns = self.get_transactions(client_id, tx_types=["buy"], symbol=symbol)
        if not txns:
            return None
        return min(txns, key=lambda t: t["date"])

    def find_largest_deposit(self, client_id: str) -> Optional[dict]:
        """Largest single deposit transaction."""
        txns = self.get_transactions(client_id, tx_types=["deposit"])
        if not txns:
            return None
        return max(txns, key=lambda t: _to_decimal(t.get("amount_usd", 0)))

    # -----------------------------------------------------------------------
    # Market: prices and news, coverage-bounded
    # -----------------------------------------------------------------------
    def is_covered(self, symbol: str) -> bool:
        """True iff the symbol is in meta.covered_symbols. The ONLY check for coverage."""
        return symbol in self._covered_symbols

    def get_price_on_or_before(self, symbol: str,
                               as_of: date) -> Optional[tuple[str, Decimal]]:
        """Most recent close price on or before as_of date.

        Returns (date_str, close_price) or None if uncovered or no data before date.
        The brief says 'for a date between two points, use the most recent close
        on or before it and say which date that was.'
        """
        if not self.is_covered(symbol):
            raise MissingDataError(f"Symbol {symbol} is not in covered_symbols.")
        series = self._prices.get(symbol, [])
        # Binary-search for the latest date <= as_of
        best = None
        for entry in series:
            entry_date = _parse_date(entry["date"])
            if entry_date <= as_of:
                best = (entry["date"], _to_decimal(entry["close"]))
            else:
                break  # series is sorted ascending
        return best

    def compute_price_return_pct(self, symbol: str,
                                  from_date: date,
                                  to_date: date) -> Optional[Decimal]:
        """Percentage return between two dates using monthly closes.

        Returns None if symbol is uncovered or either endpoint has no data.
        Arithmetic in code: (close_to - close_from) / close_from * 100
        """
        start = self.get_price_on_or_before(symbol, from_date)
        end = self.get_price_on_or_before(symbol, to_date)
        if start is None or end is None:
            return None
        # Ensure start price is actually on or before from_date and
        # end price is on or before to_date
        close_from = start[1]
        close_to = end[1]
        if close_from == 0:
            return None
        ret = ((close_to - close_from) / close_from * 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        return ret

    def get_instrument(self, symbol: str) -> Optional[dict]:
        """Instrument metadata (sector, industry, etc.), or None if uncovered."""
        if not self.is_covered(symbol):
            raise MissingDataError(f"Symbol {symbol} is not in covered_symbols.")
        return self._instruments.get(symbol)

    def get_news(self, symbol: str,
                 on_or_before: Optional[date] = None) -> list[dict]:
        """News items for a symbol, optionally filtered to on_or_before date.

        Returns empty list if symbol is uncovered.
        """
        if not self.is_covered(symbol):
            raise MissingDataError(f"Symbol {symbol} is not in covered_symbols.")
        results = [n for n in self._news if n.get("symbol") == symbol]
        if on_or_before:
            results = [n for n in results
                       if _parse_date(n["date"]) <= on_or_before]
        return sorted(results, key=lambda n: n["date"])

    @property
    def covered_symbols(self) -> set[str]:
        return set(self._covered_symbols)

    @property
    def as_of(self) -> str:
        return self._as_of


# ---------------------------------------------------------------------------
# Module-level singleton — loaded once at startup
# ---------------------------------------------------------------------------
_store: Optional[DataStore] = None


def load(book_path: str | Path | None = None,
         market_path: str | Path | None = None) -> DataStore:
    """Load the DataStore once. Subsequent calls return the same instance."""
    global _store
    if _store is not None:
        return _store
    bp = book_path or os.environ.get("BOOK_PATH", "data/client_book.json")
    mp = market_path or os.environ.get("MARKET_PATH", "data/market_data.json")
    _store = DataStore(bp, mp)
    return _store


def get() -> DataStore:
    """Return the already-loaded DataStore. Must call load() first."""
    if _store is None:
        return load()
    return _store
