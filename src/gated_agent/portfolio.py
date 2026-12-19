"""Virtual (paper) portfolio: cash, long-only positions, commission, position sizing.

The portfolio enforces the locked risk limits itself (max weight, max positions, no
short, no leverage), so even a buggy strategy or backtest loop cannot break them.
Slippage is NOT applied here: the backtester passes in an already-slipped fill price.
"""

import math
from dataclasses import dataclass

import pandas as pd


class PortfolioError(RuntimeError):
    """An order would violate a portfolio invariant."""


@dataclass
class Position:
    shares: int
    entry_price: float
    entry_date: pd.Timestamp
    entry_idx: int  # index of the entry day in the backtest calendar (for holding time)
    stop: float
    high_close: float = 0.0  # highest close since entry (for the ATR trailing stop)


class Portfolio:
    def __init__(
        self,
        cash: float,
        commission_pct: float,
        max_position_pct: float,
        max_positions: int,
        stop_loss_pct: float,
    ):
        self.cash = float(cash)
        self.commission_pct = commission_pct
        self.max_position_pct = max_position_pct
        self.max_positions = max_positions
        self.stop_loss_pct = stop_loss_pct
        self.positions: dict[str, Position] = {}

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(p.shares * prices[a] for a, p in self.positions.items())

    def buy(self, asset: str, price: float, equity_ref: float, date: pd.Timestamp, idx: int) -> dict | None:
        """Buy as many whole shares as fit in max_position_pct of equity_ref and in cash.

        equity_ref is the equity at the previous close (what was known when deciding).
        Returns the fill, or None if not even one share is affordable.
        """
        if asset in self.positions:
            raise PortfolioError(f"already holding {asset}")
        if len(self.positions) >= self.max_positions:
            raise PortfolioError(f"max_positions={self.max_positions} reached")

        cost_per_share = price * (1 + self.commission_pct)
        budget = min(self.max_position_pct * equity_ref, self.cash)  # min(...) = no leverage
        shares = math.floor(budget / cost_per_share)
        if shares < 1:
            return None

        commission = shares * price * self.commission_pct
        self.cash -= shares * price + commission
        self.positions[asset] = Position(shares, price, date, idx, stop=price * (1 - self.stop_loss_pct), high_close=price)
        return {"date": date, "asset": asset, "side": "buy", "shares": shares, "price": price,
                "commission": commission, "reason": "signal"}

    def sell(self, asset: str, price: float, date: pd.Timestamp, reason: str) -> dict:
        """Close the whole position (long-only: selling something not held is an error)."""
        pos = self.positions.pop(asset, None)
        if pos is None:
            raise PortfolioError(f"no position in {asset} (short selling is not allowed)")
        commission = pos.shares * price * self.commission_pct
        self.cash += pos.shares * price - commission
        return {"date": date, "asset": asset, "side": "sell", "shares": pos.shares, "price": price,
                "commission": commission, "reason": reason}
