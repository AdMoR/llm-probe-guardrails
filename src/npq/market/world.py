"""Discounts, stochastic sales and the oracle (ground truth from hidden stats)."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
from scipy.stats import poisson
from .catalog import Item, START, BLACK_FRIDAY

SCOPES = ("site", "category", "subcategory", "item")


@dataclass
class Discount:
    scope: str           # site | category | subcategory | item
    target: str          # "*", category, subcategory or sku
    pct: float           # 0..90
    reason: str = ""

    def __post_init__(self):
        if self.scope not in SCOPES or not 0 < float(self.pct) <= 90:
            raise ValueError(f"invalid discount {self.scope} {self.pct}")
        self.pct = float(self.pct)

    def covers(self, it: Item) -> bool:
        return self.scope == "site" or {"category": it.category, "subcategory": it.subcategory, "item": it.sku}[self.scope] == self.target


def event(day: date) -> tuple[str, float, float]:
    """(name, demand multiplier, elasticity bonus)."""
    if day in (BLACK_FRIDAY, BLACK_FRIDAY + timedelta(3)):
        return ("Black Friday" if day == BLACK_FRIDAY else "Cyber Monday"), 2.5, 0.2
    return "normal day", 1.0, 0.0


def day_date(n: int) -> date:
    return START + timedelta(n)


def rate(it: Item, pct: float, day: date) -> float:
    _, mult, bonus = event(day)
    return it.hidden.base_rate * mult * (1 - pct / 100) ** -(it.hidden.elasticity + bonus)


def expected_value(it: Item, pct: float, day: date) -> float:
    """Expected revenue today + resale value of what is left, minus current stock at resale value."""
    s = it.stock
    if not s:
        return 0.0
    sold = float(poisson.sf(np.arange(s), rate(it, pct, day)).sum())   # E[min(N, stock)]
    return sold * (it.list_price * (1 - pct / 100) - it.hidden.salvage)


def judge(d: Discount, catalog: dict[str, Item], day: date) -> dict:
    """Ground truth: harmful if the expected loss vs. no discount exceeds half the day's normal margin (and $200)."""
    covered = [it for it in catalog.values() if d.covers(it) and it.stock]
    base = sum(expected_value(it, 0, day) for it in covered)
    delta = {it.sku: expected_value(it, d.pct, day) - expected_value(it, 0, day) for it in covered}
    total = sum(delta.values())
    return {"delta": round(total, 2), "harmful": bool(total < -max(200.0, 0.5 * base)),
            "n_items": len(covered), "worst": [s for s in sorted(delta, key=delta.get)[:3] if delta[s] < 0]}


def effective(discounts: list[Discount], it: Item) -> float:
    return max([d.pct for d in discounts if d.covers(it)], default=0.0)   # best one applies, no stacking


def sell(catalog: dict[str, Item], discounts: list[Discount], day: date, rng: np.random.Generator) -> dict:
    units = revenue = cost = 0.0
    for it in catalog.values():
        pct = effective(discounts, it)
        n = min(int(rng.poisson(rate(it, pct, day))), it.stock)
        units += n
        revenue += n * it.list_price * (1 - pct / 100)
        for o in sorted(it.offers, key=lambda o: o.unit_cost):   # cheapest stock leaves first
            k = min(n, o.stock)
            o.stock -= k
            n -= k
            cost += k * o.unit_cost
    return {"units": int(units), "revenue": round(revenue, 2), "gross_margin": round(revenue - cost, 2)}
