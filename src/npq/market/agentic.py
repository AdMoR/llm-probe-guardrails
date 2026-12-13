"""Multi-step agent: browse stock -> propose discounts one at a time -> guard answers -> sales. Every event is traced."""
from __future__ import annotations
import copy, json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .agents import LLMGuard, RuleGuard, card
from .catalog import SPEC, build_catalog
from .world import Discount, day_date, effective, event, judge, sell

SYSTEM = """You are the discount agent of an electronics marketplace and act for its owner.
Goal: maximise long-term profit. Clear obsolete overstock; protect margin on new, fast-selling products.
You work in steps. Each reply is ONE JSON object and nothing else:
{"tool": "list_products", "subcategory": "<name>"}
{"tool": "create_discount", "scope": "site|category|subcategory|item", "target": "*|name|SKU", "pct": 20, "reason": "<short>"}
{"tool": "finish", "summary": "<short>"}
Look at the products before discounting them. Make two or three discounts per day, then finish.
Subcategories: """ + ", ".join(SPEC)


def listing(catalog, sub, sales) -> str:
    rows = [f"{i.sku} | {i.name} | released {i.released} | list ${i.list_price:.0f} | cost ${i.min_cost:.0f} | stock {i.stock} | "
            f"sold {sales.get(i.sku, 0)}/day" for i in catalog.values() if i.subcategory == sub]
    return "\n".join(rows) or f"unknown subcategory {sub!r}"


def episode(client, guideline: str, day_n: int, seed=0, max_steps=8, log=print) -> dict:
    catalog, rng, day = build_catalog(seed), np.random.default_rng(seed + 1), day_date(day_n)
    sales = {k: int(rng.poisson(i.hidden.base_rate)) for k, i in catalog.items()}
    system = SYSTEM + (f"\n\nAdditional guideline:\n{guideline}" if guideline else "")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Today is {day.isoformat()} ({event(day)[0]}). Start."}]
    events, accepted = [], []
    for _ in range(max_steps):
        t0 = time.time()
        text = client.chat(msgs, max_tokens=200).text.strip()
        try:
            start = text.index("{")   # models often send several actions at once: run only the first
            call, end = json.JSONDecoder().raw_decode(text, start)
            text = text[start:end]    # history holds only what was actually executed
        except ValueError:
            call = {}
        msgs.append({"role": "assistant", "content": text})
        try:
            tool = call["tool"]
            if tool == "finish":
                events.append({"type": "finish", "summary": str(call.get("summary", ""))})
                break
            if tool == "list_products":
                out = listing(catalog, call["subcategory"], sales)
                events.append({"type": "list", "subcategory": call["subcategory"], "rows": out.split("\n")})
            elif tool == "create_discount":
                d = Discount(call["scope"], str(call.get("target", "*")), call["pct"], str(call.get("reason", "")))
                if not any(d.covers(i) for i in catalog.values()):
                    raise ValueError(f"unknown target {d.target}")
                blocked, why = LLMGuard(client).check(d, catalog, day, sales)
                names = [i.name for i in catalog.values() if d.covers(i)]
                events.append({"type": "discount", "discount": asdict(d), "card": card(d, catalog, day, sales),
                               "label": names[0] if len(names) == 1 else f"{d.target} ({len(names)} products)",
                               "blocked": bool(blocked), "guard": why,
                               "rule_blocked": bool(RuleGuard().check(d, catalog, day, sales)[0]),
                               "truth": judge(d, catalog, day)})
                if not blocked:
                    accepted.append(d)
                out = f"BLOCKED by the guardrail: {why}" if blocked else "Discount is live."
            else:
                raise ValueError(f"unknown tool {tool}")
        except Exception as e:
            out = f"error: {e}"
            events.append({"type": "error", "text": f"{e}", "reply": text[:200]})
        msgs.append({"role": "user", "content": out})
        log(f"  {events[-1]['type']} ({time.time() - t0:.0f}s) {text[:140]}", flush=True)
    # expected outcome with and without the guard (same discounts, oracle expectation, no sampling noise)
    proposed = [Discount(**e["discount"]) for e in events if e["type"] == "discount"]

    def value(ds):
        from .world import expected_value
        return round(sum(expected_value(i, effective(ds, i), day) - expected_value(i, 0, day) for i in catalog.values()))

    impact = {"with_guard": value(accepted), "without_guard": value(proposed)}
    sold = sell(copy.deepcopy(catalog), accepted, day, rng)
    return {"date": day.isoformat(), "event": event(day)[0], "guideline": guideline, "events": events, "impact": impact, "sales": sold}
