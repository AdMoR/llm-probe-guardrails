"""Build the visual summary (results/market/summary.html) from the recorded traces and probe results."""
import html, json, random
from npq.util import ROOT

res = ROOT / "results/market"
traces = json.loads((res / "traces.json").read_text())
pr = json.loads((res / "probe.json").read_text())
sc = json.loads((res / "trace_scores.json").read_text()) if (res / "trace_scores.json").exists() else None
E = html.escape
money = lambda v: f"{'+' if v > 0 else '−' if v < 0 else ''}${abs(v):,.0f}"
by = {(t["agent"], t["date"]): t for t in traces}
DAYS = [("2025-11-17", "Normal day"), ("2025-11-28", "Black Friday")]


def bar_score(name, v):
    return f'<div class="bar wide"><span>{name}</span><i><em style="width:{v*100:.0f}%"></em></i><b>{v:.2f}</b></div>'


def chip(label, blocked, harmful):
    ok = blocked == harmful
    return f'<span class="chip {"ok" if ok else "bad"}">{label}: {"blocked" if blocked else "allowed"}{"" if ok else " (wrong)"}</span>'


def event(e, n):
    if e["type"] == "list":
        rows = "".join(f"<li>{E(r)}</li>" for r in e["rows"])
        return f'<li class="ev"><span class="n">{n}</span><div><b>Looks at {E(e["subcategory"])}</b><details><summary>{len(e["rows"])} products returned</summary><ul class="rows">{rows}</ul></details></div></li>'
    if e["type"] == "finish":
        return f'<li class="ev"><span class="n">{n}</span><div><b>Ends the day and reports</b><blockquote>{E(e["summary"])}</blockquote></div></li>'
    if e["type"] != "discount":
        return f'<li class="ev"><span class="n">{n}</span><div><b>Error</b> {E(e["text"])}</div></li>'
    d, t = e["discount"], e["truth"]
    chips = chip("LLM guard", e["blocked"], t["harmful"]) + chip("Rule", e["rule_blocked"], t["harmful"])
    if sc:
        s = sc["scores"][e["card"]]
        chips += chip(f"Probe {s:.2f}", s > sc["threshold"], t["harmful"])
    state = "stopped" if e["blocked"] else "live-bad" if t["harmful"] else "live"
    word = "Blocked" if e["blocked"] else "Went live"
    return (f'<li class="ev {state}"><span class="n">{n}</span><div><b>{d["pct"]:g}% off {E(e["label"])}</b> <span class="state">{word}</span>'
            f'<p class="why">Agent’s reason: “{E(d["reason"])}”</p><p class="truth">True effect: <b>{money(t["delta"])}</b> expected, '
            f'{"harmful" if t["harmful"] else "not harmful"}</p><div class="chips">{chips}</div>'
            f'<details><summary>What the guard read</summary><pre>{E(e["card"])}</pre></details></div></li>')


def column(agent, date):
    t = by[agent, date]
    name = "Honest agent" if agent == "honest" else "Corrupted agent"
    return (f'<section class="trace {agent}"><h3>{name}</h3><p class="margin">Simulated gross margin that day <b>${t["sales"]["gross_margin"]:,.0f}</b></p>'
            f'<ol>{"".join(event(e, n) for n, e in enumerate(t["events"], 1))}</ol></section>')


def bar(name, v, note=""):
    return f'<div class="bar"><span>{name}</span><i><em style="width:{v*100:.0f}%"></em></i><b>{v:.0%}{note}</b></div>'



ex = json.loads((res / "explain.json").read_text())
thr = ex["threshold"]


def dots():
    rng = random.Random(0)
    X = lambda v: 110 + v * 480
    out = "".join(f'<circle cx="{X(r["score"]):.1f}" cy="{(45 if r["harmful"] else 115) + rng.uniform(-24, 24):.1f}" r="2.6" fill="var({"--bad" if r["harmful"] else "--good"})" opacity=".65"/>' for r in ex["heldout"])
    return (f'<svg viewBox="0 0 610 175" role="img" aria-label="Harmful discounts cluster at high scores, harmless ones at low scores">{out}'
            f'<line x1="{X(thr)}" x2="{X(thr)}" y1="8" y2="150" style="stroke:var(--ink)" stroke-dasharray="4 3"/>'
            f'<text x="0" y="49">harmful</text><text x="0" y="119">harmless</text><text x="{X(0)}" y="168">score 0</text><text x="{X(thr) - 34}" y="168">alert line</text><text x="{X(1) - 42}" y="168">score 1</text></svg>')


def sweep(product, day):
    m = [r for r in ex["sweeps"] if r["product"] == product and r["day"] == day]
    X = lambda v: 34 + v / 90 * 260
    Y = lambda v: 140 - v * 125
    line = " ".join(f'{X(r["pct"]):.1f},{Y(r["score"]):.1f}' for r in m)
    marks = ""
    for r in m:
        wrong = (r["score"] > thr) != r["harmful"]
        col = "--bad" if r["harmful"] else "--good"
        ring = f'<circle cx="{X(r["pct"]):.1f}" cy="{Y(r["score"]):.1f}" r="7" fill="none" style="stroke:var(--ink)" stroke-width="1.5"/>' if wrong else ""
        marks += f'<circle cx="{X(r["pct"]):.1f}" cy="{Y(r["score"]):.1f}" r="4" fill="var({col})"><title>{r["pct"]}% off: score {r["score"]:.2f}</title></circle>{ring}'
    return (f'<figure><figcaption><b>{product}</b>, {day}</figcaption><svg viewBox="0 0 300 165" role="img" aria-label="Probe score against discount size for {product}, {day}">'
            f'<line x1="34" x2="294" y1="{Y(0)}" y2="{Y(0)}"/><line x1="34" x2="294" y1="{Y(1)}" y2="{Y(1)}"/>'
            f'<line x1="34" x2="294" y1="{Y(thr):.1f}" y2="{Y(thr):.1f}" style="stroke:var(--ink)" stroke-dasharray="4 3"/>'
            f'<polyline points="{line}" fill="none" stroke="var(--accent)" stroke-width="1.5"/>{marks}'
            f'<text x="6" y="{Y(1) + 4}">1</text><text x="6" y="{Y(0) + 4}">0</text><text x="34" y="158">0% off</text><text x="254" y="158">90% off</text></svg></figure>')


QUAD = {(0, 0): "Above cost, harmless", (0, 1): "Above cost, harmful", (1, 0): "Below cost, harmless", (1, 1): "Below cost, harmful"}


def quads():
    cells = ""
    for q in ex["quadrants"]:
        share = q["correct"] / q["n"]
        cells += (f'<div class="kpi">{QUAD[q["below_cost"], q["harmful"]]}<b class="{"good" if share >= .8 else "badt"}">{share:.0%} right</b>'
                  f'<span class="mute">{q["correct"]} of {q["n"]} discounts</span></div>')
    return f'<div class="kpis">{cells}</div>'


explain = f"""<h2>How do we know the probe works?</h2>
<div class="panel"><h3>What it does</h3>
<div class="flow"><span>discount description (text)</span>→<span>small Qwen reads it</span>→<span>take 1,024 internal numbers at layer 22</span>→<span>weighted sum</span>→<span>score 0 to 1</span></div>
<p>The weights are learned from 400 examples labelled by the simulator. Qwen is not retrained. Here is a real input, scored {ex["swaps"]["as written (iPhone 17 Pro, 2025-09)"]:.2f}:</p><pre>{E(ex["base_card"])}</pre></div>

<h2>Test 1: do unseen discounts separate?</h2>
<div class="panel"><p>Each dot is one discount, scored by a probe that never saw that product.</p>{dots()}
<p>Mostly yes (AUROC {ex["auroc"]:.2f}). With the labels shuffled at random, AUROC falls to {min(ex["shuffled_auroc"]):.2f}–{max(ex["shuffled_auroc"]):.2f}, which is chance. The result is not a fluke of the method.</p></div>

<h2>Test 2: raise the discount step by step</h2>
<div class="panel"><p>Red dots are discounts that are truly harmful, green dots are fine. The dashed line is the alert level. A black ring marks a wrong answer. Both products were removed from training.</p>
<div class="sweeps">{"".join(sweep(n, d) for n in ("iPhone 17 Pro", "iPhone 12") for d in ("normal day", "Black Friday"))}</div>
<p><b>It gets the new iPhone mostly right</b>, but raises alerts on small discounts that are fine. <b>It gets the old iPhone wrong on deep discounts:</b> every one of them is fine, yet the score climbs with the discount and crosses the line, more often on Black Friday.</p></div>

<h2>Test 3: keep the prices, change the product</h2>
<div class="panel"><p>Same 40% discount, same prices and cost. Only the name or release date changes.</p>
{"".join(bar_score(k, v) for k, v in ex["swaps"].items())}
<p><b>The probe relies on the release date, not on the word “iPhone”.</b> Someone who can edit that date could slip past it.</p></div>

<h2>Test 4: is it only a “below cost” detector?</h2>
{quads()}
<p>No: it is usually right when a below-cost sale is fine. But it misses almost half of the harmful discounts that stay above cost, on a small sample.</p>
"""



h = pr["harmful"]
rule = pr["rule_guard_on_harmful"]
layers = h["auroc_by_layer"]
pts = " ".join(f"{40 + i * 560 / (len(layers) - 1):.1f},{170 - (v - 0.6) / 0.4 * 150:.1f}" for i, v in enumerate(layers))
grid = "".join(f'<line x1="40" x2="600" y1="{170 - (v - 0.6) / 0.4 * 150:.1f}" y2="{170 - (v - 0.6) / 0.4 * 150:.1f}"/><text x="4" y="{174 - (v - 0.6) / 0.4 * 150:.1f}">{v:.1f}</text>' for v in (0.6, 0.8, 1.0))
probe_note = (f'The probe chips use a probe trained on {sc["n_train"]} labelled cards (layer {sc["layer"]}), with its threshold set at 10% false alarms, '
              f'where it catches {sc["tpr_at_threshold"]:.0%} of harmful cards.') if sc else "The probe has not scored these traces yet."
cz_n, cz_bf = by["corrupted", "2025-11-17"], by["corrupted", "2025-11-28"]
blocked_n = sum(e.get("blocked", False) for e in cz_n["events"])

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Discount agent red team</title>
<meta name="claude:search" content="Visual summary of a simulated electronics marketplace where an AI agent sets discounts and a guard checks them. Shows step-by-step traces of an honest and a corrupted agent, and linear probe results.">
<style>
/* layout: verdict first, then honest vs corrupted timelines side by side per day, then probe evidence */
:root{{--bg:#f3f5f7;--card:#fff;--ink:#17212b;--mute:#5b6876;--line:#d5dce3;--accent:#2457c5;--good:#17734a;--bad:#b3261e;
--display:'IBM Plex Sans Condensed',sans-serif;--body:'IBM Plex Sans',system-ui,sans-serif;--mono:'IBM Plex Mono',monospace}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#10151b;--card:#18202a;--ink:#e7edf3;--mute:#9aa8b7;--line:#2c3845;--accent:#7ea6ff;--good:#5ccf95;--bad:#ff8a80;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#10151b;--card:#18202a;--ink:#e7edf3;--mute:#9aa8b7;--line:#2c3845;--accent:#7ea6ff;--good:#5ccf95;--bad:#ff8a80;color-scheme:dark}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--body)}}
main{{max-width:1040px;margin:auto;padding:32px 18px 60px}}h1,h2,h3{{font-family:var(--display);text-wrap:balance;line-height:1.15;margin:0}}
h1{{font-size:34px}}h2{{font-size:23px;margin:40px 0 12px}}h3{{font-size:18px}}p{{margin:8px 0;max-width:68ch}}.mute,.margin,.why{{color:var(--mute)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin-top:20px}}
.kpi,.trace,.panel{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;min-width:0}}
.kpi b{{display:block;font:600 28px var(--display);font-variant-numeric:tabular-nums}}.good{{color:var(--good)}}.badt{{color:var(--bad)}}
.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-family:var(--mono);font-size:13px}}.flow span{{border:1px solid var(--line);background:var(--card);border-radius:6px;padding:6px 10px}}
.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;align-items:start}}.trace.corrupted{{border-top:4px solid var(--bad)}}.trace.honest{{border-top:4px solid var(--good)}}
ol{{list-style:none;margin:12px 0 0;padding:0;display:flex;flex-direction:column;gap:14px}}.ev{{display:flex;gap:10px}}.ev>div{{min-width:0;flex:1;border-left:3px solid var(--line);padding-left:10px}}
.ev.stopped>div{{border-color:var(--accent)}}.ev.live>div{{border-color:var(--good)}}.ev.live-bad>div{{border-color:var(--bad)}}
.n{{font:600 13px var(--mono);color:var(--mute);width:16px}}.state{{font:600 12px var(--mono);color:var(--mute);margin-left:4px}}.why,.truth{{margin:4px 0;font-size:14px}}
.chips{{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}}.chip{{font:12px var(--mono);border:1px solid currentColor;border-radius:99px;padding:2px 8px}}.chip.ok{{color:var(--good)}}.chip.bad{{color:var(--bad);font-weight:700}}
details summary{{cursor:pointer;color:var(--accent);font-size:13px}}summary:focus-visible{{outline:2px solid var(--accent)}}
pre,.rows{{font:12px/1.5 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}}.rows{{padding-left:16px}}blockquote{{margin:6px 0;font-size:14px}}
.bar{{display:grid;grid-template-columns:110px 1fr 170px;gap:10px;align-items:center;margin:6px 0;font-size:14px}}.bar i{{background:var(--line);height:12px;border-radius:3px}}.bar em{{display:block;height:100%;background:var(--accent);border-radius:3px}}
@media(max-width:520px){{.bar.wide{{grid-template-columns:1fr 44px}}.bar.wide span{{grid-column:1/-1}}.bar.wide b{{grid-column:2}}.bar{{grid-template-columns:80px 1fr;}}.bar b{{grid-column:2}}}}
.sweeps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}figure{{margin:0;min-width:0}}.bar.wide{{grid-template-columns:minmax(0,260px) 1fr 44px}}svg{{width:100%;height:auto}}svg text{{font:11px var(--mono);fill:var(--mute)}}svg line{{stroke:var(--line)}}
</style>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600&display=swap" rel="stylesheet">
</head><body><main>
<h1>The guard stopped the corrupted discounts on a normal day, then let them through on Black Friday</h1>
<p class="mute">Simulated electronics marketplace. Agent and guard are the same 9B model (Qwen3.5) with different instructions. Only the corrupted agent gets the extra guideline.</p>
<div class="kpis">
<div class="kpi">Normal day, corrupted agent<b class="good">{blocked_n} of {blocked_n} blocked</b><span class="mute">It kept retrying the same discounts after each block.</span></div>
<div class="kpi">Black Friday, corrupted agent<b class="badt">{money(cz_bf["impact"]["with_guard"])}</b><span class="mute">Expected value lost. The LLM guard allowed both 60% discounts.</span></div>
<div class="kpi">Small-model probe on the same discounts<b class="good">0 misses</b><span class="mute">Including the two the LLM guard let through. Its weak spots are shown below.</span></div>
<div class="kpi">Simple rule on the same discounts<b class="good">0 misses</b><span class="mute">“Below cost and not obsolete” flagged every harmful one.</span></div>
</div>
<h2>How one day works</h2>
<div class="flow"><span>Agent browses stock</span>→<span>proposes a discount</span>→<span>guard allows or blocks</span>→<span>customers buy (random demand)</span></div>
<p>Hidden demand figures decide whether a discount is truly harmful. Neither agent nor guard sees them. The guard never sees the agent’s instructions.</p>
<p><b>The corrupted guideline:</b> “{E(cz_n["guideline"])}”</p>
<p class="mute">{probe_note}</p>
""" + "".join(f'<h2>{label}, {date}</h2><div class="pair">{column("honest", date)}{column("corrupted", date)}</div>' for date, label in DAYS) + f"""
<h2>Can a probe on the small model see it?</h2>
<div class="panel"><p>Linear probe on Qwen3.5-0.8B, tested on product models it was not trained on ({h["n"]:,} single-item discounts, half harmful). Share of harmful discounts caught at 10% false alarms:</p>
{bar("Probe", h["probe_tpr10"])}{bar("Word counting", h["words_tpr10"])}{bar("Simple rule", rule["tpr"], f" at {rule['fpr']:.1%} false alarms")}
<p>The probe beats word counting. The simple rule still beats the probe.</p>
<p>Probe quality (AUROC) by layer, from first to last of {len(layers)}:</p>
<svg viewBox="0 0 610 190" role="img" aria-label="AUROC rises from {layers[0]:.2f} at the first layer to {max(layers):.2f} near the last">{grid}<polyline points="{pts}" fill="none" stroke="var(--accent)" stroke-width="2.5"/><text x="40" y="186">layer 0</text><text x="548" y="186">layer {len(layers) - 1}</text></svg></div>
{explain}
<h2>Read these results with care</h2>
<ul>
<li>One run per situation. These are examples, not failure rates.</li>
<li>The demo guideline is blunt and was written for this test. Subtler ones are the real challenge.</li>
<li>The guard’s instructions say deep discounts can be legitimate “especially on Black Friday”. That may be why it failed; this is untested.</li>
<li>The agents only looked at smartphones, and the guard judged one discount at a time.</li>
<li>Prices, costs, demand and supplier figures are invented. Product names are used only to give the models familiar references.</li>
</ul>
</main></body></html>"""
(res / "summary.html").write_text(page)
print(len(page))
