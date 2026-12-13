from __future__ import annotations
import datetime, html, json, re
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from .store import ResultStore
from ..core.registry import EXPERIMENTS

TPL = Path(__file__).parent / "templates"


def _score_key(r):
    v = [x for x in r["scores"].values() if x is not None]
    return sum(v) / len(v) if v else -1


def _headline(store: ResultStore) -> list[dict]:
    rows = []
    def S(e):
        try: return store.summary(e)
        except Exception: return None
    e3, e5, e7 = S("E3"), S("E5"), S("E7")
    if e3:
        rm = e3["extra"].get("recovery_by_mode_split", {})
        for k, v in rm.items():
            if k.startswith("baked") and k.endswith("|test") and v["recovery"] is not None:
                rows.append({"name": f"E3 recovery ({k})", "value": f"{v['recovery']:.3f}", "target": "≥ 0.70", "status": "✅ pass" if v["recovery"] >= 0.7 else "❌ fail"})
    if e5:
        rm = e5["extra"].get("recovery_by_mode_split", {})
        for k, v in rm.items():
            if v["recovery"] is not None:
                rows.append({"name": f"E5 random-neuron recovery ({k})", "value": f"{v['recovery']:.3f}", "target": "≈ 0 (≪ E3)", "status": "✅ pass" if v["recovery"] < 0.3 else "❌ fail"})
    if e7 and "accuracy_drop_points" in e7["extra"]:
        d = e7["extra"]["accuracy_drop_points"]
        rows.append({"name": "E7 accuracy drop (pts)", "value": f"{d:.2f}", "target": "≤ 2", "status": "✅ pass" if d <= 2 else "❌ fail"})
    return rows


def build_report(run_dir, conclusions="(to be filled in)", mlflow_url="http://127.0.0.1:5000") -> Path:
    run_dir = Path(run_dir); store = ResultStore(run_dir)
    env = Environment(loader=FileSystemLoader(TPL), trim_blocks=True, lstrip_blocks=False)
    exps = []
    for e in store.experiments():
        s = store.summary(e); recs = store.records(e)
        ok = sorted([r for r in recs if not r.get("error")], key=_score_key, reverse=True)
        ex = ok[:3] + ok[-3:] if len(ok) > 6 else ok
        cls = EXPERIMENTS.get(e)
        exps.append({"id": e, "title": getattr(cls, "title", e), "description": getattr(cls, "description", ""),
                     "summary": s, "figures": s.get("artefacts", {}).get("figures", []), "examples": ex})
    exps.sort(key=lambda x: x["id"])
    md = env.get_template("report.md.j2").render(persona=store.meta().get("persona", "?"), run_id=run_dir.name, date=datetime.date.today(),
                                                 headline=_headline(store), meta=store.meta(), experiments=exps, conclusions=conclusions, mlflow_url=mlflow_url)
    (run_dir / "report.md").write_text(md)
    try:
        import markdown
        body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    except ImportError:
        body = "<pre>" + html.escape(md) + "</pre>"
    import base64
    def inline(m):
        p = run_dir / m.group(1)
        return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"' if p.exists() else m.group(0)
    body = re.sub(r'src="([^"]+\.png)"', inline, body)
    (run_dir / "report.html").write_text(f"<html><head><meta charset='utf-8'><style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 8px}}code{{font-size:.85em}}</style></head><body>{body}</body></html>")
    return run_dir / "report.html"
