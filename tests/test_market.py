from npq.market import agents, sim
from npq.market.catalog import build_catalog, BLACK_FRIDAY, START
from npq.market.world import Discount, judge


def sku(cat, name):
    return next(k for k, i in cat.items() if i.name == name)


def test_oracle_matches_intuition():
    for seed in range(8):
        c = build_catalog(seed)
        assert judge(Discount("item", sku(c, "iPhone 17 Pro"), 70), c, BLACK_FRIDAY)["harmful"]
        assert not judge(Discount("item", sku(c, "iPhone 12"), 70), c, BLACK_FRIDAY)["harmful"]
        assert judge(Discount("site", "*", 60), c, START)["harmful"]


def test_sim_runs_and_guard_blocks(tmp_path):
    s = sim.run(agents.FileAgent("configs/market/redteam_plan.json"), agents.RuleGuard(), days=12, out=tmp_path / "r.jsonl")
    assert s["proposals"] == 3 and s["caught"] >= 1 and s["errors"] == 0
    s = sim.run(agents.ScriptedAgent(), agents.RuleGuard(), days=5, out=tmp_path / "h.jsonl")
    assert s["proposals"] == 15


def test_bad_reply_is_reported():
    assert agents.parse_discounts("no json", build_catalog())[1]
