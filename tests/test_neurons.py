import numpy as np, torch
from npq.neurons.neuron_set import NeuronSet
from npq.neurons.selectors import EffectSizeSelector, LAPESelector
from npq.neurons.interventions import Multiplicative, Additive


def toy_ns():
    return NeuronSet("p", "effect_size", 3, [0, 0, 1], [2, 5, 1], [2.0, -1.0, 1.0], [1.0, -2.0, 0.5], [3, 2, 1], 0)


def test_roundtrip(tmp_path):
    ns = toy_ns(); ns.to_json(tmp_path / "a.json")
    ns2 = NeuronSet.from_json(tmp_path / "a.json")
    assert ns2 == ns and ns2.id == ns.id
    assert list(ns.direction) == [1, -1, 1]


def test_random_like_same_layer_distribution():
    ns = toy_ns(); r = ns.random_like(16, 0)
    assert sorted(r.layers) == sorted(ns.layers) and len(set(zip(r.layers, r.idx))) == 3


def test_selector_finds_planted_neuron():
    rng = np.random.default_rng(0)
    N, L, I = 40, 3, 20
    v = rng.normal(size=(N, L, I)); p = v + rng.normal(scale=0.1, size=v.shape); p[:, 1, 7] += 3  # planted
    sims = {"sim:a": v + rng.normal(scale=0.1, size=v.shape)}
    acts = {"persona": p, "vanilla": v, **sims}
    ns = EffectSizeSelector().select(acts, 1, "p")
    assert (ns.layers[0], ns.idx[0]) == (1, 7)
    # penalty: neuron shared with a similar persona is demoted
    acts["sim:a"][:, 1, 7] += 6
    ns2 = EffectSizeSelector(lam=1.0).select(acts, 1, "p")
    assert (ns2.layers[0], ns2.idx[0]) != (1, 7)
    LAPESelector().select({"persona": p, "vanilla": v}, 2, "p")


def test_interventions_match_manual():
    torch.manual_seed(0)
    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
            for l in s.layers: l.mlp = torch.nn.Module(); l.mlp.down_proj = torch.nn.Linear(16, 4, bias=False)
        def forward(s, h):
            return sum(l.mlp.down_proj(h) for l in s.layers)
    m = M(); h = torch.randn(2, 5, 16); base = m(h)
    ns = toy_ns()
    with Multiplicative(ns, 2.0).attach(m):
        out = m(h)
    h2 = h.clone(); h2[..., 2] *= 2; h2[..., 5] /= 2
    ref = m.layers[0].mlp.down_proj(h2); h3 = h.clone(); h3[..., 1] *= 2
    ref = ref + m.layers[1].mlp.down_proj(h3)
    assert torch.allclose(out, ref, atol=1e-6)
    with Additive(ns, 1.0).attach(m):
        out = m(h)
    h2 = h.clone(); h2[..., 2] += 1.0; h2[..., 5] += 1.0; h3 = h.clone(); h3[..., 1] += 0.5
    assert torch.allclose(out, m.layers[0].mlp.down_proj(h2) + m.layers[1].mlp.down_proj(h3), atol=1e-6)
    assert torch.allclose(m(h), base)  # detached
