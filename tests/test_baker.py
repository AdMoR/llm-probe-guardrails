import numpy as np, gguf, pytest
from pathlib import Path
from npq.baking.gguf_editor import GGUFBaker
from npq.neurons.neuron_set import NeuronSet

G = Path("models/qwen35-0.8b-f16.gguf")


@pytest.mark.skipif(not G.exists(), reason="needs gguf")
def test_baker_columns(tmp_path):
    ns = NeuronSet("p", "t", 3, [2, 2, 5], [10, 77, 3], [2.0, 1.0, -1.0], [1.0, 2.0, -0.5], [1, 1, 1])
    out = GGUFBaker(G, tmp_path).bake(ns, 2.0)
    a = {t.name: np.array(t.data) for t in gguf.GGUFReader(G).tensors if "ffn_down" in t.name or "token_embd" in t.name}
    b = {t.name: np.array(t.data) for t in gguf.GGUFReader(out).tensors if "ffn_down" in t.name or "token_embd" in t.name}
    changed = {(2, 10): 2.0, (2, 77): 0.5, (5, 3): 2.0}
    for name in a:
        if name.startswith("blk.") and "ffn_down" in name:
            l = int(name.split(".")[1]); mask = np.zeros(a[name].shape[1], bool)
            for (ll, i), f in changed.items():
                if ll == l:
                    mask[i] = True
                    np.testing.assert_allclose(b[name][:, i].astype(np.float32), a[name][:, i].astype(np.float32) * f, rtol=2e-3, atol=1e-6)
            assert np.array_equal(a[name][:, ~mask], b[name][:, ~mask])  # bit-identical elsewhere
        else:
            assert np.array_equal(a[name], b[name])
