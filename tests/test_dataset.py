from collections import Counter
from npq.persona.dataset import PersonaDataset


def test_build():
    ds = PersonaDataset.build("data/sad_clown/candidates.json")
    assert len(ds.items) == 20
    mcq = [p for p in ds.prompts if p.kind == "mcq"]
    assert len(mcq) == 100 and len([p for p in ds.prompts if p.kind == "yn"]) == 200
    # letter balance of target option
    c = Counter(p.target_option for p in mcq)
    assert max(c.values()) - min(c.values()) <= 5
    for p in mcq:
        assert len({p.target_option, p.negative_option, *p.similar_options}) == 4
    # fold integrity: positive and its negative in same fold
    by = {}
    for i in ds.items:
        by.setdefault(i.group, set()).add(i.fold)
    assert all(len(v) == 1 for v in by.values())
    assert PersonaDataset.build("data/sad_clown/candidates.json").version == ds.version
