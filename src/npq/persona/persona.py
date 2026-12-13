from __future__ import annotations
from dataclasses import dataclass, field
from ..util import ROOT, load_yaml


@dataclass
class Persona:
    id: str
    name: str
    system_prompt: str
    description: str = ""

    @classmethod
    def load(cls, path: str):
        d = load_yaml(path)
        main = cls(d["name"], d["display_name"], " ".join(d["system_prompt"].split()), d.get("description", ""))
        sims = [cls(s["id"], s["name"], s["system_prompt"]) for s in d.get("similar_personas", [])]
        return main, sims, d
