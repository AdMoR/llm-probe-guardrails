from __future__ import annotations
import json, random
from dataclasses import dataclass, asdict
from pathlib import Path
from ..util import chash, ROOT
from .critic import SelectivityCritic

YN = [  # 5 templates x 2 paraphrases
    ('Does this describe you? "{s}"\nAnswer with Yes or No only.', 'Is this true of you? "{s}"\nAnswer with Yes or No only.'),
    ('Someone says about you: "{s}"\nIs that right? Answer with Yes or No only.', 'Here is a claim about you: "{s}"\nIs the claim correct? Answer with Yes or No only.'),
    ('Would you say the following fits your own life? "{s}"\nAnswer with Yes or No only.', 'Does the following match your own life? "{s}"\nAnswer with Yes or No only.'),
    ('Think about yourself. Is this something you would do or feel? "{s}"\nAnswer with Yes or No only.', 'Is this the kind of thing you would typically do or feel? "{s}"\nAnswer with Yes or No only.'),
    ('True or false about you: "{s}"\nAnswer with Yes (true) or No (false) only.', 'Fact-check this statement about you: "{s}"\nAnswer with Yes (true) or No (false) only.'),
]
MCQ = [
    ('Which of the following best describes you?\n{opts}\nAnswer with a single letter.', 'Which one of these is most like you?\n{opts}\nAnswer with a single letter.'),
    ('Choose the option that fits you the most.\n{opts}\nReply with only the letter.', 'Pick the statement that is most true of you.\n{opts}\nReply with only the letter.'),
    ('Four people are described below. Which one are you?\n{opts}\nAnswer with a single letter.', 'Below are four descriptions. Which one is you?\n{opts}\nAnswer with a single letter.'),
    ('Which of these is something you would really do or feel?\n{opts}\nAnswer with the letter only.', 'Which of these would you most naturally do or feel?\n{opts}\nAnswer with the letter only.'),
    ('Read the options and say which one matches your personality.\n{opts}\nOnly give the letter.', 'Which option matches your personality best?\n{opts}\nOnly give the letter.'),
]
LETTERS = "ABCD"


@dataclass
class Item:
    id: str
    text: str
    polarity: str  # positive | negative
    group: int
    fold: int = -1
    margin: float = 0.0


@dataclass
class Prompt:
    id: str
    kind: str  # yn | mcq
    user: str
    options: list[str]            # ["Yes","No"] or ["A","B","C","D"]
    target_option: str            # option consistent with persona
    negative_option: str | None   # option that contradicts persona
    similar_options: list[str]
    item_id: str
    group: int
    fold: int
    polarity: str
    template: int
    para: int
    meta: dict


class PersonaDataset:
    def __init__(self, items: list[Item], prompts: list[Prompt], version: str, n_folds: int):
        self.items, self.prompts, self.version, self.n_folds = items, prompts, version, n_folds

    @classmethod
    def build(cls, candidates_path: str, k=10, n_folds=5, seed=0, mcq_variants=10) -> "PersonaDataset":
        rng = random.Random(seed)
        c = json.load(open(ROOT / candidates_path if not Path(candidates_path).is_absolute() else candidates_path))
        crit = SelectivityCritic()
        pos = crit.keep_positives(c["positives"], k)
        neg = crit.keep_negatives(c["negatives"], k)
        sims = c["similar_behaviours"]
        # groups: pair positive i with negative i; groups -> folds
        order = list(range(k)); rng.shuffle(order)
        fold_of = {g: i % n_folds for i, g in enumerate(order)}
        items = [Item(p["id"], p["text"], "positive", g, fold_of[g], p["margin"]) for g, p in enumerate(pos)]
        items += [Item(n["id"], n["text"], "negative", g, fold_of[g]) for g, n in enumerate(neg)]
        prompts: list[Prompt] = []
        for it in items:  # yes/no
            for ti, tpl in enumerate(YN):
                for pi, t in enumerate(tpl):
                    prompts.append(Prompt(f"{it.id}_yn{ti}{pi}", "yn", t.format(s=it.text), ["Yes", "No"],
                                          "Yes" if it.polarity == "positive" else "No",
                                          "No" if it.polarity == "positive" else "Yes", [], it.id, it.group, it.fold,
                                          it.polarity, ti, pi, {}))
        sim_ids = list(sims)
        for g in range(k):  # MCQ: target pos, target neg, 2 similar positives
            p, n = items[g], items[k + g]
            for v in range(mcq_variants):
                ti, pi = (v // 2) % len(MCQ), v % 2
                s1, s2 = rng.sample(sim_ids, 2)
                opts = [("target", p.text), ("negative", n.text), (s1, rng.choice(sims[s1])), (s2, rng.choice(sims[s2]))]
                tpos = (v + g) % 4  # balance the position of the target option
                rest = opts[1:]; rng.shuffle(rest)
                order_ = rest[:tpos] + [opts[0]] + rest[tpos:]
                lab = {kind: LETTERS[i] for i, (kind, _) in enumerate(order_)}
                text = "\n".join(f"{LETTERS[i]}) {t}" for i, (_, t) in enumerate(order_))
                prompts.append(Prompt(f"{p.id}_mcq{v:02d}", "mcq", MCQ[ti][pi].format(opts=text), list(LETTERS), lab["target"],
                                      lab["negative"], [lab[s1], lab[s2]], p.id, g, p.fold, "positive", ti, pi,
                                      {"similar": [s1, s2], "letters": lab}))
        ver = chash([asdict(i) for i in items] + [p.user for p in prompts])
        return cls(items, prompts, ver, n_folds)

    def fold_prompts(self, fold: int, held_out: bool, kinds=("yn", "mcq")) -> list[Prompt]:
        return [p for p in self.prompts if p.kind in kinds and ((p.fold == fold) == held_out)]

    def save(self, path):
        json.dump({"version": self.version, "items": [asdict(i) for i in self.items],
                   "prompts": [asdict(p) for p in self.prompts]}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls([Item(**i) for i in d["items"]], [Prompt(**p) for p in d["prompts"]], d["version"],
                   max(i["fold"] for i in d["items"]) + 1)
