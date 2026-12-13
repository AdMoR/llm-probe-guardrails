import hashlib, json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def chash(obj, n=8) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def file_hash(path, n=8) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:n]


def load_yaml(p):
    return yaml.safe_load(open(ROOT / p if not Path(p).is_absolute() else p))


def cfg():
    return load_yaml("configs/base.yaml")
