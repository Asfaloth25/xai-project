"""YAML configs with single inheritance: a config may set `base: <path>` and only
override the keys that change (nested dicts are merged, everything else replaced)."""
from pathlib import Path

import yaml


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, root):
    cfg = yaml.safe_load(open(root / path)) or {}
    if "base" in cfg:
        cfg = _merge(load_config(cfg.pop("base"), root), cfg)
    return cfg
