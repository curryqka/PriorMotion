# SPDX-License-Identifier: Apache-2.0
"""YAML config loading with ${ENV} expansion and dotted-path overrides, plus seeding."""
import copy
import os
import random

import numpy as np
import torch
import yaml


def _expand(v):
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_config(path):
    with open(path) as f:
        return _expand(yaml.safe_load(f) or {})


def _coerce(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v in ("true", "false"):
        return v == "true"
    return v


def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        assert "=" in item, f"override must be key=value, got: {item}"
        key, value = item.split("=", 1)
        node = cfg
        keys = key.split(".")
        for k in keys[:-1]:
            assert k in node and isinstance(node[k], dict), f"unknown config path: {key}"
            node = node[k]
        node[keys[-1]] = _coerce(value)
    return cfg


def fix_all_seeds(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
