"""Shared helpers: config loading (with smoke-test overrides), seeding, device, workers."""
import copy
import os
import random

import numpy as np
import torch
import yaml


def load_config(path, smoke=False):
    """Load a YAML config. With smoke=True, the `smoke:` block overrides sizes/epochs (CLAUDE.md rule 4)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["is_smoke"] = bool(smoke)
    if smoke:
        s = cfg.get("smoke", {})
        cfg = copy.deepcopy(cfg)
        cfg["crop"] = s.get("crop", cfg.get("crop"))
        for run in cfg.get("runs", {}).values():
            run["epochs"] = s.get("epochs", 1)
            if "img_size" in run:
                run["img_size"] = min(run["img_size"], cfg["crop"])
        for m in cfg.get("models", {}).values():
            m["batch"] = s.get("batch", m.get("batch"))
            if "pretrained" in m:
                m["pretrained"] = s.get("pretrained", False)
        if "clip" in cfg and "clip_backbones" in s:
            cfg["clip"]["backbones"] = s["clip_backbones"]
            cfg["clip"]["batch"] = s.get("batch", 16)
    return cfg


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer_cpu=False):
    if torch.cuda.is_available() and not prefer_cpu:
        return torch.device("cuda")
    return torch.device("cpu")  # MPS is skipped on purpose: local runs are only smoke tests


def num_workers(setting="auto"):
    if setting == "auto":
        return min(12, os.cpu_count() or 2)
    return int(setting)
