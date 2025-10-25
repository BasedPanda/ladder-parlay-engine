from __future__ import annotations
import os
import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_thresholds(project_root: str) -> dict:
    return load_yaml(os.path.join(project_root, "config", "thresholds.yaml"))


def load_books(project_root: str) -> dict:
    return load_yaml(os.path.join(project_root, "config", "books.yaml"))
