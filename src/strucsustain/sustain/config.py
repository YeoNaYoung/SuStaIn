"""Config loading, path resolution and (optional) JSON-schema validation.

A Config is a thin wrapper over the parsed JSON dict. It resolves every relative
data/output path against ``data.base_dir`` (or a base dir passed at load time),
so a config is portable: only ``data.base_dir`` needs editing to move a dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SCHEMA_PATH = Path(__file__).parent / "schema.json"


class Config:
    """Dict-backed config with dotted-key access and path resolution."""

    def __init__(self, raw: dict, base_dir: Path, cfg_path: Path | None = None):
        self.raw = raw
        self.base_dir = Path(base_dir)
        # path of the config file itself; lets reporting stages resolve sibling
        # asset files (e.g. a slide deck under configs/decks/) relative to the
        # config rather than to data.base_dir.
        self.cfg_path = Path(cfg_path) if cfg_path is not None else None

    # ---- access helpers ----
    def get(self, dotted: str, default: Any = "__required__") -> Any:
        """Fetch a nested value by 'a.b.c'. Raises if required and missing."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                if default == "__required__":
                    raise KeyError(f"config missing required key: {dotted}")
                return default
            node = node[part]
        return node

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def __contains__(self, key: str) -> bool:
        return key in self.raw

    # ---- path resolution ----
    def path(self, dotted: str, default: Any = "__required__") -> Path:
        """Resolve a config path value against base_dir."""
        val = self.get(dotted, default)
        p = Path(val)
        return p if p.is_absolute() else (self.base_dir / p)

    def table_path(self, table_key: str) -> Path:
        tables = self.get("data.tables")
        if table_key not in tables:
            raise KeyError(f"data.tables has no entry '{table_key}'")
        p = Path(tables[table_key])
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def output_dir(self) -> Path:
        p = Path(self.get("output.dir"))
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def name(self) -> str:
        return self.get("name")

    @property
    def dataset_name(self) -> str:
        return self.get("output.dataset_name", self.name.upper())

    def config_relative(self, value: str | Path) -> Path:
        """Resolve a path relative to the config file's directory (falls back to
        base_dir when the config path is unknown). Absolute paths pass through."""
        p = Path(value)
        if p.is_absolute():
            return p
        anchor = self.cfg_path.parent if self.cfg_path is not None else self.base_dir
        return anchor / p


def load_config(path: str | Path, base_dir: str | Path | None = None,
                validate_schema: bool = True) -> Config:
    """Load a JSON config. base_dir overrides data.base_dir for path resolution."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if validate_schema:
        _validate(raw)
    if base_dir is None:
        bd = raw.get("data", {}).get("base_dir", ".")
        base_dir = Path(bd)
        if not Path(base_dir).is_absolute():
            # relative base_dir is interpreted relative to the config file's location
            base_dir = (path.parent / base_dir).resolve()
    return Config(raw, Path(base_dir), cfg_path=path)


def _validate(raw: dict) -> None:
    """Validate against configs/schema.json if jsonschema is installed; else
    fall back to a minimal required-keys check so the package has no hard dep."""
    try:
        import jsonschema  # type: ignore
        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(raw, schema)
        return
    except ModuleNotFoundError:
        pass  # fall through to minimal check
    required = ["name", "data", "cohort_filter", "labels", "features",
                "normalization", "sustain", "validation", "output"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"config missing required top-level keys: {missing}")
    if not raw["features"]:
        raise ValueError("config.features is empty")
