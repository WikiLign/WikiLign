"""Load entity-alias mapping based on YAML phrase_match alias flags."""

from __future__ import annotations

from typing import Any

from pipeline.data.collections import AliasMapping
from pipeline.data.null_alias import NullAliasMapping


def entity_alias_main_enabled(yaml_cfg: dict) -> bool:
    """Return whether entity alias (main object) is enabled in config."""
    phrase_match = yaml_cfg.get("phrase_match") or {}
    return bool(phrase_match.get("entity_alias_main_enabled", False))


def entity_alias_qualifier_enabled(yaml_cfg: dict) -> bool:
    """Return whether entity alias (qualifier objects) is enabled in config."""
    phrase_match = yaml_cfg.get("phrase_match") or {}
    return bool(phrase_match.get("entity_alias_qualifier_enabled", False))


def entity_alias_any_enabled(yaml_cfg: dict) -> bool:
    """True when main and/or qualifier entity alias is enabled."""
    return entity_alias_main_enabled(yaml_cfg) or entity_alias_qualifier_enabled(
        yaml_cfg
    )


def load_alias_mapping(yaml_cfg: dict, alias_mapping_file: str) -> Any:
    """
    Load the Wikidata entity-alias pickle when any alias flag is on; otherwise
    use a no-op stub.

    Controlled by ``phrase_match.entity_alias_main_enabled`` and/or
    ``phrase_match.entity_alias_qualifier_enabled`` — no separate CLI flag.
    """
    if entity_alias_any_enabled(yaml_cfg):
        print(
            "phrase_match entity alias enabled "
            f"(main={entity_alias_main_enabled(yaml_cfg)}, "
            f"qualifier={entity_alias_qualifier_enabled(yaml_cfg)}): "
            f"loading alias mapping from {alias_mapping_file}",
            flush=True,
        )
        return AliasMapping(alias_mapping_file)
    print(
        "phrase_match entity alias off (main/qualifier): skipping alias mapping pickle",
        flush=True,
    )
    return NullAliasMapping()
