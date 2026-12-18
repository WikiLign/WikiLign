"""Pipeline data layer: corpora, relations, alias loading."""

from pipeline.data.alias_loader import (
    entity_alias_any_enabled,
    entity_alias_main_enabled,
    entity_alias_qualifier_enabled,
    load_alias_mapping,
)
from pipeline.data.collections import (
    AliasMapping,
    RelationDatabase,
    WikidataFrameCollection,
    WikipediaFrameCollection,
    bm25_retrieval,
)
from pipeline.data.null_alias import NullAliasMapping

__all__ = [
    "AliasMapping",
    "NullAliasMapping",
    "RelationDatabase",
    "WikidataFrameCollection",
    "WikipediaFrameCollection",
    "bm25_retrieval",
    "entity_alias_any_enabled",
    "entity_alias_main_enabled",
    "entity_alias_qualifier_enabled",
    "load_alias_mapping",
]
