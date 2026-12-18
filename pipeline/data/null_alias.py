"""Stub alias mapping when entity-alias experiments are disabled."""

from __future__ import annotations

from typing import List


class NullAliasMapping:
    """Skip the 431MB entity-alias pickle when aliases are not needed."""

    def get_alias(self, qid: str) -> List[str]:
        return []
