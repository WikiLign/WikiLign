"""Stage 4: Wikidata linearization variants (qualifier power set)."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

from pipeline.models import WikidataFrame
from pipeline.matching.phrase_object_normalizer import PHRASE_EXACT_PASS_MATCH_TYPES

from pipeline.matching.stages.stage_3_phrase_match import PhraseMatchEngine
from pipeline.types import PhraseMatchEdgeKey, PhraseMatchScore

LinearizationVariant = Tuple[List[str], List[str], str, str, str]


class VariantBuilder:
    """Build WD linearization variants after phrase-match gating."""

    def __init__(self, phrase_engine: PhraseMatchEngine) -> None:
        self.phrase_engine = phrase_engine

    @staticmethod
    def variant_object_match_type(
        included: List[str],
        main_match_type: str,
        qualifier_match_types: Dict[str, str],
    ) -> str:
        if not included:
            return main_match_type
        if len(included) == 1:
            return qualifier_match_types.get(included[0], main_match_type)
        types = {qualifier_match_types.get(q, "semantic_match") for q in included}
        if types <= PHRASE_EXACT_PASS_MATCH_TYPES:
            return main_match_type
        return "semantic_match"

    def build_variants(
        self,
        wd_frame: WikidataFrame,
        qualifier_excluded: List[str],
        qualifier_included: List[str],
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        main_match: PhraseMatchScore,
    ) -> List[LinearizationVariant]:
        variants: List[LinearizationVariant] = []
        main_match_type, _ = main_match

        passing, qualifier_match_types = self.phrase_engine.qualifiers_passing_gate(
            wd_frame,
            qualifier_included,
            wd_frame_id,
            wk_frame_id,
            wk_linearized,
            object_match_cache,
        )
        failing = [q for q in qualifier_included if q not in passing]
        main_surface = self.phrase_engine.get_main_matched_surface(
            wd_frame_id,
            wk_frame_id,
            canonical=str(wd_frame.object),
        )

        for size in range(0, len(passing) + 1):
            for combo in combinations(passing, size):
                included = list(combo)
                not_included = failing + [q for q in passing if q not in combo]
                all_excluded = qualifier_excluded + not_included
                qualifier_surfaces: Dict[str, str] = {}
                for q_pred in included:
                    q_canonical = self.phrase_engine.qualifier_object_on_frame(
                        wd_frame, q_pred
                    )
                    if q_canonical is None:
                        continue
                    q_surface = self.phrase_engine.get_matched_surface(
                        wd_frame_id,
                        wk_frame_id,
                        f"qualifier:{q_pred}",
                        canonical=q_canonical,
                    )
                    if q_surface != q_canonical:
                        qualifier_surfaces[q_pred] = q_surface
                variants.append(
                    (
                        included,
                        not_included,
                        wd_frame.linearize_spo(
                            all_excluded,
                            main_surface=main_surface,
                            qualifier_surfaces=qualifier_surfaces or None,
                        ),
                        wd_frame.linearize_po(
                            all_excluded,
                            main_surface=main_surface,
                            qualifier_surfaces=qualifier_surfaces or None,
                        ),
                        self.variant_object_match_type(
                            included, main_match_type, qualifier_match_types
                        ),
                    )
                )
        return variants
