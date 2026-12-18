from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union


def normalize_wikidata_category_tags(
    category: Union[str, List[str], None],
) -> List[str]:
    """Normalize ``WikidataFrame.category`` to lowercase tag strings."""
    if category is None:
        return []
    if isinstance(category, str):
        return [category.lower()] if category else []
    if isinstance(category, list):
        return [str(tag).lower() for tag in category if tag is not None and str(tag)]
    return [str(category).lower()]


def frame_matches_subject_category(frame: "WikidataFrame", subject_category: str) -> bool:
    """Return whether a Wikidata frame matches a pipeline subject category filter."""
    tags = normalize_wikidata_category_tags(frame.category)
    joined = " ".join(tags)
    if subject_category == "player":
        return any(tag in tags for tag in ("player", "human", "athlete"))
    if subject_category == "team":
        return "team" in joined
    if subject_category == "event":
        return "event" in joined
    return True


@dataclass
class Relation:
    """Dictionary for main predicates"""
    predicate: str
    qualifiers: List[str]


@dataclass
class AlignmentMetadata:
    """Alignment meta data"""
    relation: str
    qualifier_included: List[str]
    qualifier_excluded: List[str]
    qualifier_removed: List[str]
    wd_frame: Dict
    wk_frame: Dict
    wd_linearized: str
    wk_linearized: str
    wd_frame_id: str
    wk_frame_id: str
    # Per-slot phrase gate (main + qualifier_included); keyed by predicate name
    slot_alignments: Optional[Dict[str, Dict[str, Any]]] = None


@dataclass
class AlignmentIDPair:
    """Alignment id"""
    relation: str
    qualifier_included: List[str]
    qualifier_excluded: List[str]
    qualifier_removed: List[str]
    wd_frame_id: str
    wk_frame_id: str
    score: float
    slot_alignments: Optional[Dict[str, Dict[str, Any]]] = None


@dataclass
class Alignment:
    """Alignment"""
    relation: str
    wikidata_frame_id: str
    wikidata_frame_qualifier_included: List[str]
    wikidata_frame_qualifier_excluded: List[str]
    wikidata_frame_qualifier_removed: List[str]
    wikidata_frame_linearized: str
    wikidata_frame_linearized_original_spo: str
    wikipedia_frame_id: str
    wikipedia_frame_linearized: str
    score: float
    slot_alignments: Optional[Dict[str, Dict[str, Any]]] = None


@dataclass
class WikidataFrame:
    """Wikidata knowledge base frame"""
    id: str
    page_title: str
    wikipedia_title: str
    content: Dict[str, Any]
    predicate: str
    object: Any
    qualifiers: List[Tuple[str, Any]]
    object_type: str
    metadata: Dict[str, Any]
    category: List[str]

    @classmethod
    def from_json(cls, frame: dict, alias_mapping: dict[str, list[str]]):
        """Create WikidataFrame from JSON"""
        content = frame.get("content", {})
        items = list(content.items())
        predicate = items[0][0] if items else ""
        obj = items[0][1] if items else ""
        qualifiers = items[1:] if len(items) > 1 else []
        all_object_type=frame.get("object_type", "")
        if all_object_type:
            # get the object type for the predicate
            object_type = all_object_type.get(predicate, "")
        else:
            object_type = ""
        metadata = frame.get("metadata", {})
        #in metadata, there is qid for each object and qualifier object, according to the qid, we can get the alias from the alias_mapping
        #if there are aliases for an object or qualifier object, we need to add the aliases to the object or qualifier object
        #we need a data structure to store the alias for each object and qualifier object. If there are aliases, the linearized string will be the same for the same frame id but with different aliases. 
        
        # wikipedia_title is for mapping the page title to wikipedia page
        return cls(
            id=frame.get("id", ""),
            page_title=frame.get("page_title", ""),
            wikipedia_title=frame.get("wikipedia_title", ""),
            category=frame.get("category", ""),
            content=content,
            predicate=predicate,
            object=obj,
            qualifiers=qualifiers,
            object_type=object_type,
            metadata=metadata
        )

    #if an object is an entity and has qid, it might have a list of aliases. for each alias, 
    # we need to generate a linearized string using its one alias. But the wikidata frame id is the same.
    # how can we record the alias for each linearized string?


    def linearize(self) -> str:
        """Linearize the frame for semantic matching"""
        parts = [self.page_title, self.predicate, str(self.object)]
        for q_label, q_value in self.qualifiers:
            if isinstance(q_value, list):
                q_value = ", ".join(q_value)
            else:
                q_value = str(q_value)
            parts.append(q_label)
            parts.append(q_value)
        return ", ".join(parts)

    def linearize_spo(
        self,
        qualifier_excluded,
        *,
        main_surface: Optional[str] = None,
        qualifier_surfaces: Optional[Dict[str, str]] = None,
    ) -> str:
        """Linearize the frame for semantic matching"""
        # subject: self.page_title, predicate: self.predicate, object: self.object
        main_obj = main_surface if main_surface is not None else str(self.object)
        q_surfaces = qualifier_surfaces or {}
        parts = [self.page_title, self.predicate, main_obj]
        for q_label, q_value in self.qualifiers:
            if q_label not in qualifier_excluded:
                if q_label in q_surfaces:
                    q_value = q_surfaces[q_label]
                elif isinstance(q_value, list):
                    q_value = ", ".join(q_value)
                else:
                    q_value = str(q_value)
                parts.append(q_label)
                parts.append(str(q_value))
        return ", ".join(parts)

    def linearize_po(
        self,
        qualifier_excluded,
        *,
        main_surface: Optional[str] = None,
        qualifier_surfaces: Optional[Dict[str, str]] = None,
    ) -> str:
        """Linearize the frame for semantic matching"""
        # predicate: self.predicate, object: self.object
        main_obj = main_surface if main_surface is not None else str(self.object)
        q_surfaces = qualifier_surfaces or {}
        parts = [self.predicate, main_obj]
        for q_label, q_value in self.qualifiers:
            if q_label not in qualifier_excluded:
                if q_label in q_surfaces:
                    q_value = q_surfaces[q_label]
                elif isinstance(q_value, list):
                    q_value = ", ".join(q_value)
                else:
                    q_value = str(q_value)
                parts.append(q_label)
                parts.append(str(q_value))
        return ", ".join(parts)


@dataclass
class WikipediaTextFrame:
    """Wikipedia text frame"""
    id: str
    page_title: str
    text: str
    wikipedia_title: list()
    page_hierarchy: list()

    @classmethod
    def from_json(cls, frame: dict):
        """Create WikipediaFrame from JSON"""
        # wikipedia_title is a list of wikipedia titles from the paragraph
        return cls(
            id=frame.get("id", ""),
            page_title=frame.get("page_title", ""),
            text=frame.get("content", {}).get("text", ""),
            wikipedia_title=frame.get("wikipedia_title", []),
            page_hierarchy=frame.get("page_hierarchy", [])
        )

    def linearize(self) -> str:
        """Linearize the frame for semantic matching"""
        return f"{'; '.join(self.page_hierarchy)}, {self.text}".strip()


@dataclass
class WikipediaTableFrame:
    """Wikipedia table frame"""
    id: str
    page_title: str
    table: dict
    wikipedia_title: list()
    page_hierarchy: list()

    @classmethod
    def from_json(cls, frame: dict):
        """Create WikipediaFrame from JSON"""
        # wikipedia_title is a list of wikipedia titles from the paragraph
        return cls(
            id=frame.get("id", ""),
            page_title=frame.get("page_title", ""),
            table=frame.get("content", {}),
            wikipedia_title=frame.get("wikipedia_title", []),
            page_hierarchy=frame.get("page_hierarchy", [])
        )

    def linearize(self) -> str:
        """Linearize the frame for semantic matching"""
        for key, value in self.table.items():
            if isinstance(value, str):
                self.table[key] = value
            elif isinstance(value, list):
                self.table[key] = ", ".join(value)
            elif isinstance(value, dict):
                self.table[key] = ", ".join([f"{k}: {v}" for k, v in value.items()])
        table_string = "; ".join([f"{k}: {v}" for k, v in self.table.items()])
        return f"{'; '.join(self.page_hierarchy)}, {table_string}".strip()


@dataclass
class WikipediaInfoboxFrame:
    """Wikipedia info frame"""
    id: str
    page_title: str
    infobox: dict
    wikipedia_title: list()
    page_hierarchy: list()

    @classmethod
    def from_json(cls, frame: dict):
        """Create WikipediaFrame from JSON"""
        # wikipedia_title is a list of wikipedia titles from the paragraph
        return cls(
            id=frame.get("id", ""),
            page_title=frame.get("page_title", ""),
            infobox=frame.get("content", {}),
            wikipedia_title=frame.get("wikipedia_title", []),
            page_hierarchy=frame.get("page_hierarchy", [])
        )

    def linearize(self) -> str:
        """Linearize the frame for semantic matching, flattening nested structures."""
        def normalize_key(k: str) -> str:
            ks = str(k).strip()
            return ks if ks else "<empty_key>"

        def flatten_value(v, prefix=""):
            # Returns list[str] fragments like ["a: 1", "b.c: x", ...]
            if isinstance(v, dict):
                parts = []
                for k, sub_v in v.items():
                    new_prefix = f"{prefix} {normalize_key(k)}" if prefix else normalize_key(k)
                    parts.extend(flatten_value(sub_v, new_prefix))
                return parts
            elif isinstance(v, list):
                # For lists, flatten each element and join as one value at this prefix
                item_texts = []
                for item in v:
                    if isinstance(item, (dict, list)):
                        item_texts.extend(flatten_value(item, ""))
                    else:
                        item_texts.append(str(item))
                joined = ", ".join(t for t in item_texts if t != "")
                if prefix:
                    return [f"{prefix}: {joined}"] if joined else []
                return [joined] if joined else []
            else:
                if prefix:
                    return [f"{prefix}: {v}"]
                return [str(v)]

        infobox_parts = []
        for key, value in self.infobox.items():
            flattened = flatten_value(value, normalize_key(key))
            if flattened:
                infobox_parts.append("; ".join(flattened))
        infobox_string = "; ".join(infobox_parts)
        return f"{'; '.join(self.page_hierarchy)}, {infobox_string}".strip(", ")
