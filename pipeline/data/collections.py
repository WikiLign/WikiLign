from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional
import pickle
from tqdm import tqdm

from pipeline.models import (
    Relation,
    WikidataFrame,
    WikipediaInfoboxFrame,
    WikipediaTableFrame,
    WikipediaTextFrame,
    frame_matches_subject_category,
)


class RelationDatabase:
    """Manages relations from relations.json"""

    def __init__(self, relation_file: str):
        # self.relations is a list of dict, each dict contains a predicate and a list of qualifiers
        self.relations = dict(defaultdict(list))
        self._load_relations(relation_file)

    def _load_relations(self, file_path: str):
        """Load relations from relations.json"""
        print(f"Loading relations from: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            predicate = item["predicate"]
            qualifiers = item["qualifiers"]
            if predicate not in self.relations:
                self.relations[predicate] = []
            for qualifier in qualifiers:
                qualifier_predicate = qualifier["qualifier"]
                self.relations[predicate].append(qualifier_predicate)

        print(f"Loaded {len(self.relations)} relations")

    def get_all_relations(self) -> List[str]:
        """Get all relations"""
        return list(self.relations.keys())

    def get_relation_qualifiers(self, predicate: str) -> List[str]:
        """Get qualifiers for a relation"""
        return self.relations.get(predicate, [])


class AliasMapping:
    """Manages QID to alias mapping"""

    def __init__(self, alias_file: str):
        self.qid_to_alias: Dict[str, List[str]] = {}
        self._load_alias(alias_file)

    def _load_alias(self, file_path: str):
        """Load QID to alias mapping"""
        print(f"Loading alias from: {file_path}")
        # load the alias file as a pickle file
        with open(file_path, "rb") as f:
            self.qid_to_alias = pickle.load(f)
        print(f"Loaded {len(self.qid_to_alias)} alias")

    def get_alias(self, qid: str) -> Optional[List[str]]:
        """Get aliases for QID"""
        return self.qid_to_alias.get(qid, [])

class WikidataFrameCollection:
    """Load Wikidata frames from a file and index them by relation for fast lookup"""

    def __init__(self, corpus_file: str, alias_mapping: AliasMapping):
        self.corpus_file = corpus_file
        self.frames_by_relation: Dict[str, List[WikidataFrame]] = defaultdict(list)
        self.frames_by_id: Dict[str, WikidataFrame] = {}
        self.alias_mapping = alias_mapping
        self._index_corpus()

    def _index_corpus(self):
        """Index corpus by relation for fast lookup"""
        print(f"Indexing Wikidata corpus from: {self.corpus_file}")

        count = 0
        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Indexing Wikidata"):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    # we only collect kb frames for alignment
                    if record.get("content_type") == "kb":
                        # we only collect the data unit with wikipedia title for alignment.
                        if not record.get("wikipedia_title"):
                            continue
                        # skip Category and Template frames
                        if record.get("wikipedia_title").startswith("Category:") or record.get("wikipedia_title").startswith(
                            "Template:"
                        ):
                            continue
                        frame = WikidataFrame.from_json(record, self.alias_mapping)
                        self.frames_by_id[frame.id] = frame
                        self.frames_by_relation[frame.predicate].append(frame)
                        count += 1
                except json.JSONDecodeError:
                    continue

        print(f"Indexed {count} Wikidata frames across {len(self.frames_by_relation)} relations")

    def get_frames_by_relation(self, relation: str, subject_type: str) -> List[WikidataFrame]:
        """Get frames by relation predicate, limited to max_frames"""
        matched_frames = self.frames_by_relation.get(relation, [])
        if subject_type in ("player", "team", "event"):
            matched_frames = [
                frame
                for frame in matched_frames
                if frame_matches_subject_category(frame, subject_type)
            ]
        return matched_frames

class bm25_retrieval:
    k1 = 1.5
    b = 0.75

    def __init__(self, wikipedia_frames: List[WikipediaTextFrame | WikipediaTableFrame | WikipediaInfoboxFrame]):
        self.wikipedia_frames = wikipedia_frames
        self._index_built = False
        self._inv_index = None  # token -> list[(doc_id, tf)]
        self._df = None  # token -> document frequency
        self._doc_len = None  # doc_id -> token count
        self._avgdl = 0.0

        self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        # basic tokenization for keyword retrieval
        return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())

    def _build_index(self) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        doc_len: list[int] = []

        for doc_id, frame in enumerate(self.wikipedia_frames):
            # index title + content for better recall
            doc_text = f"{frame.linearize()}"
            tokens = self._tokenize(doc_text)
            doc_len.append(len(tokens))

            token_counts = Counter(tokens)
            for token, tf in token_counts.items():
                postings[token].append((doc_id, tf))
            df.update(token_counts.keys())

        self._inv_index = dict(postings)
        self._df = dict(df)
        self._doc_len = doc_len
        self._avgdl = (sum(doc_len) / len(doc_len)) if doc_len else 0.0
        self._index_built = True
        

    def score_query(self, query: str) -> dict[int, float]:
        """Return BM25 scores for all indexed docs with at least one query token match."""
        if not query or not query.strip():
            return {}

        q_terms = self._tokenize(query)
        if not q_terms:
            return {}

        q_counts = Counter(q_terms)
        N = max(1, len(self.wikipedia_frames))
        avgdl = self._avgdl if self._avgdl > 0 else 1.0

        scores: dict[int, float] = defaultdict(float)
        for token, qtf in q_counts.items():
            postings = self._inv_index.get(token) if self._inv_index is not None else None
            if not postings:
                continue

            df = self._df.get(token, 0) if self._df is not None else 0
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

            for doc_id, tf in postings:
                dl = self._doc_len[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score = idf * (tf * (self.k1 + 1.0) / denom)
                scores[doc_id] += score * qtf

        return dict(scores)

    def search(self, query: str, k: int = 10) -> List[WikipediaTextFrame | WikipediaTableFrame | WikipediaInfoboxFrame]:
        """Keyword search over the collection of WikipediaFrames."""
        scores = self.score_query(query)
        ranked_doc_ids = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)
        return [self.wikipedia_frames[doc_id] for doc_id in ranked_doc_ids[:k]]
    
    
class WikipediaFrameCollection:
    """Load Wikipedia frames from a file and index them by title for fast lookup"""
    
    def __init__(self, corpus_file: str, data_type: str):
        self.corpus_file = corpus_file
        self.data_type = data_type
        
        if data_type == "text":
            self.frames: List[WikipediaTextFrame] = []
            self.frames_by_title: Dict[str, List[WikipediaTextFrame]] = defaultdict(list)
        elif data_type == "table":
            self.frames: List[WikipediaTableFrame] = []
            self.frames_by_title: Dict[str, List[WikipediaTableFrame]] = defaultdict(list)
        elif data_type == "infobox":
            self.frames: List[WikipediaInfoboxFrame] = []
            self.frames_by_title: Dict[str, List[WikipediaInfoboxFrame]] = defaultdict(list)
        else:
            raise ValueError(f"Invalid alignment type: {data_type}")

        self._load_corpus()

    def _load_corpus(self):
        """Load Wikipedia corpus"""
        print(f"Loading Wikipedia corpus from: {self.corpus_file}")

        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Loading Wikipedia"):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if record.get("content_type") == self.data_type:
                        if self.data_type == "text":
                            frame = WikipediaTextFrame.from_json(record)
                        elif self.data_type == "table":
                            frame = WikipediaTableFrame.from_json(record)
                        elif self.data_type == "infobox":
                            frame = WikipediaInfoboxFrame.from_json(record)
                        self.frames.append(frame)
                        self.frames_by_title[frame.page_title].append(frame)
                except json.JSONDecodeError:
                    continue

        print(f"Loaded {len(self.frames)} Wikipedia frames")

    def get_frames_by_title(self, title: str) -> List[WikipediaTextFrame | WikipediaTableFrame | WikipediaInfoboxFrame]:
        """Get frames by page title"""
        return self.frames_by_title.get(title, [])

    def search_candidates(self, wikidata_frame: WikidataFrame) -> List[WikipediaTextFrame | WikipediaTableFrame | WikipediaInfoboxFrame]:
        """Search for candidate Wikipedia frames for a Wikidata frame"""
        candidates = []

        # Try to match by subject's Wikipedia title
        if wikidata_frame.wikipedia_title:
            candidates.extend(self.get_frames_by_title(wikidata_frame.wikipedia_title))

        # Remove duplicates while preserving order
        seen = set()
        unique_candidates = []
        for c in candidates:
            if c.id not in seen:
                seen.add(c.id)
                unique_candidates.append(c)

        return unique_candidates
