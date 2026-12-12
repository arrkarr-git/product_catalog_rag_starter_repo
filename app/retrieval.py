from collections import Counter
import math
import re
from typing import Optional

from app.catalog import CatalogItem, CatalogStore

# Preserves C++, C#, .NET, G+, Node.js, OPQ32r
TOKEN_RE = re.compile(r"[a-z0-9+#][a-z0-9+#._-]*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "i", "in", "is", "it", "need", "of", "on", "or", "role", "test",
    "tests", "assessment", "assessments", "that", "the", "to", "we", "who",
    "with", "you", "your", "hiring", "looking", "candidate", "candidates",
}


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if (t not in STOPWORDS and len(t) > 1) or t in {"c", "r"}]


class BM25Retriever:
    """Fast, zero-dependency BM25Okapi + RRF + alias/direct-ID fusion."""

    def __init__(self, catalog: CatalogStore, k1: float = 1.5, b: float = 0.75) -> None:
        self.catalog = catalog
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(item.searchable_text) for item in catalog.items]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.n_docs = len(catalog.items)

        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            for t in set(toks):
                df[t] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def bm25_search(self, query: str, top_k: int = 35) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores: list[tuple[int, float]] = []
        for idx, tf_map in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1.0)))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def retrieve(
        self,
        queries: list[str],
        direct_ids: Optional[list[int]] = None,
        preferred_test_types: Optional[list[str]] = None,
        exclude_test_types: Optional[list[str]] = None,
        max_duration_minutes: Optional[int] = None,
        pinned_items: Optional[list[CatalogItem]] = None,
        top_k: int = 35,
    ) -> list[CatalogItem]:
        rrf_scores: dict[int, float] = {}
        k_rrf = 60.0

        pref_types = {t.strip().upper() for t in (preferred_test_types or []) if t.strip()}
        excl_types = {t.strip().upper() for t in (exclude_test_types or []) if t.strip()}

        # 1. High-weight boost for Stage-1 direct catalog ID picks
        for rank, cid in enumerate(direct_ids or []):
            if cid in self.catalog.by_id:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 2.5 / (k_rrf + rank + 1)

        # 2. Multi-query BM25 + Alias Lookup fused via RRF
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        for q in clean_queries:
            for rank, (idx, _) in enumerate(self.bm25_search(q, top_k=35)):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
            for rank, item in enumerate(self.catalog.lookup_by_name_or_alias(q, limit=6)):
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.4 / (k_rrf + rank + 1)

        # 3. Soft metadata boosts & type exclusions
        adjusted: list[tuple[float, CatalogItem]] = []
        for idx, base in rrf_scores.items():
            item = self.catalog.by_id[idx]
            item_codes = set(item.test_type_codes)
            if excl_types and item_codes and item_codes.issubset(excl_types):
                continue

            score = base
            if pref_types and (item_codes & pref_types):
                score *= 1.30
            if max_duration_minutes and item.duration_minutes is not None:
                if item.duration_minutes <= max_duration_minutes:
                    score *= 1.25
                else:
                    score *= 0.50
            adjusted.append((score, item))

        adjusted.sort(key=lambda x: x[0], reverse=True)

        # 4. Assemble candidate pool: pinned items -> direct picks -> balanced types -> RRF tail
        selected: list[CatalogItem] = []
        seen: set[int] = set()

        def _add(item: CatalogItem) -> None:
            if item.id not in seen and len(selected) < top_k:
                selected.append(item)
                seen.add(item.id)

        for item in pinned_items or []:
            _add(item)

        for cid in direct_ids or []:
            if cid in self.catalog.by_id:
                _add(self.catalog.by_id[cid])

        if pref_types:
            for t_code in pref_types:
                added = 0
                for _, item in adjusted:
                    if item.id not in seen and t_code in item.test_type_codes:
                        _add(item)
                        added += 1
                        if added >= 6:
                            break

        for _, item in adjusted:
            _add(item)

        return selected[:top_k]