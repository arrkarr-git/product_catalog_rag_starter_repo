from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Optional

# Exact mapping from CONTRACT.md Section 4
KEY_TO_CODE: dict[str, str] = {
    "ability & aptitude": "A",
    "biodata & situational judgment": "B",
    "biodata & situational judgement": "B",
    "competencies": "C",
    "development & 360": "D",
    "assessment exercises": "E",
    "knowledge & skills": "K",
    "personality & behavior": "P",
    "personality & behaviour": "P",
    "simulations": "S",
}

CODE_DESCRIPTIONS: dict[str, str] = {
    "A": "Ability & Aptitude (cognitive, numerical, verbal, deductive, inductive, Verify G+)",
    "B": "Biodata & Situational Judgment (SJT, Graduate/Managerial Scenarios)",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills (coding, technical, software, domain)",
    "P": "Personality & Behavior (OPQ32r, OPQ reports, Motivation Questionnaire)",
    "S": "Simulations (interactive, coding, call center simulations)",
}

SHL_ALIASES: dict[str, list[str]] = {
    "opq": ["opq32r", "occupational personality questionnaire opq32r", "opq leadership report"],
    "opq32": ["opq32r", "occupational personality questionnaire opq32r"],
    "gsa": ["global skills assessment", "global skills development report"],
    "mq": ["motivation questionnaire"],
    "sjt": ["situational judgment", "graduate scenarios", "managerial scenarios"],
    "g+": ["shl verify interactive g+", "verify interactive g+", "verify g+"],
    "verify g+": ["shl verify interactive g+"],
    "verify": ["shl verify interactive", "verify numerical", "verify verbal", "verify deductive", "verify inductive"],
}


def _parse_duration_minutes(duration: str, duration_raw: str) -> Optional[int]:
    for text in (duration, duration_raw):
        if not text:
            continue
        m = re.search(r"(\d+)", str(text))
        if m:
            val = int(m.group(1))
            if val > 0:
                return val
    return None


def _derive_test_type(keys: list[str]) -> tuple[str, list[str]]:
    codes: list[str] = []
    for k in keys:
        code = KEY_TO_CODE.get(k.strip().lower())
        if code and code not in codes:
            codes.append(code)
    codes.sort()
    return (", ".join(codes), codes)


@dataclass(frozen=True)
class CatalogItem:
    id: int
    entity_id: str
    name: str
    url: str
    test_type: str          # Exact CONTRACT.md format, e.g. "C, K" or "P"
    test_type_codes: list[str]
    keys: list[str]
    description: str
    duration: str
    duration_minutes: Optional[int]
    job_levels: list[str]
    languages: list[str]
    remote: str
    adaptive: str
    searchable_text: str

    def compact_line(self) -> str:
        dur = f"{self.duration_minutes}m" if self.duration_minutes else (self.duration or "-")
        lvls = ",".join(self.job_levels[:4]) if self.job_levels else "-"
        return f"{self.id}|{self.name}|{self.test_type}|{dur}|{lvls}"

    def to_stage2_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "test_type": self.test_type,
            "keys": self.keys,
            "duration": self.duration or "Not specified",
            "duration_minutes": self.duration_minutes,
            "job_levels": self.job_levels,
            "languages_count": len(self.languages),
            "languages_sample": self.languages[:8],
            "remote": self.remote,
            "adaptive": self.adaptive,
            "description": self.description[:500],
        }


class CatalogStore:
    def __init__(self, items: list[CatalogItem]) -> None:
        self.items = items
        self.by_id: dict[int, CatalogItem] = {item.id: item for item in items}
        self.compact_directory: str = "\n".join(item.compact_line() for item in items)
        # Pre-sort longest names first for accurate substring matching in assistant replies
        self._items_by_name_len = sorted(items, key=lambda x: len(x.name), reverse=True)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9+#]+", " ", text.lower()).strip()

    @classmethod
    def load(cls, path: str) -> "CatalogStore":
        resolved = Path(path)
        if not resolved.exists():
            resolved = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"
        if not resolved.exists():
            raise FileNotFoundError(f"Catalog not found at {path} or {resolved}")

        with resolved.open("r", encoding="utf-8") as f:
            records = json.load(f)

        items: list[CatalogItem] = []
        seen_urls: set[str] = set()

        for rec in records:
            if not isinstance(rec, dict):
                continue
            name = str(rec.get("name") or "").strip()
            url = str(rec.get("link") or "").strip()
            if not name or not url or url in seen_urls:
                continue
            seen_urls.add(url)

            keys = [str(k).strip() for k in (rec.get("keys") or []) if str(k).strip()]
            test_type, codes = _derive_test_type(keys)
            description = str(rec.get("description") or "").strip()
            duration = str(rec.get("duration") or "").strip()
            duration_raw = str(rec.get("duration_raw") or "").strip()
            duration_mins = _parse_duration_minutes(duration, duration_raw)
            job_levels = [str(j).strip() for j in (rec.get("job_levels") or []) if str(j).strip()]
            languages = [str(l).strip() for l in (rec.get("languages") or []) if str(l).strip()]
            remote = str(rec.get("remote") or "").strip()
            adaptive = str(rec.get("adaptive") or "").strip()

            searchable = " ".join(
                filter(
                    None,
                    [
                        name,
                        name,  # Double-weight name terms
                        description,
                        " ".join(keys),
                        " ".join(job_levels),
                        " ".join(languages[:10]),
                        duration,
                    ],
                )
            )

            items.append(
                CatalogItem(
                    id=len(items),
                    entity_id=str(rec.get("entity_id") or ""),
                    name=name,
                    url=url,
                    test_type=test_type,
                    test_type_codes=codes,
                    keys=keys,
                    description=description,
                    duration=duration,
                    duration_minutes=duration_mins,
                    job_levels=job_levels,
                    languages=languages,
                    remote=remote,
                    adaptive=adaptive,
                    searchable_text=searchable,
                )
            )

        if not items:
            raise ValueError(f"Loaded 0 items from {resolved}")
        return cls(items)

    def find_mentioned_in_text(self, text: str) -> list[CatalogItem]:
        """Deterministically extracts catalog items mentioned in an assistant turn."""
        lower_text = text.lower()
        found: list[CatalogItem] = []
        seen: set[int] = set()
        for item in self._items_by_name_len:
            if item.id in seen:
                continue
            if (item.url.lower() in lower_text) or (
                len(item.name) >= 5 and item.name.lower() in lower_text
            ):
                found.append(item)
                seen.add(item.id)
        return found

    def lookup_by_name_or_alias(self, target: str, limit: int = 8) -> list[CatalogItem]:
        """Exact + alias + token overlap lookup for comparisons & named assessments."""
        norm_target = self._norm(target)
        if not norm_target:
            return []

        terms = {norm_target}
        for alias, expansions in SHL_ALIASES.items():
            if norm_target == alias or alias in norm_target.split():
                terms.update(self._norm(e) for e in expansions)

        scored: list[tuple[float, CatalogItem]] = []
        for item in self.items:
            norm_name = self._norm(item.name)
            score = 0.0
            for t in terms:
                if norm_name == t:
                    score = max(score, 100.0)
                elif t in norm_name:
                    score = max(score, 65.0 + 20.0 * (len(t) / max(len(norm_name), 1)))
                else:
                    t_toks = set(t.split())
                    n_toks = set(norm_name.split())
                    overlap = len(t_toks & n_toks)
                    if overlap > 0:
                        score = max(score, 35.0 * (overlap / len(t_toks)))
            if score > 0:
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]