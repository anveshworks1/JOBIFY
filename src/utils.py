"""Text normalization, snippet extraction, and boundary-safe regex utilities."""

from __future__ import annotations

import re
from functools import lru_cache

# Single-character language names need stricter separators to avoid matching
# common prose phrases like "R&D", "C-level", or "Vitamin C".
_STRICT_SINGLE_CHAR_TERMS = {"c", "r"}

_BULLET_PATTERN = re.compile(r"[•●▪◦‣⁃]+")
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•\-\*])")


def clean_extracted_text(raw_text: str) -> str:
    """Normalize PDF-extracted text while preserving readable line and section breaks."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = _BULLET_PATTERN.sub(" - ", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        normalized_line = _MULTI_SPACE_PATTERN.sub(" ", line).strip()
        cleaned_lines.append(normalized_line)

    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_PATTERN.sub("\n\n", joined)
    return joined.strip()


def split_into_snippets(text: str) -> list[str]:
    """Split text into clean line/sentence units suitable for evidence snippets."""
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return []

    snippets: list[str] = []
    seen: set[str] = set()

    for line in cleaned.split("\n"):
        stripped = line.strip(" -*\t")
        if len(stripped) < 3:
            continue

        parts = _SENTENCE_SPLIT_PATTERN.split(stripped)
        for part in parts:
            candidate = part.strip()
            if len(candidate) < 3:
                continue
            dedupe_key = candidate.lower()
            if dedupe_key not in seen:
                seen.add(dedupe_key)
                snippets.append(candidate)

    return snippets


@lru_cache(maxsize=1024)
def compile_term_pattern(term: str) -> re.Pattern[str]:
    """Compile a case-insensitive regex that matches a skill term on token boundaries.

    Handles symbols such as C++, C#, .NET, Node.js, CI/CD, and scikit-learn while
    preventing partial-word false positives (e.g., matching 'Java' inside 'JavaScript').
    """
    normalized = term.strip().lower()
    if not normalized:
        raise ValueError("Skill term must not be empty.")

    escaped = re.escape(normalized)
    # Allow flexible whitespace or hyphen between multi-word terms (e.g., "scikit learn").
    escaped = escaped.replace(r"\ ", r"[\s\-]+")

    if normalized in _STRICT_SINGLE_CHAR_TERMS:
        # Match standalone C or R in lists/clauses, avoiding "R&D", "C-suite", "A/B".
        pattern = rf"(?:^|(?<=[\s,;/|(])){escaped}(?=$|[\s,;/|).:])"
        return re.compile(pattern, re.IGNORECASE)

    left_boundary = r"(?<![A-Za-z0-9_+#])" if normalized[0] == "." else r"(?<![A-Za-z0-9_+#.])"
    right_boundary = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9_])"

    return re.compile(f"{left_boundary}{escaped}{right_boundary}", re.IGNORECASE)


def truncate_snippet(snippet: str, max_length: int = 220) -> str:
    """Truncate long evidence snippets cleanly on a word boundary."""
    compact = " ".join(snippet.split())
    if len(compact) <= max_length:
        return compact
    clipped = compact[: max_length - 3].rsplit(" ", 1)[0].strip()
    return f"{clipped}..." if clipped else f"{compact[: max_length - 3]}..."


def count_words(text: str) -> int:
    """Count whitespace-delimited words in text."""
    return len(text.split()) if text and text.strip() else 0
