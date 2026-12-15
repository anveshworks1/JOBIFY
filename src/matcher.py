"""Transparent skill matching, classification, and scoring engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import pandas as pd

from src.skill_extractor import (
    INFERRED_SKILL_RELATIONS,
    SKILL_TAXONOMY,
    ExtractedSkill,
    SkillDefinition,
    extract_phrase_evidence,
    extract_skills,
    find_related_term_in_text,
    get_taxonomy_map,
)
from src.vector_store import build_index, is_substantive_chunk, retrieve

# Minimum cosine similarity required alongside a relation-map match to mark a skill Inferred.
RETRIEVAL_SIMILARITY_THRESHOLD = 0.80

SkillStatus = Literal["Explicit", "Inferred", "Missing"]


@dataclass(frozen=True)
class SkillMatchItem:
    """Single job-requirement skill evaluation against the candidate resume."""

    skill: str
    category: str
    status: SkillStatus
    weight_earned: float
    matched_terms: list[str] = field(default_factory=list)
    inferred_via: list[str] = field(default_factory=list)
    evidence_snippets: list[str] = field(default_factory=list)
    jd_evidence_snippets: list[str] = field(default_factory=list)
    retrieved_chunk: str = ""


@dataclass(frozen=True)
class MatchReport:
    """Complete, transparent comparison between a resume and a job description."""

    jd_skills_count: int
    resume_skills_count: int
    explicit_count: int
    inferred_count: int
    missing_count: int
    exact_match_pct: float
    overall_match_pct: float
    explicit_weight: float
    inferred_weight: float
    items: list[SkillMatchItem]
    bonus_resume_skills: list[ExtractedSkill]
    details_df: pd.DataFrame
    category_summary_df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _build_details_dataframe(items: list[SkillMatchItem]) -> pd.DataFrame:
    """Create a structured Pandas DataFrame for the skill-match matrix."""
    columns = [
        "Skill",
        "Category",
        "Status",
        "Score Contribution",
        "Matched / Supporting Evidence",
        "Primary Resume Snippet",
        "JD Context",
        "retrieved_chunk",
    ]
    if not items:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    for item in items:
        if item.status == "Explicit":
            support = ", ".join(item.matched_terms)
            primary_snippet = item.evidence_snippets[0] if item.evidence_snippets else ""
        elif item.status == "Inferred":
            support = f"Inferred via: {', '.join(item.inferred_via)}"
            primary_snippet = item.evidence_snippets[0] if item.evidence_snippets else ""
        else:
            support = "No direct or inferred evidence found"
            primary_snippet = "Not found in resume"

        jd_context = item.jd_evidence_snippets[0] if item.jd_evidence_snippets else ""
        rows.append(
            {
                "Skill": item.skill,
                "Category": item.category,
                "Status": item.status,
                "Score Contribution": round(item.weight_earned * 100, 1),
                "Matched / Supporting Evidence": support,
                "Primary Resume Snippet": primary_snippet,
                "JD Context": jd_context,
                "retrieved_chunk": item.retrieved_chunk,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def _build_category_summary_dataframe(items: list[SkillMatchItem]) -> pd.DataFrame:
    """Aggregate JD skill classifications by category for dashboard charts."""
    columns = ["Category", "Explicit", "Inferred", "Missing", "Total"]
    if not items:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, object]] = []
    categories = sorted({item.category for item in items})
    for category in categories:
        cat_items = [item for item in items if item.category == category]
        explicit = sum(1 for item in cat_items if item.status == "Explicit")
        inferred = sum(1 for item in cat_items if item.status == "Inferred")
        missing = sum(1 for item in cat_items if item.status == "Missing")
        records.append(
            {
                "Category": category,
                "Explicit": explicit,
                "Inferred": inferred,
                "Missing": missing,
                "Total": len(cat_items),
            }
        )

    df = pd.DataFrame(records, columns=columns)
    return df.sort_values(by=["Total", "Category"], ascending=[False, True]).reset_index(drop=True)


def match_resume_to_jd(
    resume_text: str,
    jd_text: str,
    explicit_weight: float = 1.0,
    inferred_weight: float = 0.7,
    taxonomy: Sequence[SkillDefinition] = SKILL_TAXONOMY,
) -> MatchReport:
    """Compare extracted resume skills against job description requirements.

    Classification rules:
    - Explicit: Skill (or its alias) appears directly in the resume text.
    - Inferred: Skill is absent verbatim, but related prerequisite/ecosystem skills
      defined in the taxonomy are present in the resume text.
    - Missing: Neither direct nor inferred evidence exists in the resume.
    """
    if not 0.0 <= inferred_weight <= explicit_weight:
        raise ValueError("inferred_weight must be between 0.0 and explicit_weight.")

    taxonomy_map = get_taxonomy_map(taxonomy)
    jd_skills = extract_skills(jd_text, taxonomy=taxonomy)
    resume_skills = extract_skills(resume_text, taxonomy=taxonomy)
    resume_map = {skill.name: skill for skill in resume_skills}

    warnings: list[str] = []
    if not jd_skills:
        warnings.append(
            "No recognized skills from the taxonomy were detected in the Job Description. "
            "Try pasting a more detailed technical or role-specific job description."
        )
    if not resume_skills:
        warnings.append(
            "No recognized skills from the taxonomy were detected in the extracted resume text."
        )

    # Ensure a ChromaDB resume index exists (reuses cached collection when resume is unchanged).
    index_info: dict[str, object] | None = None
    if resume_text.strip():
        try:
            index_info = build_index(resume_text)
        except Exception:
            index_info = None

    items: list[SkillMatchItem] = []
    for jd_skill in jd_skills:
        if jd_skill.name in resume_map:
            res_skill = resume_map[jd_skill.name]
            items.append(
                SkillMatchItem(
                    skill=jd_skill.name,
                    category=jd_skill.category,
                    status="Explicit",
                    weight_earned=explicit_weight,
                    matched_terms=res_skill.matched_terms,
                    evidence_snippets=res_skill.evidence_snippets,
                    jd_evidence_snippets=jd_skill.evidence_snippets,
                )
            )
            continue

        skill_def = taxonomy_map.get(jd_skill.name)
        inferred_via: list[str] = []
        inferred_snippets: list[str] = []
        seen_snippets: set[str] = set()
        retrieved_chunk_text = ""
        retrieval_failed = False

        if skill_def:
            # 1. Infer from same-family canonical prerequisite skills explicitly found in the resume.
            for src_name in skill_def.inferred_from:
                if src_name not in resume_map:
                    continue
                inferred_via.append(src_name)
                evidence_line = f'Inferred: resume mentions "{src_name}" -> {jd_skill.name}'
                if evidence_line not in seen_snippets:
                    seen_snippets.add(evidence_line)
                    inferred_snippets.append(evidence_line)
                for snippet in resume_map[src_name].evidence_snippets:
                    if snippet not in seen_snippets and len(inferred_snippets) < 3:
                        seen_snippets.add(snippet)
                        inferred_snippets.append(snippet)

        # 2. Query ChromaDB with the skill name and aliases for semantic evidence.
        query_terms = [jd_skill.name]
        if skill_def and skill_def.aliases:
            query_terms.extend(skill_def.aliases[:6])
        retrieval_query = " ".join(query_terms)

        try:
            raw_chunks = retrieve(retrieval_query, k=3)
            # Reject section headings and short fragments (< 8 words) before classification.
            substantive_chunks = [
                hit for hit in raw_chunks if is_substantive_chunk(str(hit.get("text", "")))
            ]
            if substantive_chunks:
                retrieved_chunk_text = str(substantive_chunks[0].get("text", "")).strip()
                for hit in substantive_chunks:
                    chunk_text = str(hit.get("text", "")).strip()
                    score = float(hit.get("score", 0.0))
                    if score < RETRIEVAL_SIMILARITY_THRESHOLD:
                        continue
                    related_term = find_related_term_in_text(jd_skill.name, chunk_text)
                    if not related_term:
                        continue
                    # Both high similarity AND a relation-map match are required to infer.
                    if related_term not in inferred_via:
                        inferred_via.append(related_term)
                    evidence_line = f'Inferred: resume mentions "{related_term}" -> {jd_skill.name}'
                    if evidence_line not in seen_snippets:
                        seen_snippets.add(evidence_line)
                        inferred_snippets.append(evidence_line)
                    if chunk_text not in seen_snippets and len(inferred_snippets) < 3:
                        seen_snippets.add(chunk_text)
                        inferred_snippets.append(chunk_text)
                    retrieved_chunk_text = chunk_text
                    break
        except Exception:
            retrieval_failed = True

        # 3. Offline / retrieval-error fallback using the relation map on substantive resume lines.
        using_hash_fallback = bool(index_info and index_info.get("embedding_model") == "local-hash-offline")
        if (retrieval_failed or not index_info or using_hash_fallback) and not inferred_via:
            relation_terms = list(INFERRED_SKILL_RELATIONS.get(jd_skill.name, ()))
            if skill_def and skill_def.inferred_phrases:
                for phrase in skill_def.inferred_phrases:
                    if phrase not in relation_terms:
                        relation_terms.append(phrase)
            for matched_phrase, snippet in extract_phrase_evidence(resume_text, relation_terms):
                if not is_substantive_chunk(snippet):
                    continue
                if matched_phrase not in inferred_via:
                    inferred_via.append(matched_phrase)
                evidence_line = f'Inferred: resume mentions "{matched_phrase}" -> {jd_skill.name}'
                if evidence_line not in seen_snippets:
                    seen_snippets.add(evidence_line)
                    inferred_snippets.append(evidence_line)
                if snippet not in seen_snippets and len(inferred_snippets) < 3:
                    seen_snippets.add(snippet)
                    inferred_snippets.append(snippet)

        if inferred_via:
            items.append(
                SkillMatchItem(
                    skill=jd_skill.name,
                    category=jd_skill.category,
                    status="Inferred",
                    weight_earned=inferred_weight,
                    inferred_via=inferred_via,
                    evidence_snippets=inferred_snippets,
                    jd_evidence_snippets=jd_skill.evidence_snippets,
                    retrieved_chunk=retrieved_chunk_text or (inferred_snippets[0] if inferred_snippets else ""),
                )
            )
        else:
            items.append(
                SkillMatchItem(
                    skill=jd_skill.name,
                    category=jd_skill.category,
                    status="Missing",
                    weight_earned=0.0,
                    jd_evidence_snippets=jd_skill.evidence_snippets,
                    retrieved_chunk=retrieved_chunk_text,
                )
            )

    # Sort deterministically: Explicit -> Inferred -> Missing, then alphabetically.
    status_order = {"Explicit": 0, "Inferred": 1, "Missing": 2}
    items.sort(key=lambda item: (status_order[item.status], item.skill.lower()))

    jd_skill_names = {s.name for s in jd_skills}
    bonus_resume_skills = [s for s in resume_skills if s.name not in jd_skill_names]

    jd_count = len(items)
    explicit_count = sum(1 for item in items if item.status == "Explicit")
    inferred_count = sum(1 for item in items if item.status == "Inferred")
    missing_count = sum(1 for item in items if item.status == "Missing")

    if jd_count > 0:
        exact_match_pct = round((explicit_count / jd_count) * 100, 1)
        weighted_points = explicit_count * explicit_weight + inferred_count * inferred_weight
        max_points = jd_count * explicit_weight
        overall_match_pct = round((weighted_points / max_points) * 100, 1)
    else:
        exact_match_pct = 0.0
        overall_match_pct = 0.0

    return MatchReport(
        jd_skills_count=jd_count,
        resume_skills_count=len(resume_skills),
        explicit_count=explicit_count,
        inferred_count=inferred_count,
        missing_count=missing_count,
        exact_match_pct=exact_match_pct,
        overall_match_pct=overall_match_pct,
        explicit_weight=explicit_weight,
        inferred_weight=inferred_weight,
        items=items,
        bonus_resume_skills=bonus_resume_skills,
        details_df=_build_details_dataframe(items),
        category_summary_df=_build_category_summary_dataframe(items),
        warnings=warnings,
    )
