"""Multi-job comparison engine reusing Phase 1 match_resume_to_jd."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import pandas as pd

from src.matcher import MatchReport, match_resume_to_jd


@dataclass(frozen=True)
class JobTargetInput:
    """User-supplied job description entry for multi-role comparison."""

    title: str
    jd_text: str


@dataclass(frozen=True)
class JobComparisonEntry:
    """Evaluated match report and summary lists for one target role."""

    rank: int
    title: str
    report: MatchReport
    explicit_skills: list[str]
    inferred_skills: list[str]
    missing_skills: list[str]


@dataclass(frozen=True)
class MultiJobComparisonResult:
    """Ranked comparison across multiple target job descriptions."""

    entries: list[JobComparisonEntry]
    comparison_df: pd.DataFrame
    best_fit_role: str | None
    common_missing_skills: list[str]
    warnings: list[str] = field(default_factory=list)


def compare_resume_across_jobs(
    resume_text: str,
    jobs: Sequence[JobTargetInput],
    explicit_weight: float = 1.0,
    inferred_weight: float = 0.7,
) -> MultiJobComparisonResult:
    """Evaluate one resume against multiple job descriptions and rank fit."""
    valid_jobs = [
        JobTargetInput(
            title=job.title.strip() or f"Job {idx + 1}",
            jd_text=job.jd_text.strip(),
        )
        for idx, job in enumerate(jobs)
        if job.jd_text and job.jd_text.strip()
    ]

    warnings: list[str] = []
    if not resume_text or not resume_text.strip():
        warnings.append("Resume text is empty; please upload a readable PDF resume first.")
        return MultiJobComparisonResult(
            entries=[],
            comparison_df=pd.DataFrame(),
            best_fit_role=None,
            common_missing_skills=[],
            warnings=warnings,
        )

    if not valid_jobs:
        warnings.append("Please provide at least one non-empty job description to compare.")
        return MultiJobComparisonResult(
            entries=[],
            comparison_df=pd.DataFrame(),
            best_fit_role=None,
            common_missing_skills=[],
            warnings=warnings,
        )

    if len(valid_jobs) == 1:
        warnings.append("Only 1 job description provided. Add a second job to compare roles side by side.")

    raw_results: list[tuple[str, MatchReport]] = []
    for job in valid_jobs:
        report = match_resume_to_jd(
            resume_text=resume_text,
            jd_text=job.jd_text,
            explicit_weight=explicit_weight,
            inferred_weight=inferred_weight,
        )
        raw_results.append((job.title, report))

    raw_results.sort(
        key=lambda pair: (
            -pair[1].overall_match_pct,
            -pair[1].exact_match_pct,
            pair[0].lower(),
        )
    )

    entries: list[JobComparisonEntry] = []
    missing_counter: Counter[str] = Counter()
    rows: list[dict[str, object]] = []

    for rank, (title, report) in enumerate(raw_results, start=1):
        explicit_skills = [i.skill for i in report.items if i.status == "Explicit"]
        inferred_skills = [i.skill for i in report.items if i.status == "Inferred"]
        missing_skills = [i.skill for i in report.items if i.status == "Missing"]
        for skill_name in missing_skills:
            missing_counter[skill_name] += 1

        entries.append(
            JobComparisonEntry(
                rank=rank,
                title=title,
                report=report,
                explicit_skills=explicit_skills,
                inferred_skills=inferred_skills,
                missing_skills=missing_skills,
            )
        )
        rows.append(
            {
                "Rank": rank,
                "Target Role": title,
                "Overall Match (%)": report.overall_match_pct,
                "Exact Match (%)": report.exact_match_pct,
                "Explicit": report.explicit_count,
                "Inferred": report.inferred_count,
                "Missing": report.missing_count,
                "Total JD Skills": report.jd_skills_count,
                "Missing Skills": ", ".join(missing_skills) if missing_skills else "None",
            }
        )

    common_missing = [
        skill for skill, count in missing_counter.most_common() if count >= 2
    ]

    comparison_df = pd.DataFrame(rows)
    best_fit = entries[0].title if entries else None

    return MultiJobComparisonResult(
        entries=entries,
        comparison_df=comparison_df,
        best_fit_role=best_fit,
        common_missing_skills=common_missing,
        warnings=warnings,
    )
