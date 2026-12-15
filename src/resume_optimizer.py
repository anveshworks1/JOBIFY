"""Grounded ATS resume optimizer, formatting auditor, and before/after score engine."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from src.bullet_rewriter import (
    _contains_unverified_numbers,
    _contains_unverified_skills,
    rewrite_resume_bullet,
)
from src.llm_client import invoke_structured_gemini
from src.matcher import MatchReport, match_resume_to_jd
from src.resume_improver import ResumeImprovement, analyze_resume_improvements
from src.resume_parser import (
    ResumeExperienceEntry,
    ResumeProjectEntry,
    StructuredResume,
    render_structured_resume_text,
)
from src.skill_extractor import extract_skills

_WEAK_PHRASE_RE = re.compile(
    r"^(?:worked\s+on|helped\s+with|responsible\s+for|assisted\s+in|did|made|involved\s+in)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:I|my|me|myself|we|our)\b")
_OBJECTIVE_CLICHE_RE = re.compile(
    r"\b(?:challenging\s+position|growth[-\s]+oriented\s+organization|utilize\s+my\s+skills|"
    r"hardworking\s+individual|team\s+player\s+seeking)\b",
    re.IGNORECASE,
)
_METRIC_BRACKET_RE = re.compile(r"\s*\[add verified metric\]", re.IGNORECASE)


@dataclass(frozen=True)
class ATSScoreSnapshot:
    """Transparent estimated ATS readiness breakdown for one resume version."""

    ats_score: float
    keyword_match_pct: float
    section_completeness_pct: float
    formatting_score: float
    completed_sections: list[str]
    missing_sections: list[str]
    explicit_keywords: list[str]
    inferred_keywords: list[str]
    missing_keywords: list[str]


@dataclass(frozen=True)
class ATSOptimizationResult:
    """Complete optimization bundle comparing original vs. ATS-ready resume versions."""

    optimized_resume: StructuredResume
    original_text: str
    optimized_text: str
    original_score: ATSScoreSnapshot
    optimized_score: ATSScoreSnapshot
    original_match_report: MatchReport
    optimized_match_report: MatchReport
    added_relevant_keywords: list[str]
    missing_keywords: list[str]
    weak_content_findings: list[str]
    formatting_improvements: list[str]
    section_improvements: list[ResumeImprovement]
    bullet_changes: list[tuple[str, str]]
    summary_before: str
    summary_after: str
    mode: Literal["gemini", "offline"]
    fallback_reason: str | None = None
    score_disclaimer: str = (
        "Estimated ATS readiness score combining JD keyword match (60%), section completeness (25%), "
        "and formatting compatibility (15%). It is an estimate, not a guarantee of ATS shortlisting."
    )


class _GeminiSummaryOutput(BaseModel):
    summary: str = Field(min_length=30, max_length=650)


def _evaluate_section_completeness(resume: StructuredResume) -> tuple[list[str], list[str], float]:
    """Compute core ATS section presence (Contact, Summary, Skills, Experience/Projects, Education)."""
    checks: list[tuple[str, bool]] = [
        ("Contact Info", bool(resume.full_name.strip() and (resume.email.strip() or resume.phone.strip()))),
        ("Summary", bool(resume.summary.strip())),
        ("Skills", bool([s for s in resume.skills if s.strip()])),
        ("Experience / Projects", bool(resume.experience or resume.projects)),
        ("Education", bool([e for e in resume.education if e.strip()])),
    ]
    completed = [name for name, ok in checks if ok]
    missing = [name for name, ok in checks if not ok]
    pct = round((len(completed) / len(checks)) * 100.0, 1)
    return completed, missing, pct


def compute_ats_score_snapshot(
    resume_text: str,
    structured_resume: StructuredResume,
    jd_text: str,
    formatting_issues: list[str] | None = None,
    match_report: MatchReport | None = None,
) -> tuple[ATSScoreSnapshot, MatchReport]:
    """Calculate a transparent, deterministic ATS score estimate for a resume & JD."""
    report = match_report or match_resume_to_jd(resume_text=resume_text, jd_text=jd_text)
    completed, missing_secs, section_pct = _evaluate_section_completeness(structured_resume)

    issues = formatting_issues or []
    formatting_score = max(40.0, 100.0 - (len(issues) * 15.0))
    # Weighted estimate: 60% JD keyword alignment + 25% section completeness + 15% clean formatting.
    keyword_pct = report.overall_match_pct if report.jd_skills_count > 0 else section_pct
    ats_score = round((keyword_pct * 0.60) + (section_pct * 0.25) + (formatting_score * 0.15), 1)

    snapshot = ATSScoreSnapshot(
        ats_score=min(100.0, max(0.0, ats_score)),
        keyword_match_pct=round(report.overall_match_pct, 1),
        section_completeness_pct=section_pct,
        formatting_score=round(formatting_score, 1),
        completed_sections=completed,
        missing_sections=missing_secs,
        explicit_keywords=[i.skill for i in report.items if i.status == "Explicit"],
        inferred_keywords=[i.skill for i in report.items if i.status == "Inferred"],
        missing_keywords=[i.skill for i in report.items if i.status == "Missing"],
    )
    return snapshot, report


def _detect_weak_content(resume: StructuredResume, raw_text: str) -> list[str]:
    """Identify passive openers, first-person pronouns, clichés, or sparse bullets."""
    findings: list[str] = []
    if not resume.summary.strip():
        findings.append("Missing Professional Summary: adding a grounded 2–3 line summary clarifies role fit.")
    elif _OBJECTIVE_CLICHE_RE.search(resume.summary):
        findings.append(
            "Generic objective phrasing detected in Summary (e.g. 'challenging position'); replace with verified skills and domain focus."
        )

    all_bullets = [
        b.strip()
        for entry in resume.experience
        for b in entry.bullets
        if b.strip()
    ] + [
        b.strip()
        for proj in resume.projects
        for b in proj.bullets
        if b.strip()
    ]

    weak_bullets = [b for b in all_bullets if _WEAK_PHRASE_RE.match(b)]
    if weak_bullets:
        findings.append(
            f"Found {len(weak_bullets)} bullet(s) opening with passive phrases ('Worked on', 'Responsible for'); rewritten with action verbs."
        )

    short_bullets = [b for b in all_bullets if len(b.split()) < 6]
    if short_bullets:
        findings.append(
            f"{len(short_bullets)} bullet(s) are very brief (under 6 words); consider adding concrete context or tools used."
        )

    if _FIRST_PERSON_RE.search(raw_text):
        findings.append(
            "First-person pronouns ('I', 'my', 'we') detected; standard ATS resumes omit personal pronouns."
        )

    return findings


def _build_offline_summary(
    resume: StructuredResume,
    jd_text: str,
    jd_explicit: list[str],
) -> str:
    """Create a grounded 2-sentence professional summary strictly from verified resume content."""
    role_focus = resume.target_role.strip() or (
        "Software & Technical Candidate" if resume.projects or resume.skills else "Candidate"
    )
    # Prioritize verified skills that also match the JD, then other verified resume skills.
    jd_lower = {s.lower() for s in jd_explicit}
    prioritized = [s for s in resume.skills if s.lower() in jd_lower]
    remaining = [s for s in resume.skills if s.lower() not in jd_lower]
    top_skills = (prioritized + remaining)[:6]

    exp_count = len(resume.experience)
    proj_count = len(resume.projects)
    background_parts: list[str] = []
    if exp_count:
        background_parts.append(f"{exp_count} documented work/internship role(s)")
    if proj_count:
        background_parts.append(f"{proj_count} technical project(s)")
    bg_phrase = " and ".join(background_parts) if background_parts else "documented academic and technical background"

    edu_snippet = resume.education[0].split(",")[0].strip() if resume.education else ""
    first_sentence = f"{role_focus}"
    if edu_snippet and edu_snippet.lower() not in role_focus.lower():
        first_sentence += f" ({edu_snippet})"
    first_sentence += f" with {bg_phrase}."

    if top_skills:
        second_sentence = f"Core verified capabilities include {', '.join(top_skills)}."
    else:
        second_sentence = "Focused on applying verified engineering and problem-solving experience cleanly."

    # Keep any verified existing summary details if concise and non-cliché.
    existing = resume.summary.strip()
    if existing and not _OBJECTIVE_CLICHE_RE.search(existing) and len(existing.split()) >= 12:
        cleaned_existing = _FIRST_PERSON_RE.sub("", existing).strip()
        if top_skills and not any(s.lower() in cleaned_existing.lower() for s in top_skills[:2]):
            return f"{cleaned_existing.rstrip('.')} Core skills include {', '.join(top_skills[:5])}."
        return cleaned_existing

    return f"{first_sentence} {second_sentence}".strip()


def _optimize_summary_with_gemini_or_offline(
    resume: StructuredResume,
    raw_text: str,
    jd_text: str,
    jd_explicit: list[str],
    use_gemini: bool,
) -> tuple[str, Literal["gemini", "offline"], str | None]:
    """Generate a grounded summary with Gemini AI when enabled, falling back deterministically."""
    offline_summary = _build_offline_summary(resume, jd_text, jd_explicit)
    if not use_gemini:
        return offline_summary, "offline", None

    system_prompt = (
        "You are an ethical ATS resume editor. Write a crisp 2-3 sentence Professional Summary "
        "using ONLY facts explicitly present in the candidate's resume.\n"
        "STRICT RULES:\n"
        "1. NEVER invent years of experience, job titles, companies, metrics, percentages, or degrees.\n"
        "2. NEVER mention any technical skill not already verified in the candidate's resume.\n"
        "3. Omit first-person pronouns ('I', 'my', 'me')."
    )
    user_prompt = (
        f"Candidate Verified Role/Header: {resume.target_role or 'Candidate'}\n"
        f"Verified Skills: {', '.join(resume.skills)}\n"
        f"Existing Summary: {resume.summary or 'None provided'}\n"
        f"Resume Content:\n{raw_text[:3000]}\n\n"
        f"Target Job Description:\n{jd_text[:1800]}"
    )
    llm_res = invoke_structured_gemini(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=_GeminiSummaryOutput,
        temperature=0.2,
    )
    if llm_res.used_gemini and isinstance(llm_res.data, _GeminiSummaryOutput):
        candidate = llm_res.data.summary.strip()
        if (
            candidate
            and not _contains_unverified_numbers(raw_text, candidate)
            and not _contains_unverified_skills(raw_text, candidate, resume_text=raw_text)
        ):
            return candidate, "gemini", None
        return (
            offline_summary,
            "offline",
            "Gemini summary introduced unverified terms or metrics; switched cleanly to grounded offline summary.",
        )

    return offline_summary, "offline", llm_res.fallback_reason


def _rewrite_bullet_for_export(
    bullet: str,
    jd_text: str,
    use_gemini: bool,
    resume_text: str,
) -> tuple[str, Literal["gemini", "offline"], str | None]:
    """Rewrite a bullet via existing bullet_rewriter while removing placeholder tags for export."""
    clean_orig = bullet.strip()
    if not clean_orig:
        return clean_orig, "offline", None
    res = rewrite_resume_bullet(
        bullet_text=clean_orig,
        jd_text=jd_text,
        use_gemini=use_gemini,
        resume_text=resume_text,
    )
    # Pick Action-First alternative (index 0) and strip placeholder bracket for clean PDF/DOCX export.
    chosen = res.alternatives[0].rewritten_text if res.alternatives else clean_orig
    chosen = _METRIC_BRACKET_RE.sub("", chosen).strip()
    if chosen and not chosen.endswith((".", "!", "?")):
        chosen += "."
    return chosen or clean_orig, res.mode, res.fallback_reason


def optimize_resume_for_jd(
    structured_resume: StructuredResume,
    original_raw_text: str,
    jd_text: str,
    formatting_issues: list[str] | None = None,
    use_gemini: bool = False,
) -> ATSOptimizationResult:
    """Optimize resume summary, skill alignment, and bullets without fabricating facts."""
    base_text = original_raw_text.strip() or render_structured_resume_text(structured_resume)
    orig_snapshot, orig_report = compute_ats_score_snapshot(
        resume_text=base_text,
        structured_resume=structured_resume,
        jd_text=jd_text,
        formatting_issues=formatting_issues,
    )

    optimized = copy.deepcopy(structured_resume)

    # 1. Surface only verified skills already supported by resume context (explicit or inferred in original resume).
    existing_lower = {s.lower() for s in optimized.skills}
    added_relevant_keywords: list[str] = []

    # Skills detected in resume text that weren't listed neatly in Skills yet, plus grounded JD inferred skills
    resume_detected = [s.name for s in extract_skills(base_text)]
    for skill in resume_detected:
        if skill.lower() not in existing_lower:
            optimized.skills.append(skill)
            existing_lower.add(skill.lower())
            if any(i.skill.lower() == skill.lower() for i in orig_report.items):
                added_relevant_keywords.append(skill)

    # Note: Inferred JD skills supported by verified relation-map context can be surfaced only when
    # grounded in existing resume work; missing JD skills are NEVER added automatically.
    for item in orig_report.items:
        if item.status == "Inferred" and item.skill.lower() not in existing_lower:
            optimized.skills.append(item.skill)
            existing_lower.add(item.skill.lower())
            added_relevant_keywords.append(item.skill)

    # Order Skills so JD-matching skills appear first for fast recruiter/ATS scan.
    jd_skill_order = {item.skill.lower(): idx for idx, item in enumerate(orig_report.items)}
    optimized.skills.sort(key=lambda s: (0 if s.lower() in jd_skill_order else 1, jd_skill_order.get(s.lower(), 999)))

    # 2. Improve Professional Summary
    summary_before = structured_resume.summary.strip()
    summary_after, summary_mode, summary_fallback = _optimize_summary_with_gemini_or_offline(
        resume=optimized,
        raw_text=base_text,
        jd_text=jd_text,
        jd_explicit=orig_snapshot.explicit_keywords,
        use_gemini=use_gemini,
    )
    optimized.summary = summary_after

    # 3. Rewrite Experience and Project bullets using strong action verbs (capped Gemini calls cleanly).
    bullet_changes: list[tuple[str, str]] = []
    modes_used: list[Literal["gemini", "offline"]] = [summary_mode]
    fallback_reasons: list[str] = [summary_fallback] if summary_fallback else []

    new_exp: list[ResumeExperienceEntry] = []
    for entry in optimized.experience:
        updated_bullets: list[str] = []
        for bullet in entry.bullets:
            rewritten, b_mode, b_fallback = _rewrite_bullet_for_export(
                bullet=bullet,
                jd_text=jd_text,
                use_gemini=use_gemini,
                resume_text=base_text,
            )
            modes_used.append(b_mode)
            if b_fallback and b_fallback not in fallback_reasons:
                fallback_reasons.append(b_fallback)
            if rewritten != bullet.strip():
                bullet_changes.append((bullet.strip(), rewritten))
            updated_bullets.append(rewritten)
        new_exp.append(
            ResumeExperienceEntry(
                role=entry.role,
                organization=entry.organization,
                period=entry.period,
                bullets=updated_bullets,
            )
        )
    optimized.experience = new_exp

    new_projects: list[ResumeProjectEntry] = []
    for proj in optimized.projects:
        updated_bullets = []
        for bullet in proj.bullets:
            rewritten, b_mode, b_fallback = _rewrite_bullet_for_export(
                bullet=bullet,
                jd_text=jd_text,
                use_gemini=use_gemini,
                resume_text=base_text,
            )
            modes_used.append(b_mode)
            if b_fallback and b_fallback not in fallback_reasons:
                fallback_reasons.append(b_fallback)
            if rewritten != bullet.strip():
                bullet_changes.append((bullet.strip(), rewritten))
            updated_bullets.append(rewritten)
        new_projects.append(
            ResumeProjectEntry(
                name=proj.name,
                technologies=proj.technologies,
                bullets=updated_bullets,
            )
        )
    optimized.projects = new_projects

    # 4. Formatting improvements applied by generating clean single-column templates
    formatting_improvements: list[str] = list(formatting_issues or [])
    formatting_improvements.extend(
        [
            "Converted resume into a clean single-column hierarchy with standard ATS section headings.",
            "Standardized fonts and plain ASCII bullet lists so legacy and modern ATS parsers extract lines reliably.",
        ]
    )

    weak_findings = _detect_weak_content(structured_resume, base_text)
    section_diag = analyze_resume_improvements(
        resume_text=base_text,
        jd_text=jd_text,
        report=orig_report,
        use_gemini=use_gemini,
    )
    if section_diag.fallback_reason and section_diag.fallback_reason not in fallback_reasons:
        fallback_reasons.append(section_diag.fallback_reason)

    optimized_text = render_structured_resume_text(optimized)
    # Optimized resume outputs clean single-column ATS templates, resolving layout formatting penalties.
    opt_snapshot, opt_report = compute_ats_score_snapshot(
        resume_text=optimized_text,
        structured_resume=optimized,
        jd_text=jd_text,
        formatting_issues=[],
    )

    final_mode: Literal["gemini", "offline"] = (
        "gemini" if ("gemini" in modes_used or section_diag.mode == "gemini") else "offline"
    )
    final_fallback = fallback_reasons[0] if (final_mode == "offline" and fallback_reasons) else None

    return ATSOptimizationResult(
        optimized_resume=optimized,
        original_text=base_text,
        optimized_text=optimized_text,
        original_score=orig_snapshot,
        optimized_score=opt_snapshot,
        original_match_report=orig_report,
        optimized_match_report=opt_report,
        added_relevant_keywords=added_relevant_keywords,
        missing_keywords=opt_snapshot.missing_keywords,
        weak_content_findings=weak_findings,
        formatting_improvements=formatting_improvements,
        section_improvements=section_diag.improvements,
        bullet_changes=bullet_changes,
        summary_before=summary_before,
        summary_after=summary_after,
        mode=final_mode,
        fallback_reason=final_fallback,
    )
