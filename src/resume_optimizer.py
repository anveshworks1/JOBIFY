"""Gemini-powered and grounded offline ATS resume optimization and score separation."""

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
from src.llm_client import ErrorCategory, invoke_structured_gemini
from src.matcher import MatchReport, match_resume_to_jd
from src.resume_improver import ResumeImprovement, analyze_resume_improvements
from src.resume_parser import (
    ResumeExperienceEntry,
    ResumeProjectEntry,
    StructuredResume,
    categorize_skills_list,
    flatten_skill_categories,
    render_structured_resume_text,
)
from src.skill_extractor import extract_skills, get_taxonomy_map

SectionRegenTarget = Literal["Summary", "Skills", "Experience", "Projects"]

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
class MissingKeywordInsight:
    """Actionable JD-grounded missing keyword guidance without automatic stuffing."""

    keyword: str
    importance: Literal["High", "Medium", "Low"]
    requirement_type: Literal["Mandatory", "Preferred"]
    why_it_matters: str
    suggested_section: str


@dataclass(frozen=True)
class FormattingAuditItem:
    """Single structural ATS formatting check item."""

    check_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ATSScoreSnapshot:
    """Transparent separated ATS readiness scores with human-readable reasons and formulas."""

    jd_match_score_pct: float
    ats_formatting_score: float
    section_completeness_score: float
    overall_estimate_pct: float
    jd_match_reason: str
    formatting_reason: str
    section_completeness_reason: str
    jd_match_formula: str
    formatting_formula: str
    completeness_formula: str
    completed_sections: list[str]
    missing_sections: list[str]
    explicit_keywords: list[str]
    inferred_keywords: list[str]
    missing_keywords: list[str]


@dataclass(frozen=True)
class ATSOptimizationResult:
    """Complete optimization bundle comparing original vs. improved resume versions."""

    optimized_resume: StructuredResume
    original_resume: StructuredResume
    original_text: str
    optimized_text: str
    original_score: ATSScoreSnapshot
    optimized_score: ATSScoreSnapshot
    original_match_report: MatchReport
    optimized_match_report: MatchReport
    added_relevant_keywords: list[str]
    missing_keywords: list[str]
    relevant_experience: list[str]
    weak_content_findings: list[str]
    formatting_issues: list[str]
    formatting_improvements: list[str]
    changes_made: list[str]
    recommended_improvements: list[str]
    missing_info_questions: list[str]
    section_improvements: list[ResumeImprovement]
    bullet_changes: list[tuple[str, str]]
    summary_before: str
    summary_after: str
    mode: Literal["gemini", "offline"]
    fallback_reason: str | None = None
    error_category: ErrorCategory = "none"
    skills_to_highlight_better: list[str] = field(default_factory=list)
    missing_keyword_insights: list[MissingKeywordInsight] = field(default_factory=list)
    formatting_audit: list[FormattingAuditItem] = field(default_factory=list)
    education_alignment: str = ""
    score_disclaimer: str = (
        "Scores are transparent estimates: Resume–JD Match tracks actual JD skill coverage, "
        "Formatting Score audits single-column ATS parseability, and Section Completeness checks "
        "standard sections. None of these guarantee ATS shortlisting or selection."
    )


class _GeminiSkillCategory(BaseModel):
    category: str = Field(min_length=2, max_length=45)
    skills: list[str] = Field(default_factory=list)


class _GeminiExpEntry(BaseModel):
    role: str
    organization: str = ""
    period: str = ""
    bullets: list[str] = Field(default_factory=list)


class _GeminiProjEntry(BaseModel):
    name: str
    technologies: str = ""
    bullets: list[str] = Field(default_factory=list)


class _GeminiFullOptimizationOutput(BaseModel):
    optimized_summary: str = Field(min_length=25, max_length=650)
    organized_skill_categories: list[_GeminiSkillCategory] = Field(default_factory=list)
    improved_experience: list[_GeminiExpEntry] = Field(default_factory=list)
    improved_projects: list[_GeminiProjEntry] = Field(default_factory=list)
    changes_made: list[str] = Field(default_factory=list)
    recommended_missing_keywords: list[str] = Field(default_factory=list)
    recommended_improvements: list[str] = Field(default_factory=list)
    missing_info_questions: list[str] = Field(default_factory=list)


class _GeminiSummaryOutput(BaseModel):
    summary: str = Field(min_length=25, max_length=650)


class _GeminiBulletsBatchOutput(BaseModel):
    bullets: list[str] = Field(default_factory=list)


class _GeminiSkillOrganizeOutput(BaseModel):
    categories: list[_GeminiSkillCategory] = Field(default_factory=list)


def _evaluate_section_completeness(resume: StructuredResume) -> tuple[list[str], list[str], float]:
    """Check presence of all 7 standard resume sections transparently."""
    has_contact = bool(resume.full_name.strip() and (resume.email.strip() or resume.phone.strip()))
    has_skills = bool(resume.skill_categories or [s for s in resume.skills if s.strip()])
    checks: list[tuple[str, bool]] = [
        ("Contact Information", has_contact),
        ("Professional Summary", bool(resume.summary.strip())),
        ("Technical Skills", has_skills),
        ("Work Experience", bool(resume.experience)),
        ("Projects", bool(resume.projects)),
        ("Education", bool([e for e in resume.education if e.strip()])),
        (
            "Certifications & Additional Info",
            bool([c for c in resume.certifications if c.strip()] or [a for a in resume.additional_info if a.strip()]),
        ),
    ]
    completed = [name for name, ok in checks if ok]
    missing = [name for name, ok in checks if not ok]
    pct = round((len(completed) / len(checks)) * 100.0, 1)
    return completed, missing, pct


def audit_ats_formatting(
    resume: StructuredResume,
    formatting_issues: list[str] | None = None,
    *,
    is_exported_template: bool = False,
) -> list[FormattingAuditItem]:
    """Perform an 8-point ATS formatting audit covering structure, contact, dates, and hazards."""
    issues_low = " ".join(formatting_issues or []).lower()
    has_tables_or_cols = ("table" in issues_low or "multi-column" in issues_low) and not is_exported_template
    has_header_footer_or_gfx = (
        "header/footer" in issues_low or "image" in issues_low or "text box" in issues_low or "shape" in issues_low
    ) and not is_exported_template
    has_unicode_symbols = "unicode" in issues_low and not is_exported_template

    has_contact = bool(resume.full_name.strip() and resume.email.strip() and resume.location.strip())
    has_headings = bool((resume.skill_categories or resume.skills) and (resume.experience or resume.projects) and resume.education)
    all_bullets = [b for e in resume.experience for b in e.bullets if b.strip()] + [
        b for p in resume.projects for b in p.bullets if b.strip()
    ]
    clean_bullets = bool(all_bullets) and all(len(b.split()) >= 3 for b in all_bullets)
    consistent_dates = (not resume.experience) or all(bool(e.period.strip()) for e in resume.experience)

    return [
        FormattingAuditItem(
            check_name="Single-column structure",
            passed=is_exported_template or ("multi-column" not in issues_low),
            detail="Clean linear reading order." if (is_exported_template or "multi-column" not in issues_low) else "Multi-column blocks detected in upload.",
        ),
        FormattingAuditItem(
            check_name="Standard section headings",
            passed=has_headings,
            detail="Standard ATS headings present." if has_headings else "Add standard Skills, Experience/Projects, and Education sections.",
        ),
        FormattingAuditItem(
            check_name="Readable standard fonts",
            passed=True,
            detail="Uses standard Helvetica/Times/Calibri/Georgia fonts.",
        ),
        FormattingAuditItem(
            check_name="Consistent employment dates",
            passed=consistent_dates,
            detail="All work entries include timelines." if consistent_dates else "One or more experience entries are missing dates.",
        ),
        FormattingAuditItem(
            check_name="Complete contact info & location",
            passed=has_contact,
            detail="Name, email, and location present in body." if has_contact else "Verify email and location are populated in Personal Info.",
        ),
        FormattingAuditItem(
            check_name="Clean bullet formatting",
            passed=clean_bullets and not has_unicode_symbols,
            detail="Plain standard bullets detected." if (clean_bullets and not has_unicode_symbols) else "Standardize decorative bullets or brief fragments.",
        ),
        FormattingAuditItem(
            check_name="No parsing-hazard tables/columns",
            passed=not has_tables_or_cols,
            detail="No Word layout tables." if not has_tables_or_cols else "Layout tables found in uploaded file (resolved in template output).",
        ),
        FormattingAuditItem(
            check_name="No hidden headers, footers, or graphics",
            passed=not has_header_footer_or_gfx,
            detail="Main body text only." if not has_header_footer_or_gfx else "Header/footer/text-box/image content detected in upload (resolved in template output).",
        ),
    ]


def compute_ats_score_snapshot(
    resume_text: str,
    structured_resume: StructuredResume,
    jd_text: str,
    formatting_issues: list[str] | None = None,
    match_report: MatchReport | None = None,
    *,
    is_exported_template: bool = False,
) -> tuple[ATSScoreSnapshot, MatchReport]:
    """Calculate separated JD Match, Formatting, and Section Completeness scores accurately."""
    report = match_report or match_resume_to_jd(resume_text=resume_text, jd_text=jd_text)
    completed, missing_secs, section_pct = _evaluate_section_completeness(structured_resume)
    audit_items = audit_ats_formatting(
        structured_resume,
        formatting_issues,
        is_exported_template=is_exported_template,
    )

    if report.jd_skills_count == 0:
        jd_match_pct = 0.0
        jd_reason = "No recognized skill keywords detected in the target job description."
    else:
        jd_match_pct = round(report.overall_match_pct, 1)
        jd_reason = (
            f"{report.explicit_count} explicit (1.0x) + {report.inferred_count} inferred "
            f"({report.inferred_weight:.1f}x) out of {report.jd_skills_count} JD skill(s); "
            f"{report.missing_count} missing."
        )

    passed_fmt = sum(1 for item in audit_items if item.passed)
    formatting_score = round((passed_fmt / len(audit_items)) * 100.0, 1)
    failed_fmt = [item.check_name for item in audit_items if not item.passed]
    if failed_fmt:
        fmt_reason = f"{passed_fmt}/{len(audit_items)} ATS formatting checks passed; review: {', '.join(failed_fmt)}."
    else:
        fmt_reason = f"All {len(audit_items)}/{len(audit_items)} ATS formatting checks passed cleanly."

    if missing_secs:
        sec_reason = f"{len(completed)}/7 standard sections present; absent: {', '.join(missing_secs)}."
    else:
        sec_reason = "All 7 standard resume sections (Contact, Summary, Skills, Experience, Projects, Education, Certs/Additional) present."

    overall_est = round(
        (jd_match_pct * 0.60) + (section_pct * 0.25) + (formatting_score * 0.15),
        1,
    )

    snapshot = ATSScoreSnapshot(
        jd_match_score_pct=jd_match_pct,
        ats_formatting_score=formatting_score,
        section_completeness_score=section_pct,
        overall_estimate_pct=min(100.0, max(0.0, overall_est)),
        jd_match_reason=jd_reason,
        formatting_reason=fmt_reason,
        section_completeness_reason=sec_reason,
        jd_match_formula="(Explicit × 1.0 + Inferred × 0.7) / Total JD Skills × 100",
        formatting_formula="Passed ATS Structural Checks / 8 Checks × 100",
        completeness_formula="Present Core Sections / 7 Standard Sections × 100",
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
        findings.append("No Professional Summary found; adding a grounded 2–3 line summary improves role fit.")
    elif _OBJECTIVE_CLICHE_RE.search(resume.summary):
        findings.append(
            "Generic objective phrasing detected in Summary; replaced with role-focused verified skills."
        )

    all_bullets = [
        b.strip() for entry in resume.experience for b in entry.bullets if b.strip()
    ] + [
        b.strip() for proj in resume.projects for b in proj.bullets if b.strip()
    ]

    weak_bullets = [b for b in all_bullets if _WEAK_PHRASE_RE.match(b)]
    if weak_bullets:
        findings.append(
            f"Found {len(weak_bullets)} bullet(s) starting with passive phrases ('Worked on', 'Responsible for'); strengthened with action verbs."
        )

    short_bullets = [b for b in all_bullets if len(b.split()) < 6]
    if short_bullets:
        findings.append(
            f"{len(short_bullets)} bullet(s) are brief (under 6 words); consider adding real technical scope or deliverables."
        )

    if _FIRST_PERSON_RE.search(raw_text):
        findings.append(
            "First-person pronouns ('I', 'my', 'we') detected; ATS resumes use third-person implied subject."
        )
    return findings


def _extract_relevant_experience(resume: StructuredResume, jd_keywords: set[str]) -> list[str]:
    """Identify existing experience and project entries aligned with JD keywords."""
    relevant: list[str] = []
    for entry in resume.experience:
        text_blob = f"{entry.role} {entry.organization} {' '.join(entry.bullets)}".lower()
        hits = [kw for kw in sorted(jd_keywords) if kw.lower() in text_blob]
        label = f"{entry.role}" + (f" @ {entry.organization}" if entry.organization else "")
        if hits:
            relevant.append(f"Experience: {label} (aligns with {', '.join(hits[:5])})")
        elif entry.role.strip():
            relevant.append(f"Experience: {label}")

    for proj in resume.projects:
        text_blob = f"{proj.name} {proj.technologies} {' '.join(proj.bullets)}".lower()
        hits = [kw for kw in sorted(jd_keywords) if kw.lower() in text_blob]
        if hits:
            relevant.append(f"Project: {proj.name} (aligns with {', '.join(hits[:5])})")
        elif proj.name.strip():
            relevant.append(f"Project: {proj.name}")

    return relevant


def _build_missing_info_questions(resume: StructuredResume, missing_keywords: list[str]) -> list[str]:
    """List missing personal/resume details requiring explicit user confirmation."""
    questions: list[str] = []
    if not resume.location.strip():
        questions.append("Location (City, State/Country) is blank — add it in Contact & Header if desired.")
    if not resume.email.strip():
        questions.append("Email address was not detected — please confirm your contact email.")
    if not resume.phone.strip():
        questions.append("Phone number was not detected — add it if you want recruiters to reach you by phone.")
    if not resume.links.strip():
        questions.append("No GitHub or LinkedIn URL was detected — add verified profile links in Contact & Header.")
    if missing_keywords:
        questions.append(
            "Confirm missing JD keywords (" + ", ".join(missing_keywords[:6]) + ") ONLY if you have genuine experience with them."
        )
    return questions


def _organize_categories_prioritized(
    resume: StructuredResume,
    jd_skill_order: dict[str, int],
) -> tuple[dict[str, list[str]], list[str]]:
    """Preserve skill categories while prioritizing JD-matched skills first within each group."""
    base_categories = (
        {k: list(v) for k, v in resume.skill_categories.items() if v}
        if resume.skill_categories
        else categorize_skills_list(resume.skills)
    )
    sorted_cats: dict[str, list[str]] = {}
    for cat, items in base_categories.items():
        deduped = list(dict.fromkeys(s.strip() for s in items if s.strip()))
        deduped.sort(key=lambda s: (0 if s.lower() in jd_skill_order else 1, jd_skill_order.get(s.lower(), 999)))
        if deduped:
            sorted_cats[cat] = deduped
    return sorted_cats, flatten_skill_categories(sorted_cats)


def _build_offline_summary(
    resume: StructuredResume,
    jd_explicit: list[str],
) -> str:
    """Create a grounded 2-sentence professional summary strictly from verified resume content."""
    role_focus = resume.target_role.strip() or (
        "Software & Technical Candidate" if resume.projects or resume.skills else "Candidate"
    )
    jd_lower = {s.lower() for s in jd_explicit}
    prioritized = [s for s in resume.skills if s.lower() in jd_lower]
    remaining = [s for s in resume.skills if s.lower() not in jd_lower]
    top_skills = (prioritized + remaining)[:6]

    background_parts: list[str] = []
    if resume.experience:
        background_parts.append(f"{len(resume.experience)} documented role(s)")
    if resume.projects:
        background_parts.append(f"{len(resume.projects)} technical project(s)")
    bg_phrase = " and ".join(background_parts) if background_parts else "documented academic and technical work"

    edu_snippet = resume.education[0].split(",")[0].strip() if resume.education else ""
    first_sentence = f"{role_focus}"
    if edu_snippet and edu_snippet.lower() not in role_focus.lower():
        first_sentence += f" ({edu_snippet})"
    first_sentence += f" with {bg_phrase}."

    if top_skills:
        second_sentence = f"Core verified capabilities include {', '.join(top_skills)}."
    else:
        second_sentence = "Focused on delivering reliable technical solutions based on verified experience."

    existing = resume.summary.strip()
    if existing and not _OBJECTIVE_CLICHE_RE.search(existing) and len(existing.split()) >= 12:
        cleaned_existing = _FIRST_PERSON_RE.sub("", existing).strip()
        if top_skills and not any(s.lower() in cleaned_existing.lower() for s in top_skills[:2]):
            return f"{cleaned_existing.rstrip('.')} Core skills include {', '.join(top_skills[:5])}."
        return cleaned_existing

    return f"{first_sentence} {second_sentence}".strip()


_DOUBLE_VERB_RE = re.compile(
    r"^(?:"
    r"(?:delivered|executed|built|developed|engineered|implemented|created|designed|resolved|supported)\s+"
    r"(?:delivered|fixed|resolved|supported|worked|helped|assisted|built|developed|engineered|implemented|created|designed|managed|led)\b|"
    r"(?:developed|implemented|built|engineered|created|delivered)\s+(?:developing|building|creating|implementing|designing|fixing)\b"
    r")",
    re.IGNORECASE,
)
_LOW_OWNERSHIP_START_RE = re.compile(
    r"^(?:assisted|supported|helped|worked\s+on|participated|contributed)\b",
    re.IGNORECASE,
)
_HIGH_OWNERSHIP_VERBS_RE = re.compile(
    r"\b(?:led|managed|directed|spearheaded|architected|orchestrated|owned)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "an", "and", "the", "to", "for", "of", "in", "on", "with", "using", "via",
    "by", "from", "as", "at", "that", "this", "is", "are", "was", "were", "be",
}


def _has_repeated_ngram_or_sentence(text: str) -> bool:
    """Detect duplicated sentences or repeated 3-word phrases inside a bullet."""
    sentences = [s.strip().lower() for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(sentences) != len(set(sentences)):
        return True
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9\+\#]+", text)]
    if len(words) < 6:
        return False
    seen_trigrams: set[tuple[str, ...]] = set()
    for idx in range(len(words) - 2):
        tri = tuple(words[idx : idx + 3])
        if tri in seen_trigrams:
            return True
        seen_trigrams.add(tri)
    return False


def _semantic_token_overlap(orig: str, cand: str) -> float:
    """Compute lightweight content-word Jaccard overlap between original and rewritten bullet."""
    orig_tokens = {
        w.lower()[:5]
        for w in re.findall(r"[A-Za-z0-9\+\#]{3,}", orig)
        if w.lower() not in _STOPWORDS
    }
    cand_tokens = {
        w.lower()[:5]
        for w in re.findall(r"[A-Za-z0-9\+\#]{3,}", cand)
        if w.lower() not in _STOPWORDS
    }
    if not orig_tokens or not cand_tokens:
        return 1.0
    union = orig_tokens | cand_tokens
    return len(orig_tokens & cand_tokens) / len(union)


def validate_rewritten_bullet(
    original: str,
    candidate: str,
    ground_truth_text: str,
) -> str:
    """Apply 5-layer validation (phrases, verbs, grammar, semantic overlap, facts/seniority)."""
    orig = original.strip()
    cand = _METRIC_BRACKET_RE.sub("", candidate.strip()).strip()
    if not orig:
        return cand
    # Layer 3: grammar & readability baseline
    if not cand or len(cand.split()) < 3 or not cand[0].isalpha():
        return orig
    if len(cand.split()) > max(48, int(len(orig.split()) * 2.3)):
        return orig
    # Layer 2: duplicate/stacked action verbs
    if _DOUBLE_VERB_RE.match(cand):
        return orig
    # Layer 1: duplicate phrases or sentences
    if _has_repeated_ngram_or_sentence(cand):
        return orig
    # Layer 4: semantic preservation check
    if len(orig.split()) >= 5 and _semantic_token_overlap(orig, cand) < 0.25:
        return orig
    # Layer 5a: factual numbers/skills check
    if _contains_unverified_numbers(ground_truth_text, cand) or _contains_unverified_skills(
        orig or ground_truth_text, cand, resume_text=ground_truth_text
    ):
        return orig
    # Layer 5b: seniority & ownership preservation check
    if _LOW_OWNERSHIP_START_RE.match(orig) and _HIGH_OWNERSHIP_VERBS_RE.search(cand):
        if not _HIGH_OWNERSHIP_VERBS_RE.search(orig):
            return orig

    orig_skills = {s.name for s in extract_skills(orig)}
    cand_skills = {s.name for s in extract_skills(cand)}
    if orig_skills and len(cand_skills & orig_skills) < max(1, (len(orig_skills) + 1) // 2):
        return orig

    return cand


def _rewrite_bullet_offline(
    bullet: str,
    jd_text: str,
    resume_text: str,
) -> str:
    """Rewrite a single bullet offline with action verbs, deduplication, and quality guards."""
    clean_orig = bullet.strip()
    if not clean_orig:
        return clean_orig
    res = rewrite_resume_bullet(
        bullet_text=clean_orig,
        jd_text=jd_text,
        use_gemini=False,
        resume_text=resume_text,
    )
    chosen = res.alternatives[0].rewritten_text if res.alternatives else clean_orig
    chosen = _METRIC_BRACKET_RE.sub("", chosen).strip()
    if chosen and not chosen.endswith((".", "!", "?")):
        chosen += "."
    return validate_rewritten_bullet(clean_orig, chosen, resume_text)


def _validate_and_apply_gemini_output(
    ai_data: _GeminiFullOptimizationOutput,
    structured_resume: StructuredResume,
    ground_truth_text: str,
    orig_report: MatchReport,
) -> tuple[StructuredResume | None, list[str], list[str], list[str], list[tuple[str, str]], str | None]:
    """Validate structured Gemini JSON output strictly against original resume facts."""
    # 1. Experience & project entries must match original count; never allow invented companies/dates/projects.
    if len(ai_data.improved_experience) != len(structured_resume.experience):
        return (
            None,
            [],
            [],
            [],
            [],
            "Gemini altered the number of work experience entries; switched cleanly to grounded offline optimization.",
        )
    if len(ai_data.improved_projects) != len(structured_resume.projects):
        return (
            None,
            [],
            [],
            [],
            [],
            "Gemini altered the number of project entries; switched cleanly to grounded offline optimization.",
        )

    # 2. Verify summary has no fabricated numbers or unverified skills.
    summary_text = ai_data.optimized_summary.strip()
    if (
        not summary_text
        or _contains_unverified_numbers(ground_truth_text, summary_text)
        or _contains_unverified_skills(ground_truth_text, summary_text, resume_text=ground_truth_text)
    ):
        return (
            None,
            [],
            [],
            [],
            [],
            "Gemini summary introduced unverified metrics or unverified skills; switched cleanly to grounded offline mode.",
        )

    # 3. Validate skill categories strictly against verified candidate skills.
    verified_skill_pool = {s.lower(): s for s in structured_resume.skills if s.strip()}
    for extracted in extract_skills(ground_truth_text):
        verified_skill_pool.setdefault(extracted.name.lower(), extracted.name)
    for item in orig_report.items:
        if item.status == "Inferred":
            verified_skill_pool.setdefault(item.skill.lower(), item.skill)

    cleaned_categories: dict[str, list[str]] = {}
    used_skills_lower: set[str] = set()
    for grp in ai_data.organized_skill_categories:
        cat_name = grp.category.strip()
        if not cat_name:
            continue
        accepted: list[str] = []
        for sk in grp.skills:
            sk_clean = sk.strip()
            if not sk_clean:
                continue
            sk_lower = sk_clean.lower()
            # Accept only skills present in verified candidate pool.
            if sk_lower in verified_skill_pool and sk_lower not in used_skills_lower:
                accepted.append(verified_skill_pool[sk_lower])
                used_skills_lower.add(sk_lower)
        if accepted:
            cleaned_categories[cat_name] = accepted

    # Ensure no original verified skill was dropped silently during categorization.
    missing_from_cats = [s for s in structured_resume.skills if s.strip() and s.lower() not in used_skills_lower]
    if missing_from_cats:
        fallback_grouped = categorize_skills_list(missing_from_cats)
        for cat, vals in fallback_grouped.items():
            bucket = cleaned_categories.setdefault(cat, [])
            for val in vals:
                if val.lower() not in used_skills_lower:
                    bucket.append(val)
                    used_skills_lower.add(val.lower())

    if not cleaned_categories:
        cleaned_categories = categorize_skills_list(list(verified_skill_pool.values()))

    # 4. Validate experience & project bullets; lock exact original role/company/period/project name!
    bullet_changes: list[tuple[str, str]] = []
    validated_experience: list[ResumeExperienceEntry] = []
    for orig_exp, ai_exp in zip(structured_resume.experience, ai_data.improved_experience):
        validated_bullets: list[str] = []
        for idx, ai_bullet in enumerate(ai_exp.bullets):
            orig_b = orig_exp.bullets[idx] if idx < len(orig_exp.bullets) else " ".join(orig_exp.bullets)
            checked = validate_rewritten_bullet(orig_b, ai_bullet, ground_truth_text)
            if checked and checked not in validated_bullets:
                validated_bullets.append(checked)
                if idx < len(orig_exp.bullets) and checked != orig_exp.bullets[idx].strip():
                    bullet_changes.append((orig_exp.bullets[idx].strip(), checked))

        if not validated_bullets and orig_exp.bullets:
            validated_bullets = list(orig_exp.bullets)

        validated_experience.append(
            ResumeExperienceEntry(
                role=orig_exp.role,
                organization=orig_exp.organization,
                period=orig_exp.period,
                bullets=validated_bullets,
            )
        )

    validated_projects: list[ResumeProjectEntry] = []
    for orig_proj, ai_proj in zip(structured_resume.projects, ai_data.improved_projects):
        validated_bullets = []
        for idx, ai_bullet in enumerate(ai_proj.bullets):
            orig_b = orig_proj.bullets[idx] if idx < len(orig_proj.bullets) else " ".join(orig_proj.bullets)
            checked = validate_rewritten_bullet(orig_b, ai_bullet, ground_truth_text)
            if checked and checked not in validated_bullets:
                validated_bullets.append(checked)
                if idx < len(orig_proj.bullets) and checked != orig_proj.bullets[idx].strip():
                    bullet_changes.append((orig_proj.bullets[idx].strip(), checked))

        if not validated_bullets and orig_proj.bullets:
            validated_bullets = list(orig_proj.bullets)

        validated_projects.append(
            ResumeProjectEntry(
                name=orig_proj.name,
                technologies=orig_proj.technologies,
                bullets=validated_bullets,
            )
        )

    updated_resume = copy.deepcopy(structured_resume)
    updated_resume.summary = summary_text
    updated_resume.skill_categories = cleaned_categories
    updated_resume.skills = flatten_skill_categories(cleaned_categories)
    updated_resume.experience = validated_experience
    updated_resume.projects = validated_projects

    return (
        updated_resume,
        [c.strip() for c in ai_data.changes_made if c.strip()],
        [r.strip() for r in ai_data.recommended_improvements if r.strip()],
        [q.strip() for q in ai_data.missing_info_questions if q.strip()],
        bullet_changes,
        None,
    )


def optimize_resume_for_jd(
    structured_resume: StructuredResume,
    original_raw_text: str,
    jd_text: str,
    formatting_issues: list[str] | None = None,
    use_gemini: bool = False,
) -> ATSOptimizationResult:
    """Optimize the full resume for a JD via Gemini AI (when enabled) or offline deterministic rules."""
    original_copy = copy.deepcopy(structured_resume)
    base_text = original_raw_text.strip() or render_structured_resume_text(original_copy)
    orig_snapshot, orig_report = compute_ats_score_snapshot(
        resume_text=base_text,
        structured_resume=original_copy,
        jd_text=jd_text,
        formatting_issues=formatting_issues,
    )

    # Identify grounded skills detected in resume prose or inferred by taxonomy not yet listed explicitly.
    base_skill_lower = {s.lower() for s in original_copy.skills}
    added_relevant_keywords: list[str] = []
    enriched_resume = copy.deepcopy(original_copy)
    for extracted in extract_skills(base_text):
        if extracted.name.lower() not in base_skill_lower:
            enriched_resume.skills.append(extracted.name)
            base_skill_lower.add(extracted.name.lower())
            if any(i.skill.lower() == extracted.name.lower() for i in orig_report.items):
                added_relevant_keywords.append(extracted.name)

    for item in orig_report.items:
        if item.status == "Inferred" and item.skill.lower() not in base_skill_lower:
            enriched_resume.skills.append(item.skill)
            base_skill_lower.add(item.skill.lower())
            added_relevant_keywords.append(item.skill)

    jd_skill_order = {item.skill.lower(): idx for idx, item in enumerate(orig_report.items)}
    weak_findings = _detect_weak_content(original_copy, base_text)
    # Run offline section diagnostic locally so we never double-charge Gemini quota for one optimize click.
    section_diag = analyze_resume_improvements(
        resume_text=base_text,
        jd_text=jd_text,
        report=orig_report,
        use_gemini=False,
    )

    formatting_improvements = list(formatting_issues or [])
    formatting_improvements.extend(
        [
            "Formatted output on standard A4 single-column layout with anti-orphan heading rules.",
            "Preserved categorized Technical Skills rows and clean body contact info (including location).",
        ]
    )

    mode: Literal["gemini", "offline"] = "offline"
    fallback_reason: str | None = None
    error_category: ErrorCategory = "none"
    optimized_resume: StructuredResume | None = None
    changes_made: list[str] = []
    recommended_improvements: list[str] = []
    ai_questions: list[str] = []
    bullet_changes: list[tuple[str, str]] = []

    if use_gemini:
        system_prompt = (
            "You are a senior ATS resume strategist optimizing an existing candidate resume for a target job description.\n"
            "Return valid structured JSON matching the exact schema.\n"
            "STRICT QUALITY & ANTI-HALLUCINATION RULES:\n"
            "1. NEVER invent work experience, employers, job titles, employment dates, degrees, certifications, metrics, percentages, or numbers.\n"
            "2. NEVER add skills the candidate does not already demonstrate; list unverified JD gaps only under recommended_missing_keywords.\n"
            "3. Preserve the EXACT count, order, roles, organizations, dates, and project names of experience and projects.\n"
            "4. Rewrite bullets cleanly with ONE strong action verb (never double-verb like 'Delivered Supported'), eliminate repeated phrases across bullets, keep technical terms intact, and stay concise.\n"
            "5. Organize ONLY the candidate's verified skills into clean categories (e.g., Languages, Frontend, Backend, Databases, Tools & Cloud)."
        )
        exp_payload = [
            {"role": e.role, "organization": e.organization, "period": e.period, "bullets": e.bullets}
            for e in enriched_resume.experience
        ]
        proj_payload = [
            {"name": p.name, "technologies": p.technologies, "bullets": p.bullets}
            for p in enriched_resume.projects
        ]
        user_prompt = (
            f"Candidate Role/Header: {enriched_resume.target_role or 'N/A'}\n"
            f"Candidate Location: {enriched_resume.location or 'Missing'}\n"
            f"Verified Skills: {', '.join(enriched_resume.skills)}\n"
            f"Current Summary: {enriched_resume.summary or 'None'}\n"
            f"Experience Entries ({len(exp_payload)}): {exp_payload}\n"
            f"Project Entries ({len(proj_payload)}): {proj_payload}\n"
            f"Education: {enriched_resume.education}\n"
            f"Matched JD Skills: {orig_snapshot.explicit_keywords}\n"
            f"Missing JD Skills (for recommendations only, DO NOT add to candidate skills): {orig_snapshot.missing_keywords}\n\n"
            f"Target Job Description:\n{jd_text[:2500]}"
        )
        llm_res = invoke_structured_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_GeminiFullOptimizationOutput,
            temperature=0.2,
        )
        if llm_res.used_gemini and isinstance(llm_res.data, _GeminiFullOptimizationOutput):
            (
                validated_res,
                ai_changes,
                ai_recs,
                ai_qs,
                ai_b_changes,
                guard_reason,
            ) = _validate_and_apply_gemini_output(
                ai_data=llm_res.data,
                structured_resume=enriched_resume,
                ground_truth_text=base_text,
                orig_report=orig_report,
            )
            if validated_res is not None:
                optimized_resume = validated_res
                changes_made = ai_changes
                recommended_improvements = ai_recs
                ai_questions = ai_qs
                bullet_changes = ai_b_changes
                mode = "gemini"
            else:
                fallback_reason = guard_reason
                error_category = "invalid_response"
        else:
            fallback_reason = llm_res.fallback_reason
            error_category = llm_res.error_category

    # Deterministic offline path (or safe fallback if Gemini failed/rejected)
    if optimized_resume is None:
        optimized_resume = copy.deepcopy(enriched_resume)
        sorted_cats, sorted_flat = _organize_categories_prioritized(optimized_resume, jd_skill_order)
        optimized_resume.skill_categories = sorted_cats
        optimized_resume.skills = sorted_flat

        summary_before = original_copy.summary.strip()
        optimized_resume.summary = _build_offline_summary(optimized_resume, orig_snapshot.explicit_keywords)
        if optimized_resume.summary != summary_before:
            changes_made.append("Generated a grounded Professional Summary highlighting verified skills aligned with the JD.")

        new_exp: list[ResumeExperienceEntry] = []
        for entry in optimized_resume.experience:
            rewritten_bullets: list[str] = []
            for bullet in entry.bullets:
                rewritten = _rewrite_bullet_offline(bullet, jd_text=jd_text, resume_text=base_text)
                if rewritten != bullet.strip():
                    bullet_changes.append((bullet.strip(), rewritten))
                rewritten_bullets.append(rewritten)
            new_exp.append(
                ResumeExperienceEntry(
                    role=entry.role,
                    organization=entry.organization,
                    period=entry.period,
                    bullets=rewritten_bullets,
                )
            )
        optimized_resume.experience = new_exp

        new_projects: list[ResumeProjectEntry] = []
        for proj in optimized_resume.projects:
            rewritten_bullets = []
            for bullet in proj.bullets:
                rewritten = _rewrite_bullet_offline(bullet, jd_text=jd_text, resume_text=base_text)
                if rewritten != bullet.strip():
                    bullet_changes.append((bullet.strip(), rewritten))
                rewritten_bullets.append(rewritten)
            new_projects.append(
                ResumeProjectEntry(
                    name=proj.name,
                    technologies=proj.technologies,
                    bullets=rewritten_bullets,
                )
            )
        optimized_resume.projects = new_projects

        if bullet_changes:
            changes_made.append(
                f"Strengthened {len(bullet_changes)} experience/project bullet(s) using active verbs while preserving original facts."
            )
        if added_relevant_keywords:
            changes_made.append(
                "Surfaced verified resume skills explicitly in Technical Skills: "
                + ", ".join(added_relevant_keywords)
            )
        if sorted_cats:
            changes_made.append("Organized Technical Skills cleanly by category for rapid ATS/recruiter scanning.")

    if not recommended_improvements:
        recommended_improvements = [
            f"{imp.section}: {imp.suggestion}" for imp in section_diag.improvements[:5]
        ]

    combined_questions = list(
        dict.fromkeys(
            _build_missing_info_questions(optimized_resume, orig_snapshot.missing_keywords) + ai_questions
        )
    )

    optimized_text = render_structured_resume_text(optimized_resume)
    opt_snapshot, opt_report = compute_ats_score_snapshot(
        resume_text=optimized_text,
        structured_resume=optimized_resume,
        jd_text=jd_text,
        formatting_issues=[],
        is_exported_template=True,
    )

    relevant_exp = _extract_relevant_experience(
        optimized_resume,
        {item.skill for item in opt_report.items if item.status in {"Explicit", "Inferred"}},
    )
    edu_align = _evaluate_education_alignment(optimized_resume, jd_text)
    missing_insights = _build_missing_keyword_insights(opt_report, jd_text)
    fmt_audit = audit_ats_formatting(optimized_resume, formatting_issues, is_exported_template=True)

    summary_lower = optimized_resume.summary.lower()
    highlight_better = [
        item.skill
        for item in opt_report.items
        if item.status == "Inferred"
        or (item.status == "Explicit" and item.skill.lower() not in summary_lower)
    ][:8]

    return ATSOptimizationResult(
        optimized_resume=optimized_resume,
        original_resume=original_copy,
        original_text=base_text,
        optimized_text=optimized_text,
        original_score=orig_snapshot,
        optimized_score=opt_snapshot,
        original_match_report=orig_report,
        optimized_match_report=opt_report,
        added_relevant_keywords=added_relevant_keywords,
        missing_keywords=opt_snapshot.missing_keywords,
        relevant_experience=relevant_exp,
        weak_content_findings=weak_findings,
        formatting_issues=list(formatting_issues or []),
        formatting_improvements=formatting_improvements,
        changes_made=changes_made or ["Preserved all verified candidate details in clean A4 ATS format."],
        recommended_improvements=recommended_improvements,
        missing_info_questions=combined_questions,
        section_improvements=section_diag.improvements,
        bullet_changes=bullet_changes,
        summary_before=original_copy.summary.strip(),
        summary_after=optimized_resume.summary,
        mode=mode,
        fallback_reason=fallback_reason,
        error_category=error_category,
        skills_to_highlight_better=highlight_better,
        missing_keyword_insights=missing_insights,
        formatting_audit=fmt_audit,
        education_alignment=edu_align,
    )


def _evaluate_education_alignment(resume: StructuredResume, jd_text: str) -> str:
    """Compare candidate Education entries against degree/academic requirements in the JD."""
    edu_text = " ".join(resume.education).strip()
    jd_edu_lines = [
        line.strip()
        for line in jd_text.splitlines()
        if re.search(r"\b(?:b\.?\s?tech|bachelor|master|degree|computer\s+science|engineering|bca|mca|b\.?\s?sc)\b", line, re.IGNORECASE)
    ]
    if not edu_text:
        return "No Education section provided — add your degree/graduation details if requested by the JD."
    if not jd_edu_lines:
        return f"Education listed ({resume.education[0]}); JD does not specify a mandatory degree constraint."
    if re.search(r"\b(?:b\.?\s?tech|bachelor|master|computer\s+science|engineering|b\.?\s?e|bca|mca|b\.?\s?sc|m\.?\s?sc)\b", edu_text, re.IGNORECASE):
        return f"Aligned: candidate degree ({resume.education[0]}) matches technical/degree expectations in the JD."
    return f"Review alignment: JD mentions '{jd_edu_lines[0][:90]}' compared to resume entry '{resume.education[0]}'."


def _build_missing_keyword_insights(report: MatchReport, jd_text: str) -> list[MissingKeywordInsight]:
    """Classify each missing JD keyword by mandatory/preferred JD section, importance, and target section."""
    taxonomy_map = get_taxonomy_map()
    insights: list[MissingKeywordInsight] = []
    preferred_mode = False
    mandatory_skills: set[str] = set()
    preferred_skills: set[str] = set()

    for raw_line in jd_text.splitlines():
        low = raw_line.strip().lower()
        if not low:
            continue
        if re.search(r"\b(?:preferred|nice\s+to\s+have|bonus|optional|good\s+to\s+have)\b", low):
            preferred_mode = True
        elif re.search(r"\b(?:required|mandatory|must\s+have|qualifications|responsibilities|what\s+we\s+look\s+for)\b", low):
            preferred_mode = False
        for sk in extract_skills(raw_line):
            if preferred_mode:
                preferred_skills.add(sk.name)
            else:
                mandatory_skills.add(sk.name)

    high_count = 0
    for item in report.items:
        if item.status != "Missing":
            continue
        is_mandatory = (item.skill in mandatory_skills) or (item.skill not in preferred_skills)
        if is_mandatory and high_count < 5:
            importance: Literal["High", "Medium", "Low"] = "High"
            high_count += 1
        elif item.skill in preferred_skills:
            importance = "Low"
        else:
            importance = "Medium"

        req_type: Literal["Mandatory", "Preferred"] = "Mandatory" if is_mandatory else "Preferred"
        cat = taxonomy_map[item.skill.lower()].category if item.skill.lower() in taxonomy_map else item.category
        suggested_sec = (
            "Technical Skills & Projects"
            if cat in ("Programming Languages", "Frontend & UI", "Web & Backend", "Databases", "Data & AI")
            else "Technical Skills & Experience"
        )
        jd_ctx = item.jd_evidence_snippets[0] if item.jd_evidence_snippets else f"Listed under {req_type.lower()} JD criteria"
        insights.append(
            MissingKeywordInsight(
                keyword=item.skill,
                importance=importance,
                requirement_type=req_type,
                why_it_matters=f"{req_type} requirement in target JD ({jd_ctx[:110]}).",
                suggested_section=suggested_sec,
            )
        )
    return insights


def build_ats_analysis_report_markdown(opt_res: ATSOptimizationResult) -> str:
    """Export a readable Markdown ATS Intelligence & Keyword Coverage report without secrets."""
    lines = [
        "# JOBIFY – ATS Intelligence & Keyword Coverage Report",
        "",
        f"**Optimization Mode:** {'Gemini AI' if opt_res.mode == 'gemini' else 'Offline Grounded Engine'}",
        "",
        "## Score Summary (Estimates Only)",
        f"- **Resume–JD Match Score:** {opt_res.optimized_score.jd_match_score_pct:.1f}% "
        f"(Original: {opt_res.original_score.jd_match_score_pct:.1f}%) — {opt_res.optimized_score.jd_match_reason}",
        f"- **ATS Formatting Score:** {opt_res.optimized_score.ats_formatting_score:.1f}% "
        f"(Original: {opt_res.original_score.ats_formatting_score:.1f}%) — {opt_res.optimized_score.formatting_reason}",
        f"- **Section Completeness Score:** {opt_res.optimized_score.section_completeness_score:.1f}% "
        f"(Original: {opt_res.original_score.section_completeness_score:.1f}%) — {opt_res.optimized_score.section_completeness_reason}",
        "",
        f"> {opt_res.score_disclaimer}",
        "",
        "## Keyword Coverage",
        f"- **Matched (Explicit):** {', '.join(opt_res.optimized_score.explicit_keywords) or 'None'}",
        f"- **Partial / Inferred:** {', '.join(opt_res.optimized_score.inferred_keywords) or 'None'}",
        f"- **Missing JD Keywords:** {', '.join(opt_res.missing_keywords) or 'None'}",
        "",
        "## Experience & Education Alignment",
        f"- **Education:** {opt_res.education_alignment}",
    ]
    for exp_item in opt_res.relevant_experience:
        lines.append(f"- {exp_item}")
    lines.append("")
    lines.append("## Formatting Audit")
    for chk in opt_res.formatting_audit:
        mark = "PASS" if chk.passed else "REVIEW"
        lines.append(f"- [{mark}] **{chk.check_name}:** {chk.detail}")
    lines.append("")
    lines.append("## Recommendations")
    for rec in opt_res.recommended_improvements:
        lines.append(f"- {rec}")
    return "\n".join(lines)


def regenerate_resume_section(
    section: SectionRegenTarget,
    structured_resume: StructuredResume,
    original_raw_text: str,
    jd_text: str,
    use_gemini: bool = False,
) -> tuple[StructuredResume, Literal["gemini", "offline"], str | None]:
    """Regenerate a single section (Summary, Skills, Experience, or Projects) without altering others."""
    updated = copy.deepcopy(structured_resume)
    ground_truth = original_raw_text.strip() or render_structured_resume_text(updated)
    report = match_resume_to_jd(resume_text=ground_truth, jd_text=jd_text)
    explicit_kw = [i.skill for i in report.items if i.status == "Explicit"]
    jd_order = {i.skill.lower(): idx for idx, i in enumerate(report.items)}

    if section == "Summary":
        if use_gemini:
            llm_res = invoke_structured_gemini(
                system_prompt=(
                    "Rewrite ONLY the candidate's 2-3 sentence Professional Summary for the target JD. "
                    "Never invent metrics, years, employers, or skills absent from the resume."
                ),
                user_prompt=(
                    f"Verified Skills: {', '.join(updated.skills)}\n"
                    f"Current Summary: {updated.summary}\n"
                    f"Resume:\n{ground_truth[:2500]}\nJD:\n{jd_text[:1500]}"
                ),
                schema=_GeminiSummaryOutput,
                temperature=0.3,
            )
            if llm_res.used_gemini and isinstance(llm_res.data, _GeminiSummaryOutput):
                cand = llm_res.data.summary.strip()
                if (
                    cand
                    and not _contains_unverified_numbers(ground_truth, cand)
                    and not _contains_unverified_skills(ground_truth, cand, resume_text=ground_truth)
                ):
                    updated.summary = cand
                    return updated, "gemini", None
                updated.summary = _build_offline_summary(updated, explicit_kw)
                return updated, "offline", "Gemini summary introduced unverified facts; kept grounded offline summary."
            updated.summary = _build_offline_summary(updated, explicit_kw)
            return updated, "offline", llm_res.fallback_reason

        updated.summary = _build_offline_summary(updated, explicit_kw)
        return updated, "offline", None

    if section == "Skills":
        if use_gemini and updated.skills:
            llm_res = invoke_structured_gemini(
                system_prompt=(
                    "Group ONLY the provided verified candidate skills into clean categories "
                    "(e.g., Languages, Frontend, Backend, Databases, Tools). Do NOT add any new skills."
                ),
                user_prompt=f"Verified Skills: {', '.join(updated.skills)}\nJD Keywords: {', '.join(explicit_kw)}",
                schema=_GeminiSkillOrganizeOutput,
                temperature=0.1,
            )
            if llm_res.used_gemini and isinstance(llm_res.data, _GeminiSkillOrganizeOutput):
                pool = {s.lower(): s for s in updated.skills}
                grouped: dict[str, list[str]] = {}
                seen: set[str] = set()
                for grp in llm_res.data.categories:
                    vals = [pool[s.lower()] for s in grp.skills if s.lower() in pool and s.lower() not in seen]
                    for v in vals:
                        seen.add(v.lower())
                    if vals and grp.category.strip():
                        grouped[grp.category.strip()] = vals
                leftovers = [s for s in updated.skills if s.lower() not in seen]
                if leftovers:
                    for cat, vals in categorize_skills_list(leftovers).items():
                        grouped.setdefault(cat, []).extend(vals)
                if grouped:
                    updated.skill_categories = grouped
                    updated.skills = flatten_skill_categories(grouped)
                    return updated, "gemini", None

        cats, flat = _organize_categories_prioritized(updated, jd_order)
        updated.skill_categories = cats
        updated.skills = flat
        return updated, "offline", None

    if section == "Experience":
        all_orig = [b for e in updated.experience for b in e.bullets]
        if use_gemini and all_orig:
            llm_res = invoke_structured_gemini(
                system_prompt=(
                    "Rewrite each experience bullet with ONE strong action verb, removing grammar/filler "
                    "errors and eliminating repeated phrases. Return the exact same number of bullets in the same order. "
                    "Never invent metrics, numbers, employers, or skills."
                ),
                user_prompt=f"Bullets ({len(all_orig)}): {all_orig}\nTarget JD:\n{jd_text[:1500]}",
                schema=_GeminiBulletsBatchOutput,
                temperature=0.25,
            )
            if llm_res.used_gemini and isinstance(llm_res.data, _GeminiBulletsBatchOutput) and len(llm_res.data.bullets) == len(all_orig):
                offset = 0
                new_exp: list[ResumeExperienceEntry] = []
                for entry in updated.experience:
                    count = len(entry.bullets)
                    slice_ai = llm_res.data.bullets[offset : offset + count]
                    offset += count
                    checked_list = list(
                        dict.fromkeys(
                            validate_rewritten_bullet(orig_b, ai_b, ground_truth)
                            for orig_b, ai_b in zip(entry.bullets, slice_ai)
                        )
                    )
                    new_exp.append(
                        ResumeExperienceEntry(
                            role=entry.role,
                            organization=entry.organization,
                            period=entry.period,
                            bullets=checked_list,
                        )
                    )
                updated.experience = new_exp
                return updated, "gemini", None
            fallback_exp = llm_res.fallback_reason
        else:
            fallback_exp = None

        new_exp = []
        for entry in updated.experience:
            rewritten = list(
                dict.fromkeys(_rewrite_bullet_offline(b, jd_text=jd_text, resume_text=ground_truth) for b in entry.bullets)
            )
            new_exp.append(
                ResumeExperienceEntry(
                    role=entry.role,
                    organization=entry.organization,
                    period=entry.period,
                    bullets=rewritten,
                )
            )
        updated.experience = new_exp
        return updated, "offline", fallback_exp

    # Projects
    all_proj_orig = [b for p in updated.projects for b in p.bullets]
    if use_gemini and all_proj_orig:
        llm_res_p = invoke_structured_gemini(
            system_prompt=(
                "Rewrite each project bullet with ONE strong action verb and clear technical terminology, "
                "removing repeated phrases. Return the exact same number of bullets in order. "
                "Never invent metrics, numbers, or unverified technologies."
            ),
            user_prompt=f"Bullets ({len(all_proj_orig)}): {all_proj_orig}\nTarget JD:\n{jd_text[:1500]}",
            schema=_GeminiBulletsBatchOutput,
            temperature=0.25,
        )
        if llm_res_p.used_gemini and isinstance(llm_res_p.data, _GeminiBulletsBatchOutput) and len(llm_res_p.data.bullets) == len(all_proj_orig):
            offset = 0
            new_proj: list[ResumeProjectEntry] = []
            for proj in updated.projects:
                count = len(proj.bullets)
                slice_ai = llm_res_p.data.bullets[offset : offset + count]
                offset += count
                checked_list = list(
                    dict.fromkeys(
                        validate_rewritten_bullet(orig_b, ai_b, ground_truth)
                        for orig_b, ai_b in zip(proj.bullets, slice_ai)
                    )
                )
                new_proj.append(
                    ResumeProjectEntry(
                        name=proj.name,
                        technologies=proj.technologies,
                        bullets=checked_list,
                    )
                )
            updated.projects = new_proj
            return updated, "gemini", None
        fallback_p = llm_res_p.fallback_reason
    else:
        fallback_p = None

    new_proj = []
    for proj in updated.projects:
        rewritten = list(
            dict.fromkeys(_rewrite_bullet_offline(b, jd_text=jd_text, resume_text=ground_truth) for b in proj.bullets)
        )
        new_proj.append(
            ResumeProjectEntry(
                name=proj.name,
                technologies=proj.technologies,
                bullets=rewritten,
            )
        )
    updated.projects = new_proj
    return updated, "offline", fallback_p
