"""Resume section parser and JD-aligned improvement advisor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from src.llm_client import invoke_structured_gemini
from src.matcher import MatchReport

SeverityLevel = Literal["High", "Medium", "Low"]


@dataclass(frozen=True)
class ResumeImprovement:
    """Actionable resume improvement item with clear rationale."""

    section: str
    severity: SeverityLevel
    finding: str
    suggestion: str
    why_it_matters: str
    is_ai_generated: bool = False


@dataclass(frozen=True)
class ResumeImprovementReport:
    """Complete resume diagnostic and JD-tailored improvement plan."""

    detected_sections: list[str]
    missing_sections: list[str]
    improvements: list[ResumeImprovement]
    mode: Literal["gemini", "offline"]
    fallback_reason: str | None = None
    disclaimer: str = (
        "All recommendations are improvement suggestions based strictly on your "
        "uploaded resume text and target job description."
    )


class _GeminiImprovementEntry(BaseModel):
    section: str
    severity: Literal["High", "Medium", "Low"]
    finding: str
    suggestion: str
    why_it_matters: str


class _GeminiImprovementOutput(BaseModel):
    improvements: list[_GeminiImprovementEntry] = Field(min_length=2, max_length=7)


_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Summary / Objective", re.compile(r"^(?:professional\s+)?(?:summary|profile|objective|about\s+me)\b", re.IGNORECASE)),
    ("Skills", re.compile(r"^(?:technical\s+)?(?:skills|core\s+competencies|tech\s+stack|technologies)\b", re.IGNORECASE)),
    ("Internships", re.compile(r"^internships?(?:\s+(?:experience|summary|projects?))?\b", re.IGNORECASE)),
    ("Experience", re.compile(r"^(?:work\s+|professional\s+|industry\s+)?experience\b", re.IGNORECASE)),
    ("Projects", re.compile(r"^(?:academic\s+|personal\s+|key\s+)?projects\b", re.IGNORECASE)),
    ("Education", re.compile(r"^education\b", re.IGNORECASE)),
    ("Certifications / Achievements", re.compile(r"^(?:certifications?|licenses?|achievements?|awards?)\b", re.IGNORECASE)),
)

_WEAK_OPENER_RE = re.compile(
    r"^(?:worked\s+on|helped\s+with|responsible\s+for|assisted\s+in|did|made|involved\s+in)\b",
    re.IGNORECASE,
)
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?%|\b\d+\s*(?:x|ms|s|users|records|requests|projects|clients|hours|days)\b", re.IGNORECASE)


def parse_resume_sections(resume_text: str) -> dict[str, list[str]]:
    """Group cleaned resume lines under recognized standard resume sections."""
    sections: dict[str, list[str]] = {"Header / Uncategorized": []}
    current_section = "Header / Uncategorized"

    for raw_line in resume_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        matched_section: str | None = None
        clean_heading = line.strip(":-•* ").strip()
        if len(clean_heading) <= 45:
            for section_name, pattern in _SECTION_PATTERNS:
                if pattern.match(clean_heading):
                    matched_section = section_name
                    break

        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    return {k: v for k, v in sections.items() if v or k != "Header / Uncategorized"}


def _build_offline_improvements(
    resume_text: str,
    jd_text: str,
    report: MatchReport,
    sections: dict[str, list[str]],
) -> tuple[list[str], list[str], list[ResumeImprovement]]:
    """Identify weak or missing resume sections deterministically."""
    detected_sections = [s for s in sections if s != "Header / Uncategorized"]
    has_experience = "Experience" in detected_sections
    has_projects = "Projects" in detected_sections
    has_internships = "Internships" in detected_sections

    # Freshers with Projects or Internships should not be penalized for lacking a formal Experience header.
    expected_core = ["Summary / Objective", "Skills", "Education"]
    missing_sections = [sec for sec in expected_core if sec not in detected_sections]
    if not (has_experience or has_projects or has_internships):
        missing_sections.append("Experience / Projects")

    improvements: list[ResumeImprovement] = []

    # 1. Missing Summary / Objective
    if "Summary / Objective" not in sections:
        improvements.append(
            ResumeImprovement(
                section="Summary / Objective",
                severity="Medium",
                finding="No dedicated Summary or Objective heading was detected.",
                suggestion=(
                    "Add a concise 2–3 line summary at the top highlighting your degree/role focus "
                    "and your verified core strengths relevant to the target role."
                ),
                why_it_matters=(
                    "Recruiters spend only seconds on an initial scan; a focused summary immediately "
                    "frames your relevant background for the target job description."
                ),
            )
        )
    elif len(" ".join(sections["Summary / Objective"]).split()) < 15:
        improvements.append(
            ResumeImprovement(
                section="Summary / Objective",
                severity="Low",
                finding="Your Summary section is very brief (under 15 words).",
                suggestion=(
                    "Expand the summary slightly to connect your verified projects or coursework "
                    "to the primary requirements in the job description."
                ),
                why_it_matters=(
                    "A specific, role-aligned summary improves keyword clarity without forcing "
                    "readers to hunt through lower sections."
                ),
            )
        )

    # 2. Missing or sparse Skills section
    if "Skills" not in sections:
        improvements.append(
            ResumeImprovement(
                section="Skills",
                severity="High",
                finding="No dedicated Technical Skills section heading was found.",
                suggestion=(
                    "Add a grouped 'Technical Skills' section (e.g., Languages, Frameworks, "
                    "Databases, Tools) listing only tools and skills you have genuinely used."
                ),
                why_it_matters=(
                    "Applicant Tracking Systems (ATS) and hiring managers rely on a clean skills "
                    "block to verify baseline qualifications rapidly."
                ),
            )
        )

    # 3. Practical background check (fresher-friendly framing)
    if not (has_experience or has_projects or has_internships):
        improvements.append(
            ResumeImprovement(
                section="Experience & Projects",
                severity="High",
                finding="Neither Experience, Internships, nor Projects section headings were detected.",
                suggestion=(
                    "Include a 'Projects' or 'Internships' section detailing real coursework, "
                    "personal builds, or training with the specific technologies you used."
                ),
                why_it_matters=(
                    "Listing skills without project or work context lowers credibility; employers "
                    "look for applied evidence of each technical skill."
                ),
            )
        )
    elif not has_experience and (has_projects or has_internships):
        available_label = "Projects and Internships" if (has_projects and has_internships) else (
            "Internships" if has_internships else "Projects"
        )
        improvements.append(
            ResumeImprovement(
                section="Projects & Experience Framing",
                severity="Low",
                finding=(
                    f"No separate Experience section is listed, while {available_label} are present "
                    "(common and appropriate for freshers)."
                ),
                suggestion=(
                    "Present your strongest Projects (or Internships) in an experience-style format: "
                    "specify your role or scope, architecture decisions, stack used, and concrete outcomes "
                    "so reviewers immediately read them as hands-on engineering experience."
                ),
                why_it_matters=(
                    "For students and early-career candidates, well-structured project or internship entries "
                    "carry the same practical proof as formal work experience."
                ),
            )
        )

    # 4. Inferred skills not explicitly named in resume
    inferred_items = [item for item in report.items if item.status == "Inferred"]
    if inferred_items:
        inferred_names = ", ".join(item.skill for item in inferred_items[:6])
        via_examples = ", ".join(
            f"{item.skill} (via {', '.join(item.inferred_via) or 'resume context'})"
            for item in inferred_items[:3]
        )
        improvements.append(
            ResumeImprovement(
                section="ATS Keyword Clarity",
                severity="High",
                finding=(
                    f"{len(inferred_items)} JD skill(s) were inferred rather than explicitly named: "
                    f"{via_examples}."
                ),
                suggestion=(
                    f"If you genuinely have hands-on experience with {inferred_names}, name them "
                    "explicitly in your Skills or Project descriptions alongside the tools you used."
                ),
                why_it_matters=(
                    "Many ATS filters perform exact keyword checks and may miss implied skills "
                    "like SQL or Python when only PostgreSQL or FastAPI is written."
                ),
            )
        )

    # 5. Bullet quality: weak openers and lack of measurable outcomes
    all_lines = [line.strip(" -*\t") for line in resume_text.splitlines() if len(line.strip()) >= 20]
    weak_lines = [line for line in all_lines if _WEAK_OPENER_RE.match(line)]
    metric_lines = [line for line in all_lines if _METRIC_RE.search(line)]

    if weak_lines:
        improvements.append(
            ResumeImprovement(
                section="Experience & Project Bullets",
                severity="Medium",
                finding=(
                    f"Found {len(weak_lines)} bullet(s) starting with passive phrases such as "
                    "'Worked on' or 'Responsible for'."
                ),
                suggestion=(
                    "Use the Bullet Rewriter below to replace passive openers with concrete action "
                    "verbs (e.g., 'Built', 'Implemented', 'Tested', 'Automated') describing what you actually did."
                ),
                why_it_matters=(
                    "Action-oriented bullets clearly communicate ownership and technical contribution "
                    "compared to vague duty statements."
                ),
            )
        )

    if all_lines and not metric_lines:
        improvements.append(
            ResumeImprovement(
                section="Impact & Scope",
                severity="Medium",
                finding="No concrete scope indicators or measurable outcomes (counts, timings, percentages) were detected.",
                suggestion=(
                    "Where accurate and verifiable from your own work, add real scope details "
                    "(e.g., dataset size, number of endpoints, test coverage, or latency improvement)."
                ),
                why_it_matters=(
                    "Factual scope and outcomes help reviewers understand the scale and engineering "
                    "rigor of your projects without exaggerating."
                ),
            )
        )

    # 6. Missing JD requirements honesty note
    missing_items = [item for item in report.items if item.status == "Missing"]
    if missing_items:
        missing_preview = ", ".join(item.skill for item in missing_items[:6])
        improvements.append(
            ResumeImprovement(
                section="Target JD Alignment",
                severity="High" if len(missing_items) >= 3 else "Medium",
                finding=(
                    f"{len(missing_items)} JD requirement(s) have no resume evidence: {missing_preview}."
                ),
                suggestion=(
                    "Only add these if you already have authentic coursework or project experience "
                    "that was accidentally omitted. Otherwise, build practical projects to close "
                    "genuine gaps before updating your resume."
                ),
                why_it_matters=(
                    "Honest alignment protects interview credibility while closing genuine gaps "
                    "raises your match score for the target role."
                ),
            )
        )

    return detected_sections, missing_sections, improvements


def analyze_resume_improvements(
    resume_text: str,
    jd_text: str,
    report: MatchReport,
    use_gemini: bool = False,
) -> ResumeImprovementReport:
    """Identify weak resume sections and generate JD-aligned improvement advice."""
    sections = parse_resume_sections(resume_text)
    detected_sections, missing_sections, offline_improvements = _build_offline_improvements(
        resume_text=resume_text,
        jd_text=jd_text,
        report=report,
        sections=sections,
    )

    if use_gemini:
        explicit_skills = [i.skill for i in report.items if i.status == "Explicit"]
        inferred_skills = [i.skill for i in report.items if i.status == "Inferred"]
        missing_skills = [i.skill for i in report.items if i.status == "Missing"]

        system_prompt = (
            "You are a factual, ATS-savvy technical resume reviewer. "
            "Analyze the candidate's resume text against the target job description.\n"
            "Strict Rules:\n"
            "1. Only critique sections and content that actually appear (or are absent) in the resume.\n"
            "2. NEVER invent experience, projects, metrics, or claim the user knows missing skills.\n"
            "3. For missing skills, advise learning or adding only if omitted from existing real work.\n"
            "4. For each improvement, state the section, severity (High/Medium/Low), grounded finding, "
            "concrete suggestion, and why it matters for this job description.\n"
            "5. Keep feedback fresher-friendly: if the candidate has Projects or Internships without a formal "
            "Experience heading, do NOT flag Experience as missing; instead advise framing key Projects as "
            "hands-on experience."
        )
        user_prompt = (
            f"Detected Resume Sections: {detected_sections}\n"
            f"Missing Standard Sections: {missing_sections}\n"
            f"Explicit JD Matches: {explicit_skills}\n"
            f"Inferred JD Matches: {inferred_skills}\n"
            f"Missing JD Skills: {missing_skills}\n\n"
            f"Resume Text:\n{resume_text[:4500]}\n\n"
            f"Target Job Description:\n{jd_text[:2500]}"
        )
        llm_res = invoke_structured_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_GeminiImprovementOutput,
            temperature=0.2,
        )
        if llm_res.used_gemini and isinstance(llm_res.data, _GeminiImprovementOutput):
            ai_items = [
                ResumeImprovement(
                    section=entry.section.strip(),
                    severity=entry.severity,
                    finding=entry.finding.strip(),
                    suggestion=entry.suggestion.strip(),
                    why_it_matters=entry.why_it_matters.strip(),
                    is_ai_generated=True,
                )
                for entry in llm_res.data.improvements
                if entry.section.strip()
                and entry.finding.strip()
                and entry.suggestion.strip()
                and entry.why_it_matters.strip()
            ]
            if ai_items:
                return ResumeImprovementReport(
                    detected_sections=detected_sections,
                    missing_sections=missing_sections,
                    improvements=ai_items,
                    mode="gemini",
                )
            return ResumeImprovementReport(
                detected_sections=detected_sections,
                missing_sections=missing_sections,
                improvements=offline_improvements,
                mode="offline",
                fallback_reason="Gemini returned incomplete improvement items; switched to offline mode.",
            )

        return ResumeImprovementReport(
            detected_sections=detected_sections,
            missing_sections=missing_sections,
            improvements=offline_improvements,
            mode="offline",
            fallback_reason=llm_res.fallback_reason,
        )

    return ResumeImprovementReport(
        detected_sections=detected_sections,
        missing_sections=missing_sections,
        improvements=offline_improvements,
        mode="offline",
    )
