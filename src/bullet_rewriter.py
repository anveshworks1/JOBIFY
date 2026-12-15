"""Resume bullet extraction and ATS-friendly bullet rewriter with anti-hallucination rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from src.llm_client import invoke_structured_gemini
from src.skill_extractor import extract_skills, get_taxonomy_map

_ALLOWED_SECTIONS = {"Projects", "Experience", "Internships", "Achievements"}

_SECTION_HEADING_MAP: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Projects",
        re.compile(
            r"^(?:academic\s+|personal\s+|key\s+|selected\s+|mini\s+)?projects?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Internships",
        re.compile(
            r"^(?:internship\s+experience|internships?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Experience",
        re.compile(
            r"^(?:work\s+|professional\s+|industry\s+|relevant\s+)?experience\b|^employment(?:\s+history)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Achievements",
        re.compile(
            r"^(?:key\s+|notable\s+)?(?:achievements?|accomplishments?|awards?(?:\s*(?:&|and)\s*achievements?)?|honors?(?:\s*(?:&|and)\s*awards?)?|extracurricular\s+activities)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Education",
        re.compile(
            r"^(?:education(?:al)?(?:\s+qualifications?)?|academic\s+(?:background|qualifications?|details))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Skills",
        re.compile(
            r"^(?:technical\s+)?(?:skills|core\s+competencies|tech\s+stack|technologies|tools)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Summary",
        re.compile(
            r"^(?:professional\s+)?(?:summary|profile|career\s+objective|objective|about\s+me)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Certifications",
        re.compile(
            r"^(?:certifications?|licenses?(?:\s*(?:&|and)\s*certifications?)?|courses?|interests?|hobbies|references?|languages?)\b",
            re.IGNORECASE,
        ),
    ),
)

_INLINE_ALLOWED_PREFIX_RE = re.compile(
    r"^(Projects?|Internships?|Experience|Achievements?)\s*:\s+(.+)$",
    re.IGNORECASE,
)
_INLINE_SKILL_LIST_RE = re.compile(
    r"^(?:technical\s+skills|skills|tools|technologies|tech\s+stack|languages|frameworks|databases|libraries)\s*:",
    re.IGNORECASE,
)

_BULLET_MARKER_RE = re.compile(r"^(?:[-•●▪◦‣⁃*]|\d+[.)])\s+")
_EMAIL_OR_URL_RE = re.compile(
    r"(@|https?://|www\.|linkedin\.com|github\.com|\+?\d[\d\s\-()]{7,})",
    re.IGNORECASE,
)
_EDUCATION_OR_DEGREE_RE = re.compile(
    r"\b(b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?sc|m\.?\s?sc|b\.?\s?c\.?a|m\.?\s?c\.?a|"
    r"b\.?\s?a\.?|m\.?\s?a\.?|b\.?\s?com|m\.?\s?b\.?a|ph\.?\s?d|bachelor(?:'s)?|master(?:'s)?|"
    r"diploma|undergraduate|cgpa|sgpa|gpa|percentage|high\s+school|secondary\s+school|"
    r"class\s+(?:x|xii|10th|12th)|university|institute\s+of\s+technology|college\s+of\s+engineering|"
    r"polytechnic)\b",
    re.IGNORECASE,
)
_DATE_RANGE_HEADER_RE = re.compile(
    r"(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{4}\s*[-–—to]+\s*"
    r"(?:present|current|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{4})|"
    r"\b20\d{2}\s*[-–—]\s*(?:20\d{2}|present|current)\b)",
    re.IGNORECASE,
)
_ACTION_OR_ACHIEVEMENT_VERB_RE = re.compile(
    r"^(?:built|developed|designed|implemented|created|engineered|architected|automated|"
    r"trained|deployed|tested|validated|optimized|improved|reduced|increased|analyzed|"
    r"extracted|integrated|configured|managed|led|collaborated|contributed|worked|"
    r"helped|assisted|used|applied|authored|published|presented|won|earned|ranked|"
    r"secured|awarded|achieved|delivered|shipped|refactored|migrated|maintained|"
    r"fixed|resolved|debugged|documented|coordinated|prepared|wrote|participated)\b",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?%?")

# Safe factual verb transformations: (pattern, action_primary, action_alt, infinitive, gerund)
_VERB_FORMS: tuple[tuple[re.Pattern[str], str, str, str, str], ...] = (
    (re.compile(r"^worked\s+on\s+developing\b", re.IGNORECASE), "Developed", "Implemented", "develop", "developing"),
    (re.compile(r"^worked\s+on\s+building\b", re.IGNORECASE), "Built", "Engineered", "build", "building"),
    (re.compile(r"^worked\s+on\s+creating\b", re.IGNORECASE), "Created", "Built", "create", "creating"),
    (re.compile(r"^worked\s+on\s+designing\b", re.IGNORECASE), "Designed", "Structured", "design", "designing"),
    (re.compile(r"^worked\s+on\s+implementing\b", re.IGNORECASE), "Implemented", "Built", "implement", "implementing"),
    (re.compile(r"^worked\s+on\b", re.IGNORECASE), "Developed", "Implemented", "develop", "developing"),
    (re.compile(r"^worked\s+with\b", re.IGNORECASE), "Applied", "Worked with", "apply", "applying"),
    (re.compile(r"^helped\s+(?:with|to\s+build)\b", re.IGNORECASE), "Collaborated on", "Contributed to", "support", "collaborating on"),
    (re.compile(r"^assisted\s+(?:in|with)\b", re.IGNORECASE), "Supported", "Contributed to", "support", "supporting"),
    (re.compile(r"^participated\s+in\b", re.IGNORECASE), "Participated in", "Contributed to", "participate in", "participating in"),
    (re.compile(r"^supported\s+developing\b", re.IGNORECASE), "Developed", "Built", "develop", "developing"),
    (re.compile(r"^supported\s+building\b", re.IGNORECASE), "Built", "Engineered", "build", "building"),
    (re.compile(r"^supported\s+creating\b", re.IGNORECASE), "Created", "Built", "create", "creating"),
    (re.compile(r"^supported\s+designing\b", re.IGNORECASE), "Designed", "Structured", "design", "designing"),
    (re.compile(r"^supported\s+implementing\b", re.IGNORECASE), "Implemented", "Built", "implement", "implementing"),
    (re.compile(r"^supported\s+testing\b", re.IGNORECASE), "Tested", "Validated", "test", "testing"),
    (re.compile(r"^supported\s+maintaining\b", re.IGNORECASE), "Maintained", "Enhanced", "maintain", "maintaining"),
    (re.compile(r"^supported\b", re.IGNORECASE), "Supported", "Assisted with", "support", "supporting"),
    (re.compile(r"^contributed\s+to\b", re.IGNORECASE), "Contributed to", "Supported", "contribute to", "contributing to"),
    (re.compile(r"^collaborated\s+(?:on|with)\b", re.IGNORECASE), "Collaborated on", "Partnered on", "collaborate on", "collaborating on"),
    (re.compile(r"^responsible\s+for\b", re.IGNORECASE), "Managed", "Coordinated", "manage", "managing"),
    (re.compile(r"^involved\s+in\b", re.IGNORECASE), "Contributed to", "Supported", "advance", "contributing to"),
    (re.compile(r"^made\b", re.IGNORECASE), "Built", "Created", "build", "building"),
    (re.compile(r"^did\b", re.IGNORECASE), "Executed", "Completed", "execute", "executing"),
    (re.compile(r"^used\b", re.IGNORECASE), "Applied", "Leveraged", "apply", "applying"),
    (re.compile(r"^fixed\b", re.IGNORECASE), "Resolved", "Fixed", "resolve", "resolving"),
    (re.compile(r"^resolved\b", re.IGNORECASE), "Resolved", "Addressed", "resolve", "resolving"),
    (re.compile(r"^debugged\b", re.IGNORECASE), "Debugged", "Troubleshot", "debug", "debugging"),
    (re.compile(r"^refactored\b", re.IGNORECASE), "Refactored", "Restructured", "refactor", "refactoring"),
    (re.compile(r"^documented\b", re.IGNORECASE), "Documented", "Prepared documentation for", "document", "documenting"),
    (re.compile(r"^coordinated\b", re.IGNORECASE), "Coordinated", "Organized", "coordinate", "coordinating"),
    (re.compile(r"^prepared\b", re.IGNORECASE), "Prepared", "Compiled", "prepare", "preparing"),
    (re.compile(r"^wrote\b", re.IGNORECASE), "Authored", "Wrote", "write", "writing"),
    (re.compile(r"^built\b", re.IGNORECASE), "Engineered", "Developed", "build", "building"),
    (re.compile(r"^developed\b", re.IGNORECASE), "Engineered", "Implemented", "develop", "developing"),
    (re.compile(r"^created\b", re.IGNORECASE), "Built", "Designed", "create", "creating"),
    (re.compile(r"^designed\b", re.IGNORECASE), "Designed", "Structured", "design", "designing"),
    (re.compile(r"^implemented\b", re.IGNORECASE), "Built", "Delivered", "implement", "implementing"),
    (re.compile(r"^engineered\b", re.IGNORECASE), "Engineered", "Developed", "engineer", "engineering"),
    (re.compile(r"^architected\b", re.IGNORECASE), "Architected", "Designed", "architect", "architecting"),
    (re.compile(r"^deployed\b", re.IGNORECASE), "Deployed", "Delivered", "deploy", "deploying"),
    (re.compile(r"^integrated\b", re.IGNORECASE), "Integrated", "Connected", "integrate", "integrating"),
    (re.compile(r"^configured\b", re.IGNORECASE), "Configured", "Set up", "configure", "configuring"),
    (re.compile(r"^maintained\b", re.IGNORECASE), "Maintained", "Sustained", "maintain", "maintaining"),
    (re.compile(r"^delivered\b", re.IGNORECASE), "Delivered", "Shipped", "deliver", "delivering"),
    (re.compile(r"^automated\b", re.IGNORECASE), "Streamlined", "Automated", "automate", "automating"),
    (re.compile(r"^tested\b", re.IGNORECASE), "Validated", "Verified", "test", "testing"),
    (re.compile(r"^analyzed\b", re.IGNORECASE), "Evaluated", "Examined", "analyze", "analyzing"),
    (re.compile(r"^improved\b", re.IGNORECASE), "Enhanced", "Optimized", "improve", "improving"),
    (re.compile(r"^optimized\b", re.IGNORECASE), "Streamlined", "Refined", "optimize", "optimizing"),
    (re.compile(r"^reduced\b", re.IGNORECASE), "Lowered", "Minimized", "reduce", "reducing"),
    (re.compile(r"^managed\b", re.IGNORECASE), "Directed", "Coordinated", "manage", "managing"),
    (re.compile(r"^led\b", re.IGNORECASE), "Guided", "Coordinated", "lead", "leading"),
    (re.compile(r"^won\b", re.IGNORECASE), "Earned", "Secured", "earn", "winning"),
)

_TECH_CLAUSE_RE = re.compile(
    r"\s+(?:using|with|via|powered\s+by|built\s+with|in)\s+([A-Za-z0-9.+#/\-,\s]+?)(?=(?:\s+(?:for|to)\s+|$))",
    re.IGNORECASE,
)
_PURPOSE_CLAUSE_RE = re.compile(
    r"\s+(?:for\s+(?!example\b)|in\s+order\s+to\s+|to\s+(?=(?:support|improve|enable|build|extract|manage|automate|analyze|streamline|verify|reduce|track|handle|process|serve|register|create|deliver|power)\b))(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BulletAlternative:
    """Single suggested rewrite for a resume bullet."""

    style: str
    rewritten_text: str
    rationale: str


@dataclass(frozen=True)
class BulletRewriteResult:
    """Structured output for rewriting a user-selected resume bullet."""

    original_bullet: str
    detected_skills: list[str]
    alternatives: list[BulletAlternative]
    mode: Literal["gemini", "offline"]
    suggestion_label: str
    fallback_reason: str | None = None


@dataclass(frozen=True)
class _ParsedBulletClauses:
    """Decomposed factual components of a resume bullet."""

    action_primary: str
    action_alt: str
    infinitive: str
    gerund: str
    work_object: str
    tech_phrase: str | None
    purpose_phrase: str | None
    has_metric: bool
    section_name: str | None


class _GeminiBulletOption(BaseModel):
    style: str
    rewritten_text: str
    rationale: str


class _GeminiBulletRewriteOutput(BaseModel):
    alternatives: list[_GeminiBulletOption] = Field(min_length=3, max_length=3)


def _detect_section_heading(line: str) -> str | None:
    """Return canonical section name if the line is a standalone section heading."""
    cleaned = line.strip(" :-•●▪◦*#\t").strip()
    if not cleaned or len(cleaned) > 48:
        return None

    for section_name, pattern in _SECTION_HEADING_MAP:
        if pattern.match(cleaned) and len(cleaned.split()) <= 5:
            return section_name
    return None


def _is_non_bullet_metadata(text: str, has_bullet_marker: bool) -> bool:
    """Return True if text looks like contact info, degree/college info, or a title header."""
    if _EMAIL_OR_URL_RE.search(text):
        return True
    if _INLINE_SKILL_LIST_RE.match(text):
        return True
    if _EDUCATION_OR_DEGREE_RE.search(text) and not (
        has_bullet_marker and _ACTION_OR_ACHIEVEMENT_VERB_RE.match(text)
    ):
        return True

    if not has_bullet_marker:
        if "|" in text and len(text.split("|")) >= 2 and not _ACTION_OR_ACHIEVEMENT_VERB_RE.match(text):
            return True
        if _DATE_RANGE_HEADER_RE.search(text) and not _ACTION_OR_ACHIEVEMENT_VERB_RE.match(text):
            return True

    return False


def _extract_bullets_with_sections(
    resume_text: str,
    min_words: int = 5,
) -> list[tuple[str, str]]:
    """Return (bullet_text, section_name) pairs from allowed resume sections."""
    if not resume_text or not resume_text.strip():
        return []

    current_section = "Other"
    results: list[tuple[str, str]] = []
    seen: set[str] = set()

    for raw_line in resume_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        heading = _detect_section_heading(stripped)
        if heading is not None:
            current_section = heading
            continue

        inline_match = _INLINE_ALLOWED_PREFIX_RE.match(stripped)
        if inline_match:
            prefix = inline_match.group(1).lower()
            if prefix.startswith("project"):
                current_section = "Projects"
            elif prefix.startswith("intern"):
                current_section = "Internships"
            elif prefix.startswith("experience"):
                current_section = "Experience"
            else:
                current_section = "Achievements"
            candidate_raw = inline_match.group(2).strip()
            has_bullet_marker = True
        else:
            has_bullet_marker = bool(_BULLET_MARKER_RE.match(stripped))
            candidate_raw = _BULLET_MARKER_RE.sub("", stripped).strip()

        if current_section not in _ALLOWED_SECTIONS:
            continue

        if _detect_section_heading(candidate_raw) is not None:
            continue
        if len(candidate_raw.split()) < min_words:
            continue
        if _is_non_bullet_metadata(candidate_raw, has_bullet_marker=has_bullet_marker):
            continue

        if not has_bullet_marker and not (
            _ACTION_OR_ACHIEVEMENT_VERB_RE.match(candidate_raw)
            or candidate_raw.endswith(".")
        ):
            continue

        dedupe_key = candidate_raw.lower()
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            results.append((candidate_raw, current_section))

    return results


def extract_resume_bullets(resume_text: str, min_words: int = 5) -> list[str]:
    """Extract meaningful bullets only from Projects, Experience, Internships, and Achievements.

    Excludes education headings, degree titles, college names, contact details,
    skill lists, and unbulleted role/date metadata headers.
    """
    return [bullet for bullet, _ in _extract_bullets_with_sections(resume_text, min_words=min_words)]


def _tighten_filler_words(sentence: str) -> str:
    """Remove redundant filler phrases without altering factual meaning."""
    tightened = re.sub(r"\bin order to\b", "to", sentence, flags=re.IGNORECASE)
    tightened = re.sub(r"\bsuccessfully\s+", "", tightened, flags=re.IGNORECASE)
    tightened = re.sub(r"\bvarious different\b", "multiple", tightened, flags=re.IGNORECASE)
    tightened = re.sub(r"\s{2,}", " ", tightened).strip()
    return tightened


def _contains_unverified_numbers(original: str, rewritten: str) -> bool:
    """Return True if rewritten text introduces numeric metrics absent from original."""
    orig_nums = set(_NUMBER_TOKEN_RE.findall(original))
    new_nums = set(_NUMBER_TOKEN_RE.findall(rewritten))
    return bool(new_nums - orig_nums)


def _contains_unverified_skills(
    original: str,
    rewritten: str,
    resume_text: str = "",
) -> bool:
    """Return True if rewritten text introduces taxonomy skills unsupported by the bullet/resume."""
    orig_skills = {skill.name for skill in extract_skills(original)}
    taxonomy_map = get_taxonomy_map()
    inferred_from_orig = {
        skill_name
        for skill_name, skill_def in taxonomy_map.items()
        if any(src in orig_skills for src in skill_def.inferred_from)
    }
    resume_skills = {skill.name for skill in extract_skills(resume_text)} if resume_text.strip() else set()
    allowed_skills = orig_skills | inferred_from_orig | resume_skills

    new_skills = {skill.name for skill in extract_skills(rewritten)}
    return bool(new_skills - allowed_skills)


def _format_skill_list(skills: list[str]) -> str:
    """Join skill names cleanly in natural English."""
    if not skills:
        return ""
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} and {skills[1]}"
    return f"{', '.join(skills[:-1])}, and {skills[-1]}"


def _find_bullet_section(bullet: str, resume_text: str) -> str | None:
    """Locate the verified resume section containing the selected bullet."""
    if not resume_text.strip():
        return None
    target = bullet.strip().lower()
    for text, section_name in _extract_bullets_with_sections(resume_text, min_words=1):
        if text.lower() == target:
            return section_name
    return None


def _parse_bullet_clauses(
    bullet: str,
    resume_text: str = "",
) -> _ParsedBulletClauses:
    """Decompose a bullet into action verb, work object, tech stack, and purpose."""
    cleaned = _tighten_filler_words(bullet.strip().rstrip("."))
    # Strip any already-stacked leading verb pair (e.g. "Delivered fixed UI issues" -> "fixed UI issues").
    cleaned = re.sub(
        r"^(?:delivered|executed|built|developed|engineered|implemented)\s+"
        r"(?=(?:delivered|fixed|resolved|supported|worked|built|developed|created|implemented|assisted|helped)\b)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    has_metric = bool(_NUMBER_TOKEN_RE.search(cleaned))
    section_name = _find_bullet_section(cleaned, resume_text)

    action_primary = "Delivered"
    action_alt = "Executed"
    infinitive = "deliver"
    gerund = "delivering"
    remainder = cleaned

    matched_verb = False
    for pattern, primary, alt, inf, ger in _VERB_FORMS:
        match = pattern.match(cleaned)
        if match:
            action_primary = primary
            action_alt = alt
            infinitive = inf
            gerund = ger
            remainder = cleaned[match.end() :].strip()
            matched_verb = True
            break

    # Guard against stacking a second verb on top of an already active verb opener.
    if not matched_verb:
        lead_match = _ACTION_OR_ACHIEVEMENT_VERB_RE.match(cleaned)
        if lead_match:
            lead_word = lead_match.group(0).strip()
            action_primary = lead_word.capitalize()
            action_alt = "Executed" if action_primary.lower() != "executed" else "Delivered"
            infinitive = lead_word.lower()
            gerund = f"{infinitive}ing" if not infinitive.endswith("e") else f"{infinitive[:-1]}ing"
            remainder = cleaned[lead_match.end() :].strip()

    # Extract trailing purpose clause if cleanly separable.
    purpose_phrase: str | None = None
    purpose_match = _PURPOSE_CLAUSE_RE.search(remainder)
    if purpose_match:
        candidate_purpose = purpose_match.group(1).strip(" ,.")
        prefix_part = remainder[: purpose_match.start()].strip()
        if len(prefix_part.split()) >= 2 and len(candidate_purpose.split()) >= 2:
            purpose_phrase = candidate_purpose
            remainder = prefix_part

    # Extract verified tech clause if the matched phrase actually contains recognized skills.
    tech_phrase: str | None = None
    for tech_match in _TECH_CLAUSE_RE.finditer(remainder):
        candidate_tech = tech_match.group(1).strip(" ,.")
        if extract_skills(candidate_tech):
            before = remainder[: tech_match.start()].strip()
            after = remainder[tech_match.end() :].strip()
            combined_obj = f"{before} {after}".strip(" ,.")
            if len(combined_obj.split()) >= 2:
                tech_phrase = candidate_tech
                remainder = combined_obj
                break

    work_object = remainder.strip(" ,.") or cleaned
    if work_object == cleaned and action_primary == "Delivered":
        # Unknown leading verb: lowercase start only when safe so clauses read naturally.
        work_object = cleaned[0].lower() + cleaned[1:] if len(cleaned) > 1 and not cleaned[:2].isupper() else cleaned

    return _ParsedBulletClauses(
        action_primary=action_primary,
        action_alt=action_alt,
        infinitive=infinitive,
        gerund=gerund,
        work_object=work_object,
        tech_phrase=tech_phrase,
        purpose_phrase=purpose_phrase,
        has_metric=has_metric,
        section_name=section_name,
    )


def _build_offline_alternatives(
    original_bullet: str,
    jd_text: str,
    bullet_skills: list[str],
    resume_text: str = "",
) -> list[BulletAlternative]:
    """Produce three structurally distinct, factual ATS rewrites without inventing facts."""
    parsed = _parse_bullet_clauses(original_bullet, resume_text=resume_text)
    jd_skill_names = {s.name for s in extract_skills(jd_text)}
    aligned_skills = [s for s in bullet_skills if s in jd_skill_names]
    skills_to_highlight = aligned_skills or bullet_skills

    # Deduplicate skills that already appear literally inside work_object.
    work_lower = parsed.work_object.lower()
    distinct_skills = [s for s in skills_to_highlight if s.lower() not in work_lower]
    tech_display = parsed.tech_phrase or _format_skill_list(distinct_skills)

    # 1. Action-First Version (Leads with active ownership, deliverable, and purpose — never repeats tech already in object)
    if parsed.purpose_phrase and tech_display and tech_display.lower() not in work_lower:
        alt_1_text = (
            f"{parsed.action_primary} {parsed.work_object} using {tech_display} "
            f"to support {parsed.purpose_phrase}."
        )
    elif tech_display and tech_display.lower() not in work_lower:
        alt_1_text = f"{parsed.action_primary} {parsed.work_object} using {tech_display}."
    elif parsed.purpose_phrase:
        alt_1_text = (
            f"{parsed.action_primary} {parsed.work_object} to support {parsed.purpose_phrase}."
        )
    else:
        alt_1_text = f"{parsed.action_primary} {parsed.work_object}."

    # Ensure Action-First never trivially echoes the original sentence.
    if alt_1_text.rstrip(".").lower() == original_bullet.strip().rstrip(".").lower():
        if tech_display and tech_display.lower() not in work_lower:
            alt_1_text = f"{parsed.action_alt} {parsed.work_object} using {tech_display}."
        else:
            alt_1_text = f"{parsed.action_alt} {parsed.work_object}."

    alt_1 = BulletAlternative(
        style="1. Action-First ATS Rewrite",
        rewritten_text=alt_1_text,
        rationale=(
            "Leads directly with ownership and the primary deliverable before stating "
            "implementation tools."
        ),
    )

    # 2. Skill-Focused Version (Leads with verified technical stack or section domain)
    skill_lead_list = _format_skill_list(skills_to_highlight) if skills_to_highlight else tech_display
    if skill_lead_list:
        if parsed.purpose_phrase:
            alt_2_text = (
                f"Applied {skill_lead_list} to {parsed.infinitive} {parsed.work_object} "
                f"for {parsed.purpose_phrase}."
            )
        else:
            alt_2_text = (
                f"Applied {skill_lead_list} to {parsed.infinitive} {parsed.work_object}."
            )
        alt_2_rationale = (
            f"Places verified skills ({skill_lead_list}) at the front of the bullet for "
            "immediate ATS and technical-reviewer visibility."
        )
    else:
        context_prefix = f"Within {parsed.section_name.lower()} work, " if parsed.section_name else "In hands-on execution, "
        purpose_tail = f" to support {parsed.purpose_phrase}" if parsed.purpose_phrase else ""
        alt_2_text = f"{context_prefix}{parsed.gerund} {parsed.work_object}{purpose_tail}."
        alt_2_rationale = (
            "Reframes the contribution around verified resume context and concrete execution "
            "without adding unverified skills."
        )

    alt_2 = BulletAlternative(
        style="2. Skill-Focused ATS Rewrite",
        rewritten_text=alt_2_text,
        rationale=alt_2_rationale,
    )

    # 3. Impact-Ready Version (Leads with purpose/outcome and optional metric slot)
    if parsed.has_metric:
        # Original bullet already has verified numbers/metrics — spotlight outcome without placeholders.
        if tech_display and tech_display.lower() not in work_lower:
            alt_3_text = (
                f"Achieved measurable results by {parsed.gerund} {parsed.work_object} "
                f"using {tech_display}."
            )
        else:
            alt_3_text = f"Achieved verified outcomes by {parsed.gerund} {parsed.work_object}."
        alt_3_rationale = (
            "Highlights your already-stated factual results up front while keeping the "
            "supporting method concise."
        )
    elif parsed.purpose_phrase:
        method_tail = f" with {tech_display}" if (tech_display and tech_display.lower() not in work_lower) else ""
        alt_3_text = (
            f"Supported {parsed.purpose_phrase} by {parsed.gerund} {parsed.work_object}"
            f"{method_tail} — [add verified metric or scale if measured]."
        )
        alt_3_rationale = (
            "Leads with the real purpose/beneficiary and gives a clear slot to attach a "
            "measured outcome if available."
        )
    else:
        method_tail = f" using {tech_display}" if (tech_display and tech_display.lower() not in work_lower) else ""
        alt_3_text = (
            f"Strengthened project delivery by {parsed.gerund} {parsed.work_object}"
            f"{method_tail}, resulting in [add verified outcome or metric if measured]."
        )
        alt_3_rationale = (
            "Frames the work around delivery impact and provides an explicit placeholder "
            "for verified metrics only."
        )

    alt_3 = BulletAlternative(
        style="3. Impact-Ready ATS Template",
        rewritten_text=alt_3_text,
        rationale=alt_3_rationale,
    )

    return [alt_1, alt_2, alt_3]


def rewrite_resume_bullet(
    bullet_text: str,
    jd_text: str = "",
    use_gemini: bool = False,
    resume_text: str = "",
) -> BulletRewriteResult:
    """Generate three distinct ATS-friendly alternatives for a single resume bullet.

    Strict anti-hallucination policy:
    - Never invents metrics, numbers, employers, achievements, or unverified skills.
    - Explicitly labels whether outputs came from Gemini AI or the offline fallback.
    """
    cleaned_bullet = _BULLET_MARKER_RE.sub("", bullet_text.strip()).strip()
    if not cleaned_bullet:
        raise ValueError("Please select or provide a non-empty resume bullet to rewrite.")

    bullet_skills = [s.name for s in extract_skills(cleaned_bullet)]
    offline_alts = _build_offline_alternatives(
        original_bullet=cleaned_bullet,
        jd_text=jd_text,
        bullet_skills=bullet_skills,
        resume_text=resume_text,
    )

    if use_gemini:
        jd_skills = [s.name for s in extract_skills(jd_text)]
        section_name = _find_bullet_section(cleaned_bullet, resume_text)
        system_prompt = (
            "You are an ethical, ATS-focused resume editor. Rewrite the user's existing resume bullet "
            "into EXACTLY 3 genuinely distinct ATS-friendly alternatives with different sentence structures:\n"
            "1. Action-First Version (lead with ownership verb and deliverable)\n"
            "2. Skill-Focused Version (lead with verified technical skills/tools)\n"
            "3. Impact-Ready Version (lead with purpose/outcome, using '[add verified metric]' if unmeasured)\n"
            "STRICT ANTI-HALLUCINATION RULES:\n"
            "- NEVER invent metrics, percentages, user counts, dollar amounts, employers, or dates.\n"
            "- NEVER add technical skills, frameworks, or achievements not already in the original bullet.\n"
            "- Do NOT simply repeat the original bullet with minor word swaps."
        )
        user_prompt = (
            f"Original Resume Bullet:\n{cleaned_bullet}\n\n"
            f"Resume Section Context: {section_name or 'Projects / Experience'}\n"
            f"Verified Skills in Original Bullet: {bullet_skills}\n"
            f"Target JD Keywords (for phrasing alignment only if already in bullet): {jd_skills}\n"
            f"Target Job Description Snippet:\n{jd_text[:1500]}"
        )
        llm_res = invoke_structured_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_GeminiBulletRewriteOutput,
            temperature=0.25,
        )
        if llm_res.used_gemini and isinstance(llm_res.data, _GeminiBulletRewriteOutput):
            ai_alts = [
                BulletAlternative(
                    style=opt.style.strip(),
                    rewritten_text=opt.rewritten_text.strip(),
                    rationale=opt.rationale.strip(),
                )
                for opt in llm_res.data.alternatives
            ]
            unique_texts = {alt.rewritten_text.lower() for alt in ai_alts}
            has_fabricated_nums = any(
                _contains_unverified_numbers(cleaned_bullet, alt.rewritten_text)
                for alt in ai_alts
            )
            has_fabricated_skills = any(
                _contains_unverified_skills(cleaned_bullet, alt.rewritten_text, resume_text=resume_text)
                for alt in ai_alts
            )
            if (
                len(ai_alts) == 3
                and len(unique_texts) == 3
                and not has_fabricated_nums
                and not has_fabricated_skills
            ):
                return BulletRewriteResult(
                    original_bullet=cleaned_bullet,
                    detected_skills=bullet_skills,
                    alternatives=ai_alts,
                    mode="gemini",
                    suggestion_label="Generated by Gemini AI (Suggestion only — verify accuracy before using).",
                )

            reason = (
                "Gemini output introduced unverified numbers, unverified skills, or duplicate rewrites; "
                "switched to offline fallback to preserve factual accuracy."
            )
            return BulletRewriteResult(
                original_bullet=cleaned_bullet,
                detected_skills=bullet_skills,
                alternatives=offline_alts,
                mode="offline",
                suggestion_label="Generated by Offline Fallback Engine (Suggestion only — verify accuracy before using).",
                fallback_reason=reason,
            )

        return BulletRewriteResult(
            original_bullet=cleaned_bullet,
            detected_skills=bullet_skills,
            alternatives=offline_alts,
            mode="offline",
            suggestion_label="Generated by Offline Fallback Engine (Suggestion only — verify accuracy before using).",
            fallback_reason=llm_res.fallback_reason,
        )

    return BulletRewriteResult(
        original_bullet=cleaned_bullet,
        detected_skills=bullet_skills,
        alternatives=offline_alts,
        mode="offline",
        suggestion_label="Generated by Offline Fallback Engine (Suggestion only — verify accuracy before using).",
    )
