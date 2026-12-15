"""ATS-Friendly Resume Builder page: SaaS workflow for extraction, editing, Gemini optimization & A4 export."""

from __future__ import annotations

import copy
import dataclasses
import datetime
import hashlib
import html
import json
import re

import streamlit as st

from src.config import get_config
from src.resume_exporter import (
    export_resume_to_docx,
    export_resume_to_pdf,
    get_pdf_page_count,
    verify_exported_resume,
)
from src.resume_optimizer import (
    ATSOptimizationResult,
    SectionRegenTarget,
    build_ats_analysis_report_markdown,
    compute_ats_score_snapshot,
    optimize_resume_for_jd,
    regenerate_resume_section,
)
from src.resume_parser import (
    ResumeDocumentResult,
    ResumeExperienceEntry,
    ResumeProjectEntry,
    StructuredResume,
    categorize_skills_list,
    extract_resume_document,
    flatten_skill_categories,
    parse_structured_resume,
    render_structured_resume_text,
)
from src.resume_templates import TEMPLATE_METADATA, TemplateName, build_resume_html_document
from src.ui_helpers import (
    get_gemini_app_state,
    is_gemini_enabled,
    mark_active_analysis_timestamp,
    priority_badge_markdown,
    render_improvement_card,
    render_page_header,
    render_section_header,
    render_skill_chips,
    sync_active_resume_from_builder,
)
from src.utils import count_words

config = get_config()

_HTML_MARKUP_RE = re.compile(r"<(?:!DOCTYPE|html|div|span|script|style|body|table)\b", re.IGNORECASE)
_SIMPLE_EMAIL_CHECK_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_export_bundle(
    resume_json: str,
    template_name: TemplateName,
) -> tuple[bytes, bytes, int, bool, list[str], bool, list[str]]:
    """Cache A4 PDF/DOCX export bytes and verification checks across unchanged UI reruns."""
    data = json.loads(resume_json)
    resume = StructuredResume(
        full_name=data.get("full_name", ""),
        target_role=data.get("target_role", ""),
        email=data.get("email", ""),
        phone=data.get("phone", ""),
        location=data.get("location", ""),
        links=data.get("links", ""),
        summary=data.get("summary", ""),
        skills=list(data.get("skills", [])),
        skill_categories=dict(data.get("skill_categories", {})),
        experience=[ResumeExperienceEntry(**e) for e in data.get("experience", [])],
        projects=[ResumeProjectEntry(**p) for p in data.get("projects", [])],
        education=list(data.get("education", [])),
        certifications=list(data.get("certifications", [])),
        additional_info=list(data.get("additional_info", [])),
    )
    pdf_bytes = export_resume_to_pdf(resume, template_name=template_name)
    docx_bytes = export_resume_to_docx(resume, template_name=template_name)
    pdf_pages = get_pdf_page_count(pdf_bytes)
    pdf_ok, pdf_issues = verify_exported_resume(pdf_bytes, "pdf", resume)
    docx_ok, docx_issues = verify_exported_resume(docx_bytes, "docx", resume)
    return pdf_bytes, docx_bytes, pdf_pages, pdf_ok, pdf_issues, docx_ok, docx_issues


def _bump_form_rev() -> None:
    """Increment editor widget revision so parsed/optimized values refresh cleanly."""
    st.session_state["builder_form_rev"] = int(st.session_state.get("builder_form_rev", 0)) + 1


def _push_undo_snapshot(resume: StructuredResume | None) -> None:
    """Save a deep snapshot before destructive/bulk mutations so Undo restores cleanly."""
    if resume is None:
        return
    stack: list[StructuredResume] = st.session_state.setdefault("builder_undo_stack", [])
    stack.append(copy.deepcopy(resume))
    if len(stack) > 12:
        del stack[:-12]


def _push_version_history(label: str, resume: StructuredResume, jd_score: float | None = None) -> None:
    """Record a named resume snapshot in version history."""
    history: list[dict[str, object]] = st.session_state.setdefault("builder_version_history", [])
    history.append(
        {
            "label": label,
            "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
            "score": jd_score,
            "resume": copy.deepcopy(resume),
        }
    )
    if len(history) > 10:
        del history[:-10]


def _sync_builder_jd() -> None:
    """Persist builder JD text outside widget key across multipage navigation."""
    st.session_state["builder_jd_text"] = st.session_state.get("builder_jd_input", "")


def _clear_builder_jd_only() -> None:
    """Clear only the Job Description input inside the builder."""
    st.session_state["builder_jd_text"] = ""
    st.session_state["builder_jd_input"] = ""


def _clear_builder_state() -> None:
    """Reset ATS Resume Builder and active sidebar resume state cleanly."""
    st.session_state["builder_suppressed_digest"] = str(st.session_state.get("builder_doc_digest", ""))
    st.session_state["pdf_suppressed_digest"] = str(st.session_state.get("pdf_digest", ""))
    st.session_state["builder_doc_result"] = None
    st.session_state["builder_doc_digest"] = ""
    st.session_state["builder_filename"] = ""
    st.session_state["builder_structured_resume"] = None
    st.session_state["builder_jd_text"] = ""
    st.session_state["builder_jd_input"] = ""
    st.session_state["builder_optimization_result"] = None
    st.session_state["builder_opt_cache"] = {}
    st.session_state["builder_undo_stack"] = []
    st.session_state["builder_version_history"] = []
    st.session_state["builder_bullet_decisions"] = {}
    st.session_state["pdf_result"] = None
    st.session_state["pdf_filename"] = ""
    st.session_state["pdf_digest"] = ""
    st.session_state["analysis_active"] = False
    st.session_state["active_resume_name"] = ""
    st.session_state["active_resume_format"] = ""
    st.session_state["active_resume_upload_status"] = "Not uploaded"
    st.session_state["active_resume_last_analyzed"] = ""
    st.session_state["active_resume_match_score"] = None
    st.session_state["active_resume_opt_status"] = "Not optimized"
    _bump_form_rev()


def _validate_jd_text(jd_text: str) -> str | None:
    """Validate pasted Job Description before invoking optimization."""
    cleaned = jd_text.strip()
    if not cleaned:
        return "Please paste a target job description first."
    if _HTML_MARKUP_RE.search(cleaned):
        return "The Job Description looks like HTML markup. Please paste plain job description text."
    if len(cleaned) < 20 or count_words(cleaned) < 4:
        return "Job Description is too brief. Paste the full role requirements or skills section for accurate ATS matching."
    return None


def _validate_structured_fields(resume: StructuredResume) -> list[str]:
    """Check edited personal/section fields and return clear field validation warnings."""
    errors: list[str] = []
    if not resume.full_name.strip() or resume.full_name.strip() == "Candidate Name":
        errors.append("Full Name is missing or still placeholder — enter your real name in Personal Info.")
    if resume.email.strip() and not _SIMPLE_EMAIL_CHECK_RE.match(resume.email.strip()):
        errors.append(f"Email format looks invalid ('{resume.email.strip()}').")
    if not (resume.experience or resume.projects):
        errors.append("Add at least one Work Experience or Project entry for stronger ATS relevance.")
    return errors


def _format_skill_categories_text(resume: StructuredResume) -> str:
    """Render skill_categories as clean 'Category: skill1, skill2' lines for editing."""
    if resume.skill_categories:
        return "\n".join(
            f"{cat}: {', '.join(items)}"
            for cat, items in resume.skill_categories.items()
            if items
        )
    if resume.skills:
        grouped = categorize_skills_list(resume.skills)
        return "\n".join(f"{cat}: {', '.join(items)}" for cat, items in grouped.items() if items)
    return ""


def _parse_edited_skills_block(skills_raw: str) -> tuple[dict[str, list[str]], list[str]]:
    """Parse 'Category: skill1, skill2' lines or plain comma lists back into categories + flat skills."""
    explicit_cats: dict[str, list[str]] = {}
    uncategorized: list[str] = []
    seen: set[str] = set()

    for line in skills_raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if ":" in stripped:
            cat, rest = stripped.split(":", 1)
            cat_name = cat.strip()
            if cat_name and len(cat_name.split()) <= 5:
                items = []
                for tok in rest.split(","):
                    cleaned = tok.strip()
                    if cleaned and cleaned.lower() not in seen:
                        seen.add(cleaned.lower())
                        items.append(cleaned)
                if items:
                    explicit_cats.setdefault(cat_name, []).extend(items)
                continue
        for tok in stripped.split(","):
            cleaned = tok.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                uncategorized.append(cleaned)

    if uncategorized:
        auto = categorize_skills_list(uncategorized)
        for cat, items in auto.items():
            explicit_cats.setdefault(cat, []).extend(items)

    return explicit_cats, flatten_skill_categories(explicit_cats)


def _load_structured_from_editor(current: StructuredResume, rev: int) -> StructuredResume:
    """Read manually edited form fields back into a StructuredResume."""
    full_name = str(st.session_state.get(f"bld_name_{rev}", current.full_name)).strip()
    target_role = str(st.session_state.get(f"bld_role_{rev}", current.target_role)).strip()
    email = str(st.session_state.get(f"bld_email_{rev}", current.email)).strip()
    phone = str(st.session_state.get(f"bld_phone_{rev}", current.phone)).strip()
    location = str(st.session_state.get(f"bld_location_{rev}", current.location)).strip()
    links = str(st.session_state.get(f"bld_links_{rev}", current.links)).strip()
    summary = str(st.session_state.get(f"bld_summary_{rev}", current.summary)).strip()

    default_skills_text = _format_skill_categories_text(current)
    skills_raw = str(st.session_state.get(f"bld_skills_{rev}", default_skills_text))
    skill_categories, skills = _parse_edited_skills_block(skills_raw)

    exp_entries: list[ResumeExperienceEntry] = []
    for idx, entry in enumerate(current.experience):
        role = str(st.session_state.get(f"bld_exp_role_{idx}_{rev}", entry.role)).strip()
        org = str(st.session_state.get(f"bld_exp_org_{idx}_{rev}", entry.organization)).strip()
        period = str(st.session_state.get(f"bld_exp_period_{idx}_{rev}", entry.period)).strip()
        bullets_raw = str(
            st.session_state.get(f"bld_exp_bullets_{idx}_{rev}", "\n".join(entry.bullets))
        )
        bullets = [line.lstrip("-•* ").strip() for line in bullets_raw.splitlines() if line.strip()]
        if role or org or bullets:
            exp_entries.append(
                ResumeExperienceEntry(role=role, organization=org, period=period, bullets=bullets)
            )

    proj_entries: list[ResumeProjectEntry] = []
    for idx, proj in enumerate(current.projects):
        name = str(st.session_state.get(f"bld_proj_name_{idx}_{rev}", proj.name)).strip()
        tech = str(st.session_state.get(f"bld_proj_tech_{idx}_{rev}", proj.technologies)).strip()
        bullets_raw = str(
            st.session_state.get(f"bld_proj_bullets_{idx}_{rev}", "\n".join(proj.bullets))
        )
        bullets = [line.lstrip("-•* ").strip() for line in bullets_raw.splitlines() if line.strip()]
        if name or tech or bullets:
            proj_entries.append(
                ResumeProjectEntry(name=name, technologies=tech, bullets=bullets)
            )

    edu_raw = str(st.session_state.get(f"bld_edu_{rev}", "\n".join(current.education)))
    education = [line.lstrip("-•* ").strip() for line in edu_raw.splitlines() if line.strip()]

    cert_raw = str(st.session_state.get(f"bld_cert_{rev}", "\n".join(current.certifications)))
    certifications = [line.lstrip("-•* ").strip() for line in cert_raw.splitlines() if line.strip()]

    add_raw = str(st.session_state.get(f"bld_add_{rev}", "\n".join(current.additional_info)))
    additional_info = [line.lstrip("-•* ").strip() for line in add_raw.splitlines() if line.strip()]

    return StructuredResume(
        full_name=full_name or "Candidate Name",
        target_role=target_role,
        email=email,
        phone=phone,
        location=location,
        links=links,
        summary=summary,
        skills=skills,
        skill_categories=skill_categories,
        experience=exp_entries,
        projects=proj_entries,
        education=education,
        certifications=certifications,
        additional_info=additional_info,
    )


def _refresh_optimization_result(
    updated_resume: StructuredResume,
    jd_text: str,
    existing_opt: ATSOptimizationResult | None,
    *,
    added_extra: list[str] | None = None,
    change_note: str | None = None,
) -> None:
    """Recalculate separated ATS scores cleanly after manual edits or section regeneration."""
    if existing_opt is None or not jd_text.strip():
        return
    updated_text = render_structured_resume_text(updated_resume)
    new_snap, new_rep = compute_ats_score_snapshot(
        resume_text=updated_text,
        structured_resume=updated_resume,
        jd_text=jd_text,
        formatting_issues=[],
        is_exported_template=True,
    )
    changes = list(existing_opt.changes_made)
    if change_note and change_note not in changes:
        changes.append(change_note)
    new_opt = ATSOptimizationResult(
        optimized_resume=updated_resume,
        original_resume=existing_opt.original_resume,
        original_text=existing_opt.original_text,
        optimized_text=updated_text,
        original_score=existing_opt.original_score,
        optimized_score=new_snap,
        original_match_report=existing_opt.original_match_report,
        optimized_match_report=new_rep,
        added_relevant_keywords=list(
            dict.fromkeys(existing_opt.added_relevant_keywords + (added_extra or []))
        ),
        missing_keywords=new_snap.missing_keywords,
        relevant_experience=existing_opt.relevant_experience,
        weak_content_findings=existing_opt.weak_content_findings,
        formatting_issues=existing_opt.formatting_issues,
        formatting_improvements=existing_opt.formatting_improvements,
        changes_made=changes,
        recommended_improvements=existing_opt.recommended_improvements,
        missing_info_questions=existing_opt.missing_info_questions,
        section_improvements=existing_opt.section_improvements,
        bullet_changes=existing_opt.bullet_changes,
        summary_before=existing_opt.summary_before,
        summary_after=updated_resume.summary,
        mode=existing_opt.mode,
        fallback_reason=existing_opt.fallback_reason,
        error_category=existing_opt.error_category,
        skills_to_highlight_better=existing_opt.skills_to_highlight_better,
        missing_keyword_insights=existing_opt.missing_keyword_insights,
        formatting_audit=existing_opt.formatting_audit,
        education_alignment=existing_opt.education_alignment,
    )
    st.session_state["builder_optimization_result"] = new_opt
    mark_active_analysis_timestamp(
        new_snap.jd_match_score_pct,
        opt_status="Optimized (Gemini AI)" if existing_opt.mode == "gemini" else "Optimized (Offline)",
    )


def _apply_bullet_accept_reject(
    resume: StructuredResume,
    orig_bullet: str,
    improved_bullet: str,
    accept: bool,
) -> StructuredResume:
    """Apply user's Accept (improved) or Keep Original choice onto StructuredResume."""
    updated = copy.deepcopy(resume)
    target_old = improved_bullet if not accept else orig_bullet
    target_new = orig_bullet if not accept else improved_bullet

    for entry in updated.experience:
        entry.bullets = [
            target_new if b.strip() == target_old.strip() else b
            for b in entry.bullets
        ]
    for proj in updated.projects:
        proj.bullets = [
            target_new if b.strip() == target_old.strip() else b
            for b in proj.bullets
        ]
    return updated


def _handle_section_regeneration(
    section: SectionRegenTarget,
    current_resume: StructuredResume,
    rev: int,
    jd_text: str,
) -> None:
    """Regenerate a single section via Gemini or offline fallback without touching other edits."""
    edited = _load_structured_from_editor(current_resume, rev)
    _push_undo_snapshot(edited)
    doc_res_active: ResumeDocumentResult | None = st.session_state.get("builder_doc_result")
    raw_source = (
        doc_res_active.text
        if doc_res_active is not None and doc_res_active.success
        else render_structured_resume_text(edited)
    )
    use_gemini = is_gemini_enabled(config)
    with st.spinner(f"Regenerating {section}..."):
        updated_resume, mode, fallback = regenerate_resume_section(
            section=section,
            structured_resume=edited,
            original_raw_text=raw_source,
            jd_text=jd_text,
            use_gemini=use_gemini,
        )
    if use_gemini:
        if mode == "gemini":
            st.session_state["gemini_runtime_state"] = "connected"
            st.session_state["gemini_runtime_message"] = f"Connected · {config.gemini_model}"
        elif fallback:
            st.session_state["gemini_runtime_state"] = "temporarily_unavailable"
            st.session_state["gemini_runtime_message"] = fallback

    st.session_state["builder_structured_resume"] = updated_resume
    _refresh_optimization_result(
        updated_resume,
        jd_text,
        st.session_state.get("builder_optimization_result"),
        change_note=f"Regenerated {section} ({'Gemini AI' if mode == 'gemini' else 'Offline'}).",
    )
    _push_version_history(f"Section Regen: {section}", updated_resume)
    _bump_form_rev()
    st.session_state["builder_section_notice"] = fallback if fallback else None
    st.toast(f"{section} updated ({mode})", icon=":material/check_circle:")
    st.rerun()


def _run_full_optimization(
    structured_resume: StructuredResume | None,
    rev: int,
    jd_text: str,
    *,
    force_refresh: bool = False,
) -> None:
    """Execute or return cached optimization for the current resume + JD."""
    jd_error = _validate_jd_text(jd_text)
    if structured_resume is None:
        st.warning("Please upload a PDF/DOCX resume or start from a blank form first.", icon=":material/warning:")
        return
    if jd_error:
        st.warning(jd_error, icon=":material/warning:")
        return

    edited_before_opt = _load_structured_from_editor(structured_resume, rev)
    _push_undo_snapshot(edited_before_opt)

    doc_res_active: ResumeDocumentResult | None = st.session_state.get("builder_doc_result")
    raw_source_text = (
        doc_res_active.text
        if doc_res_active is not None and doc_res_active.success
        else render_structured_resume_text(edited_before_opt)
    )
    fmt_issues = list(doc_res_active.formatting_issues) if doc_res_active is not None else []
    use_gemini = is_gemini_enabled(config)

    cache: dict[str, ATSOptimizationResult] = st.session_state.setdefault("builder_opt_cache", {})
    cache_payload = (
        render_structured_resume_text(edited_before_opt)
        + "||"
        + jd_text.strip()
        + "||"
        + str(use_gemini)
        + "||"
        + "|".join(fmt_issues)
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

    if not force_refresh and cache_key in cache:
        cached = cache[cache_key]
        st.session_state["builder_structured_resume"] = cached.optimized_resume
        st.session_state["builder_optimization_result"] = cached
        st.session_state["builder_bullet_decisions"] = {idx: True for idx in range(len(cached.bullet_changes))}
        mark_active_analysis_timestamp(
            cached.optimized_score.jd_match_score_pct,
            opt_status="Optimized (Gemini AI)" if cached.mode == "gemini" else "Optimized (Offline)",
        )
        _bump_form_rev()
        st.toast("Loaded cached optimization for unchanged inputs", icon=":material/bolt:")
        st.rerun()
        return

    with st.status("Optimizing your resume for ATS alignment...", expanded=False) as status:
        status.update(
            label="Optimizing content with Gemini AI..."
            if use_gemini
            else "Running offline grounded ATS optimization..."
        )
        opt_result = optimize_resume_for_jd(
            structured_resume=edited_before_opt,
            original_raw_text=raw_source_text,
            jd_text=jd_text,
            formatting_issues=fmt_issues,
            use_gemini=use_gemini,
        )
        if use_gemini:
            if opt_result.mode == "gemini":
                st.session_state["gemini_runtime_state"] = "connected"
                st.session_state["gemini_runtime_message"] = f"Connected · {config.gemini_model}"
            elif opt_result.fallback_reason:
                st.session_state["gemini_runtime_state"] = "temporarily_unavailable"
                st.session_state["gemini_runtime_message"] = opt_result.fallback_reason
        else:
            st.session_state["gemini_runtime_state"] = "offline"

        if opt_result.mode == "gemini" or not use_gemini:
            cache[cache_key] = opt_result
        st.session_state["builder_structured_resume"] = opt_result.optimized_resume
        st.session_state["builder_optimization_result"] = opt_result
        st.session_state["builder_bullet_decisions"] = {
            idx: True for idx in range(len(opt_result.bullet_changes))
        }
        mark_active_analysis_timestamp(
            opt_result.optimized_score.jd_match_score_pct,
            opt_status="Optimized (Gemini AI)" if opt_result.mode == "gemini" else "Optimized (Offline)",
        )
        _push_version_history(
            "Gemini Optimized" if opt_result.mode == "gemini" else "Offline Optimized",
            opt_result.optimized_resume,
            opt_result.optimized_score.jd_match_score_pct,
        )
        _bump_form_rev()
        status.update(
            label="Gemini AI optimization complete"
            if opt_result.mode == "gemini"
            else "Offline grounded optimization complete",
            state="complete",
            expanded=False,
        )
    st.toast("ATS resume ready", icon=":material/check_circle:")
    st.rerun()


def _score_color_tokens(score: float) -> tuple[str, str, str]:
    """Return (hex_color, badge_label, chip_class) for score cards (green/amber/red)."""
    if score >= 80.0:
        return "#22C55E", "Strong", "jobify-chip-explicit"
    if score >= 50.0:
        return "#F59E0B", "Moderate", "jobify-chip-inferred"
    return "#F43F5E", "Needs Work", "jobify-chip-missing"


def _render_score_card(title: str, score: float, prev_score: float, reason: str, formula: str) -> None:
    """Render a clean SaaS score card with compact progress bar and transparent formula."""
    bar_hex, tier_lbl, chip_cls = _score_color_tokens(score)
    delta = round(score - prev_score, 1)
    delta_txt = f"+{delta:.1f}" if delta > 0 else f"{delta:.1f}"
    card_html = (
        '<div class="jobify-score-card-top">'
        f'<strong style="color:#0F172A; font-size:0.95rem;">{html.escape(title)}</strong>'
        f'<span class="jobify-chip {chip_cls}">{html.escape(tier_lbl)}</span>'
        "</div>"
        '<div class="jobify-stat-num-row">'
        f'<span class="jobify-score-big">{score:.1f}%</span>'
        f'<span class="jobify-stat-pct">Original: {prev_score:.1f}% ({delta_txt}%)</span>'
        "</div>"
        '<div class="jobify-stat-bar-track">'
        f'<div class="jobify-stat-bar-fill" style="width:{min(100.0, max(0.0, score)):.1f}%; background-color:{bar_hex};"></div>'
        "</div>"
        f'<div class="jobify-stat-desc" style="margin-bottom:4px;">{html.escape(reason)}</div>'
        f'<div style="font-size:0.74rem; color:#475569;"><strong>Formula:</strong> {html.escape(formula)}</div>'
    )
    with st.container(border=True, height="stretch"):
        st.markdown(card_html, unsafe_allow_html=True)


# Restore builder JD text if saved in session.
if st.session_state.get("builder_jd_text") and not st.session_state.get("builder_jd_input"):
    st.session_state["builder_jd_input"] = st.session_state["builder_jd_text"]

structured_resume: StructuredResume | None = st.session_state.get("builder_structured_resume")
opt_res: ATSOptimizationResult | None = st.session_state.get("builder_optimization_result")
doc_result: ResumeDocumentResult | None = st.session_state.get("builder_doc_result")
rev = int(st.session_state.get("builder_form_rev", 0))
use_gemini_now = is_gemini_enabled(config)
g_state, g_msg = get_gemini_app_state(config)

# --- Polished Header & Honest 3-State Gemini Indicator ---
render_page_header(
    "ATS Resume Builder",
    "Build a job-specific, ATS-friendly resume with AI-powered optimization.",
    icon=":material/description:",
)

if g_state == "connected":
    st.markdown(
        f'<span class="jobify-chip jobify-chip-explicit">Connected</span> '
        f'<span style="color:#475569; font-size:0.84rem;">{html.escape(g_msg)}</span>',
        unsafe_allow_html=True,
    )
elif g_state == "temporarily_unavailable":
    st.markdown(
        f'<span class="jobify-chip jobify-chip-inferred">Temporarily Unavailable</span> '
        f'<span style="color:#475569; font-size:0.84rem;">{html.escape(g_msg)}</span>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<span class="jobify-chip jobify-chip-low">Offline Mode</span> '
        f'<span style="color:#475569; font-size:0.84rem;">{html.escape(g_msg)}</span>',
        unsafe_allow_html=True,
    )

# --- Four-Step Progress Indicator ---
step1_done = structured_resume is not None and bool(st.session_state.get("builder_jd_text", "").strip())
step2_done = structured_resume is not None
step3_done = opt_res is not None
current_step = 4 if opt_res is not None else (2 if structured_resume is not None else 1)


def _step_cls(num: int, is_done: bool) -> str:
    if num == current_step:
        return "is-active"
    if is_done:
        return "is-done"
    return ""


st.markdown(
    '<div class="jobify-stepper">'
    f'<div class="jobify-step-item {_step_cls(1, step1_done)}"><span class="jobify-step-circle">{"✓" if step1_done and current_step > 1 else "1"}</span><span>1. Upload Resume</span></div>'
    f'<div class="jobify-step-item {_step_cls(2, step2_done)}"><span class="jobify-step-circle">{"✓" if step2_done and current_step > 2 else "2"}</span><span>2. Review &amp; Edit</span></div>'
    f'<div class="jobify-step-item {_step_cls(3, step3_done)}"><span class="jobify-step-circle">{"✓" if step3_done and current_step > 3 else "3"}</span><span>3. Optimize &amp; Analyze</span></div>'
    f'<div class="jobify-step-item {_step_cls(4, False)}"><span class="jobify-step-circle">4</span><span>4. Preview &amp; Download</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

# --- Step 1: Two-Column Upload & Job Description ---
render_section_header("Step 1 · Upload Resume & Target Job Description", icon_name="upload", tone="indigo")

col_up, col_jd = st.columns(2, gap="medium", vertical_alignment="top")

with col_up:
    with st.container(border=True, height="stretch"):
        st.subheader("Upload Resume", icon=":material/upload_file:", anchor=False)
        uploaded = st.file_uploader(
            "PDF or DOCX resume",
            type=["pdf", "docx"],
            key="builder_file_uploader",
            help=f"Text-based PDF or DOCX files up to {config.max_pdf_size_mb} MB are supported.",
        )

        existing_pdf = st.session_state.get("pdf_result")
        if existing_pdf is not None and existing_pdf.success and uploaded is None:
            active_name = st.session_state.get("pdf_filename", "resume.pdf")
            if st.button(
                f"Use active Analyzer resume ({active_name})",
                icon=":material/content_copy:",
                key="builder_import_active_btn",
                width="stretch",
            ):
                doc_res = ResumeDocumentResult(
                    success=True,
                    file_type="pdf",
                    text=existing_pdf.text,
                    page_count=existing_pdf.page_count,
                    word_count=existing_pdf.word_count,
                    char_count=existing_pdf.char_count,
                    file_size_bytes=len(existing_pdf.text.encode("utf-8")),
                    formatting_issues=[],
                    warnings=list(existing_pdf.warnings),
                )
                parsed_imported = parse_structured_resume(existing_pdf.text)
                st.session_state["builder_doc_result"] = doc_res
                st.session_state["builder_filename"] = active_name
                st.session_state["builder_doc_digest"] = st.session_state.get("pdf_digest", "")
                st.session_state["builder_structured_resume"] = parsed_imported
                st.session_state["builder_optimization_result"] = None
                sync_active_resume_from_builder(doc_res, active_name, st.session_state.get("pdf_digest", ""))
                _push_version_history("Imported from Analyzer", parsed_imported)
                _bump_form_rev()
                st.rerun()

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            filename = str(uploaded.name)
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest == st.session_state.get("builder_suppressed_digest"):
                pass
            elif digest != st.session_state.get("builder_doc_digest"):
                st.session_state["builder_suppressed_digest"] = ""
                with st.spinner("Extracting resume structure..."):
                    doc_res = extract_resume_document(
                        raw_bytes,
                        filename=filename,
                        max_size_mb=config.max_pdf_size_mb,
                    )
                st.session_state["builder_doc_digest"] = digest
                st.session_state["builder_filename"] = filename
                st.session_state["builder_doc_result"] = doc_res
                st.session_state["builder_optimization_result"] = None
                st.session_state["builder_undo_stack"] = []
                st.session_state["builder_bullet_decisions"] = {}
                sync_active_resume_from_builder(doc_res, filename, digest)
                if doc_res.success:
                    parsed_up = parse_structured_resume(doc_res.text)
                    st.session_state["builder_structured_resume"] = parsed_up
                    _push_version_history("Original Extracted", parsed_up)
                    _bump_form_rev()
                else:
                    st.session_state["builder_structured_resume"] = None
                st.rerun()

        doc_result = st.session_state.get("builder_doc_result")
        if doc_result is not None:
            if doc_result.success:
                b_name = st.session_state.get("builder_filename", "resume")
                size_kb = max(1, round(doc_result.file_size_bytes / 1024))
                st.success(f"Extracted cleanly: **{b_name}**", icon=":material/check_circle:")
                strip_html = (
                    '<div class="jobify-upload-strip">'
                    '<div class="jobify-upload-stat">'
                    f'<div><div class="jobify-upload-stat-val">{doc_result.file_type.upper()} · {size_kb} KB</div>'
                    '<div class="jobify-upload-stat-lbl">Format &amp; Size</div></div></div>'
                    '<div class="jobify-upload-stat">'
                    f'<div><div class="jobify-upload-stat-val">{doc_result.page_count}</div>'
                    '<div class="jobify-upload-stat-lbl">Pages</div></div></div>'
                    '<div class="jobify-upload-stat">'
                    f'<div><div class="jobify-upload-stat-val">{doc_result.word_count:,}</div>'
                    '<div class="jobify-upload-stat-lbl">Words</div></div></div>'
                    "</div>"
                )
                st.markdown(strip_html, unsafe_allow_html=True)
                for warn_msg in doc_result.warnings:
                    st.warning(warn_msg, icon=":material/warning:")
                if doc_result.formatting_issues:
                    with st.expander(
                        f"Detected {len(doc_result.formatting_issues)} ATS formatting issue(s)",
                        expanded=False,
                    ):
                        for issue in doc_result.formatting_issues:
                            st.caption(f"• {issue}")
            else:
                st.error(doc_result.error_message or "Could not extract resume text.", icon=":material/error:")
        else:
            st.caption("Upload a PDF or DOCX resume to extract sections automatically.")
            if st.button(
                "Create a resume from scratch",
                icon=":material/add_circle_outline:",
                key="builder_start_blank_btn",
            ):
                blank = StructuredResume()
                st.session_state["builder_structured_resume"] = blank
                st.session_state["builder_optimization_result"] = None
                _push_version_history("Blank Draft", blank)
                _bump_form_rev()
                st.rerun()

with col_jd:
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Target Job Description", icon=":material/assignment:", anchor=False)
            if st.session_state.get("saved_jd_text") and not st.session_state.get("builder_jd_input"):
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    if st.button(
                        "Import Analyzer JD",
                        icon=":material/content_paste_go:",
                        key="builder_import_jd_btn",
                    ):
                        saved = st.session_state["saved_jd_text"]
                        st.session_state["builder_jd_text"] = saved
                        st.session_state["builder_jd_input"] = saved
                        st.rerun()

        builder_jd = st.text_area(
            "Paste the target job description",
            key="builder_jd_input",
            on_change=_sync_builder_jd,
            height=210,
            placeholder="Paste the full job description here, including the Required Skills section...",
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            optimize_clicked = st.button(
                "Generate ATS-Optimized Resume",
                type="primary",
                icon=":material/auto_fix_high:",
                key="builder_optimize_btn",
            )
            st.button(
                "Clear JD",
                icon=":material/backspace:",
                key="builder_clear_jd_btn",
                on_click=_clear_builder_jd_only,
                disabled=not bool(builder_jd.strip()),
            )
            with st.popover("Reset All", icon=":material/delete_outline:"):
                st.caption("Clears active resume, edits, optimization results, and version history.")
                st.button(
                    "Confirm Reset All",
                    type="primary",
                    icon=":material/delete_forever:",
                    key="builder_clear_btn",
                    on_click=_clear_builder_state,
                    width="stretch",
                )
        st.markdown(
            f'<span class="jobify-count-pill">{count_words(builder_jd):,} words · {len(builder_jd.strip()):,} chars</span>',
            unsafe_allow_html=True,
        )

structured_resume = st.session_state.get("builder_structured_resume")

# --- Step 2: Section-Wise Resume Editor with Add / Delete / Reorder / Undo / Validation ---
if structured_resume is not None:
    st.markdown('<div id="builder-editor-anchor"></div>', unsafe_allow_html=True)
    with st.container(horizontal=True, vertical_alignment="center"):
        render_section_header("Step 2 · Review & Edit Resume Sections", icon_name="checklist", tone="teal")
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            undo_stack: list[StructuredResume] = st.session_state.get("builder_undo_stack", [])
            if st.button(
                f"Undo ({len(undo_stack)})",
                icon=":material/undo:",
                key="builder_undo_btn",
                disabled=not bool(undo_stack),
            ):
                prev_resume = undo_stack.pop()
                st.session_state["builder_structured_resume"] = prev_resume
                _refresh_optimization_result(
                    prev_resume,
                    builder_jd,
                    st.session_state.get("builder_optimization_result"),
                    change_note="Undid last resume edit.",
                )
                _bump_form_rev()
                st.toast("Reverted to previous snapshot", icon=":material/undo:")
                st.rerun()

    if st.session_state.get("builder_section_notice"):
        st.info(st.session_state.pop("builder_section_notice"), icon=":material/info:")

    field_warnings = _validate_structured_fields(structured_resume)
    for fw in field_warnings:
        st.warning(fw, icon=":material/error_outline:")

    regen_label = "Regenerate with Gemini" if use_gemini_now else "Refine Section (Offline)"

    with st.container(border=True):
        tab_contact, tab_summary, tab_skills, tab_exp, tab_proj, tab_edu, tab_certs, tab_add = st.tabs(
            [
                "Personal Info",
                "Professional Summary",
                "Technical Skills",
                "Work Experience",
                "Projects",
                "Education",
                "Certifications",
                "Additional Info",
            ]
        )

        with tab_contact:
            c1, c2 = st.columns(2, gap="small")
            with c1:
                st.text_input("Full Name *", value=structured_resume.full_name, key=f"bld_name_{rev}")
                st.text_input("Email *", value=structured_resume.email, key=f"bld_email_{rev}")
                st.text_input(
                    "Location (City, State / Country)",
                    value=structured_resume.location,
                    key=f"bld_location_{rev}",
                    placeholder="e.g., Bengaluru, India",
                )
            with c2:
                st.text_input("Target Role / Headline", value=structured_resume.target_role, key=f"bld_role_{rev}")
                st.text_input("Phone", value=structured_resume.phone, key=f"bld_phone_{rev}")
                st.text_input("Portfolio / LinkedIn / GitHub", value=structured_resume.links, key=f"bld_links_{rev}")

        with tab_summary:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Concise 2–3 sentence summary grounded in verified skills and projects.")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    if st.button(regen_label, icon=":material/auto_awesome:", key="regen_summary_btn"):
                        _handle_section_regeneration("Summary", structured_resume, rev, builder_jd)
            st.text_area(
                "Professional Summary",
                value=structured_resume.summary,
                height=110,
                key=f"bld_summary_{rev}",
                label_visibility="collapsed",
                placeholder="Write or generate a role-aligned summary...",
            )

        with tab_skills:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Organize by category (`Category: skill1, skill2` on each line).")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    if st.button(regen_label, icon=":material/auto_awesome:", key="regen_skills_btn"):
                        _handle_section_regeneration("Skills", structured_resume, rev, builder_jd)
            st.text_area(
                "Technical Skills",
                value=_format_skill_categories_text(structured_resume),
                height=130,
                key=f"bld_skills_{rev}",
                label_visibility="collapsed",
                placeholder="Languages: Python, SQL\nBackend: FastAPI, REST API\nDatabases: PostgreSQL",
            )

        with tab_exp:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Add, edit, reorder, or delete Work/Internship entries.")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    if structured_resume.experience and st.button(
                        regen_label, icon=":material/auto_awesome:", key="regen_exp_btn"
                    ):
                        _handle_section_regeneration("Experience", structured_resume, rev, builder_jd)

            if not structured_resume.experience:
                st.caption("No Work/Internship entries yet.")
            for idx, entry in enumerate(structured_resume.experience):
                with st.expander(f"{entry.role or 'Role'} — {entry.organization or 'Organization'}", expanded=(idx == 0)):
                    ec1, ec2, ec3 = st.columns(3, gap="small")
                    with ec1:
                        st.text_input("Role Title", value=entry.role, key=f"bld_exp_role_{idx}_{rev}")
                    with ec2:
                        st.text_input("Company / Organization", value=entry.organization, key=f"bld_exp_org_{idx}_{rev}")
                    with ec3:
                        st.text_input("Dates / Duration", value=entry.period, key=f"bld_exp_period_{idx}_{rev}")
                    st.text_area(
                        "Bullets (one per line)",
                        value="\n".join(entry.bullets),
                        height=100,
                        key=f"bld_exp_bullets_{idx}_{rev}",
                    )
                    ctrl_cols = st.columns(3, gap="small")
                    with ctrl_cols[0]:
                        if st.button("Move Up", icon=":material/arrow_upward:", key=f"bld_exp_up_{idx}", disabled=(idx == 0)):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            edited.experience[idx - 1], edited.experience[idx] = edited.experience[idx], edited.experience[idx - 1]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()
                    with ctrl_cols[1]:
                        if st.button("Move Down", icon=":material/arrow_downward:", key=f"bld_exp_dn_{idx}", disabled=(idx == len(structured_resume.experience) - 1)):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            edited.experience[idx + 1], edited.experience[idx] = edited.experience[idx], edited.experience[idx + 1]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()
                    with ctrl_cols[2]:
                        if st.button("Delete Entry", icon=":material/delete:", key=f"bld_exp_del_{idx}"):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            del edited.experience[idx]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()

            if st.button("Add Work Experience", icon=":material/add:", key="bld_add_exp_btn"):
                edited = _load_structured_from_editor(structured_resume, rev)
                _push_undo_snapshot(edited)
                edited.experience.append(ResumeExperienceEntry(role="Role Title", bullets=[""]))
                st.session_state["builder_structured_resume"] = edited
                _bump_form_rev()
                st.rerun()

        with tab_proj:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Add, edit, reorder, or delete Project entries.")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    if structured_resume.projects and st.button(
                        regen_label, icon=":material/auto_awesome:", key="regen_proj_btn"
                    ):
                        _handle_section_regeneration("Projects", structured_resume, rev, builder_jd)

            if not structured_resume.projects:
                st.caption("No Projects yet.")
            for idx, proj in enumerate(structured_resume.projects):
                with st.expander(f"{proj.name or 'Project'}", expanded=(idx == 0)):
                    pc1, pc2 = st.columns(2, gap="small")
                    with pc1:
                        st.text_input("Project Name", value=proj.name, key=f"bld_proj_name_{idx}_{rev}")
                    with pc2:
                        st.text_input("Technologies", value=proj.technologies, key=f"bld_proj_tech_{idx}_{rev}")
                    st.text_area(
                        "Bullets (one per line)",
                        value="\n".join(proj.bullets),
                        height=100,
                        key=f"bld_proj_bullets_{idx}_{rev}",
                    )
                    pctrl = st.columns(3, gap="small")
                    with pctrl[0]:
                        if st.button("Move Up", icon=":material/arrow_upward:", key=f"bld_proj_up_{idx}", disabled=(idx == 0)):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            edited.projects[idx - 1], edited.projects[idx] = edited.projects[idx], edited.projects[idx - 1]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()
                    with pctrl[1]:
                        if st.button("Move Down", icon=":material/arrow_downward:", key=f"bld_proj_dn_{idx}", disabled=(idx == len(structured_resume.projects) - 1)):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            edited.projects[idx + 1], edited.projects[idx] = edited.projects[idx], edited.projects[idx + 1]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()
                    with pctrl[2]:
                        if st.button("Delete Project", icon=":material/delete:", key=f"bld_proj_del_{idx}"):
                            edited = _load_structured_from_editor(structured_resume, rev)
                            _push_undo_snapshot(edited)
                            del edited.projects[idx]
                            st.session_state["builder_structured_resume"] = edited
                            _bump_form_rev()
                            st.rerun()

            if st.button("Add Project", icon=":material/add:", key="bld_add_proj_btn"):
                edited = _load_structured_from_editor(structured_resume, rev)
                _push_undo_snapshot(edited)
                edited.projects.append(ResumeProjectEntry(name="Project Name", bullets=[""]))
                st.session_state["builder_structured_resume"] = edited
                _bump_form_rev()
                st.rerun()

        with tab_edu:
            st.text_area(
                "Education (one entry per line)",
                value="\n".join(structured_resume.education),
                height=110,
                key=f"bld_edu_{rev}",
            )

        with tab_certs:
            st.text_area(
                "Certifications & Achievements (one entry per line)",
                value="\n".join(structured_resume.certifications),
                height=110,
                key=f"bld_cert_{rev}",
            )

        with tab_add:
            st.text_area(
                "Additional Information (Strengths, Spoken Languages, Extracurriculars — one per line)",
                value="\n".join(structured_resume.additional_info),
                height=110,
                key=f"bld_add_{rev}",
            )

        if st.button(
            "Save Manual Edits & Recalculate Scores",
            icon=":material/save:",
            key="bld_apply_edits_btn",
        ):
            _push_undo_snapshot(structured_resume)
            edited_resume = _load_structured_from_editor(structured_resume, rev)
            st.session_state["builder_structured_resume"] = edited_resume
            st.session_state["active_resume_upload_status"] = "Edited"
            _refresh_optimization_result(
                edited_resume,
                builder_jd,
                st.session_state.get("builder_optimization_result"),
            )
            _push_version_history("Manual Save", edited_resume)
            st.toast("Edits saved to preview and scores", icon=":material/check_circle:")
            st.rerun()

# --- Execute Full Optimization ---
if optimize_clicked:
    _run_full_optimization(structured_resume, rev, builder_jd, force_refresh=False)

# --- Step 3: ATS Intelligence Dashboard, Insights & Accept/Reject Comparison ---
opt_res = st.session_state.get("builder_optimization_result")
if opt_res is not None:
    render_section_header("Step 3 · ATS Intelligence Dashboard & AI Insights", icon_name="chart", tone="indigo")

    with st.container(horizontal=True, vertical_alignment="center"):
        if opt_res.mode == "gemini":
            st.badge("Generated by Gemini AI", icon=":material/auto_awesome:", color="violet")
        else:
            st.badge("Offline Generated", icon=":material/rule:", color="gray")
        if use_gemini_now and opt_res.mode == "offline":
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if st.button(
                    "Retry Gemini",
                    icon=":material/refresh:",
                    key="builder_retry_gemini_btn",
                ):
                    _run_full_optimization(structured_resume, rev, builder_jd, force_refresh=True)

    if opt_res.fallback_reason:
        st.warning(opt_res.fallback_reason, icon=":material/warning:")

    st.caption(opt_res.score_disclaimer)

    # Separated 3 Score Cards with Formulas
    sc1, sc2, sc3 = st.columns(3, gap="medium")
    with sc1:
        _render_score_card(
            "Resume–JD Match Score",
            opt_res.optimized_score.jd_match_score_pct,
            opt_res.original_score.jd_match_score_pct,
            opt_res.optimized_score.jd_match_reason,
            opt_res.optimized_score.jd_match_formula,
        )
    with sc2:
        _render_score_card(
            "ATS Formatting Score",
            opt_res.optimized_score.ats_formatting_score,
            opt_res.original_score.ats_formatting_score,
            opt_res.optimized_score.formatting_reason,
            opt_res.optimized_score.formatting_formula,
        )
    with sc3:
        _render_score_card(
            "Section Completeness Score",
            opt_res.optimized_score.section_completeness_score,
            opt_res.original_score.section_completeness_score,
            opt_res.optimized_score.section_completeness_reason,
            opt_res.optimized_score.completeness_formula,
        )

    tab_insights, tab_compare, tab_keywords, tab_format, tab_history = st.tabs(
        [
            "AI Insights & Completeness",
            "Before vs. After (Accept / Reject)",
            "Missing Keyword Intelligence",
            "Formatting Audit & Advice",
            "Version History & Report",
        ]
    )

    with tab_insights:
        ins_l, ins_r = st.columns(2, gap="medium")
        with ins_l:
            with st.container(border=True, height="stretch"):
                st.markdown("**What Was Improved**")
                for ch in opt_res.changes_made:
                    st.markdown(f"- {ch}")
                st.markdown("**Experience & Education Alignment**")
                st.markdown(f"- **Education:** {opt_res.education_alignment}")
                if opt_res.relevant_experience:
                    for rel in opt_res.relevant_experience:
                        st.markdown(f"- {rel}")
                st.markdown("**Skills to Highlight Better**")
                if opt_res.skills_to_highlight_better:
                    render_skill_chips(opt_res.skills_to_highlight_better, "Inferred")
                else:
                    st.caption("All matched skills are highlighted cleanly.")

        with ins_r:
            with st.container(border=True, height="stretch"):
                st.markdown("**Resume Completeness Checklist**")
                for sec in opt_res.optimized_score.completed_sections:
                    st.markdown(f"- :green[✓] {sec}")
                for m_sec in opt_res.optimized_score.missing_sections:
                    st.markdown(f"- :red[✕] {m_sec} *(missing)*")

                st.markdown("**Keyword Coverage**")
                if opt_res.optimized_score.explicit_keywords:
                    render_skill_chips(opt_res.optimized_score.explicit_keywords, "Explicit")
                if opt_res.optimized_score.inferred_keywords:
                    render_skill_chips(opt_res.optimized_score.inferred_keywords, "Inferred")

    with tab_compare:
        cmp_l, cmp_r = st.columns(2, gap="medium")
        with cmp_l:
            st.markdown("**Original Professional Summary**")
            st.markdown(
                f'<div class="jobify-compare-block">{html.escape(opt_res.summary_before or "No summary in original resume.")}</div>',
                unsafe_allow_html=True,
            )
        with cmp_r:
            st.markdown("**Improved ATS Summary**")
            st.markdown(
                f'<div class="jobify-compare-block is-improved">{html.escape(opt_res.summary_after)}</div>',
                unsafe_allow_html=True,
            )

        if opt_res.bullet_changes:
            st.markdown("**Bullet Changes — Accept or Keep Original**")
            decisions: dict[int, bool] = st.session_state.setdefault("builder_bullet_decisions", {})
            for b_idx, (orig_b, new_b) in enumerate(opt_res.bullet_changes):
                current_choice = decisions.get(b_idx, True)
                bc1, bc2, bc3 = st.columns([1.4, 1.4, 0.7], gap="small")
                with bc1:
                    st.markdown(
                        f'<div class="jobify-compare-block"><strong>Before:</strong> {html.escape(orig_b)}</div>',
                        unsafe_allow_html=True,
                    )
                with bc2:
                    st.markdown(
                        f'<div class="jobify-compare-block is-improved"><strong>After:</strong> {html.escape(new_b)}</div>',
                        unsafe_allow_html=True,
                    )
                with bc3:
                    accepted = st.toggle(
                        "Accept rewrite",
                        value=current_choice,
                        key=f"bullet_accept_toggle_{b_idx}",
                    )
                    if accepted != current_choice:
                        decisions[b_idx] = accepted
                        latest_r = st.session_state.get("builder_structured_resume") or opt_res.optimized_resume
                        updated_r = _apply_bullet_accept_reject(latest_r, orig_b, new_b, accepted)
                        st.session_state["builder_structured_resume"] = updated_r
                        _refresh_optimization_result(
                            updated_r,
                            builder_jd,
                            opt_res,
                            change_note=f"{'Accepted' if accepted else 'Reverted'} bullet change #{b_idx + 1}.",
                        )
                        _bump_form_rev()
                        st.rerun()
        else:
            st.caption("Existing bullets retained as already strong and concise.")

    with tab_keywords:
        kw1, kw2, kw3 = st.columns(3, gap="medium")
        with kw1:
            with st.container(border=True, height="stretch"):
                st.markdown("**Matched (Explicit)**")
                if opt_res.optimized_score.explicit_keywords:
                    render_skill_chips(opt_res.optimized_score.explicit_keywords, "Explicit")
                else:
                    st.caption("No direct keyword matches yet.")
        with kw2:
            with st.container(border=True, height="stretch"):
                st.markdown("**Partial / Evidence-Inferred**")
                combined_partial = list(dict.fromkeys(opt_res.optimized_score.inferred_keywords + opt_res.added_relevant_keywords))
                if combined_partial:
                    render_skill_chips(combined_partial, "Inferred")
                else:
                    st.caption("No inferred skills.")
        with kw3:
            with st.container(border=True, height="stretch"):
                st.markdown("**Missing JD Keywords**")
                if opt_res.missing_keywords:
                    render_skill_chips(opt_res.missing_keywords, "Missing")
                else:
                    st.caption("Zero missing JD keywords.")

        if opt_res.missing_keyword_insights:
            st.markdown("**Missing Keyword Details (Never Added Automatically)**")
            for insight in opt_res.missing_keyword_insights:
                with st.container(border=True):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**{insight.keyword}** · `{insight.requirement_type}`")
                        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                            st.markdown(priority_badge_markdown(insight.importance), unsafe_allow_html=True)
                    st.caption(f"**Why it matters:** {insight.why_it_matters}")
                    st.caption(f"**Suggested section:** {insight.suggested_section}")

            with st.container(border=True):
                st.markdown("**Confirm Skills You Genuinely Possess**")
                chosen_extra = st.multiselect(
                    "Select missing JD skills ONLY if you already have authentic experience with them:",
                    options=opt_res.missing_keywords,
                    default=[],
                    key="builder_confirm_extra_skills",
                )
                if st.button(
                    "Add Confirmed Skills & Recalculate",
                    key="builder_add_confirmed_btn",
                    icon=":material/add_task:",
                ):
                    latest_resume = st.session_state.get("builder_structured_resume") or opt_res.optimized_resume
                    _push_undo_snapshot(latest_resume)
                    existing_l = {s.lower() for s in latest_resume.skills}
                    added_now: list[str] = []
                    for sk in chosen_extra:
                        if sk.lower() not in existing_l:
                            added_now.append(sk)
                            existing_l.add(sk.lower())
                    if added_now:
                        auto_cats = categorize_skills_list(added_now)
                        for cat, vals in auto_cats.items():
                            latest_resume.skill_categories.setdefault(cat, []).extend(vals)
                        latest_resume.skills = flatten_skill_categories(latest_resume.skill_categories)
                    st.session_state["builder_structured_resume"] = latest_resume
                    _refresh_optimization_result(
                        latest_resume,
                        builder_jd,
                        opt_res,
                        added_extra=added_now,
                        change_note=f"Confirmed genuine skills: {', '.join(added_now)}" if added_now else None,
                    )
                    _push_version_history("Confirmed Skills", latest_resume)
                    _bump_form_rev()
                    st.rerun()

    with tab_format:
        fm_l, fm_r = st.columns(2, gap="medium")
        with fm_l:
            with st.container(border=True, height="stretch"):
                st.markdown("**8-Point ATS Formatting Audit**")
                for chk in opt_res.formatting_audit:
                    icon_txt = ":green[✓]" if chk.passed else ":amber[!]"
                    st.markdown(f"- {icon_txt} **{chk.check_name}:** {chk.detail}")
        with fm_r:
            with st.container(border=True, height="stretch"):
                st.markdown("**Weak Content & Quality Recommendations**")
                if opt_res.weak_content_findings:
                    for wf in opt_res.weak_content_findings:
                        st.markdown(f"- {wf}")
                for rec in opt_res.recommended_improvements:
                    st.markdown(f"- {rec}")
        if opt_res.section_improvements:
            for imp in opt_res.section_improvements[:3]:
                render_improvement_card(imp)

    with tab_history:
        report_md = build_ats_analysis_report_markdown(opt_res)
        st.download_button(
            "Download ATS Analysis Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="jobify_ats_analysis_report.md",
            mime="text/markdown",
            icon=":material/analytics:",
            key="builder_download_report_btn",
        )
        history_list: list[dict[str, object]] = st.session_state.get("builder_version_history", [])
        if history_list:
            st.markdown("**Resume Version History**")
            for v_idx, entry in enumerate(reversed(history_list)):
                orig_pos = len(history_list) - 1 - v_idx
                score_note = f" · JD Match {entry['score']:.1f}%" if entry.get("score") is not None else ""
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{entry['label']}** ({entry['timestamp']}{score_note})")
                    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                        if st.button("Restore", key=f"restore_ver_{orig_pos}", icon=":material/history:"):
                            _push_undo_snapshot(structured_resume)
                            restored = copy.deepcopy(entry["resume"])
                            st.session_state["builder_structured_resume"] = restored
                            _refresh_optimization_result(restored, builder_jd, opt_res, change_note=f"Restored version: {entry['label']}.")
                            _bump_form_rev()
                            st.rerun()

# --- Step 4: Preview, Verified A4 PDF & DOCX Downloads ---
active_resume_for_preview = st.session_state.get("builder_structured_resume")
if active_resume_for_preview is not None:
    render_section_header("Step 4 · Preview Template & Download (A4)", icon_name="sparkles", tone="teal")

    tpl_names: list[TemplateName] = ["Professional", "Minimal", "Technical"]
    selected_template: TemplateName = st.radio(
        "Change Template",
        options=tpl_names,
        horizontal=True,
        key="builder_template",
    )

    live_rev = int(st.session_state.get("builder_form_rev", 0))
    preview_resume = _load_structured_from_editor(active_resume_for_preview, live_rev)

    resume_json = json.dumps(dataclasses.asdict(preview_resume), sort_keys=True)
    pdf_bytes, docx_bytes, pdf_pages, pdf_ok, pdf_issues, docx_ok, docx_issues = _cached_export_bundle(
        resume_json,
        selected_template,
    )

    page_word = "page" if pdf_pages == 1 else "pages"
    tpl_meta = TEMPLATE_METADATA[selected_template]
    verified_badge = "Verified A4 PDF & DOCX" if (pdf_ok and docx_ok) else "Export warnings"

    st.caption(
        f"**Template:** {selected_template} ({tpl_meta['audience']}) · "
        f"**A4 Length:** {pdf_pages} {page_word} · **{verified_badge}**"
    )
    if not (pdf_ok and docx_ok):
        for issue in pdf_issues + docx_issues:
            st.warning(issue, icon=":material/warning:")

    safe_slug = "".join(
        ch if ch.isalnum() else "_" for ch in (preview_resume.full_name or "resume").strip().lower()
    ).strip("_") or "resume"
    tpl_slug = selected_template.lower()

    act_cols = st.columns([1.3, 1.3, 0.9, 0.9], gap="small")
    with act_cols[0]:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"{safe_slug}_{tpl_slug}_ats.pdf",
            mime="application/pdf",
            type="primary",
            icon=":material/picture_as_pdf:",
            key="builder_download_pdf_btn",
            width="stretch",
        )
    with act_cols[1]:
        st.download_button(
            "Download DOCX",
            data=docx_bytes,
            file_name=f"{safe_slug}_{tpl_slug}_ats.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            icon=":material/description:",
            key="builder_download_docx_btn",
            width="stretch",
        )
    with act_cols[2]:
        if st.button("Regenerate Resume", icon=":material/refresh:", key="builder_regen_full_btn", width="stretch"):
            _run_full_optimization(active_resume_for_preview, live_rev, builder_jd, force_refresh=True)
    with act_cols[3]:
        st.link_button(
            "Edit Resume",
            url="#builder-editor-anchor",
            icon=":material/edit:",
            width="stretch",
        )

    st.markdown(
        build_resume_html_document(preview_resume, template_name=selected_template, for_pdf=False),
        unsafe_allow_html=True,
    )

st.divider()
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Finished building your ATS resume?** Return to the workspace overview.")
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            if st.button(
                "Back to Overview",
                type="primary",
                icon=":material/dashboard:",
                key="builder_back_to_overview",
            ):
                st.switch_page("app_pages/overview.py")
