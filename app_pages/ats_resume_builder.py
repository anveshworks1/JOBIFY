"""ATS-Friendly Resume Builder page: upload PDF/DOCX, edit, optimize for a JD, preview templates, and export."""

from __future__ import annotations

import hashlib
import html

import streamlit as st

from src.config import get_config
from src.resume_exporter import export_resume_to_docx, export_resume_to_pdf
from src.resume_optimizer import (
    ATSOptimizationResult,
    compute_ats_score_snapshot,
    optimize_resume_for_jd,
)
from src.resume_parser import (
    ResumeDocumentResult,
    ResumeExperienceEntry,
    ResumeProjectEntry,
    StructuredResume,
    extract_resume_document,
    parse_structured_resume,
    render_structured_resume_text,
)
from src.resume_templates import TEMPLATE_METADATA, TemplateName, build_resume_html_document
from src.ui_helpers import (
    is_gemini_enabled,
    render_improvement_card,
    render_match_gauge,
    render_page_header,
    render_section_header,
    render_skill_chips,
)
from src.utils import count_words

config = get_config()


def _bump_form_rev() -> None:
    """Increment editor widget revision so parsed/optimized values refresh cleanly."""
    st.session_state["builder_form_rev"] = int(st.session_state.get("builder_form_rev", 0)) + 1


def _sync_builder_jd() -> None:
    """Persist builder JD text outside widget key across multipage navigation."""
    st.session_state["builder_jd_text"] = st.session_state.get("builder_jd_input", "")


def _clear_builder_state() -> None:
    """Reset ATS Resume Builder state without erasing unrelated session data."""
    st.session_state["builder_doc_result"] = None
    st.session_state["builder_doc_digest"] = ""
    st.session_state["builder_filename"] = ""
    st.session_state["builder_structured_resume"] = None
    st.session_state["builder_jd_text"] = ""
    st.session_state["builder_jd_input"] = ""
    st.session_state["builder_optimization_result"] = None
    st.session_state["builder_confirmed_skills"] = []
    _bump_form_rev()


def _load_structured_from_editor(current: StructuredResume, rev: int) -> StructuredResume:
    """Read manually edited form fields back into a StructuredResume."""
    full_name = str(st.session_state.get(f"bld_name_{rev}", current.full_name)).strip()
    target_role = str(st.session_state.get(f"bld_role_{rev}", current.target_role)).strip()
    email = str(st.session_state.get(f"bld_email_{rev}", current.email)).strip()
    phone = str(st.session_state.get(f"bld_phone_{rev}", current.phone)).strip()
    location = str(st.session_state.get(f"bld_location_{rev}", current.location)).strip()
    links = str(st.session_state.get(f"bld_links_{rev}", current.links)).strip()
    summary = str(st.session_state.get(f"bld_summary_{rev}", current.summary)).strip()

    skills_raw = str(st.session_state.get(f"bld_skills_{rev}", ", ".join(current.skills)))
    skills = []
    seen_skills: set[str] = set()
    for token in skills_raw.replace("\n", ",").split(","):
        cleaned = token.strip()
        if cleaned and cleaned.lower() not in seen_skills:
            seen_skills.add(cleaned.lower())
            skills.append(cleaned)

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

    return StructuredResume(
        full_name=full_name or "Candidate Name",
        target_role=target_role,
        email=email,
        phone=phone,
        location=location,
        links=links,
        summary=summary,
        skills=skills,
        experience=exp_entries,
        projects=proj_entries,
        education=education,
        certifications=certifications,
    )


# Restore builder JD text if saved in session (or pre-fill from Resume Analyzer if blank).
if not st.session_state.get("builder_jd_text") and st.session_state.get("saved_jd_text"):
    st.session_state["builder_jd_text"] = st.session_state["saved_jd_text"]
if st.session_state.get("builder_jd_text") and not st.session_state.get("builder_jd_input"):
    st.session_state["builder_jd_input"] = st.session_state["builder_jd_text"]

render_page_header(
    "ATS Resume Builder",
    "Upload a PDF or DOCX resume, refine extracted details, optimize for a job description, and export an ATS-ready resume.",
    icon=":material/description:",
)

# --- Step 1: Upload Resume (PDF/DOCX) & Paste Job Description ---
render_section_header("Step 1 · Upload Resume & Target Job Description", icon_name="upload", tone="indigo")

col_up, col_jd = st.columns(2, gap="medium", vertical_alignment="top")

with col_up:
    with st.container(border=True):
        st.subheader("Upload Resume (PDF or DOCX)", icon=":material/upload_file:", anchor=False)
        uploaded = st.file_uploader(
            "Upload your existing resume (PDF or DOCX)",
            type=["pdf", "docx"],
            key="builder_file_uploader",
            help=f"Text-based PDF or DOCX files up to {config.max_pdf_size_mb} MB are supported.",
        )

        # Allow importing active Resume Analyzer upload if user already uploaded one in session.
        existing_pdf = st.session_state.get("pdf_result")
        if existing_pdf is not None and existing_pdf.success and uploaded is None:
            active_name = st.session_state.get("pdf_filename", "resume.pdf")
            if st.button(
                f"Import active resume ({active_name})",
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
                    formatting_issues=[],
                    warnings=list(existing_pdf.warnings),
                )
                st.session_state["builder_doc_result"] = doc_res
                st.session_state["builder_filename"] = active_name
                st.session_state["builder_doc_digest"] = st.session_state.get("pdf_digest", "")
                st.session_state["builder_structured_resume"] = parse_structured_resume(existing_pdf.text)
                st.session_state["builder_optimization_result"] = None
                st.session_state["builder_confirmed_skills"] = []
                _bump_form_rev()
                st.rerun()

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            filename = str(uploaded.name)
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest != st.session_state.get("builder_doc_digest"):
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
                st.session_state["builder_confirmed_skills"] = []
                if doc_res.success:
                    st.session_state["builder_structured_resume"] = parse_structured_resume(doc_res.text)
                    _bump_form_rev()
                else:
                    st.session_state["builder_structured_resume"] = None

        doc_result: ResumeDocumentResult | None = st.session_state.get("builder_doc_result")
        if doc_result is not None:
            if doc_result.success:
                b_name = st.session_state.get("builder_filename", "resume")
                st.success(f"Loaded: **{b_name}** ({doc_result.file_type.upper()})", icon=":material/check_circle:")
                strip_html = (
                    '<div class="jobify-upload-strip">'
                    '<div class="jobify-upload-stat">'
                    f'<div><div class="jobify-upload-stat-val">{doc_result.file_type.upper()}</div>'
                    '<div class="jobify-upload-stat-lbl">Format</div></div></div>'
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
                        f"Detected {len(doc_result.formatting_issues)} ATS formatting issue(s) in source file",
                        expanded=False,
                    ):
                        for issue in doc_result.formatting_issues:
                            st.caption(f"• {issue}")
            else:
                st.error(doc_result.error_message or "Could not extract resume text.", icon=":material/error:")
        else:
            st.caption("Upload a PDF or DOCX resume to auto-populate editable sections.")
            if st.button(
                "Or create a resume from scratch",
                icon=":material/add_circle_outline:",
                key="builder_start_blank_btn",
            ):
                st.session_state["builder_structured_resume"] = StructuredResume()
                st.session_state["builder_optimization_result"] = None
                _bump_form_rev()
                st.rerun()

        st.markdown(
            '<div class="jobify-privacy-box">'
            "<span>Uploaded resumes stay in this session. When Gemini AI is enabled, text is sent to Google's Gemini API without inventing facts.</span>"
            "</div>",
            unsafe_allow_html=True,
        )

with col_jd:
    with st.container(border=True):
        st.subheader("Target Job Description", icon=":material/assignment:", anchor=False)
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
                "Clear Builder",
                icon=":material/delete_outline:",
                key="builder_clear_btn",
                on_click=_clear_builder_state,
            )
            st.markdown(
                f'<span class="jobify-count-pill">{count_words(builder_jd):,} words · {len(builder_jd.strip()):,} chars</span>',
                unsafe_allow_html=True,
            )

# --- Step 2: Review & Edit Extracted Resume Details ---
structured_resume: StructuredResume | None = st.session_state.get("builder_structured_resume")
rev = int(st.session_state.get("builder_form_rev", 0))

if structured_resume is not None:
    st.divider()
    render_section_header("Step 2 · Review & Edit Extracted Resume Details", icon_name="checklist", tone="teal")
    with st.container(border=True):
        st.caption(
            "All fields below are auto-extracted from your uploaded file. Edit anything before or after optimization."
        )
        tab_contact, tab_summary, tab_exp, tab_proj, tab_edu = st.tabs(
            ["Contact & Header", "Summary & Skills", "Experience", "Projects", "Education & Certs"]
        )

        with tab_contact:
            c1, c2 = st.columns(2, gap="small")
            with c1:
                st.text_input("Full Name", value=structured_resume.full_name, key=f"bld_name_{rev}")
                st.text_input("Email", value=structured_resume.email, key=f"bld_email_{rev}")
                st.text_input("Location", value=structured_resume.location, key=f"bld_location_{rev}")
            with c2:
                st.text_input("Target Role / Headline", value=structured_resume.target_role, key=f"bld_role_{rev}")
                st.text_input("Phone", value=structured_resume.phone, key=f"bld_phone_{rev}")
                st.text_input("Links (GitHub, LinkedIn, Portfolio)", value=structured_resume.links, key=f"bld_links_{rev}")

        with tab_summary:
            st.text_area(
                "Professional Summary",
                value=structured_resume.summary,
                height=110,
                key=f"bld_summary_{rev}",
                placeholder="Concise 2-3 sentence summary grounded in your verified background...",
            )
            st.text_area(
                "Skills (comma-separated)",
                value=", ".join(structured_resume.skills),
                height=90,
                key=f"bld_skills_{rev}",
                placeholder="Python, SQL, FastAPI, Git, Docker...",
            )

        with tab_exp:
            if not structured_resume.experience:
                st.caption("No formal Work/Internship entries extracted. Add one below if applicable.")
            for idx, entry in enumerate(structured_resume.experience):
                with st.expander(f"Experience {idx + 1}: {entry.role or 'Untitled Role'}", expanded=(idx == 0)):
                    ec1, ec2, ec3 = st.columns(3, gap="small")
                    with ec1:
                        st.text_input("Role Title", value=entry.role, key=f"bld_exp_role_{idx}_{rev}")
                    with ec2:
                        st.text_input("Company / Organization", value=entry.organization, key=f"bld_exp_org_{idx}_{rev}")
                    with ec3:
                        st.text_input("Dates / Duration", value=entry.period, key=f"bld_exp_period_{idx}_{rev}")
                    st.text_area(
                        "Achievement Bullets (one per line)",
                        value="\n".join(entry.bullets),
                        height=105,
                        key=f"bld_exp_bullets_{idx}_{rev}",
                    )
            if st.button("Add Experience Entry", icon=":material/add:", key="bld_add_exp_btn"):
                edited = _load_structured_from_editor(structured_resume, rev)
                edited.experience.append(ResumeExperienceEntry(role="Role Title", bullets=[""]))
                st.session_state["builder_structured_resume"] = edited
                _bump_form_rev()
                st.rerun()

        with tab_proj:
            if not structured_resume.projects:
                st.caption("No Projects extracted yet. Add one below to highlight practical engineering work.")
            for idx, proj in enumerate(structured_resume.projects):
                with st.expander(f"Project {idx + 1}: {proj.name or 'Untitled Project'}", expanded=(idx == 0)):
                    pc1, pc2 = st.columns(2, gap="small")
                    with pc1:
                        st.text_input("Project Name", value=proj.name, key=f"bld_proj_name_{idx}_{rev}")
                    with pc2:
                        st.text_input("Tech Stack Used", value=proj.technologies, key=f"bld_proj_tech_{idx}_{rev}")
                    st.text_area(
                        "Project Bullets (one per line)",
                        value="\n".join(proj.bullets),
                        height=105,
                        key=f"bld_proj_bullets_{idx}_{rev}",
                    )
            if st.button("Add Project Entry", icon=":material/add:", key="bld_add_proj_btn"):
                edited = _load_structured_from_editor(structured_resume, rev)
                edited.projects.append(ResumeProjectEntry(name="Project Name", bullets=[""]))
                st.session_state["builder_structured_resume"] = edited
                _bump_form_rev()
                st.rerun()

        with tab_edu:
            st.text_area(
                "Education (one entry per line)",
                value="\n".join(structured_resume.education),
                height=95,
                key=f"bld_edu_{rev}",
            )
            st.text_area(
                "Certifications & Achievements (one entry per line)",
                value="\n".join(structured_resume.certifications),
                height=95,
                key=f"bld_cert_{rev}",
            )

        if st.button(
            "Save Manual Edits to Preview & Score",
            icon=":material/save:",
            key="bld_apply_edits_btn",
        ):
            edited_resume = _load_structured_from_editor(structured_resume, rev)
            st.session_state["builder_structured_resume"] = edited_resume
            opt_existing: ATSOptimizationResult | None = st.session_state.get("builder_optimization_result")
            if opt_existing is not None and builder_jd.strip():
                updated_text = render_structured_resume_text(edited_resume)
                new_snap, new_rep = compute_ats_score_snapshot(
                    resume_text=updated_text,
                    structured_resume=edited_resume,
                    jd_text=builder_jd,
                    formatting_issues=[],
                )
                st.session_state["builder_optimization_result"] = ATSOptimizationResult(
                    optimized_resume=edited_resume,
                    original_text=opt_existing.original_text,
                    optimized_text=updated_text,
                    original_score=opt_existing.original_score,
                    optimized_score=new_snap,
                    original_match_report=opt_existing.original_match_report,
                    optimized_match_report=new_rep,
                    added_relevant_keywords=opt_existing.added_relevant_keywords,
                    missing_keywords=new_snap.missing_keywords,
                    weak_content_findings=opt_existing.weak_content_findings,
                    formatting_improvements=opt_existing.formatting_improvements,
                    section_improvements=opt_existing.section_improvements,
                    bullet_changes=opt_existing.bullet_changes,
                    summary_before=opt_existing.summary_before,
                    summary_after=edited_resume.summary,
                    mode=opt_existing.mode,
                    fallback_reason=opt_existing.fallback_reason,
                )
            st.toast("Edits applied to resume preview", icon=":material/check_circle:")

# --- Run Optimization when button clicked ---
if optimize_clicked:
    if structured_resume is None:
        st.warning("Please upload a PDF or DOCX resume (or start from a blank form) first.", icon=":material/warning:")
    elif not builder_jd.strip():
        st.warning("Please paste a target job description first.", icon=":material/warning:")
    else:
        edited_before_opt = _load_structured_from_editor(structured_resume, rev)
        doc_res_active: ResumeDocumentResult | None = st.session_state.get("builder_doc_result")
        raw_source_text = (
            doc_res_active.text
            if doc_res_active is not None and doc_res_active.success
            else render_structured_resume_text(edited_before_opt)
        )
        fmt_issues = list(doc_res_active.formatting_issues) if doc_res_active is not None else []
        use_gemini = is_gemini_enabled(config)

        with st.status("Optimizing your resume for ATS alignment...", expanded=False) as status:
            status.update(label="Auditing keywords, sections, and ATS formatting...")
            opt_result = optimize_resume_for_jd(
                structured_resume=edited_before_opt,
                original_raw_text=raw_source_text,
                jd_text=builder_jd,
                formatting_issues=fmt_issues,
                use_gemini=use_gemini,
            )
            st.session_state["builder_structured_resume"] = opt_result.optimized_resume
            st.session_state["builder_optimization_result"] = opt_result
            _bump_form_rev()
            status.update(label="ATS optimization complete", state="complete", expanded=False)
        st.toast("Optimized resume ready", icon=":material/check_circle:")
        st.rerun()

# --- Step 3: ATS Score Comparison & Optimization Insights ---
opt_res: ATSOptimizationResult | None = st.session_state.get("builder_optimization_result")
if opt_res is not None:
    st.divider()
    with st.container(horizontal=True, vertical_alignment="center"):
        render_section_header("Step 3 · ATS Score Comparison & Optimization Insights", icon_name="chart", tone="indigo")
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            if opt_res.mode == "gemini":
                st.badge("Gemini AI Optimized", icon=":material/auto_awesome:", color="violet")
            else:
                st.badge("Offline Grounded Optimizer", icon=":material/rule:", color="gray")

    if opt_res.fallback_reason:
        st.info(opt_res.fallback_reason, icon=":material/info:")

    st.info(opt_res.score_disclaimer, icon=":material/info:")

    score_delta = round(opt_res.optimized_score.ats_score - opt_res.original_score.ats_score, 1)
    delta_prefix = "+" if score_delta >= 0 else ""

    s_left, s_right, s_meta = st.columns([1, 1, 1.15], gap="medium")
    with s_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Original Resume ATS Score**")
            render_match_gauge(opt_res.original_score.ats_score, key="builder_orig_gauge", height=185)
            st.caption(
                f"Keywords: {opt_res.original_score.keyword_match_pct:.0f}% · "
                f"Sections: {opt_res.original_score.section_completeness_pct:.0f}% · "
                f"Format: {opt_res.original_score.formatting_score:.0f}%"
            )
    with s_right:
        with st.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Optimized Resume ATS Score**")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    st.markdown(
                        f'<span class="jobify-delta-pill">{delta_prefix}{score_delta:.1f} pts</span>',
                        unsafe_allow_html=True,
                    )
            render_match_gauge(opt_res.optimized_score.ats_score, key="builder_opt_gauge", height=185)
            st.caption(
                f"Keywords: {opt_res.optimized_score.keyword_match_pct:.0f}% · "
                f"Sections: {opt_res.optimized_score.section_completeness_pct:.0f}% · "
                f"Format: {opt_res.optimized_score.formatting_score:.0f}%"
            )
    with s_meta:
        with st.container(border=True, height="stretch"):
            st.markdown("**Section Completeness**")
            if opt_res.optimized_score.completed_sections:
                render_skill_chips(opt_res.optimized_score.completed_sections, "Explicit")
            if opt_res.optimized_score.missing_sections:
                st.caption("Still missing:")
                render_skill_chips(opt_res.optimized_score.missing_sections, "Missing")
            else:
                st.caption("All 5 core ATS sections complete.")

    kw_tab, fmt_tab, rewrite_tab = st.tabs(
        ["Keywords & Skill Gaps", "Formatting & Weak Content", "Rewritten Summary & Bullets"]
    )

    with kw_tab:
        kc1, kc2, kc3 = st.columns(3, gap="medium")
        with kc1:
            with st.container(border=True, height="stretch"):
                st.markdown("**Matched Keywords**")
                if opt_res.optimized_score.explicit_keywords:
                    render_skill_chips(opt_res.optimized_score.explicit_keywords, "Explicit")
                else:
                    st.caption("No explicit JD skills matched yet.")
        with kc2:
            with st.container(border=True, height="stretch"):
                st.markdown("**Added Relevant Keywords**")
                st.caption("Verified from resume context and surfaced explicitly.")
                if opt_res.added_relevant_keywords:
                    render_skill_chips(opt_res.added_relevant_keywords, "Inferred")
                else:
                    st.caption("All verified resume skills were already explicitly listed.")
        with kc3:
            with st.container(border=True, height="stretch"):
                st.markdown("**Missing Keywords**")
                st.caption("Never invented automatically. Add only if you genuinely know them.")
                if opt_res.missing_keywords:
                    render_skill_chips(opt_res.missing_keywords, "Missing")
                else:
                    st.caption("No missing JD keywords detected.")

        if opt_res.missing_keywords:
            with st.container(border=True):
                st.markdown("**Confirm Additional Genuine Skills (Optional)**")
                st.caption(
                    "If you already have real hands-on experience with any missing JD skill above that wasn't on your resume, select it to add cleanly to Skills."
                )
                chosen_extra = st.multiselect(
                    "Skills I genuinely possess",
                    options=opt_res.missing_keywords,
                    default=[],
                    key="builder_confirm_extra_skills",
                )
                if st.button("Add Confirmed Skills & Recalculate", key="builder_add_confirmed_btn", icon=":material/add_task:"):
                    latest_resume = st.session_state.get("builder_structured_resume") or opt_res.optimized_resume
                    existing_l = {s.lower() for s in latest_resume.skills}
                    added_now: list[str] = []
                    for sk in chosen_extra:
                        if sk.lower() not in existing_l:
                            latest_resume.skills.append(sk)
                            existing_l.add(sk.lower())
                            added_now.append(sk)
                    updated_text = render_structured_resume_text(latest_resume)
                    new_snap, new_rep = compute_ats_score_snapshot(
                        resume_text=updated_text,
                        structured_resume=latest_resume,
                        jd_text=builder_jd,
                        formatting_issues=[],
                    )
                    st.session_state["builder_structured_resume"] = latest_resume
                    st.session_state["builder_optimization_result"] = ATSOptimizationResult(
                        optimized_resume=latest_resume,
                        original_text=opt_res.original_text,
                        optimized_text=updated_text,
                        original_score=opt_res.original_score,
                        optimized_score=new_snap,
                        original_match_report=opt_res.original_match_report,
                        optimized_match_report=new_rep,
                        added_relevant_keywords=list(dict.fromkeys(opt_res.added_relevant_keywords + added_now)),
                        missing_keywords=new_snap.missing_keywords,
                        weak_content_findings=opt_res.weak_content_findings,
                        formatting_improvements=opt_res.formatting_improvements,
                        section_improvements=opt_res.section_improvements,
                        bullet_changes=opt_res.bullet_changes,
                        summary_before=opt_res.summary_before,
                        summary_after=opt_res.summary_after,
                        mode=opt_res.mode,
                        fallback_reason=opt_res.fallback_reason,
                    )
                    _bump_form_rev()
                    st.rerun()

    with fmt_tab:
        fc1, fc2 = st.columns(2, gap="medium")
        with fc1:
            with st.container(border=True, height="stretch"):
                st.markdown("**Formatting Improvements Applied**")
                for item in opt_res.formatting_improvements:
                    st.markdown(f"- {item}")
        with fc2:
            with st.container(border=True, height="stretch"):
                st.markdown("**Weak / Irrelevant Content Findings**")
                if opt_res.weak_content_findings:
                    for item in opt_res.weak_content_findings:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No weak phrasing or generic objective clichés detected.")
        if opt_res.section_improvements:
            st.markdown("**Section Improvement Suggestions**")
            for imp in opt_res.section_improvements[:4]:
                render_improvement_card(imp)

    with rewrite_tab:
        with st.container(border=True):
            st.markdown("**Professional Summary Comparison**")
            sc1, sc2 = st.columns(2, gap="medium")
            with sc1:
                st.caption("Before")
                st.markdown(f"> {opt_res.summary_before or 'No summary in uploaded resume.'}")
            with sc2:
                st.caption("After (Grounded ATS Summary)")
                st.markdown(f"> {opt_res.summary_after}")

        with st.container(border=True):
            st.markdown("**Action-Verb Bullet Rewrites**")
            if opt_res.bullet_changes:
                for orig_b, new_b in opt_res.bullet_changes:
                    st.caption(f"Original: {orig_b}")
                    st.markdown(f"> **Rewritten:** {new_b}")
            else:
                st.caption("Existing bullets already start cleanly or no Experience/Project bullets were present.")

# --- Step 4: Choose Template, Live Preview & Download (PDF / DOCX) ---
active_resume_for_preview: StructuredResume | None = st.session_state.get("builder_structured_resume")
if active_resume_for_preview is not None:
    st.divider()
    render_section_header("Step 4 · Choose ATS Template, Preview & Download", icon_name="sparkles", tone="teal")

    tpl_names: list[TemplateName] = ["Professional", "Minimal", "Technical"]
    selected_template: TemplateName = st.radio(
        "Select an ATS-friendly template",
        options=tpl_names,
        horizontal=True,
        key="builder_template",
    )
    tpl_meta = TEMPLATE_METADATA[selected_template]
    st.caption(f"**{selected_template}** ({tpl_meta['audience']}) — {tpl_meta['description']} · {tpl_meta['ats_note']}")

    # Sync latest manual edits live so preview and downloads match what the user sees.
    live_rev = int(st.session_state.get("builder_form_rev", 0))
    preview_resume = _load_structured_from_editor(active_resume_for_preview, live_rev)

    pdf_bytes = export_resume_to_pdf(preview_resume, template_name=selected_template)
    docx_bytes = export_resume_to_docx(preview_resume, template_name=selected_template)

    safe_slug = "".join(
        ch if ch.isalnum() else "_" for ch in (preview_resume.full_name or "resume").strip().lower()
    ).strip("_") or "resume"
    tpl_slug = selected_template.lower()

    dl_col1, dl_col2 = st.columns(2, gap="medium")
    with dl_col1:
        st.download_button(
            "Download ATS Resume (PDF)",
            data=pdf_bytes,
            file_name=f"{safe_slug}_{tpl_slug}_ats.pdf",
            mime="application/pdf",
            type="primary",
            icon=":material/picture_as_pdf:",
            key="builder_download_pdf_btn",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            "Download ATS Resume (DOCX)",
            data=docx_bytes,
            file_name=f"{safe_slug}_{tpl_slug}_ats.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            icon=":material/description:",
            key="builder_download_docx_btn",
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
