"""Overview dashboard page for JOBIFY."""

from __future__ import annotations

import streamlit as st

from src.config import get_config
from src.ui_helpers import (
    get_active_match_context,
    render_empty_state,
    render_match_gauge,
    render_next_step_bar,
    render_page_header,
    render_resume_upload_widget,
    render_section_header,
    render_skill_chips,
)
from src.utils import count_words

config = get_config()
pdf_result, active_jd, report = get_active_match_context(config)

if st.session_state.pop("data_cleared_notice", False):
    st.success(
        "Your session data and indexed resume have been cleared.",
        icon=":material/check_circle:",
    )

render_page_header(
    "Overview",
    "Evidence-backed skill matching, resume diagnostics, and bullet improvements.",
    title="Welcome to JOBIFY",
    icon=":material/dashboard:",
)

# --- Hero Section (with pure CSS/inline SVG floating match card on wide screens) ---
_HERO_HTML = (
    '<div class="jobify-hero-wrap">'
    '<div class="jobify-hero-copy">'
    '<span class="jobify-hero-eyebrow">Resume Intelligence Workspace</span>'
    '<div class="jobify-hero-title">Match your resume to any job, with evidence.</div>'
    '<p class="jobify-hero-subtitle">'
    "Upload a PDF resume to uncover explicit matches, context-backed inferences, and tailored resume improvements."
    "</p>"
    "</div>"
    '<div class="jobify-hero-preview" aria-hidden="true">'
    '<div class="jobify-hero-ring">'
    '<svg width="46" height="46" viewBox="0 0 46 46">'
    '<circle cx="23" cy="23" r="18" fill="none" stroke="#E2E8F0" stroke-width="5"></circle>'
    '<circle cx="23" cy="23" r="18" fill="none" stroke="#22C55E" stroke-width="5" '
    'stroke-linecap="round" stroke-dasharray="93 113" transform="rotate(-90 23 23)"></circle>'
    "</svg>"
    '<div><div class="jobify-hero-ring-label">82% match</div>'
    '<div class="jobify-hero-ring-sub">Sample preview</div></div>'
    "</div>"
    '<div class="jobify-hero-chips">'
    '<span class="jobify-chip jobify-chip-explicit">Python</span>'
    '<span class="jobify-chip jobify-chip-inferred">HTML</span>'
    '<span class="jobify-chip jobify-chip-missing">Docker</span>'
    "</div>"
    "</div>"
    "</div>"
)

with st.container(border=True):
    st.markdown(_HERO_HTML, unsafe_allow_html=True)
    if st.button(
        "Analyze my resume",
        type="primary",
        icon=":material/analytics:",
        key="hero_analyze_btn",
    ):
        st.switch_page("app_pages/resume_analyzer.py")

# --- How it works in 3 steps ---
render_section_header("How it works in 3 steps", icon_name="layers", tone="indigo")
_STEPS: tuple[tuple[str, str, str, str], ...] = (
    ("1", ":material/upload_file:", "Upload resume", "Drop your text-based PDF resume for clean extraction."),
    ("2", ":material/assignment:", "Paste job description", "Paste the full target job description you want to match."),
    ("3", ":material/fact_check:", "Get skills gap + insights", "Inspect evidence-backed gaps and actionable edits."),
)
step_cols = st.columns(3, gap="medium")
for col, (num, icon_md, step_title, step_desc) in zip(step_cols, _STEPS):
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(
                f'<span class="jobify-step-num">{num}</span> <strong>{step_title}</strong>',
                unsafe_allow_html=True,
            )
            st.caption(f"{icon_md} {step_desc}")

# --- Your workspace ---
render_section_header("Your workspace", icon_name="briefcase", tone="teal")
entry_col, summary_col = st.columns([1.05, 1], gap="medium")

with entry_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Resume Upload", icon=":material/upload_file:", anchor=False)
        pdf_result = render_resume_upload_widget("overview_pdf_uploader", config)
        st.space("stretch")
        if st.button(
            "Open Resume Analyzer",
            type="primary",
            icon=":material/analytics:",
            key="overview_to_analyzer_btn",
            width="stretch",
        ):
            st.switch_page("app_pages/resume_analyzer.py")

with summary_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Current Session Summary", icon=":material/insights:", anchor=False)
        if report is not None and pdf_result is not None and pdf_result.success:
            active_name = st.session_state.get("pdf_filename", "resume.pdf")
            st.markdown(f"**Resume:** `{active_name}` ({pdf_result.word_count:,} words)")
            st.markdown(f"**Target JD:** {count_words(active_jd):,} words analyzed")

            g_col, m_col = st.columns([1.15, 1], gap="small")
            with g_col:
                render_match_gauge(report.overall_match_pct, key="overview_summary_gauge", height=195)
            with m_col:
                st.metric(
                    "Matched Skills",
                    f"{report.explicit_count + report.inferred_count} / {report.jd_skills_count}",
                    delta=f"{report.missing_count} missing",
                    delta_color="off",
                    border=True,
                    help="Explicit plus inferred skills matched against the job description.",
                )

            explicit_names = [i.skill for i in report.items if i.status == "Explicit"]
            missing_names = [i.skill for i in report.items if i.status == "Missing"]
            if explicit_names:
                st.caption("Top matched skills:")
                render_skill_chips(explicit_names[:5], "Explicit")
            if missing_names:
                st.caption("Top missing gaps:")
                render_skill_chips(missing_names[:5], "Missing")
        elif pdf_result is not None and pdf_result.success:
            active_name = st.session_state.get("pdf_filename", "resume.pdf")
            render_empty_state(
                "Ready for Job Description",
                f"Resume {active_name} is loaded ({pdf_result.word_count:,} words). Open Resume Analyzer to paste a job description and run skill matching.",
                key="overview_ready_cta",
                icon=":material/description:",
                cta_label="Analyze Against a Job Description",
            )
        else:
            render_empty_state(
                "No Active Session Yet",
                "No resume analysis has been run in this session yet. Upload a PDF resume to get started.",
                key="overview_empty_cta",
                icon=":material/upload_file:",
                cta_label="Go to Resume Analyzer",
            )

# --- Compact Stats Row (shown only when real analysis data exists) ---
if report is not None:
    render_section_header("Latest Alignment Stats", icon_name="chart", tone="green")
    gauge_col, cards_col = st.columns([1.1, 2.2], gap="medium")
    with gauge_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Match Score**")
            render_match_gauge(report.overall_match_pct, key="overview_main_gauge", height=210)
    with cards_col:
        c1, c2, c3 = st.columns(3, gap="medium")
        c1.metric(
            "Explicit Skills",
            f"{report.explicit_count} / {report.jd_skills_count}",
            border=True,
            height="stretch",
            help="Skills named directly in your uploaded resume.",
        )
        c2.metric(
            "Inferred Skills",
            f"{report.inferred_count} / {report.jd_skills_count}",
            border=True,
            height="stretch",
            help="Skills supported by related tools or project context in your resume.",
        )
        c3.metric(
            "Missing Skills",
            f"{report.missing_count} / {report.jd_skills_count}",
            border=True,
            height="stretch",
            help="Target job requirements with no direct or inferred evidence.",
        )

# --- Grouped Feature Cards (Analyze & Improve only) ---
render_section_header("Explore JOBIFY Features", icon_name="grid", tone="indigo")

_FEATURE_CARDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "Analyze",
        "jobify-badge-indigo",
        "Resume Analyzer",
        "Upload a PDF resume, paste a JD, and compute skill alignment.",
        "app_pages/resume_analyzer.py",
        "quick_analyzer_btn",
    ),
    (
        "Analyze",
        "jobify-badge-indigo",
        "Skill Matrix",
        "Inspect Explicit, Inferred, and Missing skills with verbatim proof.",
        "app_pages/skill_matrix.py",
        "quick_matrix_btn",
    ),
    (
        "Improve",
        "jobify-badge-teal",
        "Resume Coach",
        "Get fresher-friendly section diagnostics aligned to the target role.",
        "app_pages/resume_coach.py",
        "quick_coach_btn",
    ),
    (
        "Improve",
        "jobify-badge-teal",
        "ATS Bullet Rewriter",
        "Turn project and work bullets into three grounded ATS options.",
        "app_pages/bullet_rewriter.py",
        "quick_rewriter_btn",
    ),
    (
        "Improve",
        "jobify-badge-teal",
        "ATS Resume Builder",
        "Optimize your PDF or DOCX resume for a JD, preview templates, and export PDF/DOCX.",
        "app_pages/ats_resume_builder.py",
        "quick_builder_btn",
    ),
)

with st.grid(2, gap="medium"):
    for group_name, badge_cls, title, desc, target_page, btn_key in _FEATURE_CARDS:
        with st.container(border=True, height="stretch"):
            st.markdown(
                f'<span class="jobify-feature-badge {badge_cls}">{group_name}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"#### {title}")
            st.caption(desc)
            st.space("stretch")
            if st.button(
                "Open →",
                key=btn_key,
                width="stretch",
            ):
                st.switch_page(target_page)

render_next_step_bar(
    "Resume Analyzer",
    "app_pages/resume_analyzer.py",
    "Upload your resume and match it against a target job description.",
    key="overview_next_step",
)
