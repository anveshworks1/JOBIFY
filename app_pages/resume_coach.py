"""Resume Coach page: AI-powered and offline resume improvement suggestions."""

from __future__ import annotations

import html
import streamlit as st

from src.config import get_config
from src.ui_helpers import (
    get_active_match_context,
    get_or_compute_improvements,
    is_gemini_enabled,
    render_empty_state,
    render_improvement_card,
    render_next_step_bar,
    render_page_header,
    render_section_header,
)

config = get_config()
pdf_result, active_jd, report = get_active_match_context(config)

render_page_header(
    "Resume Coach",
    "Actionable resume improvement suggestions tailored to your target job description.",
    icon=":material/auto_fix_high:",
)

if report is None or pdf_result is None or not pdf_result.success:
    render_empty_state(
        "No Active Resume Analysis",
        "Upload a PDF resume and run Analyze Skill Match in Resume Analyzer to unlock personalized coaching.",
        key="coach_to_analyzer",
    )
else:
    use_gemini = is_gemini_enabled(config)
    with st.spinner("Reviewing your resume..."):
        improvement_report = get_or_compute_improvements(
            resume_text=pdf_result.text,
            jd_text=active_jd,
            explicit_weight=config.explicit_weight,
            inferred_weight=config.default_inferred_weight,
            use_gemini=use_gemini,
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        render_section_header("Resume Improvement Suggestions", icon_name="sparkles", tone="teal")
        with st.container(horizontal_alignment="right", width="content"):
            if improvement_report.mode == "gemini":
                st.badge("Gemini AI Review", icon=":material/auto_awesome:", color="violet")
            else:
                st.badge("Offline Diagnostic", icon=":material/rule:", color="gray")

    if improvement_report.fallback_reason:
        st.info(improvement_report.fallback_reason, icon=":material/info:")

    st.caption(improvement_report.disclaimer)

    sec_left, sec_right = st.columns(2, gap="medium")
    with sec_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Detected Resume Sections**")
            if improvement_report.detected_sections:
                chips = "".join(
                    f'<span class="jobify-chip jobify-chip-explicit">{html.escape(sec)}</span>'
                    for sec in improvement_report.detected_sections
                )
                st.markdown(f'<div class="jobify-chip-row">{chips}</div>', unsafe_allow_html=True)
            else:
                st.caption("No standard section headings detected.")

    with sec_right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Missing Standard Sections**")
            if improvement_report.missing_sections:
                chips = "".join(
                    f'<span class="jobify-chip jobify-chip-inferred">{html.escape(sec)}</span>'
                    for sec in improvement_report.missing_sections
                )
                st.markdown(f'<div class="jobify-chip-row">{chips}</div>', unsafe_allow_html=True)
            else:
                st.caption("All core resume sections were detected.")

    if improvement_report.improvements:
        for imp in improvement_report.improvements:
            render_improvement_card(imp)
    else:
        st.success(
            "No structural weaknesses detected for the target job description.",
            icon=":material/check_circle:",
        )

    render_next_step_bar(
        "ATS Bullet Rewriter",
        "app_pages/bullet_rewriter.py",
        "Polish project and experience bullets into three ATS-friendly alternatives.",
        key="coach_next_step",
    )
