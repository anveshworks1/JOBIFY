"""Resume Analyzer page: PDF upload, target JD input, and skill breakdown."""

from __future__ import annotations

import html

import streamlit as st

from src.config import get_config
from src.matcher import RETRIEVAL_SIMILARITY_THRESHOLD
from src.ui_helpers import (
    get_active_match_context,
    is_gemini_enabled,
    match_tier_chip_class,
    match_tier_explanation,
    match_tier_hex,
    render_match_gauge,
    render_next_step_bar,
    render_page_header,
    render_resume_upload_widget,
    render_section_header,
    render_skill_stat_card,
)
from src.utils import count_words
from src.vector_store import build_index

config = get_config()


def _sync_jd_text() -> None:
    """Persist typed JD text outside the widget key across multipage navigation."""
    st.session_state["saved_jd_text"] = st.session_state.get("jd_text_input", "")


def _clear_jd_input() -> None:
    """Reset the JD input and active analysis state."""
    st.session_state["saved_jd_text"] = ""
    st.session_state["jd_text_input"] = ""
    st.session_state["analyzed_jd_text"] = ""
    st.session_state["analysis_active"] = False
    st.session_state["selected_bullet_rewrite"] = None
    st.session_state["chroma_index_info"] = None
    st.session_state["ai_result_cache"] = {}


def _toggle_resume_preview() -> None:
    """Toggle extracted resume text preview visibility."""
    st.session_state["show_resume_preview"] = not bool(
        st.session_state.get("show_resume_preview", False)
    )


# Restore persisted JD text when returning to Resume Analyzer from another page.
if st.session_state.get("saved_jd_text") and not st.session_state.get("jd_text_input"):
    st.session_state["jd_text_input"] = st.session_state["saved_jd_text"]

render_page_header(
    "Resume Analyzer",
    "Upload a PDF resume and paste a target job description to analyze skill alignment.",
    icon=":material/analytics:",
)

col_resume, col_jd = st.columns(2, gap="medium", vertical_alignment="top")

with col_resume:
    with st.container(border=True):
        st.subheader("Candidate Resume (PDF)", icon=":material/upload_file:", anchor=False)
        pdf_result = render_resume_upload_widget("resume_pdf_uploader", config)
        if pdf_result is not None and pdf_result.success:
            preview_open = bool(st.session_state.get("show_resume_preview", False))
            btn_cols = st.columns(2, gap="small")
            with btn_cols[0]:
                st.button(
                    "Hide extracted text" if preview_open else "Preview extracted resume text",
                    icon=":material/visibility_off:" if preview_open else ":material/visibility:",
                    key="toggle_resume_preview_btn",
                    on_click=_toggle_resume_preview,
                    width="stretch",
                )
            with btn_cols[1]:
                st.download_button(
                    "Download extracted text (.txt)",
                    data=pdf_result.text.encode("utf-8"),
                    file_name="extracted_resume.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    key="download_extracted_txt",
                    width="stretch",
                )
            if preview_open:
                st.text_area(
                    "Extracted PDF text preview",
                    value=pdf_result.text,
                    height=180,
                    disabled=True,
                    key="extracted_resume_quick_preview",
                    label_visibility="collapsed",
                )

with col_jd:
    with st.container(border=True):
        st.subheader("Target Job Description", icon=":material/assignment:", anchor=False)

        jd_text = st.text_area(
            "Paste the target job description",
            key="jd_text_input",
            on_change=_sync_jd_text,
            height=195,
            placeholder="Paste the full job description here, including the Required Skills section...",
        )

        with st.container(horizontal=True, vertical_alignment="center"):
            analyze_clicked = st.button(
                "Analyze Skill Match",
                type="primary",
                icon=":material/analytics:",
                key="analyze_match_btn",
            )
            st.button(
                "Clear JD",
                icon=":material/delete_outline:",
                key="clear_jd_btn",
                on_click=_clear_jd_input,
                disabled=not bool(jd_text.strip()),
            )
            st.markdown(
                f'<span class="jobify-count-pill">{count_words(jd_text):,} words · {len(jd_text.strip()):,} chars</span>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="jobify-tips-box">'
            '<div class="jobify-tips-title">Tips for better results</div>'
            "<ul>"
            "<li>Paste the full job description for accurate coverage.</li>"
            "<li>Include the Required Skills or Qualifications section.</li>"
            "<li>Analyze one target job at a time for focused evidence.</li>"
            "</ul>"
            "</div>",
            unsafe_allow_html=True,
        )

if analyze_clicked:
    has_valid_resume = pdf_result is not None and pdf_result.success
    has_jd = bool(jd_text.strip())

    if not has_valid_resume or not has_jd:
        st.session_state["analysis_active"] = False
        if not has_jd:
            st.warning(
                "Please paste a job description first.",
                icon=":material/warning:",
            )
        if not has_valid_resume:
            st.warning(
                "Please upload a valid, text-readable PDF resume first.",
                icon=":material/warning:",
            )
    else:
        with st.status("Reading your resume...", expanded=False) as status:
            status.update(label="Loading skills...")
            try:
                index_info = build_index(pdf_result.text)
            except Exception:
                index_info = None
            st.session_state["chroma_index_info"] = index_info
            st.session_state["analyzed_jd_text"] = jd_text
            st.session_state["analysis_active"] = True
            status.update(label="Matching skills with the job description...")
            pdf_result, active_jd, report = get_active_match_context(config)
            status.update(label="Almost done...")
            status.update(label="Analysis complete", state="complete", expanded=False)
        st.toast("Analysis ready", icon=":material/check_circle:")

if not (analyze_clicked and st.session_state.get("analysis_active")):
    with st.spinner("Matching skills with the job description..."):
        pdf_result, active_jd, report = get_active_match_context(config)

if report is not None:
    for warning_msg in report.warnings:
        st.warning(warning_msg, icon=":material/info:")

    st.divider()
    render_section_header("Results", icon_name="chart", tone="indigo")

    explicit_skills = [i.skill for i in report.items if i.status == "Explicit"]
    inferred_skills = [i.skill for i in report.items if i.status == "Inferred"]
    missing_skills = [i.skill for i in report.items if i.status == "Missing"]

    # Gauge card (~35% width) on left + compact top-aligned 3-column stat cards on right.
    results_left, results_right = st.columns([1.05, 1.95], gap="medium", vertical_alignment="top")
    with results_left:
        with st.container(border=True):
            st.markdown('<span class="jobify-gauge-marker"></span>**Overall Match Score**', unsafe_allow_html=True)
            render_match_gauge(report.overall_match_pct, key="analyzer_match_gauge", height=205)
            with st.popover("How is this score calculated?", icon=":material/info:"):
                st.markdown(
                    f"**Formula used:**\n\n"
                    f"`((Explicit × {report.explicit_weight:.1f} + Inferred × {report.inferred_weight:.1f}) "
                    f"/ ({report.jd_skills_count} × {report.explicit_weight:.1f})) × 100`\n\n"
                    f"- **Explicit matches:** {report.explicit_count} (weight `{report.explicit_weight:.1f}`)\n"
                    f"- **Inferred matches:** {report.inferred_count} (weight `{report.inferred_weight:.1f}`)\n"
                    f"- **Total JD skills:** {report.jd_skills_count}"
                )

    with results_right:
        stat_cols = st.columns(3, gap="small", vertical_alignment="top")
        with stat_cols[0]:
            render_skill_stat_card(
                title="Explicit Skills",
                count=report.explicit_count,
                total=report.jd_skills_count,
                description="Found directly in your resume",
                skills=explicit_skills,
                status="Explicit",
                help_text="Skills named directly or by alias in your resume text (full credit).",
            )
        with stat_cols[1]:
            render_skill_stat_card(
                title="Inferred Skills",
                count=report.inferred_count,
                total=report.jd_skills_count,
                description="Implied by related experience",
                skills=inferred_skills,
                status="Inferred",
                help_text="Skills supported by related tools or project phrasing in your resume.",
            )
        with stat_cols[2]:
            render_skill_stat_card(
                title="Missing Skills",
                count=report.missing_count,
                total=report.jd_skills_count,
                description="Not found, worth adding",
                skills=missing_skills,
                status="Missing",
                help_text="Job description skills with no direct or inferred evidence in your resume.",
            )

    # Tier-accented "What this means" summary card + 3 equal-width action buttons.
    _hex, tier_label = match_tier_hex(report.overall_match_pct)
    tier_chip_cls = match_tier_chip_class(report.overall_match_pct)
    accent_cls = (
        "jobify-accent-strong"
        if report.overall_match_pct >= 80.0
        else "jobify-accent-good"
        if report.overall_match_pct >= 60.0
        else "jobify-accent-moderate"
        if report.overall_match_pct >= 30.0
        else "jobify-accent-low"
    )
    with st.container(border=True):
        st.markdown(
            f'<span class="{accent_cls}"></span>'
            '<div style="display:flex; align-items:center; gap:8px; margin-bottom:6px;">'
            '<strong style="color:#0F172A; font-size:1rem;">What this means</strong>'
            f'<span class="jobify-chip {tier_chip_cls}">{html.escape(tier_label)}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(match_tier_explanation(report.overall_match_pct))
        action_cols = st.columns(3, gap="small")
        with action_cols[0]:
            if st.button(
                "View skill gaps",
                icon=":material/fact_check:",
                key="what_means_matrix_btn",
                width="stretch",
            ):
                st.switch_page("app_pages/skill_matrix.py")
        with action_cols[1]:
            if st.button(
                "Improve my resume",
                icon=":material/auto_fix_high:",
                key="what_means_coach_btn",
                width="stretch",
            ):
                st.switch_page("app_pages/resume_coach.py")
        with action_cols[2]:
            if st.button(
                "Rewrite a bullet",
                icon=":material/edit_note:",
                key="what_means_rewriter_btn",
                width="stretch",
            ):
                st.switch_page("app_pages/bullet_rewriter.py")

    if report.items:
        chart_left, chart_right = st.columns(2, gap="medium")

        with chart_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Skill Classification**")
                st.caption("Explicit (green), Inferred (amber), and Missing (rose) job skills.")
                # Bind explicit color per slice so Missing stays rose even when Inferred is 0.
                donut_data = [
                    entry
                    for entry in (
                        {
                            "name": "Explicit",
                            "value": report.explicit_count,
                            "itemStyle": {"color": "#22C55E"},
                        },
                        {
                            "name": "Inferred",
                            "value": report.inferred_count,
                            "itemStyle": {"color": "#F59E0B"},
                        },
                        {
                            "name": "Missing",
                            "value": report.missing_count,
                            "itemStyle": {"color": "#F43F5E"},
                        },
                    )
                    if entry["value"] > 0
                ]
                st.echarts_chart(
                    {
                        "backgroundColor": "transparent",
                        "tooltip": {
                            "trigger": "item",
                            "formatter": "{b}: {c} ({d}%)",
                            "backgroundColor": "#FFFFFF",
                            "borderColor": "#E2E8F0",
                            "textStyle": {"color": "#0F172A", "fontSize": 12},
                        },
                        "legend": {"bottom": 0, "textStyle": {"color": "#1E293B", "fontSize": 12}},
                        "series": [
                            {
                                "name": "Skill status",
                                "type": "pie",
                                "radius": ["44%", "70%"],
                                "center": ["50%", "45%"],
                                "label": {"formatter": "{b}: {c}", "color": "#334155", "fontSize": 12},
                                "data": donut_data,
                            }
                        ],
                    },
                    height=265,
                    key="status_donut_chart",
                    alt=(
                        f"Job skill match distribution: {report.explicit_count} explicit, "
                        f"{report.inferred_count} inferred, and {report.missing_count} missing."
                    ),
                )

        with chart_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Coverage by Skill Category**")
                st.caption("Explicit, inferred, and missing counts across technical categories.")
                cat_df = report.category_summary_df
                chart_height = max(240, 70 + 38 * len(cat_df))
                st.echarts_chart(
                    {
                        "backgroundColor": "transparent",
                        "tooltip": {
                            "trigger": "axis",
                            "axisPointer": {"type": "shadow"},
                            "backgroundColor": "#FFFFFF",
                            "borderColor": "#E2E8F0",
                            "textStyle": {"color": "#0F172A", "fontSize": 12},
                        },
                        "legend": {"bottom": 0, "textStyle": {"color": "#1E293B", "fontSize": 12}},
                        "grid": {
                            "left": "3%",
                            "right": "4%",
                            "top": 16,
                            "bottom": 40,
                            "containLabel": True,
                        },
                        "color": ["#22C55E", "#F59E0B", "#F43F5E"],
                        "dataset": {"source": cat_df},
                        "xAxis": {
                            "type": "value",
                            "minInterval": 1,
                            "axisLabel": {"color": "#334155", "fontSize": 12},
                            "splitLine": {"lineStyle": {"color": "#E2E8F0"}},
                        },
                        "yAxis": {
                            "type": "category",
                            "inverse": True,
                            "axisLabel": {"color": "#334155", "fontSize": 12},
                            "axisLine": {"lineStyle": {"color": "#E2E8F0"}},
                        },
                        "series": [
                            {
                                "name": "Explicit",
                                "type": "bar",
                                "stack": "total",
                                "encode": {"x": "Explicit", "y": "Category"},
                            },
                            {
                                "name": "Inferred",
                                "type": "bar",
                                "stack": "total",
                                "encode": {"x": "Inferred", "y": "Category"},
                            },
                            {
                                "name": "Missing",
                                "type": "bar",
                                "stack": "total",
                                "encode": {"x": "Missing", "y": "Category"},
                            },
                        ],
                    },
                    height=chart_height,
                    key="category_stacked_chart",
                    alt="Stacked bar chart of explicit, inferred, and missing skills by category.",
                )

    with st.expander("Technical details", expanded=False):
        idx_info = st.session_state.get("chroma_index_info") or {}
        chunk_count = int(idx_info.get("chunk_count", 0)) if isinstance(idx_info, dict) else 0
        embed_model = str(idx_info.get("embedding_model", "unavailable")) if isinstance(idx_info, dict) else "unavailable"
        ai_enabled = is_gemini_enabled(config)
        ai_mode_text = (
            f"Gemini AI enabled (`{config.gemini_model}`)"
            if ai_enabled
            else "Offline deterministic mode"
        )
        st.markdown(
            f"- **Resume segments indexed:** `{chunk_count}`\n"
            f"- **Embedding model:** `{embed_model}`\n"
            f"- **Inference similarity threshold:** `{RETRIEVAL_SIMILARITY_THRESHOLD:.2f}`\n"
            f"- **AI coaching mode:** {ai_mode_text}"
        )

    render_next_step_bar(
        "Skill Matrix",
        "app_pages/skill_matrix.py",
        "Inspect Explicit, Inferred, and Missing skills backed by resume evidence.",
        key="analyzer_next_step",
    )
