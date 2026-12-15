"""JOBIFY entrypoint configuring light SaaS theme, navigation, sidebar, and footer."""

from __future__ import annotations

import base64
import html

import streamlit as st

from src.config import get_config
from src.styles import inject_global_styles
from src.ui_helpers import (
    clear_user_data,
    get_active_match_context,
    init_session_state,
    match_tier,
    match_tier_chip_class,
    render_footer,
    scroll_to_top,
)

# Standalone Option A SVG used for the browser tab favicon (base64 data-URI).
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="44" height="44" viewBox="0 0 44 44">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#4F46E5"/><stop offset="100%" stop-color="#7C3AED"/>'
    '</linearGradient></defs>'
    '<rect width="44" height="44" rx="13" fill="url(#g)"/>'
    '<rect x="11" y="17" width="22" height="15" rx="2.5" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M18 17v-2.5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2V17" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M11 23h22" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M35 5l1.2 2.8L39 9l-2.8 1.2L35 13l-1.2-2.8L31 9l2.8-1.2z" fill="#2DD4BF"/>'
    '</svg>'
)
_FAVICON_URI = "data:image/svg+xml;base64," + base64.b64encode(_FAVICON_SVG.encode("utf-8")).decode("ascii")

# Single-line HTML/SVG avoids Markdown 4-space code block rules and keeps crisp inline SVG.
_SIDEBAR_BRAND_HTML = (
    '<a class="jobify-brand-link" href="/" target="_self" aria-label="JOBIFY Overview">'
    '<span class="jobify-brand-mark" aria-hidden="true">'
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2" y="7" width="20" height="14" rx="2.5" ry="2.5"></rect>'
    '<path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"></path>'
    '<path d="M2 12h20"></path>'
    '</svg>'
    '<span class="jobify-brand-sparkle">'
    '<svg width="11" height="11" viewBox="0 0 16 16" fill="#2DD4BF">'
    '<path d="M8 1l1.8 5.2L15 8l-5.2 1.8L8 15l-1.8-5.2L1 8l5.2-1.8z"></path>'
    '</svg>'
    '</span>'
    '</span>'
    '<span class="jobify-brand-text">'
    '<span class="jobify-brand-wordmark">JOBIFY</span>'
    '<span class="jobify-brand-tagline">RESUME &amp; JOB MATCH</span>'
    '</span>'
    '</a>'
)

st.set_page_config(
    page_title="JOBIFY – Resume & Job Match",
    page_icon=_FAVICON_URI,
    layout="wide",
)

config = get_config()
init_session_state(config)
if st.session_state.pop("pending_clear_jd", False):
    # Clear widget-bound JD text before any page instantiates jd_text_input.
    st.session_state["jd_text_input"] = ""
inject_global_styles()

pages = {
    "Analyze": [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/dashboard:",
            default=True,
            help="Session overview, resume upload entry point, and quick access to tools.",
        ),
        st.Page(
            "app_pages/resume_analyzer.py",
            title="Resume Analyzer",
            icon=":material/analytics:",
            help="Upload a PDF resume, enter a job description, and run skill matching.",
        ),
        st.Page(
            "app_pages/skill_matrix.py",
            title="Skill Matrix",
            icon=":material/fact_check:",
            help="Inspect explicit, inferred, and missing skills with resume evidence.",
        ),
    ],
    "Improve": [
        st.Page(
            "app_pages/resume_coach.py",
            title="Resume Coach",
            icon=":material/auto_fix_high:",
            help="Review structured resume improvement suggestions for the target role.",
        ),
        st.Page(
            "app_pages/bullet_rewriter.py",
            title="ATS Bullet Rewriter",
            icon=":material/edit_note:",
            help="Generate three distinct ATS-friendly rewrites for existing resume bullets.",
        ),
        st.Page(
            "app_pages/ats_resume_builder.py",
            title="ATS Resume Builder",
            icon=":material/description:",
            help="Build, optimize, preview, and download an ATS-friendly PDF or DOCX resume.",
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar", expanded=True)

# Collapsed Advanced settings holds only the Gemini toggle so sidebar stays compact on 1080p.
with st.sidebar:
    st.markdown(_SIDEBAR_BRAND_HTML, unsafe_allow_html=True)
    with st.expander("Advanced settings", expanded=False):
        if config.gemini_configured:
            st.toggle(
                "Use Gemini AI",
                key="use_gemini_toggle",
                help="Automatically uses Gemini AI when configured; turn off for offline-only mode.",
            )
        else:
            st.toggle(
                "Use Gemini AI",
                value=False,
                disabled=True,
                key="use_gemini_disabled_toggle",
                help="Configure GEMINI_API_KEY in .env to enable Gemini AI.",
            )

current_page.run()
scroll_to_top(current_page.url_path)
render_footer()

# Compact active-resume card at the bottom of the sidebar.
with st.sidebar:
    pdf_res, _jd, active_report = get_active_match_context(config)
    active_resume = st.session_state.get("pdf_filename") or "No resume uploaded"
    escaped_name = html.escape(active_resume)
    with st.container(border=True):
        st.markdown('<div class="jobify-sidebar-label">ACTIVE RESUME</div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="jobify-filename-ellipsis" title="{escaped_name}">{escaped_name}</span>',
            unsafe_allow_html=True,
        )
        if active_report is not None and pdf_res is not None and pdf_res.success:
            tier_text, _ = match_tier(active_report.overall_match_pct)
            chip_cls = match_tier_chip_class(active_report.overall_match_pct)
            pct_str = f"{active_report.overall_match_pct:.0f}%"
            st.markdown(
                f'<div class="jobify-match-line"><span>Latest match:</span>'
                f'<span class="jobify-chip {chip_cls}">{pct_str} · {tier_text}</span></div>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Clear my data",
                icon=":material/delete_sweep:",
                key="sidebar_clear_data_btn",
                width="stretch",
            ):
                clear_user_data(config)
        elif pdf_res is not None and pdf_res.success:
            st.caption("Latest match: Not analyzed yet")
            if st.button(
                "Clear my data",
                icon=":material/delete_sweep:",
                key="sidebar_clear_data_btn",
                width="stretch",
            ):
                clear_user_data(config)
        else:
            st.caption("Latest match: Not analyzed yet")
