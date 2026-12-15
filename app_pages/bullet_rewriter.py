"""ATS Bullet Rewriter page: Rewrite existing resume bullets into 3 distinct options."""

from __future__ import annotations

import html

import streamlit as st

from src.bullet_rewriter import BulletRewriteResult, extract_resume_bullets
from src.config import get_config
from src.ui_helpers import (
    get_or_compute_bullet_rewrite,
    is_gemini_enabled,
    render_copy_button,
    render_empty_state,
    render_page_header,
)

config = get_config()


def _clear_bullet_rewrite() -> None:
    """Clear previous rewrite suggestions when the selected bullet changes."""
    st.session_state["selected_bullet_rewrite"] = None


def _format_rewritten_bullet_html(text: str) -> str:
    """Highlight [add verified metric] placeholders cleanly as intentional inline chips."""
    escaped = html.escape(text)
    marker = "[add verified metric]"
    if marker in escaped:
        escaped = escaped.replace(
            marker,
            '<span class="jobify-metric-chip">[add verified metric]</span>',
        )
    return f"<blockquote>{escaped}</blockquote>"


render_page_header(
    "ATS Bullet Rewriter",
    "Select an existing project or experience bullet to generate three grounded ATS-friendly rewrites.",
    icon=":material/edit_note:",
)

pdf_result = st.session_state.get("pdf_result")
jd_context = st.session_state.get("analyzed_jd_text") or st.session_state.get("jd_text_input", "")

if pdf_result is None or not pdf_result.success:
    render_empty_state(
        "No Resume Loaded",
        "Upload a PDF resume in Overview or Resume Analyzer to extract and rewrite your bullets.",
        key="rewriter_to_analyzer",
    )
else:
    extracted_bullets = extract_resume_bullets(pdf_result.text)
    if not extracted_bullets:
        st.info(
            "No valid resume bullets were found under Projects, Experience, Internships, "
            "or Achievements. Please add project or work experience details to your resume "
            "to generate ATS bullet rewrites.",
            icon=":material/info:",
        )
    else:
        selected_bullet = st.selectbox(
            "Select an existing resume bullet",
            options=extracted_bullets,
            key="bullet_rewriter_select",
            on_change=_clear_bullet_rewrite,
        )

        use_gemini = is_gemini_enabled(config)
        if st.button(
            "Generate ATS bullet suggestions",
            type="primary",
            icon=":material/auto_fix_high:",
            key="rewrite_bullet_btn",
        ):
            with st.spinner("Polishing your bullet..."):
                st.session_state["selected_bullet_rewrite"] = get_or_compute_bullet_rewrite(
                    bullet_text=selected_bullet,
                    jd_text=jd_context,
                    use_gemini=use_gemini,
                    resume_text=pdf_result.text,
                )

        rewrite_res: BulletRewriteResult | None = st.session_state.get("selected_bullet_rewrite")
        if rewrite_res is not None and rewrite_res.original_bullet == selected_bullet:
            if rewrite_res.fallback_reason:
                st.info(rewrite_res.fallback_reason, icon=":material/info:")

            if rewrite_res.mode == "gemini":
                st.info(rewrite_res.suggestion_label, icon=":material/auto_awesome:")
                mode_badge = '<span class="jobify-chip jobify-chip-indigo">Gemini AI Suggestion</span>'
            else:
                st.info(rewrite_res.suggestion_label, icon=":material/rule:")
                mode_badge = '<span class="jobify-chip jobify-chip-low">Offline Fallback Suggestion</span>'

            with st.container(border=True):
                st.markdown("**Original Resume Bullet**")
                st.markdown(f"> {rewrite_res.original_bullet}")
                if rewrite_res.detected_skills:
                    st.caption(
                        "Verified skills in this bullet: " + ", ".join(rewrite_res.detected_skills)
                    )

            for alt_idx, alt_option in enumerate(rewrite_res.alternatives):
                with st.container(border=True):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**{alt_option.style}**")
                        with st.container(horizontal_alignment="right", width="content"):
                            st.markdown(mode_badge, unsafe_allow_html=True)
                    st.markdown(
                        _format_rewritten_bullet_html(alt_option.rewritten_text),
                        unsafe_allow_html=True,
                    )
                    if "[add verified metric]" in alt_option.rewritten_text:
                        st.markdown(
                            '<span style="color:#475569; font-size:0.84rem;">Replace with your real number before using.</span>',
                            unsafe_allow_html=True,
                        )
                    with st.container(horizontal=True, vertical_alignment="center"):
                        render_copy_button(
                            alt_option.rewritten_text,
                            key=f"copy_rewrite_{alt_idx}",
                        )
                        st.caption(alt_option.rationale)

st.divider()
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Finished polishing bullets?** Return to the workspace overview.")
        with st.container(horizontal_alignment="right", width="content"):
            if st.button(
                "Back to Overview",
                type="primary",
                icon=":material/dashboard:",
                key="rewriter_back_to_overview",
            ):
                st.switch_page("app_pages/overview.py")
