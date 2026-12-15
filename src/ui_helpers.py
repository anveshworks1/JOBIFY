"""Shared Streamlit UI state, caching helpers, copy button, and card renderers for JOBIFY."""

from __future__ import annotations

import datetime
import hashlib
import html
from typing import Literal

import streamlit as st

from src.bullet_rewriter import BulletRewriteResult, rewrite_resume_bullet
from src.config import AppConfig, get_config
from src.matcher import MatchReport, SkillMatchItem, match_resume_to_jd
from src.pdf_processor import PDFExtractionResult, extract_text_from_pdf
from src.resume_improver import (
    ResumeImprovement,
    ResumeImprovementReport,
    analyze_resume_improvements,
)
from src.vector_store import delete_active_collection

# Register CCv2 copy button once at module import time.
_COPY_BUTTON_COMPONENT = st.components.v2.component(
    "jobify_copy_button",
    html="""
<div class="copy-row">
  <button id="copy-btn" type="button" class="copy-btn" aria-label="Copy suggested bullet">
    Copy suggestion
  </button>
</div>
""",
    css="""
.copy-row {
  display: flex;
  align-items: center;
  padding: 2px 0;
}
.copy-btn {
  font-family: var(--st-font, Inter, -apple-system, BlinkMacSystemFont, sans-serif);
  font-size: 13px;
  font-weight: 500;
  color: var(--st-text-color, #0F172A);
  background: var(--st-secondary-background-color, #FFFFFF);
  border: 1px solid var(--st-border-color, #E2E8F0);
  border-radius: var(--st-button-radius, 0.5rem);
  padding: 6px 12px;
  cursor: pointer;
  transition: border-color 120ms ease, color 120ms ease;
}
.copy-btn:hover {
  border-color: var(--st-primary-color, #4F46E5);
  color: var(--st-primary-color, #4F46E5);
}
.copy-btn.copied {
  border-color: var(--st-green-color, #16A34A);
  color: var(--st-green-color, #16A34A);
}
""",
    js="""
export default function (component) {
  const { data, parentElement } = component;
  const btn = parentElement.querySelector("#copy-btn");
  if (!btn) return;

  const textToCopy = (data && data.text) ? String(data.text) : "";
  btn.textContent = "Copy suggestion";
  btn.classList.remove("copied");

  let resetTimer = null;
  btn.onclick = async () => {
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(textToCopy);
        ok = true;
      }
    } catch (_err) {
      ok = false;
    }
    if (!ok) {
      const ta = document.createElement("textarea");
      ta.value = textToCopy;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand("copy");
      } catch (_err2) {
        ok = false;
      }
      document.body.removeChild(ta);
    }
    btn.textContent = ok ? "Copied!" : "Copy failed";
    if (ok) btn.classList.add("copied");
    if (resetTimer) clearTimeout(resetTimer);
    resetTimer = setTimeout(() => {
      btn.textContent = "Copy suggestion";
      btn.classList.remove("copied");
    }, 1800);
  };

  return () => {
    if (resetTimer) clearTimeout(resetTimer);
  };
}
""",
)


def render_copy_button(text: str, key: str) -> None:
    """Render a visible, theme-aware copy-to-clipboard button."""
    _COPY_BUTTON_COMPONENT(data={"text": text}, key=key)


_SCROLL_TOP_COMPONENT = st.components.v2.component(
    "jobify_scroll_top",
    html="<span></span>",
    js="""
export default function () {
  try {
    const main = document.querySelector('[data-testid="stMain"]');
    const view = document.querySelector('[data-testid="stAppViewContainer"]');
    if (main) main.scrollTop = 0;
    if (view) view.scrollTop = 0;
    window.scrollTo({ top: 0, behavior: "instant" });
  } catch (_e) {}
}
""",
)


def scroll_to_top(page_key: str) -> None:
    """Reset scroll position to the top when navigating to a new page."""
    if st.session_state.get("_last_page_key") != page_key:
        st.session_state["_last_page_key"] = page_key
        _SCROLL_TOP_COMPONENT(data={"page": page_key}, key="jobify_scroll_reset")


def init_session_state(config: AppConfig) -> None:
    """Initialize all shared JOBIFY session state keys in one place."""
    defaults: dict[str, object] = {
        "jd_text_input": "",
        "saved_jd_text": "",
        "analyzed_jd_text": "",
        "analysis_active": False,
        "use_gemini_toggle": config.gemini_configured,
        "selected_bullet_rewrite": None,
        "ai_result_cache": {},
        "pdf_result": None,
        "pdf_filename": "",
        "pdf_digest": "",
        "pdf_suppressed_digest": "",
        "last_analysis_summary": None,
        "chroma_index_info": None,
        "data_cleared_notice": False,
        "show_resume_preview": False,
        "builder_doc_result": None,
        "builder_doc_digest": "",
        "builder_filename": "",
        "builder_structured_resume": None,
        "builder_jd_text": "",
        "builder_optimization_result": None,
        "builder_template": "Professional",
        "builder_opt_cache": {},
        "builder_undo_stack": [],
        "builder_version_history": [],
        "builder_bullet_decisions": {},
        "gemini_connection_result": None,
        "gemini_runtime_state": "offline",
        "gemini_runtime_message": "",
        "active_resume_name": "",
        "active_resume_format": "",
        "active_resume_upload_status": "Not uploaded",
        "active_resume_last_analyzed": "",
        "active_resume_match_score": None,
        "active_resume_opt_status": "Not optimized",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner=False)
def cached_extract_pdf(
    pdf_bytes: bytes,
    filename: str,
    max_size_mb: int,
) -> PDFExtractionResult:
    """Cache PDF text extraction across reruns for identical uploads."""
    return extract_text_from_pdf(pdf_bytes, filename=filename, max_size_mb=max_size_mb)


@st.cache_data(show_spinner=False)
def cached_match_report(
    resume_text: str,
    jd_text: str,
    explicit_weight: float,
    inferred_weight: float,
) -> MatchReport:
    """Cache deterministic skill extraction and matching results."""
    return match_resume_to_jd(
        resume_text=resume_text,
        jd_text=jd_text,
        explicit_weight=explicit_weight,
        inferred_weight=inferred_weight,
    )


def get_or_compute_improvements(
    resume_text: str,
    jd_text: str,
    explicit_weight: float,
    inferred_weight: float,
    use_gemini: bool,
) -> ResumeImprovementReport:
    """Compute resume improvement advice without caching transient Gemini fallbacks."""
    cache: dict[tuple[object, ...], object] = st.session_state["ai_result_cache"]
    cache_key = ("improver", hash(resume_text), hash(jd_text), explicit_weight, inferred_weight, use_gemini)
    if cache_key in cache:
        return cache[cache_key]  # type: ignore[return-value]

    report = cached_match_report(resume_text, jd_text, explicit_weight, inferred_weight)
    result = analyze_resume_improvements(
        resume_text=resume_text,
        jd_text=jd_text,
        report=report,
        use_gemini=use_gemini,
    )
    if not use_gemini or result.mode == "gemini":
        cache[cache_key] = result
    return result


def get_or_compute_bullet_rewrite(
    bullet_text: str,
    jd_text: str,
    use_gemini: bool,
    resume_text: str = "",
) -> BulletRewriteResult:
    """Compute bullet rewrites without caching transient Gemini fallback failures."""
    cache: dict[tuple[object, ...], object] = st.session_state["ai_result_cache"]
    cache_key = ("bullet", bullet_text, hash(jd_text), use_gemini, hash(resume_text))
    if cache_key in cache:
        return cache[cache_key]  # type: ignore[return-value]

    result = rewrite_resume_bullet(
        bullet_text=bullet_text,
        jd_text=jd_text,
        use_gemini=use_gemini,
        resume_text=resume_text,
    )
    if not use_gemini or result.mode == "gemini":
        cache[cache_key] = result
    return result


def handle_pdf_upload(uploaded_file: object | None, config: AppConfig) -> PDFExtractionResult | None:
    """Process a newly uploaded PDF and persist extraction state across page navigation."""
    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()  # type: ignore[attr-defined]
        filename = str(uploaded_file.name)  # type: ignore[attr-defined]
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        if digest == st.session_state.get("pdf_suppressed_digest"):
            return st.session_state.get("pdf_result")
        st.session_state["pdf_suppressed_digest"] = ""
        result = cached_extract_pdf(
            pdf_bytes=pdf_bytes,
            filename=filename,
            max_size_mb=config.max_pdf_size_mb,
        )
        if digest != st.session_state.get("pdf_digest"):
            # Clear previous analysis/caches when switching to a different resume PDF.
            if st.session_state.get("pdf_digest"):
                st.session_state["analysis_active"] = False
            st.session_state["chroma_index_info"] = None
            st.session_state["selected_bullet_rewrite"] = None
            st.session_state["ai_result_cache"] = {}
            st.session_state["pdf_digest"] = digest
        if not result.success:
            st.session_state["analysis_active"] = False
            st.session_state["chroma_index_info"] = None
            st.session_state["active_resume_upload_status"] = "Upload error"
        else:
            st.session_state["active_resume_name"] = filename
            st.session_state["active_resume_format"] = "PDF"
            st.session_state["active_resume_upload_status"] = "Extracted"
        st.session_state["pdf_result"] = result
        st.session_state["pdf_filename"] = filename
        return result

    return st.session_state.get("pdf_result")


def sync_active_resume_from_builder(
    doc_result: object,
    filename: str,
    digest: str,
) -> None:
    """Keep sidebar and cross-page active resume state synchronized when uploading in Builder."""
    st.session_state["active_resume_name"] = filename
    file_fmt = str(getattr(doc_result, "file_type", "pdf")).upper()
    st.session_state["active_resume_format"] = file_fmt
    success = bool(getattr(doc_result, "success", False))
    st.session_state["active_resume_upload_status"] = "Extracted" if success else "Error"

    if success:
        if digest != st.session_state.get("pdf_digest"):
            st.session_state["analysis_active"] = False
            st.session_state["chroma_index_info"] = None
            st.session_state["selected_bullet_rewrite"] = None
            st.session_state["ai_result_cache"] = {}
            st.session_state["pdf_digest"] = digest
            st.session_state["active_resume_match_score"] = None
            st.session_state["active_resume_opt_status"] = "Pending optimization"
        st.session_state["pdf_filename"] = filename
        st.session_state["pdf_result"] = PDFExtractionResult(
            success=True,
            text=str(getattr(doc_result, "text", "")),
            page_count=int(getattr(doc_result, "page_count", 1)),
            pages_with_text=int(getattr(doc_result, "page_count", 1)),
            word_count=int(getattr(doc_result, "word_count", 0)),
            char_count=int(getattr(doc_result, "char_count", 0)),
            warnings=list(getattr(doc_result, "warnings", [])),
        )
    else:
        st.session_state["pdf_result"] = None
        st.session_state["pdf_filename"] = ""
        st.session_state["analysis_active"] = False


def mark_active_analysis_timestamp(
    match_score_pct: float | None = None,
    *,
    opt_status: str | None = None,
) -> None:
    """Record latest analysis timestamp, JD match score, and optimization status for sidebar display."""
    st.session_state["active_resume_last_analyzed"] = datetime.datetime.now().strftime("%b %d, %H:%M")
    if match_score_pct is not None:
        st.session_state["active_resume_match_score"] = round(float(match_score_pct), 1)
    if opt_status is not None:
        st.session_state["active_resume_opt_status"] = opt_status


def get_gemini_app_state(
    config: AppConfig,
) -> tuple[Literal["connected", "temporarily_unavailable", "offline"], str]:
    """Return clean 3-state Gemini status: Connected, Temporarily Unavailable, or Offline Mode."""
    if not is_gemini_enabled(config):
        reason = (
            "Offline Mode (Gemini toggle disabled)."
            if config.gemini_configured
            else "Offline Mode (GEMINI_API_KEY not configured)."
        )
        return "offline", reason

    runtime_state = st.session_state.get("gemini_runtime_state", "")
    runtime_msg = str(st.session_state.get("gemini_runtime_message", "")).strip()
    if runtime_state == "temporarily_unavailable":
        return "temporarily_unavailable", runtime_msg or "Gemini API temporarily unavailable; using offline fallback."
    if runtime_state == "connected":
        return "connected", runtime_msg or f"Connected · {config.gemini_model}"

    conn_res = st.session_state.get("gemini_connection_result")
    if conn_res is not None:
        if getattr(conn_res, "connected", False):
            latency = getattr(conn_res, "latency_ms", 0)
            return "connected", f"Connected · {conn_res.model} ({latency} ms)"
        return "temporarily_unavailable", str(getattr(conn_res, "message", "Gemini connection failed."))

    return "offline", f"Gemini Configured ({config.gemini_model}) — click Test or Optimize to verify."


def get_active_match_context(config: AppConfig) -> tuple[PDFExtractionResult | None, str, MatchReport | None]:
    """Return active (pdf_result, analyzed_jd_text, match_report) when real data exists."""
    pdf_result: PDFExtractionResult | None = st.session_state.get("pdf_result")
    analyzed_jd: str = st.session_state.get("analyzed_jd_text", "")
    analysis_active: bool = bool(st.session_state.get("analysis_active"))

    if not (
        analysis_active
        and pdf_result is not None
        and pdf_result.success
        and analyzed_jd.strip()
    ):
        return pdf_result, analyzed_jd, None

    report = cached_match_report(
        resume_text=pdf_result.text,
        jd_text=analyzed_jd,
        explicit_weight=config.explicit_weight,
        inferred_weight=config.default_inferred_weight,
    )
    if not st.session_state.get("active_resume_last_analyzed"):
        mark_active_analysis_timestamp(report.overall_match_pct)
    else:
        st.session_state["active_resume_match_score"] = round(float(report.overall_match_pct), 1)
    return pdf_result, analyzed_jd, report


def clear_user_data(config: AppConfig) -> None:
    """Clear active session resume/JD state, delete ChromaDB collection, and return to Overview."""
    index_info = st.session_state.get("chroma_index_info")
    collection_name = (
        str(index_info.get("collection_name"))
        if isinstance(index_info, dict) and index_info.get("collection_name")
        else None
    )
    delete_active_collection(collection_name=collection_name, persist_directory=config.chroma_persist_dir)

    st.session_state["pdf_suppressed_digest"] = str(st.session_state.get("pdf_digest", ""))
    st.session_state["builder_suppressed_digest"] = str(st.session_state.get("builder_doc_digest", ""))
    st.session_state["pdf_result"] = None
    st.session_state["pdf_filename"] = ""
    st.session_state["pdf_digest"] = ""
    st.session_state["saved_jd_text"] = ""
    st.session_state["analyzed_jd_text"] = ""
    st.session_state["analysis_active"] = False
    st.session_state["selected_bullet_rewrite"] = None
    st.session_state["chroma_index_info"] = None
    st.session_state["ai_result_cache"] = {}
    st.session_state["last_analysis_summary"] = None
    st.session_state["builder_doc_result"] = None
    st.session_state["builder_doc_digest"] = ""
    st.session_state["builder_filename"] = ""
    st.session_state["builder_structured_resume"] = None
    st.session_state["builder_jd_text"] = ""
    st.session_state["builder_optimization_result"] = None
    st.session_state["builder_opt_cache"] = {}
    st.session_state["builder_undo_stack"] = []
    st.session_state["builder_version_history"] = []
    st.session_state["builder_bullet_decisions"] = {}
    st.session_state["builder_template"] = "Professional"
    st.session_state["gemini_runtime_state"] = "offline"
    st.session_state["gemini_runtime_message"] = ""
    st.session_state["active_resume_name"] = ""
    st.session_state["active_resume_format"] = ""
    st.session_state["active_resume_upload_status"] = "Not uploaded"
    st.session_state["active_resume_last_analyzed"] = ""
    st.session_state["active_resume_match_score"] = None
    st.session_state["active_resume_opt_status"] = "Not optimized"
    st.session_state["pending_clear_jd"] = True
    st.session_state["data_cleared_notice"] = True
    st.switch_page("app_pages/overview.py")


def is_gemini_enabled(config: AppConfig) -> bool:
    """Return whether Gemini AI mode is both configured and enabled by the user."""
    return bool(config.gemini_configured and st.session_state.get("use_gemini_toggle", False))


def match_tier(score_pct: float) -> tuple[str, str]:
    """Map overall match percentage to a tier label and Streamlit delta color."""
    if score_pct >= 80.0:
        return "Strong match", "green"
    if score_pct >= 60.0:
        return "Good match", "blue"
    if score_pct >= 30.0:
        return "Moderate match", "orange"
    return "Low match", "red"


def match_tier_hex(score_pct: float) -> tuple[str, str]:
    """Return exact hex color and tier label matching the SaaS color system."""
    if score_pct >= 80.0:
        return "#22C55E", "Strong match"
    if score_pct >= 60.0:
        return "#14B8A6", "Good match"
    if score_pct >= 30.0:
        return "#F59E0B", "Moderate match"
    return "#F43F5E", "Low match"


def match_tier_chip_class(score_pct: float) -> str:
    """Return CSS chip class corresponding to the match tier."""
    if score_pct >= 80.0:
        return "jobify-chip-explicit"
    if score_pct >= 60.0:
        return "jobify-chip-teal"
    if score_pct >= 30.0:
        return "jobify-chip-inferred"
    return "jobify-chip-missing"


def match_tier_explanation(score_pct: float) -> str:
    """Return one plain-English sentence explaining what the current score tier means."""
    if score_pct >= 80.0:
        return "Strong match — your resume covers most of the listed skills; refining bullet phrasing can make your application stand out."
    if score_pct >= 60.0:
        return "Good match — core requirements are supported; addressing the remaining gaps and tightening bullets will improve readiness."
    if score_pct >= 30.0:
        return "Moderate match — you have a solid foundation; making implied skills explicit and closing key gaps can lift your score."
    return "Low match — only a small portion of the job's skills appear in your resume today; review missing skills and tailor relevant projects."


def readiness_label(score_pct: float) -> str:
    """Return the human-readable tier label for an overall match percentage."""
    return match_tier(score_pct)[0]


def render_page_header(
    page_name: str,
    description: str,
    *,
    title: str | None = None,
    icon: str | None = None,
) -> None:
    """Render a consistent breadcrumb, page title, and one-line summary."""
    st.html(
        f'<div class="jobify-breadcrumb">Home / <span>{html.escape(page_name)}</span></div>'
    )
    st.title(title or page_name, icon=icon, anchor=False)
    st.caption(description)


_SECTION_SVG_ICONS: dict[str, str] = {
    "layers": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>'
        '<polyline points="2 12 12 17 22 12"></polyline>'
        '<polyline points="2 17 12 22 22 17"></polyline>'
        "</svg>"
    ),
    "briefcase": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect>'
        '<path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"></path>'
        "</svg>"
    ),
    "chart": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"></line>'
        '<line x1="12" y1="20" x2="12" y2="4"></line>'
        '<line x1="6" y1="20" x2="6" y2="14"></line>'
        "</svg>"
    ),
    "grid": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="7" height="7" rx="1"></rect>'
        '<rect x="14" y="3" width="7" height="7" rx="1"></rect>'
        '<rect x="14" y="14" width="7" height="7" rx="1"></rect>'
        '<rect x="3" y="14" width="7" height="7" rx="1"></rect>'
        "</svg>"
    ),
    "quote": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>'
        '<polyline points="14 2 14 8 20 8"></polyline>'
        '<line x1="16" y1="13" x2="8" y2="13"></line>'
        '<line x1="16" y1="17" x2="8" y2="17"></line>'
        "</svg>"
    ),
    "plus": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"></circle>'
        '<line x1="12" y1="8" x2="12" y2="16"></line>'
        '<line x1="8" y1="12" x2="16" y2="12"></line>'
        "</svg>"
    ),
    "sparkles": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"></path>'
        "</svg>"
    ),
}


def render_section_header(title: str, icon_name: str = "sparkles", tone: str = "indigo") -> None:
    """Render a section heading with a small colored SVG line-icon badge."""
    tone_map = {
        "indigo": ("#EEF2FF", "#4338CA"),
        "teal": ("#CCFBF1", "#0F766E"),
        "amber": ("#FEF3C7", "#92400E"),
        "rose": ("#FFE4E6", "#9F1239"),
        "green": ("#DCFCE7", "#166534"),
    }
    bg, fg = tone_map.get(tone, tone_map["indigo"])
    svg_icon = _SECTION_SVG_ICONS.get(icon_name, _SECTION_SVG_ICONS["sparkles"])
    html_snippet = (
        '<div class="jobify-section-header">'
        f'<span class="jobify-section-pill" style="background:{bg}; color:{fg}; border:1px solid {fg}22;">{svg_icon}</span>'
        f'<span class="jobify-section-title">{html.escape(title)}</span>'
        "</div>"
    )
    st.markdown(html_snippet, unsafe_allow_html=True)


def render_footer() -> None:
    """Render a centered muted project footer with a thin divider above."""
    st.html(
        '<div class="jobify-footer">JOBIFY · Resume Analysis &amp; Job Description Matcher · 2026</div>'
    )


def render_match_gauge(
    score_pct: float,
    key: str,
    height: int = 200,
    show_pill: bool = True,
) -> None:
    """Render a circular ECharts match score gauge with thick track and tier pill below."""
    hex_color, tier_label = match_tier_hex(score_pct)
    chip_cls = match_tier_chip_class(score_pct)
    clamped = round(max(0.0, min(100.0, score_pct)), 1)
    st.echarts_chart(
        {
            "backgroundColor": "transparent",
            "series": [
                {
                    "type": "gauge",
                    "startAngle": 210,
                    "endAngle": -30,
                    "min": 0,
                    "max": 100,
                    "radius": "94%",
                    "progress": {
                        "show": True,
                        "roundCap": True,
                        "width": 14,
                        "itemStyle": {"color": hex_color},
                    },
                    "pointer": {"show": False},
                    "axisLine": {
                        "roundCap": True,
                        "lineStyle": {"width": 14, "color": [[1, "#E2E8F0"]]},
                    },
                    "axisTick": {"show": False},
                    "splitLine": {"show": False},
                    "axisLabel": {"show": False},
                    "title": {"show": False},
                    "detail": {
                        "valueAnimation": False,
                        "offsetCenter": [0, "4%"],
                        "fontSize": 36,
                        "fontWeight": 700,
                        "formatter": "{value}%",
                        "color": "#0F172A",
                    },
                    "data": [{"value": clamped, "name": tier_label}],
                }
            ],
        },
        height=height,
        key=key,
        alt=f"Circular match score gauge showing {clamped:.1f}% ({tier_label}).",
    )
    if show_pill:
        st.markdown(
            f'<div style="text-align:center; margin-top:-6px; margin-bottom:6px;">'
            f'<span class="jobify-chip {chip_cls}">{html.escape(tier_label)}</span></div>',
            unsafe_allow_html=True,
        )


def render_skill_stat_card(
    *,
    title: str,
    count: int,
    total: int,
    description: str,
    skills: list[str],
    status: str,
    help_text: str,
) -> None:
    """Render a compact, content-sized stat card with progress bar and up to 4 chips."""
    pct = (count / total * 100.0) if total > 0 else 0.0
    if status == "Explicit":
        marker_cls = "jobify-stat-explicit"
        chip_cls = "jobify-chip-explicit"
        color_hex = "#22C55E"
        icon_bg, icon_fg = "#DCFCE7", "#166534"
        icon_svg = (
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            '<polyline points="20 6 9 17 4 12"></polyline></svg>'
        )
    elif status == "Inferred":
        marker_cls = "jobify-stat-inferred"
        chip_cls = "jobify-chip-inferred"
        color_hex = "#F59E0B"
        icon_bg, icon_fg = "#FEF3C7", "#92400E"
        icon_svg = (
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"></path>'
            '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"></path></svg>'
        )
    else:
        marker_cls = "jobify-stat-missing"
        chip_cls = "jobify-chip-missing"
        color_hex = "#F43F5E"
        icon_bg, icon_fg = "#FFE4E6", "#9F1239"
        icon_svg = (
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            '<line x1="18" y1="6" x2="6" y2="18"></line>'
            '<line x1="6" y1="6" x2="18" y2="18"></line></svg>'
        )

    shown_skills = skills[:4]
    overflow = len(skills) - len(shown_skills)
    if shown_skills:
        chips_html = "".join(
            f'<span class="jobify-chip {chip_cls}">{html.escape(s)}</span>'
            for s in shown_skills
        )
        if overflow > 0:
            chips_html += f'<span class="jobify-chip jobify-chip-low">+{overflow} more</span>'
    else:
        chips_html = '<span class="jobify-chip jobify-chip-low">None yet</span>'

    card_html = (
        f'<span class="{marker_cls}"></span>'
        '<div class="jobify-stat-head">'
        '<div class="jobify-stat-title-wrap">'
        f'<span class="jobify-stat-icon" style="background:{icon_bg}; color:{icon_fg};">{icon_svg}</span>'
        f'<span class="jobify-stat-title">{html.escape(title)}</span>'
        '</div>'
        f'<span class="jobify-stat-help" title="{html.escape(help_text)}" aria-label="{html.escape(help_text)}">?</span>'
        '</div>'
        '<div class="jobify-stat-num-row">'
        f'<span class="jobify-stat-num">{count} / {total}</span>'
        f'<span class="jobify-stat-pct">{pct:.0f}% of total</span>'
        '</div>'
        '<div class="jobify-stat-bar-track">'
        f'<div class="jobify-stat-bar-fill" style="width:{pct:.1f}%; background-color:{color_hex};"></div>'
        '</div>'
        f'<div class="jobify-stat-desc">{html.escape(description)}</div>'
        f'<div class="jobify-chip-row">{chips_html}</div>'
    )
    with st.container(border=True):
        st.markdown(card_html, unsafe_allow_html=True)


def render_skill_chips(skills: list[str], status: str) -> None:
    """Render consistent light-mode skill chips (Explicit, Inferred, Missing)."""
    if status == "Explicit":
        chip_class = "jobify-chip-explicit"
    elif status == "Inferred":
        chip_class = "jobify-chip-inferred"
    else:
        chip_class = "jobify-chip-missing"
    chips_html = "".join(
        f'<span class="jobify-chip {chip_class}">{html.escape(name)}</span>'
        for name in skills
    )
    st.markdown(f'<div class="jobify-chip-row">{chips_html}</div>', unsafe_allow_html=True)


def render_empty_state(
    title: str,
    message: str,
    key: str,
    *,
    icon: str = ":material/upload_file:",
    cta_label: str = "Go to Resume Analyzer",
    target_page: str = "app_pages/resume_analyzer.py",
) -> None:
    """Render a consistent empty-state card guiding users back to Resume Analyzer."""
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.info(message, icon=":material/info:")
        if st.button(cta_label, type="primary", icon=":material/analytics:", key=key):
            st.switch_page(target_page)


def render_next_step_bar(
    next_label: str,
    next_page: str,
    description: str,
    key: str,
) -> None:
    """Render a consistent Next Step card at the bottom of a workflow page."""
    st.divider()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Next step:** {description}")
            with st.container(horizontal_alignment="right", width="content"):
                if st.button(
                    f"Next step: {next_label}",
                    type="primary",
                    icon=":material/arrow_forward:",
                    key=key,
                ):
                    st.switch_page(next_page)


def status_badge_markdown(status: str) -> str:
    """Return an inline light-tinted chip for Explicit, Inferred, or Missing classification."""
    if status == "Explicit":
        return '<span class="jobify-chip jobify-chip-explicit">Explicit</span>'
    if status == "Inferred":
        return '<span class="jobify-chip jobify-chip-inferred">Inferred</span>'
    return '<span class="jobify-chip jobify-chip-missing">Missing</span>'


def priority_badge_markdown(priority: str) -> str:
    """Return an inline light-tinted chip for priority or severity levels."""
    if priority == "High":
        return '<span class="jobify-chip jobify-chip-missing">High priority</span>'
    if priority == "Medium":
        return '<span class="jobify-chip jobify-chip-inferred">Medium priority</span>'
    return '<span class="jobify-chip jobify-chip-low">Low priority</span>'


def render_evidence_card(item: SkillMatchItem) -> None:
    """Render a bordered card showing skill classification and verbatim evidence."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{item.skill}** · `{item.category}`")
            with st.container(horizontal_alignment="right", width="content"):
                st.markdown(status_badge_markdown(item.status), unsafe_allow_html=True)

        if item.status == "Explicit":
            st.caption(f"Matched terms in resume: {', '.join(item.matched_terms)}")
            for snippet in item.evidence_snippets:
                st.markdown(f"> {snippet}")
        elif item.status == "Inferred":
            st.caption(
                f"Inferred from resume context: {', '.join(item.inferred_via)}"
            )
            for snippet in item.evidence_snippets:
                st.markdown(f"> {snippet}")
        else:
            st.caption("No direct or inferred evidence found in the uploaded resume.")

        if item.jd_evidence_snippets:
            st.caption(f"JD requirement: \"{item.jd_evidence_snippets[0]}\"")


def render_improvement_card(item: ResumeImprovement) -> None:
    """Render a structured resume improvement suggestion card."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            source_tag = (
                ' <span class="jobify-chip jobify-chip-indigo">Gemini AI</span>'
                if item.is_ai_generated
                else ""
            )
            st.markdown(
                f"<strong>{html.escape(item.section)}</strong>{source_tag}",
                unsafe_allow_html=True,
            )
            with st.container(horizontal_alignment="right", width="content"):
                st.markdown(priority_badge_markdown(item.severity), unsafe_allow_html=True)

        st.markdown(f"**Observation:** {item.finding}")
        st.markdown(f"**Suggested improvement:** {item.suggestion}")
        st.caption(f"Why this matters: {item.why_it_matters}")


def render_resume_upload_widget(
    uploader_key: str,
    config: AppConfig,
) -> PDFExtractionResult | None:
    """Render a PDF resume uploader that preserves previously uploaded resume state."""
    uploaded_file = st.file_uploader(
        "Upload resume (PDF)",
        type=["pdf"],
        key=uploader_key,
        help=f"Text-based PDF files up to {config.max_pdf_size_mb} MB are supported.",
    )
    privacy_html = (
        '<div class="jobify-privacy-box">'
        '<span aria-hidden="true" style="color:#4F46E5; flex-shrink:0; margin-top:1px;">'
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"></path></svg>'
        '</span>'
        "<span>Your resume stays in this session. When AI features are on, resume text is sent to Google's Gemini API.</span>"
        "</div>"
    )
    st.markdown(privacy_html, unsafe_allow_html=True)
    pdf_result = handle_pdf_upload(uploaded_file, config)
    active_name = st.session_state.get("pdf_filename", "")

    if pdf_result is not None:
        if pdf_result.success:
            st.success(
                f"Active resume: **{active_name}**",
                icon=":material/check_circle:",
            )
            for warn_msg in pdf_result.warnings:
                st.warning(warn_msg, icon=":material/warning:")

            strip_html = (
                '<div class="jobify-upload-strip">'
                '<div class="jobify-upload-stat">'
                '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#4F46E5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>'
                '<polyline points="14 2 14 8 20 8"></polyline></svg>'
                f'<div><div class="jobify-upload-stat-val">{pdf_result.page_count}</div>'
                '<div class="jobify-upload-stat-lbl">Pages</div></div></div>'
                '<div class="jobify-upload-stat">'
                '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#4F46E5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<line x1="17" y1="10" x2="3" y2="10"></line><line x1="21" y1="6" x2="3" y2="6"></line>'
                '<line x1="21" y1="14" x2="3" y2="14"></line><line x1="17" y1="18" x2="3" y2="18"></line></svg>'
                f'<div><div class="jobify-upload-stat-val">{pdf_result.word_count:,}</div>'
                '<div class="jobify-upload-stat-lbl">Words</div></div></div>'
                '<div class="jobify-upload-stat">'
                '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#4F46E5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<polyline points="4 7 4 4 20 4 20 7"></polyline><line x1="9" y1="20" x2="15" y2="20"></line>'
                '<line x1="12" y1="4" x2="12" y2="20"></line></svg>'
                f'<div><div class="jobify-upload-stat-val">{pdf_result.char_count:,}</div>'
                '<div class="jobify-upload-stat-lbl">Characters</div></div></div>'
                "</div>"
            )
            st.markdown(strip_html, unsafe_allow_html=True)
        else:
            st.error(
                pdf_result.error_message or "Failed to extract text from PDF.",
                icon=":material/error:",
            )
    else:
        st.caption("Upload a text-based PDF resume to begin.")

    return pdf_result
