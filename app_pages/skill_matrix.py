"""Skill Matrix page: Explicit, Inferred, and Missing skills with resume evidence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import get_config
from src.ui_helpers import (
    get_active_match_context,
    render_empty_state,
    render_evidence_card,
    render_next_step_bar,
    render_page_header,
    render_section_header,
    render_skill_chips,
)

config = get_config()
pdf_result, active_jd, report = get_active_match_context(config)


def _style_status_cell(val: object) -> str:
    """Color Skill Matrix Status cells as soft Explicit, Inferred, or Missing chips."""
    if val == "Explicit":
        return "background-color: #DCFCE7; color: #166534; font-weight: 600;"
    if val == "Inferred":
        return "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
    if val == "Missing":
        return "background-color: #FFE4E6; color: #9F1239; font-weight: 600;"
    return ""


def _style_skill_cell(_val: object) -> str:
    """Render Skill column cells in bold dark slate matching headings."""
    return "color: #0F172A; font-weight: 700;"


render_page_header(
    "Skill Matrix",
    "Inspect explicitly matched, inferred, and missing skills backed by verbatim resume evidence.",
    icon=":material/fact_check:",
)

if report is None:
    render_empty_state(
        "No Skill Match Analysis Found",
        "Upload a PDF resume and click Analyze Skill Match in Resume Analyzer to unlock the Skill Matrix.",
        key="matrix_to_analyzer",
    )
else:
    summary_cols = st.columns(3, gap="medium")
    explicit_names = [i.skill for i in report.items if i.status == "Explicit"]
    inferred_names = [i.skill for i in report.items if i.status == "Inferred"]
    missing_names = [i.skill for i in report.items if i.status == "Missing"]

    with summary_cols[0]:
        with st.container(border=True, height="stretch"):
            st.markdown("**Explicitly Matched**", help="Skills found verbatim or by alias in your resume.")
            if explicit_names:
                render_skill_chips(explicit_names, "Explicit")
            else:
                st.caption("No explicit matches found.")

    with summary_cols[1]:
        with st.container(border=True, height="stretch"):
            st.markdown("**Inferred Skills**", help="Skills supported by related tools or project context.")
            if inferred_names:
                render_skill_chips(inferred_names, "Inferred")
            else:
                st.caption("No inferred skills found.")

    with summary_cols[2]:
        with st.container(border=True, height="stretch"):
            st.markdown("**Missing Skills**", help="Job description requirements without resume evidence.")
            if missing_names:
                render_skill_chips(missing_names, "Missing")
            else:
                st.caption("No missing skills detected.")

    if report.items:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            status_filter = st.pills(
                "Filter by status",
                options=["Explicit", "Inferred", "Missing"],
                default=["Explicit", "Inferred", "Missing"],
                selection_mode="multi",
                key="matrix_status_filter",
            )
            categories_available = sorted({item.category for item in report.items})
            category_filter = st.multiselect(
                "Filter by category",
                options=categories_available,
                default=[],
                placeholder="All categories",
                key="matrix_category_filter",
            )
            search_skill = st.text_input(
                "Search skill or evidence",
                placeholder="e.g., Python, FastAPI...",
                key="matrix_search_input",
            )

        filtered_items = [
            item
            for item in report.items
            if (not status_filter or item.status in status_filter)
            and (not category_filter or item.category in category_filter)
            and (
                not search_skill.strip()
                or search_skill.strip().lower() in item.skill.lower()
                or any(
                    search_skill.strip().lower() in snip.lower()
                    for snip in item.evidence_snippets
                )
            )
        ]

        if filtered_items:
            filtered_skills_set = {item.skill for item in filtered_items}
            matrix_columns = [
                "Skill",
                "Category",
                "Status",
                "Matched / Supporting Evidence",
                "Primary Resume Snippet",
                "JD Context",
            ]
            filtered_df = report.details_df[
                report.details_df["Skill"].isin(filtered_skills_set)
            ][matrix_columns].reset_index(drop=True)

            styled_matrix = (
                filtered_df.style
                .map(_style_skill_cell, subset=["Skill"])
                .map(_style_status_cell, subset=["Status"])
            )

            st.dataframe(
                styled_matrix,
                hide_index=True,
                width="stretch",
                column_config={
                    "Skill": st.column_config.TextColumn("Skill", width=165, pinned=True),
                    "Category": st.column_config.TextColumn("Category", width="medium"),
                    "Status": st.column_config.TextColumn("Status", width=110),
                    "Matched / Supporting Evidence": st.column_config.TextColumn("Evidence", width="medium"),
                    "Primary Resume Snippet": st.column_config.TextColumn("Resume Snippet", width="large"),
                    "JD Context": st.column_config.TextColumn("JD Context", width="large"),
                },
                alt="Skill matrix table listing matched, inferred, and missing skills with evidence snippets.",
            )

            export_df = report.details_df[matrix_columns]
            st.download_button(
                "Download skill matrix (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="jobify_skill_matrix.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_csv_report",
            )

            render_section_header("Resume Evidence", icon_name="quote", tone="teal")
            for item in filtered_items:
                render_evidence_card(item)
        else:
            st.info("No skills match the active filter criteria.", icon=":material/filter_alt_off:")
    else:
        st.info("No job description skills available to display.", icon=":material/info:")

    if report.bonus_resume_skills:
        with st.container(border=True):
            render_section_header("Additional Resume Skills", icon_name="plus", tone="green")
            st.caption("Skills identified in your resume outside the target job description.")
            bonus_df = pd.DataFrame(
                [
                    {
                        "Skill": skill.name,
                        "Category": skill.category,
                        "Matched Terms": ", ".join(skill.matched_terms),
                        "Evidence": skill.evidence_snippets[0] if skill.evidence_snippets else "",
                    }
                    for skill in report.bonus_resume_skills
                ]
            )
            st.dataframe(
                bonus_df.style.map(_style_skill_cell, subset=["Skill"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Skill": st.column_config.TextColumn("Skill", width=165, pinned=True),
                    "Category": st.column_config.TextColumn("Category", width="medium"),
                    "Matched Terms": st.column_config.TextColumn("Matched Terms", width="medium"),
                    "Evidence": st.column_config.TextColumn("Evidence", width="large"),
                },
                alt="Additional skills found in the resume outside the job description.",
            )

    render_next_step_bar(
        "Resume Coach",
        "app_pages/resume_coach.py",
        "Review targeted improvements for resume structure and missing keywords.",
        key="matrix_next_step",
    )
