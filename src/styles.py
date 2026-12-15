"""Shared light SaaS CSS styling for JOBIFY injected once from app.py."""

from __future__ import annotations

import streamlit as st

_SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --jobify-bg: #F8FAFC;
    --jobify-card: #FFFFFF;
    --jobify-border: #E2E8F0;
    --jobify-input-border: #CBD5E1;
    --jobify-primary: #4F46E5;
    --jobify-violet: #7C3AED;
    --jobify-heading: #0F172A;
    --jobify-body: #1E293B;
    --jobify-secondary: #334155;
    --jobify-placeholder: #64748B;
    --jobify-radius: 14px;
}

/* Global typography, subtle background, and 3px top indigo-violet accent bar */
html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--jobify-bg) !important;
    color: var(--jobify-body) !important;
    overflow-x: hidden;
}

.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
    z-index: 999999;
    pointer-events: none;
}

/* Top header clean height & zero border/frame on any non-card main page wrappers */
[data-testid="stHeader"] {
    height: 2.75rem !important;
    background: transparent !important;
}

[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
[data-testid="stAppViewContainer"] > section > div,
[data-testid="stAppViewBlockContainer"],
section.main,
section.main > div {
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    background-color: transparent !important;
}

[data-testid="stMainBlockContainer"] {
    padding-top: calc(2.75rem + 24px) !important;
}

h1, h2, h3, h4, h5, h6,
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    color: #0F172A !important;
    letter-spacing: -0.02em;
}

[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-weight: 600 !important;
}

/* Main page title: consistent icon + 32px Space Grotesk + 40px indigo-violet underline */
[data-testid="stHeading"] h1 {
    font-size: 2rem !important;
    line-height: 1.2 !important;
    font-weight: 700 !important;
    margin-top: 0 !important;
    margin-bottom: 0.25rem !important;
}

[data-testid="stHeading"] h1::after {
    content: "";
    display: block;
    width: 40px;
    height: 3px;
    margin-top: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
}

/* Darkened readable text hierarchy: #1E293B body, #334155 small/captions, #64748B placeholders */
p, li, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {
    color: #1E293B !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
.stCaption,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span,
small {
    color: #334155 !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

::placeholder,
input::placeholder,
textarea::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #0F172A !important;
}

/* Quote blocks for bullets, suggestions, snippets & evidence */
blockquote,
[data-testid="stMarkdownContainer"] blockquote {
    color: #334155 !important;
    border-left: 3px solid #4F46E5 !important;
    background-color: #F8FAFC !important;
    padding: 8px 12px !important;
    margin: 6px 0 !important;
    border-radius: 0 8px 8px 0 !important;
}

blockquote p,
[data-testid="stMarkdownContainer"] blockquote p {
    color: #334155 !important;
    margin: 0 !important;
}

/* Hide Streamlit Deploy button and default footer */
[data-testid="stAppDeployButton"],
.stAppDeployButton,
footer,
[data-testid="stFooter"] {
    display: none !important;
}

/* Sidebar shell, top Option A brand block, section heading, and aligned nav spacing */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}

[data-testid="stSidebarHeader"] {
    position: absolute !important;
    top: 8px !important;
    right: 8px !important;
    z-index: 5 !important;
    width: auto !important;
    height: auto !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
}

[data-testid="stSidebarUserContent"] {
    position: static !important;
    padding: 0 16px 16px 16px !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.jobify-brand-link),
[data-testid="stSidebar"] [data-testid="stMarkdown"]:has(.jobify-brand-link),
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.jobify-brand-link) {
    position: static !important;
}

.jobify-brand-link,
.jobify-brand-link:link,
.jobify-brand-link:visited {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    z-index: 2;
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 16px;
    background-color: #FFFFFF;
    border-bottom: 1px solid #E2E8F0;
    text-decoration: none !important;
    box-sizing: border-box;
    transition: background-color 150ms ease;
}

.jobify-brand-link:hover {
    background-color: #F8FAFC;
}

.jobify-brand-mark {
    position: relative;
    flex: 0 0 44px;
    width: 44px;
    height: 44px;
    border-radius: 13px;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.3), 0 6px 16px rgba(79, 70, 229, 0.35);
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.jobify-brand-sparkle {
    position: absolute;
    top: 4px;
    right: 4px;
    width: 11px;
    height: 11px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
}

.jobify-brand-text {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 2px;
    min-width: 0;
}

.jobify-brand-wordmark {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-weight: 700;
    font-size: 22px;
    line-height: 1.1;
    letter-spacing: 0.06em;
    color: #4F46E5;
    background: linear-gradient(135deg, #0F172A 0%, #4F46E5 60%, #7C3AED 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.jobify-brand-tagline {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 11px;
    font-weight: 500;
    line-height: 1.2;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #334155;
}

[data-testid="stSidebarNav"] {
    margin-top: 78px !important;
    padding: 0 16px !important;
}

[data-testid="stSidebarNav"]::before {
    content: "JOBIFY FEATURES";
    display: block;
    font-family: 'Inter', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #334155;
    padding: 0.5rem 0 0.35rem 0;
}

[data-testid="stSidebarNavItems"] {
    padding: 0 !important;
}

[data-testid="stSidebarNavItems"] > div,
[data-testid="stSidebarNav"] ul {
    margin-bottom: 20px !important;
}

[data-testid="stSidebarNav"] header,
[data-testid="stSidebarNavItems"] > div > span,
[data-testid="stSidebarNavItems"] [data-testid="stNavSectionHeader"] {
    font-size: 0.7rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #334155 !important;
    opacity: 1 !important;
    padding-left: 0 !important;
}

[data-testid="stSidebarNavLink"] {
    min-height: 36px !important;
    padding: 0.45rem 0.65rem !important;
    margin: 0 0 8px 0 !important;
    border-radius: 10px !important;
    border-left: 3px solid transparent !important;
    color: #1E293B !important;
    font-weight: 500 !important;
    transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease;
}

[data-testid="stSidebarNavLink"] span {
    color: inherit !important;
}

[data-testid="stSidebarNavLink"]:hover {
    background-color: #EEF2FF !important;
    color: #4F46E5 !important;
}

[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"].active {
    background-color: #EEF2FF !important;
    color: #4F46E5 !important;
    font-weight: 600 !important;
    border-left: 3px solid #4F46E5 !important;
}

[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] svg,
[data-testid="stSidebarNavLink"].active span,
[data-testid="stSidebarNavLink"].active svg {
    color: #4F46E5 !important;
    fill: #4F46E5 !important;
}

[data-testid="stSidebarUserContent"] [data-testid="stExpander"],
[data-testid="stSidebarUserContent"] div[style*="border: 1px solid"] {
    width: 100% !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
    box-sizing: border-box !important;
}

/* Sidebar active resume card helpers */
.jobify-sidebar-label {
    font-size: 11px;
    font-weight: 700;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
}

.jobify-filename-ellipsis {
    display: block;
    max-width: 100%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: #0F172A;
    font-weight: 600;
    font-size: 0.86rem;
    margin-bottom: 6px;
}

.jobify-match-line {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.8rem;
    color: #334155;
    font-weight: 500;
    margin-bottom: 6px;
}

/* Card polish strictly for explicit bordered cards & metrics */
div[style*="border: 1px solid"],
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
    transition: transform 170ms ease, border-color 170ms ease, box-shadow 170ms ease;
}

[data-testid="stMetric"] {
    border: 1px solid #E2E8F0 !important;
    padding: 16px !important;
}

div[style*="border: 1px solid"]:hover,
[data-testid="stMetric"]:hover {
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08) !important;
}

/* Match Results: 4px colored top borders on compact stat cards & left accent on What this means */
div:has(> [data-testid="stElementContainer"] .jobify-stat-explicit) {
    border-top: 4px solid #22C55E !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-stat-inferred) {
    border-top: 4px solid #F59E0B !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-stat-missing) {
    border-top: 4px solid #F43F5E !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-accent-low) {
    border-left: 4px solid #F43F5E !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-accent-moderate) {
    border-left: 4px solid #F59E0B !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-accent-good) {
    border-left: 4px solid #14B8A6 !important;
}

div:has(> [data-testid="stElementContainer"] .jobify-accent-strong) {
    border-left: 4px solid #22C55E !important;
}

/* Compact stat card typography, progress bar, and tooltip */
.jobify-stat-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
}

.jobify-stat-title-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
}

.jobify-stat-icon {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.jobify-stat-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: #0F172A;
}

.jobify-stat-help {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 999px;
    background-color: #F1F5F9;
    color: #334155;
    font-size: 11px;
    font-weight: 700;
    cursor: help;
    border: 1px solid #CBD5E1;
}

.jobify-stat-num-row {
    display: flex;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 6px;
}

.jobify-stat-num {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.1;
}

.jobify-stat-pct {
    font-size: 0.8rem;
    font-weight: 500;
    color: #334155;
}

.jobify-stat-bar-track {
    width: 100%;
    height: 5px;
    background-color: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 8px;
}

.jobify-stat-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.jobify-stat-desc {
    font-size: 0.82rem;
    font-weight: 500;
    color: #334155;
    margin-bottom: 8px;
}

/* Subtle text-style popover link under Match Score gauge */
div:has(.jobify-gauge-marker) [data-testid="stPopover"] {
    display: flex;
    justify-content: center;
}

div:has(.jobify-gauge-marker) [data-testid="stPopover"] button {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 2px 6px !important;
    min-height: 0 !important;
    color: #4F46E5 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

div:has(.jobify-gauge-marker) [data-testid="stPopover"] button p,
div:has(.jobify-gauge-marker) [data-testid="stPopover"] button span {
    color: #4F46E5 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

div:has(.jobify-gauge-marker) [data-testid="stPopover"] button:hover {
    text-decoration: underline !important;
    background: transparent !important;
    transform: none !important;
}

/* Compact horizontal upload stats strip & lock privacy info box */
.jobify-upload-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 8px 0 10px 0;
}

.jobify-upload-stat {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: 1 1 0;
    justify-content: center;
}

.jobify-upload-stat + .jobify-upload-stat {
    border-left: 1px solid #E2E8F0;
}

.jobify-upload-stat-val {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.1;
}

.jobify-upload-stat-lbl {
    font-size: 12px;
    font-weight: 500;
    color: #334155;
    line-height: 1.2;
}

.jobify-privacy-box {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    background-color: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 10px;
    padding: 8px 12px;
    margin: 8px 0;
    font-size: 0.8rem;
    font-weight: 500;
    color: #334155;
    line-height: 1.35;
}

/* JD Tips box & inline word/char count pill */
.jobify-tips-box {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 14px;
    margin-top: 12px;
    font-size: 0.83rem;
    color: #334155;
    font-weight: 500;
}

.jobify-tips-title {
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 4px;
    font-size: 0.84rem;
}

.jobify-tips-box ul {
    margin: 0;
    padding-left: 18px;
}

.jobify-tips-box li {
    color: #334155 !important;
    margin: 2px 0;
}

.jobify-count-pill {
    display: inline-flex;
    align-items: center;
    background-color: #F1F5F9;
    border: 1px solid #E2E8F0;
    color: #334155;
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}

/* Hero container soft gradient styling & right-side floating match card */
div:has(> [data-testid="stElementContainer"] .jobify-hero-wrap) {
    background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 100%) !important;
    border-color: #C7D2FE !important;
}

.jobify-hero-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
}

.jobify-hero-copy {
    flex: 1 1 auto;
    min-width: 0;
}

.jobify-hero-eyebrow {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #4338CA;
    background-color: #FFFFFF;
    border: 1px solid #C7D2FE;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 4px;
}

.jobify-hero-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.22;
    margin: 0 0 6px 0;
}

.jobify-hero-subtitle {
    font-size: 0.98rem;
    color: #334155 !important;
    font-weight: 500;
    margin: 0 0 8px 0;
}

.jobify-hero-preview {
    flex: 0 0 220px;
    background-color: #FFFFFF;
    border: 1px solid #C7D2FE;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 12px 28px rgba(79, 70, 229, 0.14);
    transform: rotate(-1.5deg);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
}

.jobify-hero-ring {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    justify-content: center;
}

.jobify-hero-ring-label {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}

.jobify-hero-ring-sub {
    font-size: 0.72rem;
    color: #334155;
    font-weight: 500;
}

.jobify-hero-chips {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 6px;
}

/* Buttons: lift on hover, pressed active state, clearly disabled state */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.25) !important;
    transition: transform 150ms ease, filter 150ms ease, box-shadow 150ms ease;
}

.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stDownloadButton > button[kind="primary"] p,
.stDownloadButton > button[kind="primary"] span {
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover:not(:disabled),
.stDownloadButton > button[kind="primary"]:hover:not(:disabled) {
    filter: brightness(1.06);
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.32) !important;
}

.stButton > button[kind="primary"]:active:not(:disabled),
.stDownloadButton > button[kind="primary"]:active:not(:disabled) {
    transform: translateY(0) scale(0.985);
    filter: brightness(0.95);
    box-shadow: 0 2px 6px rgba(79, 70, 229, 0.22) !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #4F46E5 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease, transform 150ms ease;
}

.stButton > button[kind="secondary"] p,
.stButton > button[kind="secondary"] span,
.stDownloadButton > button[kind="secondary"] p,
.stDownloadButton > button[kind="secondary"] span {
    color: #4F46E5 !important;
}

.stButton > button[kind="secondary"]:hover:not(:disabled),
.stDownloadButton > button[kind="secondary"]:hover:not(:disabled) {
    background-color: #EEF2FF !important;
    border-color: #4F46E5 !important;
    color: #4F46E5 !important;
    transform: translateY(-1px);
}

.stButton > button[kind="secondary"]:active:not(:disabled),
.stDownloadButton > button[kind="secondary"]:active:not(:disabled) {
    transform: translateY(0) scale(0.985);
}

.stButton > button:disabled,
.stDownloadButton > button:disabled {
    opacity: 0.48 !important;
    cursor: not-allowed !important;
    background: #E2E8F0 !important;
    color: #64748B !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: none !important;
    transform: none !important;
}

.stButton > button:disabled p,
.stButton > button:disabled span,
.stDownloadButton > button:disabled p,
.stDownloadButton > button:disabled span {
    color: #64748B !important;
}

div:has(.jobify-feature-badge) .stButton > button[kind="secondary"] {
    border-color: #C7D2FE !important;
    color: #4F46E5 !important;
}

div:has(.jobify-feature-badge) .stButton > button[kind="secondary"]:hover:not(:disabled) {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
    border-color: #4F46E5 !important;
    color: #FFFFFF !important;
}

div:has(.jobify-feature-badge) .stButton > button[kind="secondary"]:hover:not(:disabled) p,
div:has(.jobify-feature-badge) .stButton > button[kind="secondary"]:hover:not(:disabled) span {
    color: #FFFFFF !important;
}

/* Single 2px #6366F1 ring with 2px offset ONLY on keyboard focus (:focus-visible) */
[data-testid="stSidebarNavLink"]:focus-visible,
button:focus-visible,
a:focus-visible,
input:focus-visible,
textarea:focus-visible,
[data-baseweb="select"] *:focus-visible {
    outline: 2px solid #6366F1 !important;
    outline-offset: 2px !important;
    box-shadow: none !important;
}

/* Inputs, text areas, selectboxes & file uploader */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    transition: border-color 150ms ease;
}

[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
}

/* Light dataframes without overriding Glide virtual row sizing */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    overflow: hidden;
}

/* Soft light-tinted alert boxes */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    color: #0F172A !important;
}

[data-testid="stAlert"] p {
    color: #0F172A !important;
}

/* Skill & priority chips (contrast >= #334155) */
.jobify-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 4px 0;
}

.jobify-chip {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.4;
}

.jobify-chip-explicit {
    background-color: #DCFCE7;
    color: #166534;
    border: 1px solid #BBF7D0;
}

.jobify-chip-inferred {
    background-color: #FEF3C7;
    color: #92400E;
    border: 1px solid #FDE68A;
}

.jobify-chip-missing {
    background-color: #FFE4E6;
    color: #9F1239;
    border: 1px solid #FECDD3;
}

.jobify-chip-low {
    background-color: #F1F5F9;
    color: #334155;
    border: 1px solid #E2E8F0;
}

.jobify-chip-indigo {
    background-color: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
}

.jobify-chip-teal {
    background-color: #CCFBF1;
    color: #115E59;
    border: 1px solid #99F6E4;
}

.jobify-metric-chip {
    display: inline-block;
    background-color: #FEF3C7;
    color: #92400E;
    border: 1px solid #F59E0B;
    padding: 1px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.88em;
}

/* Breadcrumb */
.jobify-breadcrumb {
    font-size: 13px;
    font-weight: 500;
    color: #334155;
    letter-spacing: 0.01em;
    margin-bottom: 0.1rem;
}

.jobify-breadcrumb span {
    color: #4F46E5;
    font-weight: 600;
}

.jobify-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 999px;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 700;
    margin-right: 8px;
}

.jobify-feature-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.jobify-badge-indigo {
    background-color: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
}

.jobify-badge-teal {
    background-color: #CCFBF1;
    color: #115E59;
    border: 1px solid #99F6E4;
}

/* Section header colored icon pill */
.jobify-section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 24px 0 10px 0;
}

.jobify-section-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 9px;
}

.jobify-section-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #0F172A;
}

/* Global page footer */
.jobify-footer {
    margin-top: 2.25rem;
    padding-top: 1rem;
    border-top: 1px solid #E2E8F0;
    text-align: center;
    font-size: 0.84rem;
    color: #334155;
    font-weight: 500;
}

/* ATS Resume Builder live paper preview & comparison cards */
.jobify-resume-paper {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
    padding: 28px 34px;
    color: #111827;
    margin-top: 0.4rem;
}

.jobify-resume-paper .ats-doc {
    color: #111827;
    line-height: 1.44;
    font-size: 0.91rem;
}

.jobify-resume-paper .ats-template-professional {
    font-family: Georgia, 'Times New Roman', serif;
}

.jobify-resume-paper .ats-template-minimal,
.jobify-resume-paper .ats-template-technical {
    font-family: 'Inter', Arial, sans-serif;
}

.jobify-resume-paper .ats-header {
    margin-bottom: 10px;
    padding-bottom: 8px;
}

.jobify-resume-paper .ats-template-professional .ats-header {
    text-align: center;
    border-bottom: 2px solid #1E3A8A;
}

.jobify-resume-paper .ats-template-minimal .ats-header {
    text-align: left;
    border-bottom: 1px solid #D1D5DB;
}

.jobify-resume-paper .ats-template-technical .ats-header {
    text-align: left;
    border-bottom: 2px solid #0F766E;
}

.jobify-resume-paper .ats-name {
    font-size: 1.48rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 2px 0;
}

.jobify-resume-paper .ats-role {
    font-size: 0.96rem;
    font-weight: 600;
    color: #334155;
    margin: 0 0 4px 0;
}

.jobify-resume-paper .ats-contact {
    font-size: 0.84rem;
    color: #374151;
    margin: 0;
}

.jobify-resume-paper .ats-section-title {
    font-size: 0.84rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 1px solid #E5E7EB;
    margin: 13px 0 6px 0;
    padding-bottom: 2px;
}

.jobify-resume-paper .ats-template-professional .ats-section-title {
    color: #1E3A8A;
}

.jobify-resume-paper .ats-template-minimal .ats-section-title {
    color: #374151;
}

.jobify-resume-paper .ats-template-technical .ats-section-title {
    color: #0F766E;
}

.jobify-resume-paper .ats-summary,
.jobify-resume-paper .ats-skills,
.jobify-resume-paper .ats-skill-line {
    margin: 0 0 4px 0;
    color: #1F2937;
}

.jobify-resume-paper .ats-entry {
    margin: 0 0 8px 0;
}

.jobify-resume-paper .ats-entry-head {
    font-weight: 700;
    color: #111827;
    margin: 0 0 2px 0;
}

.jobify-resume-paper .ats-entry-sub {
    font-weight: 500;
    color: #475569;
}

.jobify-resume-paper .ats-tech-tag {
    font-weight: 600;
    color: #0F766E;
    font-size: 0.88em;
}

.jobify-resume-paper .ats-list {
    margin: 2px 0 4px 18px;
    padding: 0;
}

.jobify-resume-paper .ats-list li {
    margin: 0 0 3px 0;
    color: #1F2937;
}

.jobify-delta-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
}

/* 4-step ATS Resume Builder stepper */
.jobify-stepper {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 0.4rem 0 1.15rem 0;
}

.jobify-step-item {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #475569;
}

.jobify-step-item.is-done {
    border-color: #BBF7D0;
    background-color: #F0FDF4;
    color: #166534;
}

.jobify-step-item.is-active {
    border-color: #4F46E5;
    background-color: #EEF2FF;
    color: #3730A3;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.12);
}

.jobify-step-circle {
    width: 24px;
    height: 24px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.76rem;
    font-weight: 700;
    flex-shrink: 0;
    background-color: #E2E8F0;
    color: #334155;
}

.jobify-step-item.is-done .jobify-step-circle {
    background-color: #22C55E;
    color: #FFFFFF;
}

.jobify-step-item.is-active .jobify-step-circle {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    color: #FFFFFF;
}

.jobify-score-card-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
}

.jobify-score-big {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.1;
}

.jobify-compare-block {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #94A3B8;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.87rem;
    color: #1E293B;
    line-height: 1.48;
    margin-bottom: 8px;
}

.jobify-compare-block.is-improved {
    background-color: #F5F3FF;
    border-color: #DDD6FE;
    border-left: 3px solid #4F46E5;
}

@media (max-width: 900px) {
    .jobify-stepper {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Responsive stacking and hidden floating hero card on narrow screens */
@media (max-width: 900px) {
    .jobify-hero-preview {
        display: none !important;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
}
</style>
"""


def inject_global_styles() -> None:
    """Inject JOBIFY's centralized light SaaS CSS once from the app shell."""
    st.html(_SHARED_CSS)
