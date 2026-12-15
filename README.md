# JOBIFY — Resume Analysis & Job Description Matcher

**JOBIFY** is a modular Python 3.12 and Streamlit application for analyzing how closely a candidate's PDF resume aligns with a target job description. It combines deterministic boundary-safe skill extraction, LangChain + ChromaDB retrieval, transparent **Explicit / Inferred / Missing** evidence reporting, fresher-friendly resume coaching, and an anti-hallucination ATS bullet rewriter with optional Gemini AI enhancement via `langchain-google-genai`.

---

## Features

1. **PDF Resume Upload & Validation**: Validates uploaded PDFs (up to 5 MB) and handles empty, corrupted, non-PDF, encrypted, or image-only/scanned files gracefully using `import pymupdf`.
2. **Boundary-Safe Skill Extraction**: Matches canonical technical skills and aliases (`C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `REST API`, etc.) without false substring matches (`Java` vs. `JavaScript`, `C` vs. `CI/CD`).
3. **ChromaDB + LangChain RAG Layer**: Splits resumes with `RecursiveCharacterTextSplitter` (`chunk_size=300`, `chunk_overlap=50`), stores per-resume hash-keyed collections in `Chroma`, uses `GoogleGenerativeAIEmbeddings` when configured (with automatic local offline fallback), and rejects short or heading-only chunks (`< 8` words).
4. **Evidence-Grounded Classification**:
   - **Explicit**: Skill or alias appears directly in the resume (`1.0x` credit).
   - **Inferred**: Supported by same-family prerequisite skills or high-similarity retrieved chunks (`>= 0.80`) containing a verified relation-map phrase (`0.7x` credit), with exact evidence snippets shown.
   - **Missing**: Neither direct nor verified inferred evidence exists in the resume (`0.0x` credit).
5. **Interactive Overview & Skill Matrix**: Light SaaS dashboard with circular ECharts match gauges, donut/bar breakdowns, status-colored Skill Matrix tables with CSV export, and a **Clear my data** session/index cleanup action.
6. **Resume Coach**: Parses resume sections (`Summary`, `Skills`, `Internships`, `Experience`, `Projects`, `Education`, `Certifications`), provides fresher-friendly guidance when `Projects`/`Internships` appear without `Experience`, and explains why each improvement matters.
7. **ATS Bullet Rewriter**: Filters meaningful bullets from Projects, Experience, Internships, and Achievements, generates three distinct ATS alternatives (`Action-First`, `Skill-Focused`, `Impact-Ready`) without inventing facts or metrics, highlights `[add verified metric]` placeholders, and provides one-click copy buttons.
8. **Automatic Gemini AI + Offline Fallback**: Reads `GEMINI_API_KEY` from `.env` via `python-dotenv` without exposing secrets, enables Gemini automatically when configured (toggleable under **Advanced settings**), and falls back cleanly to deterministic offline mode whenever unavailable or rate-limited.

---

## Project Structure

```text
JOBIFY/
├── .streamlit/
│   └── config.toml             # Light SaaS theme (#F8FAFC canvas, #FFFFFF cards, #4F46E5 primary)
├── app_pages/
│   ├── overview.py             # Hero landing page, 3-step guide, session summary & feature cards
│   ├── resume_analyzer.py      # PDF upload, target JD input, analysis workflow & ECharts charts
│   ├── skill_matrix.py         # Explicit/Inferred/Missing table, CSV export & evidence cards
│   ├── resume_coach.py         # Section diagnostics & JD-aligned improvement suggestions
│   └── bullet_rewriter.py      # Meaningful bullet filter, 3 ATS rewrites & copy buttons
├── src/
│   ├── __init__.py
│   ├── config.py               # Environment loading (.env) & AppConfig
│   ├── styles.py               # Centralized light SaaS CSS injected from app.py
│   ├── utils.py                # Text normalization, snippet splitting & boundary-safe regex helpers
│   ├── pdf_processor.py        # PyMuPDF PDF validation and text extraction
│   ├── skill_extractor.py      # Canonical skill taxonomy, aliases & relation map
│   ├── vector_store.py         # LangChain text splitting, ChromaDB persistence & retrieval
│   ├── matcher.py              # Explicit/Inferred/Missing classification, scoring & DataFrames
│   ├── llm_client.py           # Gemini ChatGoogleGenerativeAI wrapper with safe fallback
│   ├── resume_improver.py      # Section parser & fresher-friendly resume coaching
│   ├── bullet_rewriter.py      # Bullet extractor, anti-hallucination validator & rewriter
│   ├── multi_job_comparer.py   # Multi-role backend comparison utility
│   └── ui_helpers.py           # Shared session state, ECharts gauge, cards, footer & copy button
├── tests/
│   ├── __init__.py
│   ├── test_pdf_processor.py
│   ├── test_skill_extractor.py
│   ├── test_matcher.py
│   ├── test_vector_store.py
│   ├── test_phase2.py
│   └── test_app.py
├── app.py                      # Streamlit entrypoint configuring navigation, sidebar & footer
├── requirements.txt            # Project dependencies
├── .env.example                # Optional Gemini API & ChromaDB environment template
├── .gitignore                  # Excludes venv, secrets, caches, and .chroma_db/
└── README.md                   # Project documentation
```

---

## Setup & Run Instructions (Windows PowerShell)

1. **Activate the Python 3.12 virtual environment** inside `JOBIFY`:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies** (if setting up a fresh environment):

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **(Optional) Configure Gemini AI**:

   Copy `.env.example` to `.env` and set your `GEMINI_API_KEY` (never commit `.env`):

   ```powershell
   Copy-Item .env.example .env
   ```

   Without an API key, JOBIFY runs completely in deterministic offline mode.

4. **Launch the Streamlit application**:

   ```powershell
   .\venv\Scripts\python.exe -m streamlit run app.py
   ```

5. **Run the automated test suite**:

   ```powershell
   $env:OPENBLAS_NUM_THREADS='1'; .\venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

---

## Limitations

- **Text-based PDFs only**: Image-only/scanned PDFs without an embedded text layer cannot be extracted cleanly without OCR.
- **Offline embeddings**: When offline without cached ONNX weights or a Gemini API key, ChromaDB falls back to deterministic local hash embeddings, and inference relies on the explicit same-domain relation map rather than neural embeddings.
- **Taxonomy coverage**: Skill extraction focuses on software, data, AI/ML, cloud/DevOps, and engineering collaboration skills defined in `SKILL_TAXONOMY`.
- **Single active JD in UI**: Multi-role comparison remains available as a backend module (`src/multi_job_comparer.py`) but is not exposed in the UI.
