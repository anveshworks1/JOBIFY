"""Deterministic skill taxonomy, extraction, and evidence-snippet matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.utils import compile_term_pattern, split_into_snippets, truncate_snippet


@dataclass(frozen=True)
class SkillDefinition:
    """Canonical skill definition with aliases and valid domain inference rules."""

    name: str
    category: str
    aliases: tuple[str, ...]
    inferred_from: tuple[str, ...] = ()
    inferred_phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedSkill:
    """Skill detected inside a resume or job description with verbatim evidence."""

    name: str
    category: str
    matched_terms: list[str] = field(default_factory=list)
    evidence_snippets: list[str] = field(default_factory=list)


SKILL_TAXONOMY: tuple[SkillDefinition, ...] = (
    # Programming Languages
    SkillDefinition(
        name="Python",
        category="Programming Languages",
        aliases=("python", "python3", "python 3", "py"),
        inferred_from=("FastAPI", "Django", "Flask", "Streamlit", "Pandas", "NumPy", "PyTorch", "Scikit-learn", "Pytest"),
    ),
    SkillDefinition(
        name="Java",
        category="Programming Languages",
        aliases=("java", "core java", "jdk"),
        inferred_from=("Spring Boot",),
    ),
    SkillDefinition(
        name="JavaScript",
        category="Programming Languages",
        aliases=("javascript", "js", "ecmascript", "es6"),
        inferred_from=("TypeScript", "React", "Next.js", "Node.js", "Express.js", "Vue.js", "Angular"),
        inferred_phrases=("web development", "web app", "web application", "interactive website", "frontend", "front-end"),
    ),
    SkillDefinition(
        name="TypeScript",
        category="Programming Languages",
        aliases=("typescript", "ts"),
    ),
    SkillDefinition(
        name="C++",
        category="Programming Languages",
        aliases=("c++", "cpp"),
    ),
    SkillDefinition(
        name="C#",
        category="Programming Languages",
        aliases=("c#", "c sharp", "csharp"),
        inferred_from=("ASP.NET",),
    ),
    SkillDefinition(
        name="C",
        category="Programming Languages",
        aliases=("c", "c language", "c programming"),
    ),
    SkillDefinition(
        name="Go",
        category="Programming Languages",
        aliases=("golang", "go language"),
    ),
    SkillDefinition(
        name="Rust",
        category="Programming Languages",
        aliases=("rust", "rustlang"),
    ),
    SkillDefinition(
        name="SQL",
        category="Programming Languages",
        aliases=("sql", "t-sql", "pl/sql", "structured query language"),
        inferred_from=("PostgreSQL", "MySQL", "SQLite", "SQLAlchemy"),
        inferred_phrases=("database schema", "relational database", "crud operations", "database queries"),
    ),
    SkillDefinition(
        name="R",
        category="Programming Languages",
        aliases=("r", "r programming", "r language", "rstudio"),
    ),
    SkillDefinition(
        name="Kotlin",
        category="Programming Languages",
        aliases=("kotlin",),
    ),
    SkillDefinition(
        name="Swift",
        category="Programming Languages",
        aliases=("swift", "swiftui"),
    ),
    SkillDefinition(
        name="PHP",
        category="Programming Languages",
        aliases=("php", "laravel"),
    ),
    SkillDefinition(
        name="Bash / Shell",
        category="Programming Languages",
        aliases=("bash", "shell scripting", "shell script", "zsh", "powershell"),
    ),

    # Web & Backend Frameworks
    SkillDefinition(
        name="FastAPI",
        category="Web & Backend",
        aliases=("fastapi",),
    ),
    SkillDefinition(
        name="Django",
        category="Web & Backend",
        aliases=("django", "django rest framework", "drf"),
    ),
    SkillDefinition(
        name="Flask",
        category="Web & Backend",
        aliases=("flask",),
    ),
    SkillDefinition(
        name="Streamlit",
        category="Web & Backend",
        aliases=("streamlit",),
    ),
    SkillDefinition(
        name="React",
        category="Web & Backend",
        aliases=("react", "reactjs", "react.js"),
        inferred_from=("Next.js",),
    ),
    SkillDefinition(
        name="Next.js",
        category="Web & Backend",
        aliases=("next.js", "nextjs"),
    ),
    SkillDefinition(
        name="Node.js",
        category="Web & Backend",
        aliases=("node.js", "nodejs", "node js"),
        inferred_from=("Express.js",),
    ),
    SkillDefinition(
        name="Express.js",
        category="Web & Backend",
        aliases=("express.js", "expressjs", "express js"),
    ),
    SkillDefinition(
        name="Angular",
        category="Web & Backend",
        aliases=("angular", "angularjs"),
    ),
    SkillDefinition(
        name="Vue.js",
        category="Web & Backend",
        aliases=("vue.js", "vuejs", "vue"),
    ),
    SkillDefinition(
        name="Spring Boot",
        category="Web & Backend",
        aliases=("spring boot", "springboot", "spring framework"),
    ),
    SkillDefinition(
        name="ASP.NET",
        category="Web & Backend",
        aliases=("asp.net", ".net", "dotnet", ".net core"),
    ),
    SkillDefinition(
        name="HTML",
        category="Web & Backend",
        aliases=("html", "html5"),
        inferred_from=("React", "Next.js", "Angular", "Vue.js"),
        inferred_phrases=("web development", "web app", "web application", "website", "frontend", "front-end"),
    ),
    SkillDefinition(
        name="CSS",
        category="Web & Backend",
        aliases=("css", "css3", "scss", "sass"),
        inferred_from=("Tailwind CSS", "React", "Next.js", "Angular", "Vue.js"),
        inferred_phrases=("web development", "web app", "web application", "website", "frontend", "front-end", "responsive ui"),
    ),
    SkillDefinition(
        name="Tailwind CSS",
        category="Web & Backend",
        aliases=("tailwind", "tailwind css", "tailwindcss"),
    ),
    SkillDefinition(
        name="REST API",
        category="Web & Backend",
        aliases=("rest api", "rest apis", "restful", "restful api", "restful apis", "api development"),
        inferred_from=("FastAPI", "Django", "Flask", "Express.js", "Spring Boot"),
        inferred_phrases=("backend service", "web service", "api endpoints", "web api"),
    ),
    SkillDefinition(
        name="GraphQL",
        category="Web & Backend",
        aliases=("graphql",),
    ),

    # Data & Databases
    SkillDefinition(
        name="Pandas",
        category="Data & Databases",
        aliases=("pandas",),
    ),
    SkillDefinition(
        name="NumPy",
        category="Data & Databases",
        aliases=("numpy",),
    ),
    SkillDefinition(
        name="PostgreSQL",
        category="Data & Databases",
        aliases=("postgresql", "postgres", "psql"),
    ),
    SkillDefinition(
        name="MySQL",
        category="Data & Databases",
        aliases=("mysql",),
    ),
    SkillDefinition(
        name="SQLite",
        category="Data & Databases",
        aliases=("sqlite", "sqlite3"),
    ),
    SkillDefinition(
        name="MongoDB",
        category="Data & Databases",
        aliases=("mongodb", "mongo"),
    ),
    SkillDefinition(
        name="Redis",
        category="Data & Databases",
        aliases=("redis",),
    ),
    SkillDefinition(
        name="ChromaDB",
        category="Data & Databases",
        aliases=("chromadb", "chroma db", "chroma"),
    ),
    SkillDefinition(
        name="Pinecone",
        category="Data & Databases",
        aliases=("pinecone",),
    ),
    SkillDefinition(
        name="FAISS",
        category="Data & Databases",
        aliases=("faiss",),
    ),
    SkillDefinition(
        name="Vector Databases",
        category="Data & Databases",
        aliases=("vector database", "vector databases", "vector db", "vector store", "vector stores"),
        inferred_from=("ChromaDB", "Pinecone", "FAISS"),
    ),
    SkillDefinition(
        name="SQLAlchemy",
        category="Data & Databases",
        aliases=("sqlalchemy",),
    ),
    SkillDefinition(
        name="Data Analysis",
        category="Data & Databases",
        aliases=("data analysis", "data analytics", "exploratory data analysis", "eda", "data cleaning"),
        inferred_from=("Pandas", "NumPy", "Power BI", "Tableau"),
        inferred_phrases=("dataset", "data processing", "analytics dashboard", "data insights"),
    ),
    SkillDefinition(
        name="Data Visualization",
        category="Data & Databases",
        aliases=("data visualization", "data visualisation", "dashboards", "dashboarding"),
        inferred_from=("Plotly", "Tableau", "Power BI", "Streamlit"),
        inferred_phrases=("dashboard", "interactive chart", "analytics dashboard", "reporting tool"),
    ),
    SkillDefinition(
        name="ETL",
        category="Data & Databases",
        aliases=("etl", "data pipeline", "data pipelines"),
    ),
    SkillDefinition(
        name="Apache Spark",
        category="Data & Databases",
        aliases=("apache spark", "pyspark", "spark"),
    ),
    SkillDefinition(
        name="Tableau",
        category="Data & Databases",
        aliases=("tableau",),
    ),
    SkillDefinition(
        name="Power BI",
        category="Data & Databases",
        aliases=("power bi", "powerbi"),
    ),
    SkillDefinition(
        name="Plotly",
        category="Data & Databases",
        aliases=("plotly",),
    ),
    SkillDefinition(
        name="Excel",
        category="Data & Databases",
        aliases=("excel", "microsoft excel", "ms excel"),
    ),

    # AI, ML & NLP
    SkillDefinition(
        name="Machine Learning",
        category="AI / ML & NLP",
        aliases=("machine learning", "ml"),
        inferred_from=("Scikit-learn", "PyTorch", "TensorFlow", "Deep Learning"),
    ),
    SkillDefinition(
        name="Deep Learning",
        category="AI / ML & NLP",
        aliases=("deep learning", "neural networks", "neural network", "cnn", "rnn", "transformers"),
        inferred_from=("PyTorch", "TensorFlow"),
    ),
    SkillDefinition(
        name="Natural Language Processing",
        category="AI / ML & NLP",
        aliases=("natural language processing", "nlp", "text mining", "text classification"),
        inferred_from=("Hugging Face", "LangChain", "Large Language Models"),
    ),
    SkillDefinition(
        name="Large Language Models",
        category="AI / ML & NLP",
        aliases=("large language models", "large language model", "llms", "llm", "generative ai", "genai"),
        inferred_from=("LangChain", "Gemini API", "OpenAI API", "RAG"),
    ),
    SkillDefinition(
        name="RAG",
        category="AI / ML & NLP",
        aliases=("rag", "retrieval augmented generation", "retrieval-augmented generation"),
    ),
    SkillDefinition(
        name="LangChain",
        category="AI / ML & NLP",
        aliases=("langchain", "langgraph"),
    ),
    SkillDefinition(
        name="PyTorch",
        category="AI / ML & NLP",
        aliases=("pytorch", "torch"),
    ),
    SkillDefinition(
        name="TensorFlow",
        category="AI / ML & NLP",
        aliases=("tensorflow", "keras"),
    ),
    SkillDefinition(
        name="Scikit-learn",
        category="AI / ML & NLP",
        aliases=("scikit-learn", "scikit learn", "sklearn"),
    ),
    SkillDefinition(
        name="Hugging Face",
        category="AI / ML & NLP",
        aliases=("hugging face", "huggingface"),
    ),
    SkillDefinition(
        name="Prompt Engineering",
        category="AI / ML & NLP",
        aliases=("prompt engineering", "prompt design"),
    ),
    SkillDefinition(
        name="Computer Vision",
        category="AI / ML & NLP",
        aliases=("computer vision", "image processing", "object detection"),
        inferred_from=("OpenCV",),
    ),
    SkillDefinition(
        name="OpenCV",
        category="AI / ML & NLP",
        aliases=("opencv", "cv2"),
    ),
    SkillDefinition(
        name="Gemini API",
        category="AI / ML & NLP",
        aliases=("gemini api", "google gemini", "google genai"),
    ),
    SkillDefinition(
        name="OpenAI API",
        category="AI / ML & NLP",
        aliases=("openai api", "openai", "gpt-4", "chatgpt api"),
    ),

    # Cloud, DevOps & Testing
    SkillDefinition(
        name="Git",
        category="Cloud, DevOps & Testing",
        aliases=("git", "version control"),
        inferred_from=("GitHub", "GitHub Actions"),
    ),
    SkillDefinition(
        name="GitHub",
        category="Cloud, DevOps & Testing",
        aliases=("github",),
        inferred_from=("GitHub Actions",),
    ),
    SkillDefinition(
        name="Docker",
        category="Cloud, DevOps & Testing",
        aliases=("docker", "dockerfile", "docker compose", "docker-compose", "containerization"),
    ),
    SkillDefinition(
        name="Kubernetes",
        category="Cloud, DevOps & Testing",
        aliases=("kubernetes", "k8s"),
    ),
    SkillDefinition(
        name="AWS",
        category="Cloud, DevOps & Testing",
        aliases=("aws", "amazon web services", "ec2", "s3", "aws lambda"),
    ),
    SkillDefinition(
        name="Google Cloud",
        category="Cloud, DevOps & Testing",
        aliases=("google cloud", "gcp", "google cloud platform"),
    ),
    SkillDefinition(
        name="Azure",
        category="Cloud, DevOps & Testing",
        aliases=("azure", "microsoft azure"),
    ),
    SkillDefinition(
        name="CI/CD",
        category="Cloud, DevOps & Testing",
        aliases=("ci/cd", "ci cd", "continuous integration", "continuous deployment", "continuous delivery"),
        inferred_from=("GitHub Actions", "Jenkins"),
    ),
    SkillDefinition(
        name="GitHub Actions",
        category="Cloud, DevOps & Testing",
        aliases=("github actions",),
    ),
    SkillDefinition(
        name="Jenkins",
        category="Cloud, DevOps & Testing",
        aliases=("jenkins",),
    ),
    SkillDefinition(
        name="Linux",
        category="Cloud, DevOps & Testing",
        aliases=("linux", "ubuntu", "debian", "unix"),
    ),
    SkillDefinition(
        name="Terraform",
        category="Cloud, DevOps & Testing",
        aliases=("terraform", "infrastructure as code", "iac"),
    ),
    SkillDefinition(
        name="Pytest",
        category="Cloud, DevOps & Testing",
        aliases=("pytest",),
    ),
    SkillDefinition(
        name="Unit Testing",
        category="Cloud, DevOps & Testing",
        aliases=("unit testing", "unit tests", "automated testing", "test automation", "tdd", "jest", "unittest"),
        inferred_from=("Pytest",),
        inferred_phrases=("test suite", "integration tests", "test cases", "qa testing"),
    ),
    SkillDefinition(
        name="Playwright",
        category="Cloud, DevOps & Testing",
        aliases=("playwright",),
    ),
    SkillDefinition(
        name="Selenium",
        category="Cloud, DevOps & Testing",
        aliases=("selenium",),
    ),

    # Engineering Practices & Soft Skills
    SkillDefinition(
        name="Object-Oriented Programming",
        category="Practices & Collaboration",
        aliases=("object-oriented programming", "object oriented programming", "oop", "oops"),
        inferred_phrases=("timetable tool", "management system", "modular architecture", "class hierarchy"),
    ),
    SkillDefinition(
        name="Data Structures & Algorithms",
        category="Practices & Collaboration",
        aliases=("data structures", "algorithms", "dsa", "data structures & algorithms", "data structures and algorithms"),
    ),
    SkillDefinition(
        name="System Design",
        category="Practices & Collaboration",
        aliases=("system design", "software architecture", "microservices"),
    ),
    SkillDefinition(
        name="Agile",
        category="Practices & Collaboration",
        aliases=("agile", "agile methodology", "agile workflows"),
        inferred_from=("Scrum", "Jira"),
    ),
    SkillDefinition(
        name="Scrum",
        category="Practices & Collaboration",
        aliases=("scrum",),
    ),
    SkillDefinition(
        name="Jira",
        category="Practices & Collaboration",
        aliases=("jira",),
    ),
    SkillDefinition(
        name="Technical Documentation",
        category="Practices & Collaboration",
        aliases=("technical documentation", "documentation", "api documentation", "swagger", "openapi"),
    ),
    SkillDefinition(
        name="Problem Solving",
        category="Practices & Collaboration",
        aliases=("problem solving", "problem-solving", "analytical thinking"),
        inferred_phrases=("timetable tool", "scheduling tool", "management tool", "automation tool", "troubleshooting", "debugging"),
    ),
    SkillDefinition(
        name="Communication",
        category="Practices & Collaboration",
        aliases=("communication", "written communication", "presentation skills"),
    ),
    SkillDefinition(
        name="Team Collaboration",
        category="Practices & Collaboration",
        aliases=("collaboration", "teamwork", "team collaboration", "cross-functional"),
    ),
)


def get_taxonomy_map(
    taxonomy: Sequence[SkillDefinition] = SKILL_TAXONOMY,
) -> dict[str, SkillDefinition]:
    """Return a lookup map from canonical skill name to SkillDefinition."""
    return {skill.name: skill for skill in taxonomy}


def extract_skills(
    text: str,
    taxonomy: Sequence[SkillDefinition] = SKILL_TAXONOMY,
    max_snippets_per_skill: int = 3,
) -> list[ExtractedSkill]:
    """Extract canonical skills and verbatim evidence snippets from input text."""
    if not text or not text.strip():
        return []

    snippets = split_into_snippets(text)
    if not snippets:
        return []

    extracted: list[ExtractedSkill] = []
    for skill in taxonomy:
        patterns = [(alias, compile_term_pattern(alias)) for alias in skill.aliases]
        matched_terms: list[str] = []
        matched_term_keys: set[str] = set()
        evidence_snippets: list[str] = []

        for snippet in snippets:
            snippet_matched = False
            for _, pattern in patterns:
                for match in pattern.finditer(snippet):
                    snippet_matched = True
                    found_text = match.group(0).strip()
                    key = found_text.lower()
                    if key not in matched_term_keys:
                        matched_term_keys.add(key)
                        matched_terms.append(found_text)

            if snippet_matched and len(evidence_snippets) < max_snippets_per_skill:
                evidence_snippets.append(truncate_snippet(snippet))

        if matched_terms:
            extracted.append(
                ExtractedSkill(
                    name=skill.name,
                    category=skill.category,
                    matched_terms=matched_terms,
                    evidence_snippets=evidence_snippets,
                )
            )

    return extracted


def extract_phrase_evidence(
    text: str,
    phrases: Sequence[str],
    max_snippets: int = 3,
) -> list[tuple[str, str]]:
    """Find contextual phrases (e.g., 'web development') and their source resume sentences."""
    if not text or not text.strip() or not phrases:
        return []

    snippets = split_into_snippets(text)
    if not snippets:
        return []

    patterns = [(phrase, compile_term_pattern(phrase)) for phrase in phrases]
    evidence: list[tuple[str, str]] = []
    seen_snippets: set[str] = set()

    for snippet in snippets:
        for _, pattern in patterns:
            match = pattern.search(snippet)
            if match:
                clipped = truncate_snippet(snippet)
                if clipped not in seen_snippets:
                    seen_snippets.add(clipped)
                    evidence.append((match.group(0).strip(), clipped))
                break
        if len(evidence) >= max_snippets:
            break

    return evidence


# Explicit relation map: a retrieved chunk may infer a skill only when it contains
# a matching same-domain phrase/tool from this map (never cross-family guessing).
INFERRED_SKILL_RELATIONS: dict[str, tuple[str, ...]] = {
    "HTML": ("web development", "web app", "web application", "website", "frontend", "front-end", "react", "next.js", "angular", "vue.js"),
    "CSS": ("web development", "web app", "web application", "website", "frontend", "front-end", "responsive ui", "tailwind", "react", "next.js", "angular", "vue.js"),
    "JavaScript": ("web development", "web app", "web application", "interactive website", "frontend", "front-end", "typescript", "react", "next.js", "node.js", "express.js", "vue.js", "angular"),
    "SQL": ("database-backed", "relational database", "database queries", "postgresql", "mysql", "sqlite", "rdbms"),
    "Git": ("version control", "source control", "github", "gitlab", "git workflow"),
    "Python": ("fastapi", "django", "flask", "streamlit", "pandas", "numpy", "pytorch", "scikit-learn", "pytest"),
    "Java": ("spring boot", "jdk"),
    "REST API": ("backend service", "web service", "api endpoints", "web api", "fastapi", "django", "flask", "express.js", "spring boot"),
    "Data Analysis": ("dataset", "data processing", "analytics dashboard", "data insights", "pandas", "numpy", "power bi", "tableau"),
    "Data Visualization": ("dashboard", "interactive chart", "analytics dashboard", "reporting tool", "plotly", "tableau", "power bi", "streamlit"),
    "Unit Testing": ("test suite", "integration tests", "test cases", "qa testing", "pytest"),
    "Object-Oriented Programming": ("timetable tool", "management system", "modular architecture", "class hierarchy"),
    "Problem Solving": ("timetable tool", "scheduling tool", "management tool", "automation tool", "troubleshooting", "debugging"),
    "Machine Learning": ("scikit-learn", "pytorch", "tensorflow", "deep learning"),
    "Deep Learning": ("pytorch", "tensorflow", "neural network", "neural networks"),
    "Natural Language Processing": ("hugging face", "langchain", "large language models", "llms"),
    "Large Language Models": ("langchain", "gemini api", "openai api", "rag"),
    "Vector Databases": ("chromadb", "pinecone", "faiss"),
    "CI/CD": ("github actions", "jenkins", "build pipeline"),
    "Agile": ("scrum", "jira", "sprint", "sprints"),
}


def find_related_term_in_text(skill_name: str, text: str) -> str | None:
    """Return the first matching relation-map term found in text for skill_name, if any."""
    if not text or not text.strip():
        return None
    related_terms = INFERRED_SKILL_RELATIONS.get(skill_name, ())
    for term in related_terms:
        pattern = compile_term_pattern(term)
        match = pattern.search(text)
        if match:
            return match.group(0).strip()
    return None
