import re 
import io
import string
from collections import Counter
import streamlit as st
import pdfplumber
import docx
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Analyzer For IT Job Applications", page_icon="📄", layout="wide")

SKILL_BANK = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "sql",
    # Web / frameworks
    "react", "angular", "vue", "django", "flask", "fastapi", "node.js", "nodejs",
    "express", "spring", "next.js", "streamlit", "html", "css", "graphql", "rest",
    "rest api", "restful", "asp.net",
    # Data / ML
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow",
    "pytorch", "keras", "spark", "hadoop", "airflow", "etl", "data pipeline",
    "data engineering", "data analysis", "data visualization", "tableau",
    "power bi", "statistics", "a/b testing", "regression", "classification",
    "llm", "generative ai", "prompt engineering", "rag",
    # Cloud / devops
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
    "ci/cd", "jenkins", "git", "github", "gitlab", "linux", "bash", "microservices",
    "devops", "serverless", "lambda",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "sqlite",
    "dynamodb", "nosql",
    # Soft / business skills
    "leadership", "communication", "project management", "agile", "scrum",
    "stakeholder management", "team management", "problem solving", "collaboration",
    "cross-functional", "mentoring", "strategic planning", "budgeting",
    "product management", "kanban", "jira", "confluence",
    # General office / tools
    "excel", "powerpoint", "word", "figma", "salesforce", "sap",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "to", "of", "in",
    "on", "for", "with", "as", "by", "at", "is", "are", "was", "were", "be",
    "been", "being", "this", "that", "these", "those", "it", "its", "you",
    "your", "our", "we", "will", "shall", "can", "could", "would", "should",
    "have", "has", "had", "do", "does", "did", "not", "no", "yes", "from",
    "about", "into", "over", "after", "before", "than", "such", "also",
    "including", "etc", "e.g", "i.e", "per", "any", "all", "each", "other",
}

def extract_text_from_pdf(file) -> str:
    text = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
    return "\n".join(text)
 
def extract_text_from_docx(file) -> str:
    document = docx.Document(file)
    return "\n".join(p.text for p in document.paragraphs)
 
 
def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    elif name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    else:
        return ""
 
 # NLP / scoring helpers

def clean_text(text: str) -> str:
    text = text.lower()
    # Keep important characters for skills (+, #, ., -, /)
    text = re.sub(r"[^a-z0-9\s\+\#\./-]", " ", text)
    return text
 
 
def tokenize(text: str):
    text = clean_text(text)
    tokens = re.findall(r"[a-z0-9\+\#\./-]{2,}", text)
    return [t for t in tokens if t not in STOPWORDS and not t.isdigit()]
 
def extract_skills(text: str) -> set:
    """Find known skills/keywords (single or multi-word) present in text."""
    cleaned = clean_text(text)
    found = set()
    for skill in SKILL_BANK:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, cleaned):
            found.add(skill)
    return found
 
 
def tfidf_similarity(resume_text: str, jd_text: str) -> float:
    # Use a more flexible vectorizer with n-grams to capture phrases better
    vectorizer = TfidfVectorizer(
        stop_words="english", 
        ngram_range=(1, 2),  # Include bigrams
        max_features=500,
        min_df=1
    )
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    # Multiply the score slightly to make it more meaningful for display
    # This gives a better spread of scores
    adjusted_score = min(100, max(0, sim * 120))  # Cap at 100
    return round(adjusted_score, 1)
 
def top_jd_keywords(jd_text: str, n: int = 25):
    vectorizer = TfidfVectorizer(
        stop_words="english", 
        ngram_range=(1, 2), 
        max_features=200,
        min_df=1
    )
    matrix = vectorizer.fit_transform([jd_text])
    scores = matrix.toarray()[0]
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    return [t for t, s in ranked[:n] if s > 0]
 
 
def gauge_chart(score: float):
    if score >= 75:
        color = "#2ecc71"
    elif score >= 50:
        color = "#f39c12"
    else:
        color = "#e74c3c"
 
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 50], "color": "#fdecea"},
                {"range": [50, 75], "color": "#fef5e7"},
                {"range": [75, 100], "color": "#eafaf1"},
            ],
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10))
    return fig

#UI
st.title("📄 Resume / CV Analyzer For IT Job Applications")
st.caption("Upload your resume and a job description to see how well they match, "
           "and which important keywords might be missing.")
 
col1, col2 = st.columns(2)
 
with col1:
    st.subheader("1. Your Resume")
    resume_file = st.file_uploader("Upload resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"])
 
with col2:
    st.subheader("2. Job Description")
    jd_input_mode = st.radio("How would you like to provide the JD?", ["Paste text", "Upload file"], horizontal=True)
    if jd_input_mode == "Paste text":
        jd_text_input = st.text_area("Paste the job description here", height=220)
        jd_file = None
    else:
        jd_file = st.file_uploader("Upload job description (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"], key="jd")
        jd_text_input = ""
 
analyze = st.button("Analyze Match", type="primary", use_container_width=True)
 
if analyze:
    if not resume_file:
        st.error("Please upload a resume.")
        st.stop()
 
    resume_text = extract_text(resume_file)
 
    if jd_input_mode == "Paste text":
        jd_text = jd_text_input
    else:
        if not jd_file:
            st.error("Please upload a job description file.")
            st.stop()
        jd_text = extract_text(jd_file)
 
    if not resume_text.strip():
        st.error("Couldn't extract any text from the resume. Try a different file.")
        st.stop()
    if not jd_text.strip():
        st.error("Job description is empty.")
        st.stop()
 
    with st.spinner("Analyzing..."):
        score = tfidf_similarity(resume_text, jd_text)
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd_text)
        matched_skills = sorted(resume_skills & jd_skills)
        missing_skills = sorted(jd_skills - resume_skills)
        jd_keywords = top_jd_keywords(jd_text)
 
        resume_tokens = set(tokenize(resume_text))
        missing_general_keywords = [
            kw for kw in jd_keywords
            if kw not in resume_tokens and kw not in matched_skills
        ][:15]
 
    st.divider()
    st.header("Results")
 
    res_col1, res_col2 = st.columns([1, 1.4])
 
    with res_col1:
        st.subheader("Overall Match Score")
        st.plotly_chart(gauge_chart(score), use_container_width=True)
        if score >= 75:
            st.success("Strong match! Your resume aligns well with this job description.")
        elif score >= 50:
            st.warning("Moderate match. Consider tailoring your resume further.")
        else:
            st.error("Low match. This resume may need significant tailoring for this role.")
 
    with res_col2:
        st.subheader("✅ Matched Skills / Keywords")
        if matched_skills:
            st.write(", ".join(f"`{s}`" for s in matched_skills))
        else:
            st.write("No known skills matched.")
 
        st.subheader("❌ Missing Skills / Keywords")
        if missing_skills:
            st.write(", ".join(f"`{s}`" for s in missing_skills))
        else:
            st.write("No obvious skill gaps found — nice!")
 
        if missing_general_keywords:
            st.subheader("Other Frequent JD Terms Not Found in Resume")
            st.write(", ".join(f"`{k}`" for k in missing_general_keywords))
 
    st.divider()
    with st.expander("See resume word count vs. JD word count"):
        wc1, wc2 = st.columns(2)
        wc1.metric("Resume word count", len(tokenize(resume_text)))
        wc2.metric("Job description word count", len(tokenize(jd_text)))
 
    # Downloadable summary report
    report_lines = [
        "RESUME ANALYSIS REPORT",
        "=" * 40,
        f"Overall Match Score: {score}%",
        "",
        "Matched Skills/Keywords:",
        ", ".join(matched_skills) if matched_skills else "None found",
        "",
        "Missing Skills/Keywords:",
        ", ".join(missing_skills) if missing_skills else "None found",
        "",
        "Other Frequent JD Terms Not Found in Resume:",
        ", ".join(missing_general_keywords) if missing_general_keywords else "None found",
    ]
    report_text = "\n".join(report_lines)
    st.download_button(
        " Download Report (TXT)",
        data=report_text,
        file_name="resume_analysis_report.txt",
        mime="text/plain",
    )
 
else:
    st.info("Upload a resume and provide a job description, then click **Analyze Match**.")