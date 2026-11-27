import streamlit as st
import pandas as pd
import plotly.express as px
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from io import BytesIO
from datetime import datetime
import re

# -------------------- PAGE CONFIGURATION --------------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# -------------------- CUSTOM STYLING --------------------
st.markdown("""
<style>
    /* Main page */
    .stApp {
        background-color: #0E1117;
        color: #FFFFFF;
    }

    /* Headings and general text */
    h1, h2, h3, p, label,
    [data-testid="stMarkdownContainer"] {
        color: #FFFFFF !important;
    }

    /* Dashboard score cards */
    div[data-testid="stMetric"] {
        background-color: #1E293B !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 12px;
        padding: 20px;
    }

    div[data-testid="stMetricLabel"] {
        color: #FFFFFF !important;
    }

    div[data-testid="stMetricValue"] {
        color: #38BDF8 !important;
        font-size: 30px !important;
        font-weight: bold;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #FFFFFF !important;
    }

    /* Download button */
    div.stDownloadButton button {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px;
        border: none;
    }

    /* General buttons */
    div.stButton button {
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- SKILLS LIST --------------------
SKILLS = [
    "python", "java", "c++", "c", "sql", "mysql", "postgresql",
    "mongodb", "excel", "power bi", "tableau", "machine learning",
    "deep learning", "natural language processing", "nlp",
    "artificial intelligence", "data science", "data analysis",
    "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn",
    "tensorflow", "pytorch", "keras", "opencv", "streamlit",
    "flask", "django", "fastapi", "html", "css", "javascript",
    "react", "node.js", "git", "github", "docker", "aws", "azure",
    "google cloud", "linux", "statistics", "data visualization",
    "communication", "teamwork", "problem solving", "leadership",
    "project management", "sap", "nlp", "powerpoint"
]

# -------------------- HELPER FUNCTIONS --------------------
def extract_pdf_text(uploaded_file):
    """Extract text from a PDF uploaded in Streamlit."""
    try:
        pdf_bytes = BytesIO(uploaded_file.getvalue())
        reader = PdfReader(pdf_bytes)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages).strip()
    except Exception as error:
        st.error(f"Could not read {uploaded_file.name}: {error}")
        return ""


def clean_text(text):
    """Basic text cleanup for NLP."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_skills(text):
    """Find known skills mentioned in the text."""
    text_lower = clean_text(text)
    found = []
    for skill in sorted(set(SKILLS), key=len, reverse=True):
        pattern = r"(?<![a-z0-9+#.])" + re.escape(skill) + r"(?![a-z0-9+#.])"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


def calculate_similarity(resume_text, job_description):
    """Return TF-IDF cosine similarity as a percentage."""
    if not resume_text.strip() or not job_description.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([resume_text, job_description])
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return round(float(score) * 100, 2)
    except ValueError:
        return 0.0


def analyze_resume(resume_text, job_description):
    """Calculate a combined match score and return skills analysis."""
    resume_skills = find_skills(resume_text)
    job_skills = find_skills(job_description)

    if job_skills:
        matched_skills = sorted(set(resume_skills) & set(job_skills))
        missing_skills = sorted(set(job_skills) - set(resume_skills))
        skill_score = len(matched_skills) / len(job_skills) * 100
    else:
        matched_skills = []
        missing_skills = []
        skill_score = 0.0

    nlp_score = calculate_similarity(resume_text, job_description)

    # If the job description contains no detected listed skills,
    # use NLP similarity alone to avoid an artificial zero score.
    if job_skills:
        final_score = 0.60 * nlp_score + 0.40 * skill_score
    else:
        final_score = nlp_score

    return {
        "score": round(final_score, 2),
        "nlp_score": round(nlp_score, 2),
        "skill_score": round(skill_score, 2),
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "resume_word_count": len(resume_text.split()),
    }


def build_recommendations(result):
    recommendations = []
    missing = result["missing_skills"]

    if missing:
        recommendations.append(
            "Add relevant experience or projects demonstrating these job-description skills: "
            + ", ".join(missing[:12]) + "."
        )
    else:
        recommendations.append(
            "The listed skills are covered. Make sure your resume gives evidence of how you used them."
        )

    if result["resume_word_count"] < 150:
        recommendations.append(
            "Your resume text looks short. Include relevant projects, internships, education, and achievements where applicable."
        )

    if result["nlp_score"] < 30:
        recommendations.append(
            "Tailor the resume summary and project descriptions to the role using accurate, relevant wording from the job description."
        )

    recommendations.append(
        "Use measurable results where possible, for example project outcomes, performance improvements, or team contributions."
    )
    recommendations.append(
        "Keep formatting clear and check that the PDF text can be selected and copied."
    )
    return recommendations


def make_report(name1, name2, result1, result2, job_description):
    best_name = name1 if result1["score"] >= result2["score"] else name2
    lines = [
        "AI RESUME ANALYZER — COMPARISON REPORT",
        "=" * 48,
        f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
        "",
        "JOB DESCRIPTION",
        "-" * 48,
        job_description.strip() or "No job description provided.",
        "",
        "SCORE COMPARISON",
        "-" * 48,
        f"{name1}: Overall match {result1['score']}% | NLP similarity {result1['nlp_score']}% | Skill coverage {result1['skill_score']}%",
        f"{name2}: Overall match {result2['score']}% | NLP similarity {result2['nlp_score']}% | Skill coverage {result2['skill_score']}%",
        f"Higher-scoring resume in this comparison: {best_name}",
        "",
    ]

    for name, result in [(name1, result1), (name2, result2)]:
        lines.extend([
            name.upper(),
            "-" * 48,
            f"Word count: {result['resume_word_count']}",
            "Skills detected: " + (", ".join(result["resume_skills"]) or "None detected"),
            "Matched job skills: " + (", ".join(result["matched_skills"]) or "None detected"),
            "Missing job skills: " + (", ".join(result["missing_skills"]) or "None detected"),
            "Recommendations:",
        ])
        for recommendation in build_recommendations(result):
            lines.append(f"- {recommendation}")
        lines.append("")

    lines.extend([
        "NOTE",
        "-" * 48,
        "This is an automated text-based estimate, not a hiring decision. Scores depend on extracted PDF text, the wording of the job description, and the skills list.",
    ])
    return "\n".join(lines)


# -------------------- APP HEADER --------------------
st.markdown('<div class="main-title">📄 AI Resume Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Multi-Resume NLP Comparison System — compare multiple resumes against one job description.</div>',
    unsafe_allow_html=True
)

# -------------------- INPUT SECTION --------------------
st.header("1. Upload Multiple Resumes and Job Description")

resume_files = st.file_uploader(
    "Upload resumes (PDF) — select two or more files",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can select multiple PDF resumes at once."
)

job_description = st.text_area(
    "Paste Job Description Here",
    height=180,
    placeholder="Paste the job role, responsibilities, required skills, and qualifications here..."
)

analyze_clicked = st.button(
    "🔍 Analyze All Resumes",
    type="primary",
    use_container_width=True
)

# -------------------- ANALYSIS --------------------
if analyze_clicked:
    if not resume_files or len(resume_files) < 2:
        st.error("Please upload at least two PDF resumes.")
    elif not job_description.strip():
        st.error("Please paste a job description before analyzing.")
    else:
        with st.spinner(f"Analyzing {len(resume_files)} resumes..."):
            resume_results = []
            unreadable_files = []

            for uploaded_file in resume_files:
                resume_text = extract_pdf_text(uploaded_file)
                if not resume_text:
                    unreadable_files.append(uploaded_file.name)
                    continue

                result = analyze_resume(resume_text, job_description)
                resume_results.append({
                    "name": uploaded_file.name,
                    "text": resume_text,
                    "result": result
                })

            if unreadable_files:
                st.warning(
                    "Could not extract text from: " + ", ".join(unreadable_files) +
                    ". If a PDF is scanned, use a text-based PDF or OCR."
                )

            if len(resume_results) < 2:
                st.error("At least two readable PDF resumes are needed. Please check the uploaded files.")
                st.session_state.pop("multi_analysis_data", None)
            else:
                st.session_state["multi_analysis_data"] = {
                    "resumes": resume_results,
                    "job_description": job_description
                }

# Display saved analysis after Streamlit reruns.
if "multi_analysis_data" in st.session_state:
    data = st.session_state["multi_analysis_data"]
    resumes = data["resumes"]
    job_description = data["job_description"]

    score_rows = []
    for item in resumes:
        result = item["result"]
        score_rows.append({
            "Resume": item["name"],
            "Overall Match (%)": result["score"],
            "NLP Similarity (%)": result["nlp_score"],
            "Skill Coverage (%)": result["skill_score"],
            "Matched Skills": len(result["matched_skills"]),
            "Missing Skills": len(result["missing_skills"]),
            "Word Count": result["resume_word_count"]
        })

    score_df = pd.DataFrame(score_rows).sort_values(
        by="Overall Match (%)", ascending=False
    ).reset_index(drop=True)

    best_resume = score_df.iloc[0]["Resume"]
    average_score = score_df["Overall Match (%)"].mean()

    st.divider()
    st.header("2. 📊 Resume Analytics Dashboard")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Resumes Analyzed", len(resumes))
    k2.metric("Average Match Score", f"{average_score:.2f}%")
    k3.metric("Best Resume Score", f"{score_df.iloc[0]['Overall Match (%)']:.2f}%")
    k4.metric("Highest-Matching Resume", best_resume)

    st.caption(
        "Scores are estimates based on TF-IDF text similarity and detected job-skill coverage. "
        "They are not probabilities of being hired."
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Overall Resume Score Comparison")
        fig = px.bar(
            score_df,
            x="Resume",
            y="Overall Match (%)",
            text="Overall Match (%)",
            color="Overall Match (%)",
            color_continuous_scale=["#F97316", "#38BDF8"],
            range_y=[0, 100]
        )
        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            cliponaxis=False
        )
        fig.update_layout(
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="white",
            yaxis=dict(range=[0, 110], gridcolor="#334155"),
            xaxis_title="Resume",
            yaxis_title="Match Score (%)",
            margin=dict(t=30, b=80, l=35, r=25)
        )
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with chart_col2:
        st.subheader("Matched vs Missing Job Skills")
        skills_df = score_df[["Resume", "Matched Skills", "Missing Skills"]].melt(
            id_vars="Resume",
            var_name="Skill Type",
            value_name="Number of Skills"
        )
        fig2 = px.bar(
            skills_df,
            x="Resume",
            y="Number of Skills",
            color="Skill Type",
            barmode="group",
            color_discrete_sequence=["#38BDF8", "#F97316"]
        )
        fig2.update_layout(
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="white",
            xaxis_title="Resume",
            yaxis_title="Number of Skills",
            margin=dict(t=30, b=80, l=35, r=25)
        )
        st.plotly_chart(fig2, use_container_width=True, theme=None)

    st.subheader("3. All Resume Results")
    display_df = score_df.copy()
    for column in ["Overall Match (%)", "NLP Similarity (%)", "Skill Coverage (%)"]:
        display_df[column] = display_df[column].map(lambda value: f"{value:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    tabs = st.tabs(["Resume Details", "Recommendations", "Comparison Report"])

    with tabs[0]:
        selected_resume = st.selectbox(
            "Choose a resume to inspect",
            options=[item["name"] for item in resumes]
        )
        selected_item = next(item for item in resumes if item["name"] == selected_resume)
        result = selected_item["result"]

        a, b, c = st.columns(3)
        a.metric("Overall Match", f"{result['score']:.2f}%")
        b.metric("NLP Similarity", f"{result['nlp_score']:.2f}%")
        c.metric("Skill Coverage", f"{result['skill_score']:.2f}%")

        st.write(f"**Resume word count:** {result['resume_word_count']}")
        st.write("**Skills detected:**")
        st.write(", ".join(result["resume_skills"]) or "No listed skills detected.")
        st.write("**Matched job skills:**")
        if result["matched_skills"]:
            st.success(", ".join(result["matched_skills"]))
        else:
            st.info("No matching listed skills detected.")
        st.write("**Missing job skills:**")
        if result["missing_skills"]:
            st.warning(", ".join(result["missing_skills"]))
        else:
            st.success("No missing skills from the built-in list were detected.")

    with tabs[1]:
        for item in sorted(resumes, key=lambda x: x["result"]["score"], reverse=True):
            with st.expander(
                f"{item['name']} — {item['result']['score']:.2f}%",
                expanded=False
            ):
                for recommendation in build_recommendations(item["result"]):
                    st.write(f"• {recommendation}")

    with tabs[2]:
        st.subheader("Download Comparison Report")
        report_lines = [
            "AI RESUME ANALYZER — MULTI-RESUME COMPARISON REPORT",
            "=" * 58,
            f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
            f"Number of readable resumes analyzed: {len(resumes)}",
            "",
            "JOB DESCRIPTION",
            "-" * 58,
            job_description,
            "",
            "RANKED RESUME SCORES",
            "-" * 58
        ]

        for rank, item in enumerate(
            sorted(resumes, key=lambda x: x["result"]["score"], reverse=True), start=1
        ):
            result = item["result"]
            report_lines.extend([
                f"{rank}. {item['name']}",
                f"   Overall match: {result['score']:.2f}%",
                f"   NLP similarity: {result['nlp_score']:.2f}%",
                f"   Skill coverage: {result['skill_score']:.2f}%",
                f"   Word count: {result['resume_word_count']}",
                "   Matched skills: " + (", ".join(result["matched_skills"]) or "None detected"),
                "   Missing skills: " + (", ".join(result["missing_skills"]) or "None detected"),
                "   Recommendations:"
            ])
            report_lines.extend(
                "   - " + recommendation
                for recommendation in build_recommendations(result)
            )
            report_lines.append("")

        report_lines.extend([
            "NOTE",
            "-" * 58,
            "This automated score is only a text-based estimate, not a hiring decision."
        ])
        report_text = "\n".join(report_lines)

        st.download_button(
            "📥 Download Multi-Resume Comparison Report",
            data=report_text,
            file_name="AI_Multi_Resume_Comparison_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

st.divider()
st.caption(
    "AI Resume Analyzer • Multi-resume NLP comparison support tool • "
    "Review each resume fairly and verify results before hiring decisions."
)