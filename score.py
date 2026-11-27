import streamlit as st
import PyPDF2
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📄 AI Resume Analyzer")
st.write("Upload your resume and compare it with a Job Description using NLP.")


# --------------------------------------------------
# RESUME UPLOAD
# --------------------------------------------------

st.header("📤 Upload Resume")

resume_file = st.file_uploader(
    "Upload your Resume PDF",
    type=["pdf"]
)


# --------------------------------------------------
# JOB DESCRIPTION
# --------------------------------------------------

st.header("💼 Job Description")

jd = st.text_area(
    "Paste Job Description Here",
    height=200,
    placeholder="Paste the job description here..."
)


# --------------------------------------------------
# EXTRACT TEXT FROM PDF
# --------------------------------------------------

def extract_text_from_pdf(file):

    reader = PyPDF2.PdfReader(file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# --------------------------------------------------
# SKILL LIST
# --------------------------------------------------

skills = [
    "python",
    "java",
    "c",
    "c++",
    "sql",
    "machine learning",
    "deep learning",
    "nlp",
    "data analysis",
    "data science",
    "artificial intelligence",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "pandas",
    "numpy",
    "matplotlib",
    "power bi",
    "tableau",
    "excel",
    "aws",
    "azure",
    "docker",
    "git",
    "github",
    "flask",
    "fastapi",
    "streamlit"
]


# --------------------------------------------------
# FIND SKILLS
# --------------------------------------------------

def find_skills(text):

    text = text.lower()

    found_skills = []

    for skill in skills:

        if skill in text:
            found_skills.append(skill)

    return found_skills


# --------------------------------------------------
# CALCULATE MATCH SCORE
# --------------------------------------------------

def calculate_score(resume_text, job_description):

    resume_text = resume_text.lower()
    job_description = job_description.lower()

    documents = [
        resume_text,
        job_description
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    vectors = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    score = similarity * 100

    return round(score, 2)


# --------------------------------------------------
# ANALYZE RESUME BUTTON
# --------------------------------------------------

if st.button("🔍 Analyze Resume"):

    # Check resume
    if resume_file is None:

        st.error("Please upload a resume PDF.")

    # Check job description
    elif jd.strip() == "":

        st.error("Please enter a Job Description.")

    else:

        # ------------------------------------------
        # Extract resume text
        # ------------------------------------------

        try:

            resume_text = extract_text_from_pdf(resume_file)

        except Exception as e:

            st.error("Error reading the PDF.")
            st.error(str(e))
            st.stop()


        # ------------------------------------------
        # Check extracted text
        # ------------------------------------------

        if resume_text.strip() == "":

            st.error(
                "Could not extract text from the PDF. "
                "Please upload a text-based PDF."
            )

            st.stop()


        # ------------------------------------------
        # Success message
        # ------------------------------------------

        st.success("Resume uploaded successfully!")


        # ------------------------------------------
        # Calculate score
        # ------------------------------------------

        score = calculate_score(
            resume_text,
            jd
        )


        # ------------------------------------------
        # Display score
        # ------------------------------------------

        st.header("📊 Resume Match Score")

        st.progress(min(int(score), 100))

        st.success(f"{score}%")


        # ------------------------------------------
        # Score message
        # ------------------------------------------

        if score >= 70:

            st.success(
                "High match! Your resume matches the Job Description well."
            )

        elif score >= 40:

            st.warning(
                "Moderate match. Some skills should be improved."
            )

        else:

            st.warning(
                "Low match. Improve your resume according to the Job Description."
            )


        # ------------------------------------------
        # Find skills
        # ------------------------------------------

        resume_skills = find_skills(resume_text)

        jd_skills = find_skills(jd)


        # ------------------------------------------
        # Matching skills
        # ------------------------------------------

        matching_skills = list(
            set(resume_skills) & set(jd_skills)
        )


        # ------------------------------------------
        # Missing skills
        # ------------------------------------------

        missing_skills = list(
            set(jd_skills) - set(resume_skills)
        )


        # ------------------------------------------
        # Display matching skills
        # ------------------------------------------

        st.header("✅ Matching Skills")

        if matching_skills:

            st.write(", ".join(matching_skills))

        else:

            st.write("No matching skills found.")


        # ------------------------------------------
        # Display missing skills
        # ------------------------------------------

        st.header("❌ Missing Skills")

        if missing_skills:

            st.write(", ".join(missing_skills))

        else:

            st.write("No major missing skills detected.")


        # ------------------------------------------
        # Recommendations
        # ------------------------------------------

        st.header("💡 Recommendations")

        if missing_skills:

            for skill in missing_skills:

                st.write(
                    f"• Consider adding or learning **{skill}** "
                    "if it is relevant to your experience."
                )

        else:

            st.write(
                "Your resume contains the major skills detected in the Job Description."
            )


        # ------------------------------------------
        # Resume preview
        # ------------------------------------------

        with st.expander("📄 View Extracted Resume Text"):

            st.text(resume_text[:5000])