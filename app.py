import io
import os
from typing import Dict

import pandas as pd
import streamlit as st

from resume_screening import compute_fit_scores, clean_text, extract_skills


try:
    from docx import Document  # type: ignore
except ImportError:
    Document = None

try:
    import pdfplumber  # type: ignore
except ImportError:
    pdfplumber = None


st.set_page_config(page_title="AI Resume Screening", layout="wide")

st.title("💼 AI Resume Screening System")
st.write(
    "Upload a job description and multiple resumes. "
    "The app will compute a Fit Score (0–100) for each resume and rank candidates."
)


def extract_text_from_uploaded_file(uploaded_file) -> str:
    """Extract text from an uploaded file (.txt, .pdf, .docx)."""
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        bytes_data = uploaded_file.read()
        return bytes_data.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        if pdfplumber is None:
            return "PDF support requires `pdfplumber` to be installed."
        text = []
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            for page in pdf.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text)

    if filename.endswith(".docx"):
        if Document is None:
            return "DOCX support requires `python-docx` to be installed."
        doc = Document(io.BytesIO(uploaded_file.read()))
        return "\n".join(para.text for para in doc.paragraphs)

    return ""


st.subheader("1️⃣ Job Description")

jd_mode = st.radio(
    "How do you want to provide the Job Description?",
    ["Type / paste text", "Upload .txt file"],
    horizontal=True,
)

jd_text = ""

if jd_mode == "Type / paste text":
    jd_text = st.text_area(
        "Paste Job Description here:",
        height=200,
        placeholder="Paste the job description (required skills, responsibilities, etc.)",
    )
else:
    jd_file = st.file_uploader("Upload JD (.txt file):", type=["txt"], key="jd_upload")
    if jd_file is not None:
        jd_text = jd_file.read().decode("utf-8", errors="ignore")

if jd_text:
    st.markdown("**JD Preview (first 400 characters):**")
    st.code(jd_text[:400] + ("..." if len(jd_text) > 400 else ""))

    jd_skills = extract_skills(jd_text)
    if jd_skills:
        st.markdown("**Skills detected in JD:** " + ", ".join(jd_skills))
    else:
        st.markdown("_No predefined skills detected in the JD. You can extend the skill list in `resume_screening.py`._")

st.subheader("2️⃣ Upload Resumes")

uploaded_resumes = st.file_uploader(
    "Upload one or more resumes (.txt, .pdf, .docx):",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True,
)

if uploaded_resumes:
    st.write(f"**{len(uploaded_resumes)} resume(s) uploaded.**")

st.subheader("3️⃣ Run Screening")

run_button = st.button("🔎 Run Resume Screening")

if run_button:
    if not jd_text:
        st.error("Please provide a Job Description first.")
    elif not uploaded_resumes:
        st.error("Please upload at least one resume file.")
    else:
        resumes_dict: Dict[str, str] = {}
        for file in uploaded_resumes:
            text = extract_text_from_uploaded_file(file)
            resumes_dict[file.name] = text

        with st.spinner("Computing fit scores..."):
            try:
                df_results = compute_fit_scores(jd_text, resumes_dict)
            except Exception as e:
                st.error(f"Error while computing scores: {e}")
            else:
                st.success("Screening completed!")

                st.subheader("📊 Ranked Candidates")
                st.dataframe(df_results, use_container_width=True)

                csv_data = df_results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇ Download Results as CSV",
                    data=csv_data,
                    file_name="resume_fit_scores.csv",
                    mime="text/csv",
                )

                st.subheader("📈 Simple Insights")
                if not df_results.empty:
                    best = df_results.iloc[0]
                    st.write(f"**Top candidate:** {best['Resume']} (Fit Score: {best['Fit Score']})")
                    st.write(f"**Matched Skills:** {best['Matched Skills']}")
                    st.write(f"**Missing Skills:** {best['Missing Skills']}")
