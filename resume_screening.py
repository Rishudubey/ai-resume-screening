"""Core logic for AI-based resume screening.

You can:
- Run this file directly as a script, or
- Import its functions in other modules (like the Streamlit app).
"""

import os
import string
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords


# Predefined skill keywords (you can extend this list)
SKILL_KEYWORDS = {
    "python", "pandas", "numpy", "scikit-learn", "machine learning", "ml",
    "nlp", "natural language processing", "data analysis", "data analyst",
    "power bi", "excel", "sql", "git", "github", "streamlit", "flask",
    "django", "matplotlib", "seaborn", "deep learning", "tensorflow", "pytorch"
}


def ensure_nltk_resources() -> None:
    """Ensure that NLTK stopwords are available."""
    try:
        _ = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")


def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, remove punctuation, extra spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def extract_skills(text: str) -> List[str]:
    """Extract skills from text using a simple keyword match over SKILL_KEYWORDS."""
    if not isinstance(text, str):
        return []
    text_lower = text.lower()
    found = set()
    for skill in SKILL_KEYWORDS:
        if skill in text_lower:
            found.add(skill)
    return sorted(found)


def load_job_description(path: str = "job_description.txt") -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Job description file not found: {path}")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_resumes_from_folder(folder: str = "resumes") -> Dict[str, str]:
    """Load all .txt resumes from the given folder into a dict: {filename: text}."""
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Resumes folder not found: {folder}")

    resumes: Dict[str, str] = {}
    for fname in os.listdir(folder):
        if fname.lower().endswith(".txt"):
            path = os.path.join(folder, fname)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                resumes[fname] = f.read()
    if not resumes:
        raise ValueError(f"No .txt resumes found in folder: {folder}")
    return resumes


def compute_fit_scores(
    jd_text: str,
    resumes: Dict[str, str],
) -> pd.DataFrame:
    """Compute fit scores and skill matches for each resume.

    Returns a DataFrame with:
    - Resume
    - Fit Score
    - Matched Skills
    - Missing Skills
    """
    ensure_nltk_resources()
    stop_words = stopwords.words("english")

    jd_clean = clean_text(jd_text)
    resume_names = list(resumes.keys())
    resume_texts = [resumes[name] for name in resume_names]
    resumes_clean = [clean_text(t) for t in resume_texts]

    # TF-IDF over JD + resumes
    corpus = [jd_clean] + resumes_clean
    vectorizer = TfidfVectorizer(stop_words=stop_words)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vec = tfidf_matrix[0:1]
    resume_vecs = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vec, resume_vecs)[0]
    scores = (similarities * 100).round(2)

    # Skill extraction
    jd_skills = extract_skills(jd_text)
    results = []
    for name, text, score in zip(resume_names, resume_texts, scores):
        res_skills = extract_skills(text)
        matched = sorted(set(jd_skills).intersection(res_skills))
        missing = sorted(set(jd_skills).difference(res_skills))
        results.append(
            {
                "Resume": name,
                "Fit Score": score,
                "Matched Skills": ", ".join(matched) if matched else "-",
                "Missing Skills": ", ".join(missing) if missing else "-",
            }
        )

    df = pd.DataFrame(results)
    df = df.sort_values(by="Fit Score", ascending=False).reset_index(drop=True)
    return df


def main() -> None:
    print("Loading job description...")
    jd_text = load_job_description("job_description.txt")

    print("Loading resumes from 'resumes' folder...")
    resumes = load_resumes_from_folder("resumes")

    print("Computing fit scores...")
    df = compute_fit_scores(jd_text, resumes)

    print("\n===== RESUME RANKING =====\n")
    print(df)

    out_path = "resume_fit_scores.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
