# AI Resume Screening System

This project is a simple **AI-powered resume screening tool** built with **Python, NLP, and Machine Learning**.

It reads a **Job Description (JD)** and multiple **resumes**, computes a **Fit Score (0–100)** for each resume, and ranks candidates from best to worst match. It also extracts **required skills** from the JD and checks which skills are **present** or **missing** in each resume.

## Features

- Clean, modular Python code
- Uses TF-IDF and cosine similarity for matching
- Basic NLP text cleaning (lowercasing, punctuation removal, stopwords)
- Skill extraction from JD (based on a predefined skill list)
- Per-resume:
  - Fit Score (0–100)
  - Matched skills
  - Missing skills
- Saves results to `resume_fit_scores.csv`
- Streamlit web app:
  - Paste or upload JD
  - Upload multiple resumes (`.txt`, `.pdf`, `.docx`)
  - View ranked candidates in a table
  - Download results as CSV

## Tech Stack

- Python 3.9+ (recommended 3.10 or 3.11)
- numpy, pandas
- scikit-learn
- nltk
- pdfplumber (for PDFs)
- python-docx (for DOCX files)
- streamlit

## Project Structure

```text
resume_ai_pro/
│
├── app.py                  # Streamlit web app
├── resume_screening.py     # Core logic (can be used as a script or imported)
├── job_description.txt     # Example job description
├── resumes/                # Sample resumes (as .txt files)
│   ├── resume1.txt
│   ├── resume2.txt
│   └── resume3.txt
├── requirements.txt
└── README.md
```

## Setup Instructions

1. **Create and activate a virtual environment (recommended)**

On Windows (PowerShell):

```bash
cd path/to/resume_ai_pro
python -m venv venv
.env\Scripts\Activate.ps1
```

On Linux / macOS:

```bash
cd path/to/resume_ai_pro
python3 -m venv venv
source venv/bin/activate
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **(First time only) Download NLTK stopwords**

You can do this once in a Python shell:

```python
import nltk
nltk.download("stopwords")
```

4. **Run the screening as a script**

```bash
python resume_screening.py
```

This will:

- Read `job_description.txt`
- Read all `.txt` resumes from `resumes/`
- Compute scores
- Save `resume_fit_scores.csv`

5. **Run the Streamlit app**

```bash
streamlit run app.py
```

Then open the URL (usually `http://localhost:8501`) in your browser.

## How It Works (Short Explanation)

1. The JD and resumes are cleaned (lowercase, remove punctuation, stopwords).
2. TF-IDF converts texts to numeric vectors.
3. Cosine similarity measures how close each resume is to the JD.
4. Similarity is scaled to **0–100 Fit Score**.
5. A predefined skill list is compared with both JD and each resume to find:
   - Required skills
   - Matched skills
   - Missing skills

## Good for Your Resume / GitHub

You can present this project as:

> *“Built an AI-based resume screening system using Python, NLP, and ML that ranks candidates by JD match score, extracts skills, and provides an interactive Streamlit dashboard for HR.”*

Feel free to customize skill lists, add more advanced NLP (like BERT), or connect it to a database.
