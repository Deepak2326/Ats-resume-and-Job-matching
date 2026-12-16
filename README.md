# ATS Resume Analyzer & Job Matching

Upload a resume, find open roles, and see which skills in a job description your resume already covers. This Streamlit app gives you two separate scores so you can review your resume's overall structure and assess its fit for a specific job.

## Quick start

Use Python 3.11 and Git. Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Deepak2326/Ats-resume-and-Job-matching.git
cd Ats-resume-and-Job-matching
python -m venv .venv
```

Activate the environment using the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux (Bash/Zsh) | `source .venv/bin/activate` |

Install the dependencies and launch the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or the local URL printed by Streamlit. Choose **Sign Up** to create an account, then **Sign In**.

## Analyze a resume

1. **Resume & ATS Score** — Upload a text-based PDF or DOCX file. Review detected skills, contact details, section headings, and suggestions for improving your resume.
2. **Job Search** — Start with a suggested job title or enter your own. Set your location and filter by job type, posting age, and job board. Select **Search Jobs**, then pick a listing below the results.
3. **JD Match** — Review the job description and select **Analyze Fit**. Compare matched skills, missing skills, and keywords. If the listing has no description, open the **Apply** link and paste the description into the field provided.
4. **Courses** — Explore Coursera, Udemy, and edX resources for missing skills. Select **Download Analysis Summary** to save both scores, skill gaps, and course links as `ats_analysis_summary.txt`.

> A missing skill means the app didn't find a recognized term in your resume. Check the original job description and add relevant examples only when they reflect your experience.

## How scoring works

| Score | What it measures | Calculation |
| --- | --- | --- |
| ATS score | General resume quality, independent of any job listing | 60% model prediction + 40% rule-based checks |
| Job description match | Fit for the selected role | 75% text similarity + 25% coverage of recognized job skills |

The **ATS scorer** combines TF-IDF features with checks for resume sections, contact information, bullet points, and measurable achievements. Its Random Forest regressor trains on synthetic examples. Use the score as editing guidance. It cannot predict an employer's screening decision.

The **job matcher** uses `sentence-transformers/all-MiniLM-L6-v2` to compare resume and job text. The first match may trigger a model download. If the model is unavailable, the matcher falls back to TF-IDF cosine similarity. When the job description contains no skills from the app's dictionary, text similarity determines the entire score.

## Project structure

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit interface, session state, and report downloads |
| [auth.py](auth.py) | Account management and saved resumes in SQLite |
| [parser.py](parser.py) | PDF and DOCX extraction with pdfplumber, python-docx, and docx2txt |
| [ats_scorer.py](ats_scorer.py) | Resume scoring, skill extraction, and job title suggestions |
| [scraper.py](scraper.py) | Live job search with JobSpy and results cleanup with pandas |
| [matcher.py](matcher.py) | Text similarity, skill coverage, and missing keywords |
| [recommender.py](recommender.py) | Curated courses and platform search links |
| [tests/](tests/) | Component, interface, and end-to-end tests |

## Data and availability

- **Saved resumes** — The app stores accounts and uploaded resumes in `app_users.db` on the machine running Streamlit. Use **Remove Saved Resume** in the sidebar to delete your saved copy. Keep the database out of version control.
- **Live listings** — JobSpy searches Indeed, LinkedIn, Glassdoor, and ZipRecruiter. Network issues or job board limits can leave results empty. Try another board or broaden your filters.
- **Scanned PDFs** — The parser needs extractable text. If you cannot select text in a PDF, run OCR first or upload the original DOCX.

## Run the tests

Run the eight test scripts from the repository root with the virtual environment active. Each command runs one suite.

```bash
python tests/test_phase1.py
python tests/test_phase2.py
python tests/test_e2e_phase12.py
python tests/test_phase3.py
python tests/test_phase3_ui.py
python tests/test_phase4.py
python tests/test_phase4_ui.py
python tests/test_auth.py
```

The included PowerShell scripts use a machine-specific Python path. Use the commands above on a fresh installation.
