# Tech Stack & Working — ATS Resume Analyzer & Job Recommendation Platform

A complete, plain-English explanation of what the app is built with, how each
part works, and how to explain the workflow to someone else.

---

## 1. What the application does (30-second version)

A user creates an account (email + password), uploads their resume **once**
(it stays saved to their account), and the app:

1. **Parses** the resume (PDF/DOCX) into clean text.
2. **Scores** it like an ATS (Applicant Tracking System) would — 0–100 with a
   letter grade and concrete improvement tips.
3. **Searches live job boards** (Indeed, LinkedIn, Glassdoor, ZipRecruiter) for
   real openings.
4. **Matches** the resume against any selected job description — a JD-Match
   score, matched/missing skills, and missing keywords.
5. **Recommends courses** (Coursera / Udemy / edX) for exactly the skills the
   user is missing.

---

## 2. High-level architecture

```
                    +--------------------------------------+
                    |      FRONTEND - Streamlit app        |
                    |   (app.py: auth gate + 4 tabs)       |
                    +------------------+-------------------+
                                       |
      +--------------+--------+--------+-------+---------------+
      |              |                 |               |               |
      v              v                 v               v               v
  parser.py    ats_scorer.py     scraper.py      matcher.py    recommender.py
  PDF/DOCX     ATS scoring       live jobs       JD matching   course recs
  text + links                                    |
                                     JobSpy -> Indeed / LinkedIn /
                                               Glassdoor / ZipRecruiter

   auth.py (accounts)  <---->  SQLite database  app_users.db
                               tables: users, resumes
```

**Simple way to say it:** the frontend is one Streamlit page; the backend is a
set of small, single-responsibility Python engines; the database is a local
SQLite file; the only external connections are the live job boards (via
JobSpy) and a one-time download of the AI embedding model.

---

## 3. Frontend

| Item | Detail |
|---|---|
| Framework | **Streamlit** (Python -> web UI, no hand-written HTML/JS) |
| Entry point | `app.py`, launched by `run_app.ps1` (`streamlit run app.py`) |
| Screens | Auth screen (Sign In / Sign Up toggle) -> 4 tabs: **Upload & ATS Score**, **Job Search**, **Match Resume to JD**, **Course Recommendations** |
| State | `st.session_state` holds the logged-in user, parsed resume, ATS report, job results, selected job, match result, missing skills |
| UI elements | Forms, metric cards, tabs, dataframes, expanders, enroll links; a little custom CSS for the course cards |

**Explain it as:** "The entire UI is written in pure Python with Streamlit —
every interaction reruns the script, and session state remembers where the
user is in the workflow."

---

## 4. Backend — module by module

| Module | Responsibility | Key libraries |
|---|---|---|
| `parser.py` | Extract text + links from **PDF** (`pdfplumber`, keeps page order + hyperlink annotations) and **DOCX** (`python-docx`, keeps bullets and hyperlinks; `docx2txt` as fallback). Returns one normalised `ParsedResume` object so nothing downstream cares about the original file format. | pdfplumber, python-docx, docx2txt |
| `ats_scorer.py` | The **ATS scoring engine** (see section 6): regex/rule-based feature extraction + a RandomForest ML head. | scikit-learn, NumPy |
| `scraper.py` | **Live-only** job search via `python-jobspy`; cleans results into a Pandas DataFrame (title, company, location, type, URL, description). If boards rate-limit or return nothing it reports an honest "unavailable"/"empty" status — it **never fabricates sample jobs**. | python-jobspy, Pandas |
| `matcher.py` | **Semantic resume vs JD matching** (see section 7): transformer embeddings with TF-IDF fallback, skill-gap analysis, missing keywords, feedback tips. | sentence-transformers, scikit-learn |
| `recommender.py` | Maps each missing skill to up to 3 courses: a curated list for common skills + auto-generated platform search links (Coursera/Udemy/edX) for anything else. | pure Python |
| `auth.py` | Accounts + per-account resume storage (see section 5). | sqlite3, hashlib |


---

## 5. Database & connections

### Database — SQLite (`app_users.db`)
* **Why SQLite:** zero setup, zero server, file-based — perfect for a desktop /
  single-instance app. Accessed via Python's built-in `sqlite3` module.
* **Table `users`:** `email` (primary key), `password_hash`, `salt`,
  `verified`, `verify_code`, `created_at`.
* **Table `resumes`:** `email` (primary key), `filename`, `file_bytes` (the
  original file stored as a BLOB), `parsed_text`, `uploaded_at`.
* **Self-healing schema:** every connection runs `CREATE TABLE IF NOT EXISTS`
  plus `PRAGMA table_info` + `ALTER TABLE ADD COLUMN` for anything missing, so
  databases created by older versions of the app keep working.
* **Lock-tolerant:** connections retry 3x with backoff and wait up to 15 s for
  locks, so two simultaneous clicks can never surface a "database is locked"
  error to the user.

### Password security
* **Algorithm: PBKDF2-SHA256 with 200,000 iterations** plus a per-user random
  salt (`secrets.token_hex`). Plaintext passwords are never stored.
* Sign-in recomputes the hash with the stored salt and compares — match means
  the password is correct.

### External connections
| Connection | Purpose | Notes |
|---|---|---|
| Job boards (HTTP) | Live listings via **JobSpy** scraping Indeed, LinkedIn, Glassdoor, ZipRecruiter | Only runtime internet dependency; failures degrade gracefully to an honest status banner |
| HuggingFace Hub | One-time download of the embedding model `all-MiniLM-L6-v2` | Cached locally; app then runs with `HF_HUB_OFFLINE=1` |
| **None** for DB/auth | No DB server, no SMTP/e-mail service | Fully local |

---

## 6. Model building — the ATS score

### Features (model input: 10 numbers)
Extracted by rules/regex from the resume text:
`word_count`, `bullet_count`, `action_verb_density`, `metric_density`
(quantified achievements per 100 words), `has_email`, `has_phone`,
`has_linkedin`, `sections_present` (Summary / Experience / Education / Skills /
Projects / Certifications), plus two text-richness stats: `tfidf_mean` and
`tfidf_max` (TF-IDF of the resume measured against a small fixed reference
corpus of 8 role descriptions, so IDF is meaningful for a single document).

Supporting rule libraries: **80+ action verbs**, standard section-header
aliases, and a curated **skills database of 57 canonical skills** with aliases
(e.g. "Scikit-learn" also matches "sklearn"; word-boundary matching so "Java"
never matches "JavaScript").

### Training dataset
* **800 fully synthetic, deterministic samples** (NumPy default RNG, seed = 42
  — identical data on every machine and every run).
* Ground truth = a transparent rubric that rewards contact info, section
  coverage, ideal length, bullets, action verbs, quantified impact and lexical
  richness, plus small Gaussian noise (sigma = 2.5), clipped to 0–100.
* **Why synthetic:** no recruiter-labelled resume dataset exists yet. The
  synthetic set encodes the exact scoring contract, and the code is built so a
  real labelled dataset can later replace it with a one-line `joblib.load`.

### Algorithm
* **Primary:** `RandomForestRegressor` (scikit-learn) — **120 trees, max depth
  12, random_state 42**. A Random Forest is an ensemble of decision trees
  whose predictions are averaged; it captures non-linear "more is better up to
  a cap" relationships (e.g. word count) very well.
* **Automatic fallback:** a closed-form **ridge regression** head in pure
  NumPy, used only if sklearn's compiled extensions are blocked by policy.
  Scores stay within about 2 points of the RandomForest head.

### Final score formula
```
overall_score = round( 0.6 * ML_score + 0.4 * heuristic_rubric_score )
grade:  A >= 80,  B >= 65,  C >= 50,  D < 50
```
The transparent heuristic rubric (0–100) is shown alongside, together with
pass/fail checks (email found, 3+ quantified achievements, adequate length,
…) and rule-based improvement tips.


---

## 7. Matching algorithm — JD-Match score

1. **Embed both documents** with `sentence-transformers/all-MiniLM-L6-v2`
   (a 6-layer MiniLM: small, fast, strong semantic quality). Long documents
   are split into **180-word chunks** and the chunk embeddings are
   **mean-pooled**, so any resume/JD length fits the model's 256-token window.
2. **Cosine similarity** between the two document vectors, then a square-root
   stretch (realistic resume/JD pairs land at 0.2–0.6 cosine; sqrt spreads
   them legibly over 0–100).
3. **Blend:** `JD-Match = 75% semantic similarity + 25% skill coverage`, so
   closing a skill gap visibly moves the score (purely semantic when the JD
   names no curated skills).
4. **Skill gap:** skills from the 57-skill DB found in the JD are split into
   matched vs missing; missing skills are ranked by how often the JD mentions
   them (mention count, then alphabetical).
5. **Missing keywords:** top TF-IDF terms in the JD (bigrams preferred) that
   the resume never uses — the "domain vocabulary" layer of the gap.
6. **Feedback:** rule-based, actionable tips (e.g. "Weave 'PyTorch' into a
   recent experience bullet with a quantified outcome").
7. **Fallback backend:** pure scikit-learn TF-IDF cosine if PyTorch or the
   model download is unavailable — the app never hard-depends on the
   transformer, and every check it reports works on both backends.

---

## 8. Recommendation logic (courses)

* Input: the missing-skills list handed off from the matcher.
* **Curated map** for common skills (e.g. "Deep Learning" -> Deep Learning
  Specialization), plus a **dynamic fallback** that builds platform search
  URLs (Coursera / Udemy / edX) for any skill not in the map.
* Up to 3 recommendations per skill, de-duplicated, each with a per-platform
  "Enroll Now" link. Deterministic — same gap, same recommendations.

---

## 9. Accuracy & validation (the honest answer)

* **ATS model:** because the training data is synthetic with a known rubric,
  the RandomForest reproduces that rubric almost exactly (residual error is
  about the injected noise, sigma = 2.5 points). There is **no
  recruiter-labelled ground truth yet**, so we deliberately do not quote a
  real-world accuracy percentage — the model is a deterministic stand-in with
  exactly the input/output contract a production model will consume.
* **Matching model:** `all-MiniLM-L6-v2` is a published, benchmarked
  sentence-embedding model. In-app correctness is enforced by behavior tests:
  identical texts score ~100%, a related JD beats an unrelated one by >15
  points, and skill coverage matches hand-computed expectations (5/8 = 62.5%).
* **Whole system:** 9 automated test suites, all passing — Phase 1
  parser/scorer, Phase 2 scraper (contract + live-failure honesty),
  end-to-end Phase 1->2 (9 checks), matcher engine (30 checks), Phase 3 UI
  (32), recommender (29), Phase 4 UI (34), and auth (65). UI suites drive the
  real app through Streamlit's `AppTest` harness.

---

## 10. Tools & libraries summary

| Layer | Tool / library | Used for |
|---|---|---|
| Language | Python 3.11 (uv-managed interpreter) | Everything |
| Frontend | Streamlit >= 1.30 | Web UI, session state, auth screens |
| PDF parsing | pdfplumber >= 0.11 | Text + hyperlink extraction |
| DOCX parsing | python-docx >= 1.1, docx2txt >= 0.8 | Word files (bullets, links) + fallback |
| Data | pandas >= 2.0, NumPy >= 1.24 | Job tables, feature vectors |
| ML | scikit-learn >= 1.3 | RandomForest ATS head, TF-IDF layers |
| ML (optional) | XGBoost >= 2.0 | Future boosted scoring head |
| NLP embeddings | sentence-transformers >= 2.2 (PyTorch) | Semantic JD matching |
| Job data | python-jobspy >= 1.1.60 | Live multi-board job scraping |
| Database | SQLite (stdlib `sqlite3`) | Accounts + saved resumes |
| Security | `hashlib` PBKDF2-SHA256, `secrets` | Password hashing / salting |
| Scripts | PowerShell (`run_app.ps1`, `run_tests.ps1`) | Launch + full regression |
| Editor / env | VS Code, virtualenv (`.venv`) | Development |

---

## 11. End-to-end workflow (how to explain it)

1. **Sign Up** with an email + password (8+ chars, at least one letter and one
   number). The password is salted & PBKDF2-hashed into SQLite, and you land
   back on the Sign In form with a success banner.
2. **Sign In** with the same credentials. If you have used the app before,
   your **saved resume and its ATS report are restored automatically** — no
   re-upload needed.
3. **Upload a resume** -> the parser extracts text -> the **ATS dashboard**
   shows the score, grade, pass/fail checks, detected skills, and tips. The
   file + report are saved to your account.
4. **Job Search** -> keyword / location / job type -> **live** listings from
   four boards. If the boards rate-limit, the app says so honestly instead of
   showing fake listings.
5. **Select a job** -> **Match tab**: JD-Match score, matched/missing skills,
   missing keywords, and tips for weaving the missing skills into your resume.
6. **Courses tab** -> one-click course links for each missing skill.
7. Improve your resume, re-upload, and watch the ATS score and JD-Match rise.

**One-liner for a presentation:** "It's a full-stack Python app: a Streamlit
frontend, a modular ML/NLP backend, SQLite persistence, live job data via
JobSpy, a RandomForest ATS scorer, and a transformer-based semantic matcher
that turns 'your resume vs this job' into a score, a skill gap, and a learning
plan."
