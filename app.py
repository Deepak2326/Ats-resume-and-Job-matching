"""
app.py
======
Streamlit entry point — ATS Resume Analyzer & Job Recommendation Platform.

Features: email/password accounts (auth.py, SQLite-backed), resume
upload (PDF/DOCX) with per-account persistence so returning users never
re-upload, an ATS score dashboard (heuristics + ML head), live job scraping
via JobSpy, semantic resume-to-JD matching with
skill-gap analysis (sentence-transformers with TF-IDF fallback), and course
recommendations keyed off the identified skill gaps (recommender.py) with
dual Apply/Upskill actions, score cards and a downloadable analysis summary.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
from datetime import datetime

import streamlit as st

from ats_scorer import ATSReport, ATSScorer, suggest_job_titles
from auth import (
    authenticate,
    create_user,
    delete_resume,
    load_resume,
    save_resume,
)
from matcher import MatchResult, match_resume_to_job
from parser import ParsedResume, ResumeParserError, parse_resume
from recommender import recommend_courses
from scraper import (
    JOB_TYPE_OPTIONS,
    SUPPORTED_SITES,
    JobSearchResult,
    scrape_job_listings,
)
from ui import components as ui

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="JobMatch · ATS Resume Analyzer",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner="Warming up the ATS scoring engine…")
def load_scorer() -> ATSScorer:
    """Train/cache the fallback RF head once per server process."""
    return ATSScorer()


def init_session_state() -> None:
    """Guarantee the session-state keys the app relies on."""
    defaults = {
        "authenticated": False,
        "username": None,
        "resume": None,            # ParsedResume
        "ats_report": None,        # ATSReport
        "uploaded_filename": None,
        "jobs_df": None,           # pd.DataFrame
        "jobs_result": None,       # JobSearchResult
        "selected_job": None,      # dict
        "match_result": None,      # MatchResult
        "match_context": None,     # {"filename", "job_url"} staleness check
        "missing_skills": [],      # list[str] — feeds the course engine
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ---------------------------------------------------------------------------
# Auth screens
# ---------------------------------------------------------------------------
def _restore_saved_resume(email: str) -> None:
    """Load the account's saved resume (if any) so returning users can skip
    the upload step entirely — resume + ATS report land straight in session."""
    try:
        saved = load_resume(email)
        if not saved:
            return
        resume = parse_resume(saved["file_bytes"], filename=saved["filename"])
        report = load_scorer().score(resume.text)
    except Exception:
        # A corrupt or unreadable saved resume must never block sign-in.
        return
    st.session_state.resume = resume
    st.session_state.ats_report = report
    st.session_state.uploaded_filename = saved["filename"]


def login_screen() -> None:
    """Single clean auth view — Sign In by default, Sign Up one click away.
    A successful sign-up drops the user straight back on the Sign In form."""
    with st.container(key="landing"):
        ui.landing_art()
        ui.brand()
        left, right = st.columns([1.2, 1])
        with left:
            ui.introduction()
        with right:
            account = st.container(key="account")
        st.html('<div class="jm-footer">ATS Resume Analyzer &amp; Job Recommendation Platform</div>')

    with account:
        heading = st.container()
        if st.session_state.pop("just_signed_up", False):
            # Reset the switcher so the new user lands on the Sign In form.
            st.session_state.pop("auth_mode", None)
            st.success("Account created — sign in with your new credentials.",
                       icon=":material/check_circle:")

        mode = st.radio(
            "Account access",
            ["Sign In", "Sign Up"],
            horizontal=True, width="stretch",
            label_visibility="collapsed",
            key="auth_mode",
        )

        with heading:
            ui.auth_heading(mode == "Sign Up")

        if mode == "Sign In":
            with st.form("signin_form", clear_on_submit=False):
                email = st.text_input("Email", key="signin_email",
                                      icon=":material/mail:", placeholder="you@example.com")
                password = st.text_input("Password", type="password", icon=":material/lock:",
                                         key="signin_password",
                                         placeholder="Your password")
                submitted = st.form_submit_button(
                    "Sign In", type="primary", icon=":material/arrow_forward:",
                    icon_position="right", width="stretch")
            if submitted:
                try:
                    # Index-unpack tolerates any legacy tuple shape.
                    result = authenticate(email, password)
                    ok, message = result[0], result[1]
                except Exception:  # defensive: never show a raw crash
                    ok, message = (False, "Sign-in is temporarily unavailable "
                                          "— please try again.")
                if ok:
                    st.session_state.authenticated = True
                    st.session_state.username = email.strip().lower()
                    _restore_saved_resume(st.session_state.username)
                    st.rerun()
                else:
                    st.error(message, icon=":material/error:")
        else:
            with st.form("signup_form", clear_on_submit=False):
                new_email = st.text_input("Email", key="signup_email",
                                          icon=":material/mail:", placeholder="you@example.com")
                pw1 = st.text_input("Password", type="password", icon=":material/lock:",
                                    key="signup_pw1",
                                    placeholder="Minimum 8 characters",
                                    help="Minimum 8 characters.")
                pw2 = st.text_input("Confirm password", type="password", icon=":material/lock:",
                                    key="signup_pw2",
                                    placeholder="Repeat your password")
                submitted = st.form_submit_button(
                    "Create Account", type="primary", icon=":material/arrow_forward:",
                    icon_position="right", width="stretch")
            if submitted:
                if pw1 != pw2:
                    st.error("Passwords do not match.", icon=":material/error:")
                else:
                    try:
                        # Index-unpack tolerates any legacy tuple shape.
                        result = create_user(new_email, pw1)
                        ok, message = result[0], result[1]
                    except Exception:  # defensive: never show a raw crash
                        ok, message = (False, "We couldn't create the account "
                                              "just now — please try again.")
                    if not ok:
                        st.error(message, icon=":material/error:")
                    else:
                        st.session_state.just_signed_up = True
                        st.rerun()


def render_sidebar():
    """Reserve the file status until this run has processed the uploader."""
    with st.sidebar:
        ui.brand()
        st.divider()
        resume_controls = st.container()
        st.divider()
        ui.account(st.session_state.username)
        if st.button("Log out", icon=":material/logout:", width="stretch"):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.session_state.resume = None
            st.session_state.ats_report = None
            st.session_state.uploaded_filename = None
            st.session_state.jobs_df = None
            st.session_state.jobs_result = None
            st.session_state.selected_job = None
            st.session_state.match_result = None
            st.session_state.match_context = None
            st.session_state.missing_skills = []
            st.rerun()
    with resume_controls:
        st.markdown("#### Your resume")
        file_status = st.container()
        if st.session_state.resume is not None:
            if st.button("Remove Saved Resume", icon=":material/delete:", width="stretch"):
                # Detach the resume from the account AND this session.
                delete_resume(st.session_state.username)
                st.session_state.resume = None
                st.session_state.ats_report = None
                st.session_state.uploaded_filename = None
                st.session_state.match_result = None
                st.session_state.match_context = None
                st.session_state.missing_skills = []
                st.rerun()
        if st.button("Reset / Analyze Another Resume", icon=":material/restart_alt:",
                     width="stretch"):
            # Keep the login; clear every analysis artifact so the user can
            # restart the pipeline with a fresh resume.
            st.session_state.resume = None
            st.session_state.ats_report = None
            st.session_state.uploaded_filename = None
            st.session_state.jobs_df = None
            st.session_state.jobs_result = None
            st.session_state.selected_job = None
            st.session_state.match_result = None
            st.session_state.match_context = None
            st.session_state.missing_skills = []
            st.rerun()
    return file_status


# ---------------------------------------------------------------------------
# Upload + ATS score dashboard
# ---------------------------------------------------------------------------
def render_upload_and_score() -> None:
    ui.page_header("Resume & ATS Score",
                   "Check how well an applicant tracking system can read your resume.")

    uploaded = st.file_uploader(
        "Upload your resume (PDF or DOCX)",
        type=["pdf", "docx"],
        help="Text-based PDFs parse best. Scanned-image PDFs are flagged — OCR support is on the way.",
    )

    # Re-parse only when a *new* file arrives — reruns stay cheap.
    if uploaded is not None and uploaded.name != st.session_state.uploaded_filename:
        try:
            with st.spinner("Extracting text from resume…"):
                resume = parse_resume(uploaded)
        except ResumeParserError as exc:
            st.error(f"Could not parse the file: {exc}", icon=":material/error:")
            return
        if resume.is_empty:
            st.warning(
                "No machine-readable text found — this looks like a scanned image. "
                "OCR support is planned for a future update."
            )
            return
        with st.spinner("Scoring resume against ATS heuristics + ML head…"):
            report = load_scorer().score(resume.text)
        st.session_state.resume = resume
        st.session_state.ats_report = report
        st.session_state.uploaded_filename = uploaded.name
        # Persist to the account — signed-in users never have to re-upload.
        save_resume(st.session_state.username, uploaded.name,
                    uploaded.getvalue(), resume.text)
        # A new resume invalidates any match analysis computed on the old one.
        st.session_state.match_result = None
        st.session_state.match_context = None
        st.session_state.missing_skills = []

    resume: ParsedResume | None = st.session_state.resume
    report: ATSReport | None = st.session_state.ats_report
    if resume and report:
        st.caption(
            f"**{resume.filename}** is saved to your account — no need to "
            "re-upload. Upload a new file above to replace it."
        )
        for warning in resume.extraction_warnings:
            st.caption(f"{warning}")
        _render_report(resume, report)
    else:
        st.info("Upload a resume to see your ATS score, detected skills and improvement tips.",
                icon=":material/description:")


def _render_report(resume: ParsedResume, report: ATSReport) -> None:
    ui.resume_overview(resume, report)
    left, right = st.columns(2)
    with left, st.container(key="health"):
        st.markdown("#### Resume health checks")
        ui.checks(report.checks)
    with right:
        with st.container(key="impact"):
            st.markdown("#### Impact signals")
            ui.impact_metrics(report.features)
        with st.container(key="sections"):
            st.markdown("#### Standard sections")
            st.caption("Found")
            ui.badges(sorted(report.sections_found), "green")
            st.caption("Missing")
            ui.badges(sorted(report.sections_missing), "amber")

    with st.container(key="skills"):
        st.markdown("#### Top extracted skills")
        st.caption("The number beside each skill shows how often it appears in your resume.")
        ui.badges([f"{item['skill']} · {item['mentions']}" for item in report.skills],
                  empty="No recognised skills detected.")
    with st.container(key="ats_feedback"):
        st.markdown("#### Improvement suggestions")
        ui.feedback(report.feedback)

    with st.expander("View extracted raw text"):
        preview = resume.text[:5000]
        st.text(preview + ("…" if len(resume.text) > 5000 else ""))


# ---------------------------------------------------------------------------
# Live job search
# ---------------------------------------------------------------------------
def render_job_search() -> None:
    """Search form + interactive results + single-job selection for matching."""
    ui.page_header("Job Search",
                   "Find live listings and select a role to compare with your resume.")

    # Prefill the search term from the resume analysis (manual override OK).
    report: ATSReport | None = st.session_state.ats_report
    suggested = suggest_job_titles(report.skills if report else None)
    if report:
        st.caption(
            "Suggested from your resume skills: "
            + " · ".join(f"**{title}**" for title in suggested)
        )
    else:
        st.caption("Upload a resume in the first tab for skill-based search suggestions.")

    with st.form("job_search_form", clear_on_submit=False):
        col_term, col_loc = st.columns(2)
        search_term = col_term.text_input(
            "Search term", icon=":material/search:",
            value=suggested[0],
            help="Prefilled from your resume analysis — edit freely.",
        )
        location = col_loc.text_input("Location", value="United States", icon=":material/location_on:")

        col_sites, col_type = st.columns(2)
        sites = col_sites.multiselect(
            "Job boards", SUPPORTED_SITES, default=["indeed", "linkedin"]
        )
        job_type_label = col_type.selectbox(
            "Experience level / job type", list(JOB_TYPE_OPTIONS.keys())
        )
        col_n, col_hours = st.columns(2)
        results_wanted = col_n.slider("Number of results", 5, 50, 15, step=5)

        hours_old = col_hours.number_input(
            "Posted within last N hours (0 = any time)", 0, 720, 0, step=24
        )

        submitted = st.form_submit_button(
            "Search Jobs", icon=":material/search:", type="primary", width="stretch")

    if submitted:
        if not search_term.strip():
            st.error("Please enter a search term.")
            return
        if not sites:
            st.error("Please select at least one job board.")
            return
        with st.spinner("Scraping live job boards… this can take up to a minute."):
            result = scrape_job_listings(
                site_name=sites,
                search_term=search_term,
                location=location,
                results_wanted=results_wanted,
                hours_old=int(hours_old) or None,
                job_type=JOB_TYPE_OPTIONS[job_type_label],
            )
        # Session-state contract: jobs_df + selected_job.
        st.session_state.jobs_result = result
        st.session_state.jobs_df = result.jobs
        st.session_state.selected_job = None  # stale selection from a previous search

    result: JobSearchResult | None = st.session_state.jobs_result
    if result is None:
        st.info(
            "Run a search to aggregate live listings from Indeed, LinkedIn, "
            "Glassdoor and ZipRecruiter.", icon=":material/travel_explore:"
        )
        return
    _render_job_results(result)


def _render_job_results(result: JobSearchResult) -> None:
    """Interactive results table + selection card feeding the JD matcher."""
    if result.source == "live":
        st.success(result.message, icon=":material/check_circle:")
    elif result.source == "empty":
        st.info(result.message, icon=":material/search_off:")
    else:  # "unavailable"
        st.warning(result.message, icon=":material/cloud_off:")

    df = result.jobs
    if df.empty:
        # "empty"/"unavailable" searches carry no rows — the banner above
        # already explained what happened.
        return
    ui.listings_heading(len(df), result.search_term, result.location)

    display_cols = [
        c for c in ("job_title", "company", "location", "job_type", "site",
                    "date_posted", "job_url")
        if c in df.columns
    ]
    st.dataframe(
        df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "job_title": st.column_config.TextColumn("Job Title", width=220),
            "company": st.column_config.TextColumn("Company"),
            "location": st.column_config.TextColumn("Location"),
            "job_type": st.column_config.TextColumn("Type"),
            "site": st.column_config.TextColumn("Board"),
            "date_posted": st.column_config.Column("Posted"),
            "job_url": st.column_config.LinkColumn("Apply", display_text="Open"),
        },
    )

    st.markdown("#### Select a job to match against your resume")
    labels = {
        i: f"{row.job_title} — {row.company} ({row.location})"
        for i, row in df.iterrows()
    }
    selected_idx = st.selectbox(
        "Pick one listing to load its full description into the JD-Match engine:",
        options=list(labels.keys()),
        format_func=lambda i: labels[i],
    )
    if selected_idx is None:
        return

    row = df.loc[selected_idx]
    # Boards (esp. LinkedIn) often withhold the description when detail
    # scraping is blocked/rate-limited — normalise None/NaN to "" instead of
    # crashing on len() below, and let the JD Match tab recover gracefully.
    description = row.description if isinstance(row.description, str) else ""
    st.session_state.selected_job = {
        "job_title": row.job_title,
        "company": row.company,
        "location": row.location,
        "job_type": row.job_type,
        "job_url": row.job_url,
        "description": description,
        "site": row.get("site", ""),
    }

    with st.container(key="listing"):
        ui.job_heading(st.session_state.selected_job, row.get("date_posted"))
        col_apply, col_meta = st.columns([1, 2], vertical_alignment="center")
        col_apply.link_button("Apply to this job", row.job_url,
                              icon=":material/open_in_new:", width="stretch")
        if description.strip():
            col_meta.caption(
                f"Description: {len(description):,} characters — ready for "
                "semantic matching in the JD Match tab."
            )
        else:
            col_meta.warning(
                "This listing came back without description text — the "
                "JD Match tab will let you paste the JD manually."
            )
        with st.expander("Full job description", expanded=False):
            description = description or "_No description returned by this board._"
            st.markdown(description[:6000] + ("…" if len(description) > 6000 else ""))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    ui.load_custom_styles()
    if not st.session_state.authenticated:
        login_screen()
        return

    file_status = render_sidebar()
    tab_resume, tab_jobs, tab_match, tab_courses = st.tabs(
        [":material/description: Resume & ATS Score", ":material/search: Job Search",
         ":material/target: JD Match", ":material/school: Courses"]
    )
    with tab_resume:
        render_upload_and_score()
    with file_status:
        if st.session_state.resume is not None:
            ui.file_name(st.session_state.resume.filename)
        else:
            st.caption("No resume loaded")
    with tab_jobs:
        render_job_search()
    with tab_match:
        render_jd_match()
    with tab_courses:
        render_courses_tab()


# ---------------------------------------------------------------------------
# Gap analysis & JD-match score
# ---------------------------------------------------------------------------
def render_jd_match() -> None:
    """Semantic resume-to-JD matching UI — unlocked by a job selection."""
    ui.page_header("JD Match",
                   "Compare your resume with the selected job description and identify skill gaps.")

    resume: ParsedResume | None = st.session_state.resume
    job: dict | None = st.session_state.selected_job
    if resume is None:
        st.info("Upload a resume in the **Resume & ATS Score** tab first.",
                icon=":material/description:")
        return
    if job is None:
        st.info(
            "Pick a listing in the **Job Search** tab — its full description "
            "loads into the matching engine.", icon=":material/search:"
        )
        return

    with st.container(key="match_job"):
        ui.job_heading(job)
        ui.file_name(resume.filename)

    # --- Resolve the JD text ---------------------------------------------
    # Boards frequently return listings with no description (detail fetch
    # blocked / rate-limited). Recover with a manual paste instead of
    # dead-ending the tab.
    raw_description = job.get("description")
    scraped_jd = raw_description.strip() if isinstance(raw_description, str) else ""
    jd_text = scraped_jd
    jd_source = f"scraped from {job.get('site') or 'the board'}"

    if not scraped_jd:
        st.error(
            f"**No job description was extracted from "
            f"{job.get('site') or 'the job board'}** — the listing withheld "
            "it (common when detail scraping is rate-limited or blocked)."
        )
        manual_key = f"manual_jd::{job.get('job_url', '')}"
        st.markdown(
            "**How to fix it:** open the listing via **Apply**, copy the "
            "full description, and paste it below."
        )
        st.text_area(
            "Job description (paste here)",
            key=manual_key,
            height=220,
            placeholder="Paste the complete job description here…",
            label_visibility="collapsed",
        )
        jd_text = (st.session_state.get(manual_key) or "").strip()
        if not jd_text:
            st.info("Paste the job description above to enable matching.")
            return
        jd_source = "manual paste"

    with st.expander(
        f"Job description used for matching — {jd_source} · "
        f"{len(jd_text):,} characters"
    ):
        preview = (jd_text if len(jd_text) <= 6000
                   else jd_text[:6000] + "\n\n… *(preview truncated)*")
        st.markdown(preview)

    if st.button("Analyze Fit", icon=":material/target:", type="primary", width="stretch"):
        with st.spinner(
            "Embedding resume & job description… "
            "(first transformer run downloads the ~90 MB model)"
        ):
            result = match_resume_to_job(
                resume.text, jd_text,
                # TF-IDF fast mode stays available for tests/headless runs via
                # session state, but is no longer exposed in the UI.
                use_transformer=not st.session_state.get("fast_mode", False),
            )
        st.session_state.match_result = result
        st.session_state.match_context = {
            "filename": resume.filename,
            "job_url": job["job_url"],
            "jd_hash": hashlib.md5(jd_text.encode()).hexdigest()[:8],
        }
        # Course-engine contract: recommendations key off this list.
        st.session_state.missing_skills = result.missing_skills

    result: MatchResult | None = st.session_state.match_result
    if result is None:
        st.info("Click **Analyze Fit** to compute the JD-Match Score and skill gaps.",
                icon=":material/target:")
        return

    context = st.session_state.match_context or {}
    current_jd_hash = hashlib.md5(jd_text.encode()).hexdigest()[:8]
    if (context.get("job_url") != job["job_url"]
            or context.get("filename") != resume.filename
            or context.get("jd_hash") != current_jd_hash):
        st.warning(
            "Resume, selected job or JD text changed since the last analysis — "
            "click **Analyze Fit** again for fresh results."
        )
    _render_match_result(result)
    _render_action_area(job, result)
    _render_course_section(result.missing_skills, anchor="courses")


def _render_match_result(result: MatchResult) -> None:
    """Job-specific score, skill coverage and feedback."""
    score = result.jd_match_score
    if score >= 75:
        band, color = "Excellent fit", "green"
    elif score >= 60:
        band, color = "Strong fit", "green"
    elif score >= 40:
        band, color = "Moderate fit", "amber"
    else:
        band, color = "Low fit", "red"

    left, right = st.columns([1, 1.2])
    with left, st.container(key="match_score"):
        with st.container(key="match_ring"):
            ui.score_ring(score, "")
            st.metric("JD-Match Score", f"{score:.1f}%")
        ui.badges([band], color)
        st.progress(score / 100)
        st.metric("Semantic similarity", f"{result.semantic_similarity:.1f}%")
        st.metric("Skill coverage", f"{result.skill_coverage:.0f}%",
                  f"{len(result.matched_skills)}/{len(result.jd_skills)} JD skills",
                  delta_arrow="off")
        weights = ("75% semantic similarity + 25% skill coverage"
                   if result.jd_skills else "Semantic similarity only")
        st.caption(f"{weights} · `{result.backend}` · raw cosine {result.raw_cosine:.3f}")
    with right, st.container(key="gaps"):
        st.markdown(f"#### Matched skills ({len(result.matched_skills)})")
        ui.badges(result.matched_skills, "green",
                  "None of the JD's curated skills detected in your resume.")
        st.markdown(f"#### Missing skills ({len(result.missing_skills)})")
        ui.badges(result.missing_skills, "amber", "No missing skills detected.")
        if result.missing_keywords:
            st.markdown("**JD keywords to work into your bullets & summary**")
            ui.badges(result.missing_keywords)
            st.caption("Use these phrases where they describe your experience accurately. "
                       "Include measurable outcomes when you can.")

    with st.container(key="match_feedback"):
        st.markdown("#### Suggestions to improve your match score")
        ui.feedback(result.feedback)
        st.caption("The Courses tab uses your skill gaps to recommend what to study next.")


# ---------------------------------------------------------------------------
# Course recommendations & action links
# ---------------------------------------------------------------------------
def _score_glance() -> None:
    """Metric cards for the two headline scores (ATS + JD match)."""
    report: ATSReport | None = st.session_state.ats_report
    result: MatchResult | None = st.session_state.match_result
    col_ats, col_match = st.columns(2)
    with col_ats, st.container(key="baseline"):
        if report is not None:
            st.metric("Baseline ATS Score", f"{report.overall_score}/100",
                      f"Grade {report.grade}", delta_arrow="off")
            st.progress(report.overall_score / 100)
        else:
            st.metric("Baseline ATS Score", "—")
            st.caption("Upload a resume to see your score.")
    with col_match, st.container(key="comparison"):
        if result is not None:
            st.metric("JD Match Score", f"{result.jd_match_score:.1f}%",
                      f"{len(result.matched_skills)}/{len(result.jd_skills)} "
                      "JD skills covered", delta_arrow="off")
            st.progress(result.jd_match_score / 100)
        else:
            st.metric("JD Match Score", "—")
            st.caption("Run Analyze Fit in JD Match.")


def _render_action_area(job: dict, result: MatchResult) -> None:
    col_apply, col_upskill = st.columns(2)
    with col_apply:
        st.markdown(ui.action_link("Apply Now", job["job_url"]), unsafe_allow_html=True)
        st.caption("Opens the original listing in a new browser tab.")
    with col_upskill:
        if result.missing_skills:
            st.markdown(ui.action_link("Enroll & Upskill", "#courses"), unsafe_allow_html=True)
            st.caption("Jump to your recommended courses below.")
        else:
            st.success("No skill gaps — you're ready to apply!")


def _render_course_section(skills: list[str], *, anchor: str | None) -> None:
    """Keep the same grouped recommendations in both tabs."""
    if not skills:
        return
    st.header("Bridge Your Skill Gap", anchor=anchor)
    st.caption("Explore courses for each missing skill. Where a curated course is "
               "unavailable, the link opens a search on the learning platform.")
    grouped: dict[str, list[dict]] = {}
    for rec in recommend_courses(skills, max_per_skill=3):
        grouped.setdefault(rec["skill"], []).append(rec)
    for skill, courses in grouped.items():
        st.markdown(f"#### {skill}")
        ui.course_cards(courses)


def _build_analysis_summary() -> str:
    """Lightweight plain-text snapshot for the download button."""
    resume: ParsedResume | None = st.session_state.resume
    report: ATSReport | None = st.session_state.ats_report
    result: MatchResult | None = st.session_state.match_result
    job: dict | None = st.session_state.selected_job

    lines = [
        "ATS RESUME ANALYZER — ANALYSIS SUMMARY",
        "=" * 46,
        f"Generated : {datetime.now():%Y-%m-%d %H:%M}",
        f"User      : {st.session_state.username or '—'}",
        f"Resume    : {resume.filename if resume else '—'}",
        "",
        "1) BASELINE ATS SCORE",
    ]
    if report is not None:
        lines.append(
            f"   Score  : {report.overall_score}/100 (grade {report.grade})")
        lines.append(
            f"   Engine : {report.model_backend} (60% ML head "
            f"{report.ml_score:.1f} + 40% heuristics {report.heuristic_score:.1f})")
        if report.skills:
            lines.append("   Skills : "
                         + ", ".join(s["skill"] for s in report.skills[:12]))
    else:
        lines.append("   Not computed — upload a resume in the Resume tab.")
    lines += ["", "2) JD MATCH"]
    if result is not None and job is not None:
        lines.append(f"   Role       : {job['job_title']} @ {job['company']}")
        lines.append(f"   Apply here : {job['job_url']}")
        lines.append(
            f"   JD Match   : {result.jd_match_score:.1f}% (semantic "
            f"{result.semantic_similarity:.1f}%, backend {result.backend})")
        lines.append(f"   Matched    : {', '.join(result.matched_skills) or '—'}")
        lines.append(f"   Missing    : {', '.join(result.missing_skills) or '—'}")
        lines.append(
            f"   JD keywords: {', '.join(result.missing_keywords) or '—'}")
    else:
        lines.append("   Not computed — run Analyze Fit in the JD Match tab.")
    lines += ["", "3) RECOMMENDED COURSES"]
    recommendations = recommend_courses(st.session_state.missing_skills or [])
    if recommendations:
        current_skill = None
        for rec in recommendations:
            if rec["skill"] != current_skill:
                current_skill = rec["skill"]
                lines.append(f"   • {current_skill}")
            lines.append(f"       - [{rec['platform']}] {rec['course_title']}")
            lines.append(f"         {rec['url']}")
    else:
        lines.append("   No skill gaps identified — nothing to recommend.")
    lines += [
        "", "—",
        "Generated by the ATS Resume Analyzer & Job Recommendation Platform.",
    ]
    return "\n".join(lines)


def render_courses_tab() -> None:
    """Upskilling dashboard: score glance + course plan + summary."""
    ui.page_header("Upskilling Dashboard",
                   "Compare your scores and find courses for the skills missing from your resume.")
    if st.session_state.resume is None:
        st.info(
            "Upload a resume in the **Resume & ATS Score** tab, then match "
            "against a job in **JD Match** — your personalized course plan "
            "builds from the identified skill gaps.", icon=":material/school:"
        )
        return

    _score_glance()
    st.divider()

    result: MatchResult | None = st.session_state.match_result
    if result is None:
        st.info(
            "No JD match yet — pick a job in **Job Search** and click "
            "**Analyze Fit** in **JD Match** to reveal your skill gaps.",
            icon=":material/target:"
        )
    elif not result.missing_skills:
        st.success(
            "Full skill coverage — no gaps to bridge for this job! "
            "Match against another listing to keep benchmarking yourself."
        )
    else:
        _render_course_section(result.missing_skills, anchor=None)

    st.divider()
    st.download_button(
        "Download Analysis Summary", icon=":material/download:",
        data=_build_analysis_summary(),
        file_name="ats_analysis_summary.txt",
        mime="text/plain",
        help="Plain-text snapshot of both scores, skill gaps and course links.",
    )


if __name__ == "__main__":
    main()

