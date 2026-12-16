"""Presentation only. All reports, recommendations and actions come from app.py."""

from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st


def load_custom_styles() -> None:
    st.html(Path(__file__).with_name("styles.css"))


def _illustration(markup: str) -> None:
    # st.html strips inline SVG. Only internal artwork and formatted numbers
    # go through Markdown, with indentation removed to avoid code blocks.
    st.markdown(" ".join(line.strip() for line in markup.splitlines()),
                unsafe_allow_html=True)


def brand() -> None:
    _illustration("""
        <div class="jm-brand">
          <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
            <path d="M2 24 20 34 38 24v6L20 40 2 30Z" fill="#6366f1"/>
            <path d="M2 15 20 25 38 15v6L20 31 2 21Z" fill="#818cf8"/>
            <path d="M2 10 20 0 38 10 20 20Z" fill="#a5b4fc"/>
            <path d="m14 10 4 3 8-6" stroke="#202252" stroke-width="2.6"
                  fill="none" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>JobMatch
        </div>
    """)


def _ring(score: float, display: str, tone: str = "indigo") -> str:
    # pathLength keeps the SVG in the same 0–100 units as the report.
    return f"""
        <div class="jm-ring {tone}">
          <svg viewBox="0 0 100 100" aria-hidden="true">
            <circle cx="50" cy="50" r="44"/>
            <circle cx="50" cy="50" r="44" pathLength="100"
                    stroke-dasharray="{float(score)} 100"/>
          </svg><strong>{escape(display)}</strong>
        </div>"""


def _badges(labels, tone: str) -> str:
    return '<div class="jm-badges">' + "".join(
        f'<span class="jm-badge {tone}">{escape(str(label))}</span>'
        for label in labels
    ) + "</div>"


def landing_art() -> None:
    """A static line drawing behind the sign-in page, independent of reports."""
    lines = "".join(
        f'<path d="M-20 {75+i*6} C230 {70+i*7} 310 {480-i*6} 710 {245+i*3} '
        f'S1240 {-60+i*13} 1460 {195+i*4}"/>'
        for i in range(36)
    )
    _illustration(f"""<svg class="jm-waves" aria-hidden="true" viewBox="0 0 1440 480"
                     preserveAspectRatio="none" fill="none" stroke="currentColor">{lines}</svg>""")


def introduction() -> None:
    # Illustrative content lives only on this unauthenticated page.
    _illustration(f"""
        <div class="jm-intro">
          <h1>See how your resume<br><span class="jm-accent">fits the role.</span></h1>
          <p>Analyze your resume, discover relevant jobs, and identify the skills
             you need to move forward.</p>
          <section class="jm-sample" aria-label="Sample report">
            <div class="jm-sample-title">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                   stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"
                   stroke-linecap="round" aria-hidden="true">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>
                <path d="M14 2v6h6M9 17v-3m3 3v-6m3 6v-4"/>
              </svg>Sample report
            </div>
            <div class="jm-sample-scores">
              <div>{_ring(86, '86')}<div>ATS score<small>Grade A</small></div></div>
              <div>{_ring(92, '92%', 'green')}<div>Job match<small>Excellent fit</small></div></div>
            </div>
            <div class="jm-sample-skills">
              <span>Matched skills</span>{_badges(['Python', 'SQL', 'Tableau'], 'green')}
              <span>Skill gaps</span>{_badges(['Power BI', 'R'], 'amber')}
            </div>
          </section>
        </div>""")


def auth_heading(signup: bool) -> None:
    heading = "Create your account" if signup else "Welcome back"
    subtitle = ("Sign up to save your resume and explore jobs." if signup
                else "Sign in to your JobMatch account.")
    st.html(f'<div class="jm-welcome"><h2>{heading}</h2><p>{subtitle}</p></div>')


def page_header(title: str, subtitle: str) -> None:
    st.header(title, anchor=False)
    st.caption(subtitle)


def score_ring(score: float, display: str) -> None:
    _illustration(_ring(score, display))


def badges(labels, tone: str = "indigo", empty: str = "None") -> None:
    if labels:
        st.html(_badges(labels, tone))
    else:
        st.caption(empty)


def feedback(tips: list[str]) -> None:
    items = "".join(f"<li>{escape(tip)}</li>" for tip in tips)
    st.html(f'<ol class="jm-tips">{items}</ol>')


def checks(items: dict[str, bool]) -> None:
    rows = "".join(
        f'<li><span class="{"green" if ok else "amber"}" '
        f'aria-label="{"Passed" if ok else "Needs attention"}">'
        f'{"✓" if ok else "!"}</span>{escape(label)}</li>'
        for label, ok in items.items()
    )
    st.html(f'<ul class="jm-checks">{rows}</ul>')


def action_link(label: str, url: str) -> str:
    """Allow the existing course anchor and external web links only."""
    if url == "#courses":
        attrs = 'class="jm-link secondary"'
    elif urlsplit(url).scheme.lower() in ("https", "http"):
        attrs = 'class="jm-link" target="_blank" rel="noopener noreferrer"'
    else:
        return escape(label)
    return f'<a {attrs} href="{escape(url, quote=True)}">{escape(label)}</a>'


def course_cards(courses: list[dict]) -> None:
    tones = {"Coursera": "blue", "Udemy": "purple", "edX": "green"}
    cards = []
    for course in courses:
        platform = course["platform"]
        cards.append(
            '<article class="jm-course">'
            + _badges([platform], tones.get(platform, "indigo"))
            + f'<strong>{escape(course["course_title"])}</strong>'
            + action_link("Enroll Now", course["url"]) + "</article>"
        )
    st.markdown('<div class="jm-courses">' + "".join(cards) + "</div>",
                unsafe_allow_html=True)


def account(email: str) -> None:
    st.html(f"""
        <div class="jm-account">
          <span aria-hidden="true">{escape(email[:1].upper())}</span>
          <div><small>Signed in as</small>{escape(email)}</div>
        </div>""")


def file_name(name: str) -> None:
    st.html(f'<div class="jm-file">{escape(name)}</div>')


def _stat(label: str, value) -> str:
    return (f'<div class="jm-stat"><small>{escape(label)}</small>'
            f'<strong>{escape(str(value))}</strong></div>')


def resume_overview(resume, report) -> None:
    _illustration(f"""
        <div class="jm-overview">
          <div class="jm-total">
            {_ring(report.overall_score, str(report.overall_score))}
            <div><strong>ATS score</strong><small>Out of 100</small></div>
          </div>
          {_stat("Grade", report.grade)}
          {_stat("Words", resume.word_count)}
          {_stat("Pages", resume.page_count or "—")}
        </div>""")
    st.progress(report.overall_score / 100)
    st.caption(f"60% ML score ({report.ml_score:.1f}, `{report.model_backend}`) "
               f"+ 40% heuristic score ({report.heuristic_score:.1f})")


def impact_metrics(features: dict) -> None:
    st.html('<div class="jm-impact">'
            + _stat("Action verbs", features["action_verb_count"])
            + _stat("Quantified metrics", features["metric_count"])
            + _stat("Bullet points", features["bullet_count"])
            + _stat("Sections detected", features["sections_present"])
            + '</div>')


def listings_heading(count: int, term: str, location: str) -> None:
    st.html(f"<h4>{count} listings for {escape(term)} · {escape(location)}</h4>")


def job_heading(job: dict, date=None) -> None:
    fields = [job.get(key) for key in ("company", "location", "job_type", "site")]
    fields.append(date)
    labels = [str(value) for value in fields if str(value) not in ("", "None", "<NA>", "nan", "NaT")]
    st.html(f'<h3 class="jm-role">{escape(str(job["job_title"]))}</h3>'
            + _badges(labels, "indigo"))
