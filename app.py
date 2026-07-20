"""Streamlit front end for the Self-Auditing Data Pipeline.

    .venv/bin/streamlit run app.py

Two views: HOME (upload, describe, choose intent, run) and RESULTS
(a dedicated page with the verdict summary, downloads, and back-to-home).
"""
import contextlib
import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from tools.intents import INTENTS

st.set_page_config(page_title="Self-Auditing Data Pipeline",
                   page_icon="🧹", layout="centered")

# ---- style: gradients + animations -----------------------------------------
st.markdown("""
<style>
@keyframes gradientShift {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: none; }
}
.hero {
  background: linear-gradient(270deg, #2a78d6, #7b5ce0, #1baf7a, #2a78d6);
  background-size: 500% 500%;
  animation: gradientShift 14s ease infinite;
  border-radius: 18px; padding: 30px 34px; margin-bottom: 6px;
  color: #ffffff;
}
.hero h1 { margin: 0 0 6px 0; font-size: 30px; }
.hero p { margin: 0; opacity: .92; font-size: 15px; }
.block-container { animation: fadeUp .5s ease; }
div[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(42,120,214,.10), rgba(27,175,122,.10));
  border: 1px solid rgba(120,120,140,.25);
  border-radius: 14px; padding: 12px 16px;
  animation: fadeUp .6s ease;
}
.stButton > button, .stDownloadButton > button {
  background: linear-gradient(90deg, #2a78d6, #7b5ce0);
  color: white; border: none; border-radius: 10px;
  padding: .55rem 1.3rem; font-weight: 600;
  transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 18px rgba(42,120,214,.35);
  color: white;
}
.verdict-banner {
  border-radius: 12px; padding: 14px 18px; margin: 10px 0;
  background: linear-gradient(90deg, rgba(42,120,214,.12), rgba(27,175,122,.12));
  border: 1px solid rgba(120,120,140,.25);
  animation: fadeUp .5s ease;
}
.results-hero {
  background: linear-gradient(270deg, #1baf7a, #2a78d6, #1baf7a);
  background-size: 400% 400%;
  animation: gradientShift 10s ease infinite;
  border-radius: 18px; padding: 26px 30px; margin-bottom: 14px;
  color: #ffffff;
}
.results-hero h1 { margin: 0 0 4px 0; font-size: 26px; }
.results-hero p { margin: 0; opacity: .92; font-size: 14.5px; }
</style>
""", unsafe_allow_html=True)

# cost guards for public deployments — each run spends the host's API credit
MAX_UPLOAD_MB = 2
MAX_ROWS = 5000
MAX_RUNS_PER_SESSION = 3

if "view" not in st.session_state:
    st.session_state.view = "home"
    st.session_state.runs_used = 0


def _go_home() -> None:
    st.session_state.view = "home"
    st.session_state.pop("result", None)


# ============================================================== RESULTS ====
def results_view() -> None:
    r = st.session_state["result"]

    if st.session_state.pop("celebrate", False):
        st.balloons()

    st.markdown(f"""
    <div class="results-hero">
      <h1>✅ Cleaning complete</h1>
      <p>{r['dataset_name']} · {r['n_fixes']} fixes proposed —
      <b>{r['applied']} applied, {r['vetoed']} vetoed</b></p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Proposed", r["n_fixes"])
    m2.metric("Applied", r["applied"])
    m3.metric("Vetoed", r["vetoed"])
    m4.metric("Rows", f"{r['rows_before']} → {r['rows_after']}")

    st.subheader("Downloads")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("⬇ Report (HTML)",
                           Path(r["report_html"]).read_bytes(),
                           file_name=f"cleaning_report_{r['run_id']}.html",
                           mime="text/html", width="stretch")
    with d2:
        st.download_button("⬇ Report (Markdown)",
                           Path(r["report_md"]).read_bytes(),
                           file_name=f"cleaning_report_{r['run_id']}.md",
                           mime="text/markdown", width="stretch")
    with d3:
        st.download_button("⬇ Cleaned CSV",
                           Path(r["cleaned_csv"]).read_bytes(),
                           file_name=Path(r["cleaned_csv"]).name,
                           mime="text/csv", width="stretch")

    st.button("← Back to home", on_click=_go_home, width="stretch")

    with st.expander("Preview the report here instead of downloading"):
        st.components.v1.html(Path(r["report_html"]).read_text(),
                              height=1200, scrolling=True)
    with st.expander("Raw run output"):
        st.code(r["stdout"])


# ================================================================= HOME ====
def home_view() -> None:
    st.markdown("""
    <div class="hero">
      <h1>🧹 Self-Auditing Data Pipeline</h1>
      <p>Upload a CSV and get a cleaned dataset with a full report of every
      change made — and every change rejected.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload a CSV", type="csv",
        help=f"Up to {MAX_UPLOAD_MB} MB / {MAX_ROWS:,} rows")

    df_preview = None
    if uploaded is not None:
        if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File is over the {MAX_UPLOAD_MB} MB limit for this "
                     "demo. Run the pipeline locally for larger files.")
            return
        df_preview = pd.read_csv(uploaded)
        if len(df_preview) > MAX_ROWS:
            st.error(f"Dataset has {len(df_preview):,} rows — over the "
                     f"{MAX_ROWS:,}-row limit for this demo. Run the "
                     "pipeline locally for larger files.")
            return
        st.caption(f"{len(df_preview)} rows × {df_preview.shape[1]} columns")
        st.dataframe(df_preview.head(5), width="stretch")

    description = st.text_area(
        "Describe this dataset (optional but recommended)",
        placeholder=("e.g. Customer export from our CRM. 'cust_id' is an "
                     "identifier — don't impute it. 'mrr' is monthly "
                     "revenue in cents."),
        help="Sent to every agent — column meanings and known quirks make "
             "proposals noticeably smarter.")

    col_a, col_b = st.columns(2)
    with col_a:
        intent_key = st.selectbox(
            "What do you want?", options=list(INTENTS),
            format_func=lambda k: INTENTS[k]["label"])
    with col_b:
        target_options = ["(no target column)"] + (
            list(df_preview.columns) if df_preview is not None else [])
        target_choice = st.selectbox(
            "Target / label column", options=target_options,
            help="The column a model would predict. Leave unset for "
                 "visualization/analysis datasets.")

    goal = st.text_input("Goal in one sentence (optional)",
                         placeholder="e.g. prep for a churn model")

    if st.session_state.runs_used >= MAX_RUNS_PER_SESSION:
        st.warning(f"Demo limit reached ({MAX_RUNS_PER_SESSION} runs per "
                   "session). Clone the repo to run it locally with your "
                   "own API key.")
        return

    run = st.button("Run the pipeline", disabled=uploaded is None,
                    width="stretch")
    if not (run and df_preview is not None):
        return
    st.session_state.runs_used += 1

    uploads = Path("uploads")
    uploads.mkdir(exist_ok=True)
    csv_path = uploads / f"{int(time.time())}_{uploaded.name}"
    df_preview.to_csv(csv_path, index=False)

    target = None if target_choice == "(no target column)" else target_choice
    from pipeline.orchestrator import Pipeline

    pipe = Pipeline(str(csv_path), target,
                    goal or INTENTS[intent_key]["label"],
                    description, intent_key)
    captured = io.StringIO()
    try:
        with st.status("Agents at work — profile → propose → skeptic "
                       "review → execute…", expanded=False) as status:
            with contextlib.redirect_stdout(captured):
                pipe.run()
            status.update(label="Pipeline finished", state="complete")
    except SystemExit as e:
        st.error(f"Pipeline stopped: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Pipeline failed: {type(e).__name__}: {e}")
        with st.expander("Run output"):
            st.code(captured.getvalue())
        st.stop()

    n_veto = sum(1 for v in pipe.verdicts if v.verdict == "VETO")
    applied = sum(1 for r in pipe.exec_records if r.get("applied"))
    st.session_state["result"] = {
        "run_id": pipe.run_id,
        "dataset_name": uploaded.name,
        "n_fixes": len(pipe.fixes),
        "applied": applied,
        "vetoed": n_veto,
        "rows_before": len(pipe.profiler.df),
        "rows_after": len(pipe.cleaned),
        "report_html": f"reports/report_{pipe.run_id}.html",
        "report_md": f"reports/report_{pipe.run_id}.md",
        "cleaned_csv": str(csv_path.with_name(csv_path.stem
                                              + "_cleaned.csv")),
        "stdout": captured.getvalue(),
    }
    st.session_state.view = "results"
    st.session_state.celebrate = True
    st.rerun()


# ---- router ----------------------------------------------------------------
if st.session_state.view == "results" and "result" in st.session_state:
    results_view()
else:
    home_view()
