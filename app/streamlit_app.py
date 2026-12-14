"""ClaimCheck - fact-checking triage assistant (Streamlit front end).

Run:  streamlit run app/streamlit_app.py      (after `python -m src.pipeline`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

st.set_page_config(page_title="ClaimCheck", page_icon="🔎", layout="wide")
cfg = load_config()
RES = ROOT / "reports" / "results"

if not (ROOT / "models" / "claimcheck_model.joblib").exists():
    st.error("No trained model found. Run `python -m src.pipeline` first.")
    st.stop()

from src.data.clean import load_split  # noqa: E402
from src.evaluation.metrics import top_k_mask  # noqa: E402
from src.models.predict import explain, load_released, score, to_frame  # noqa: E402

rel = load_released()
card = rel.card


@st.cache_data
def test_claims() -> pd.DataFrame:
    return load_split(cfg, "test")


# ---------------- sidebar
st.sidebar.title("🔎 ClaimCheck")
st.sidebar.caption("AI triage for a fact-checking desk")
st.sidebar.markdown(f"**Model:** `{card['model']}`  \n**Trained:** {card['trained_utc'][:10]}  \n"
                    f"**Test ROC-AUC:** {card['test']['roc_auc']:.2f}  \n"
                    f"**Test precision @ top 20%:** {card['test']['precision_at_cap']:.0%} "
                    f"(random: {card['test']['base_rate']:.0%})")
st.sidebar.warning("Triage aid only. A high score means *check this first*, never *this is false*. "
                   "Every verdict is made by a human fact-checker.")

tab1, tab2, tab3, tab4 = st.tabs(["✍️ Check a claim", "📋 Triage queue", "🎓 Learn to spot", "📊 Model insights"])

# ---------------- 1. single claim
with tab1:
    st.header("How urgently should this claim be checked?")
    examples = {
        "(type your own)": ("", "", "", ""),
        "Unemployment claim in a TV ad": ("Says the unemployment rate in the state has tripled since the governor took office.",
                                          "", "jobs,economy", "a tv ad"),
        "Health-care cost claim": ("Under the new health care law, premiums for every family will double next year.",
                                   "", "health-care", "a campaign rally"),
        "Budget statistic in a press release": ("The city's budget for road repairs increased by 4 percent compared with last year.",
                                                "", "transportation,state-budget", "a news release"),
    }
    pick = st.selectbox("Start from an example", list(examples))
    s0, sp0, su0, c0 = examples[pick]
    statement = st.text_area("Claim", value=s0, height=90, placeholder="Paste a claim made by a public figure…")
    c1, c2, c3 = st.columns(3)
    speaker = c1.text_input("Speaker (PolitiFact slug, optional)", value=sp0, placeholder="e.g. scott-walker")
    subjects = c2.text_input("Subjects (comma-separated)", value=su0, placeholder="e.g. taxes,economy")
    context = c3.text_input("Where was it said?", value=c0, placeholder="e.g. a tv ad")
    if st.button("Assess claim", type="primary", disabled=len(statement.strip()) < 10):
        claim = pd.DataFrame([{"statement": statement, "speaker": speaker, "subjects": subjects, "context": context}])
        res = score(claim).iloc[0]
        p = res.p_likely_false
        m1, m2, m3 = st.columns(3)
        m1.metric("Probability 'likely false'", f"{p:.0%}")
        m2.metric("Priority", res.priority.split(" - ")[0])
        m3.metric("Speaker track record", "known" if res.speaker_known else "none (new speaker)")
        {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[res.priority.split(" ")[0]](res.priority)
        ex = explain(rel, to_frame(claim, rel), top=10)
        if len(ex):
            ex["direction"] = np.where(ex.contribution > 0, "towards 'likely false'", "towards 'likely true'")
            st.subheader("Why? The signals that moved the score")
            st.altair_chart(alt.Chart(ex).mark_bar().encode(
                x=alt.X("contribution:Q", title="contribution to the score (log-odds)"),
                y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["towards 'likely false'", "towards 'likely true'"],
                                                                range=["#ec4647", "#00b894"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["feature", alt.Tooltip("contribution:Q", format=".3f")]).properties(height=34 * len(ex))
                .configure_axisY(labelLimit=380, labelFontSize=12),
                width="stretch")
        st.caption("Signals are statistical associations learned from 10,240 PolitiFact verdicts (2007-2016). "
                   "They are not evidence about this specific claim.")

# ---------------- 2. triage queue
with tab2:
    st.header("This week's check queue")
    st.write("Upload a CSV with a `statement` column (optional: `speaker`, `subjects`, `context`, `job`, `state`), "
             "or use a sample of unseen test claims.")
    up = st.file_uploader("Claims CSV", type="csv")
    n = st.slider("Claims arriving this week", 50, 500, cfg["business"]["claims_per_week"], 25)
    cap = st.slider("Desk capacity (% of claims you can check)", 5, 60, int(100 * cfg["business"]["capacity_share"]), 5)
    if up is not None:
        batch = pd.read_csv(up)
    else:
        batch = test_claims().sample(n, random_state=7)
    ranked = score(batch).sort_values("p_likely_false", ascending=False).reset_index(drop=True)
    k = int(round(len(ranked) * cap / 100))
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked["in_queue"] = ranked["rank"] <= k
    if "y" in ranked:  # demo data has known verdicts -> show what the queue would have found
        found, base = ranked.loc[ranked.in_queue, "y"].mean(), ranked["y"].mean()
        a, b, c = st.columns(3)
        a.metric("Claims checked", k)
        b.metric("Of which false (model queue)", f"{found:.0%}", delta=f"{100 * (found - base):+.0f} pts vs random")
        c.metric("False claims found", int(ranked.loc[ranked.in_queue, "y"].sum()),
                 delta=f"{ranked.loc[ranked.in_queue, 'y'].sum() - k * base:+.1f} vs random")
    show = ["rank", "statement", "speaker", "p_likely_false", "priority"] + (["label"] if "label" in ranked else [])
    st.dataframe(ranked.loc[ranked.in_queue, [c for c in show if c in ranked]], hide_index=True, width="stretch",
                 column_config={"p_likely_false": st.column_config.ProgressColumn("p(likely false)", min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download full ranked list (CSV)", ranked.to_csv(index=False), "claimcheck_queue.csv", "text/csv")

# ---------------- 3. learn to spot (teaching mode + human vs AI)
with tab3:
    st.header("Can you beat the model?")
    st.write("Read a real claim that was fact-checked by PolitiFact and guess whether it was rated *likely false* "
             "(pants-fire, false, barely-true). Then see what the model said and the real verdict.")
    ss = st.session_state
    ss.setdefault("quiz_i", 0); ss.setdefault("you", 0); ss.setdefault("ai", 0); ss.setdefault("n", 0); ss.setdefault("answered", False)
    pool = test_claims().sample(200, random_state=11).reset_index(drop=True)
    q = pool.iloc[ss.quiz_i % len(pool)]
    st.info(f"**“{q.statement}”**  \n— {q.speaker.replace('-', ' ').title()}, {q.context}")
    g1, g2 = st.columns(2)
    guess = None
    if g1.button("🚩 Likely false", disabled=ss.answered):
        guess = 1
    if g2.button("✅ Likely true", disabled=ss.answered):
        guess = 0
    if guess is not None:
        p = score(pd.DataFrame([q]))["p_likely_false"].iloc[0]
        ai = int(p >= 0.5)
        ss.n += 1; ss.you += int(guess == q.y); ss.ai += int(ai == q.y); ss.answered = True
        ss.last = (guess, ai, p)
    if ss.answered:
        guess, ai, p = ss.last
        (st.success if guess == q.y else st.error)(f"PolitiFact rating: **{q.label}**. You were {'right' if guess == q.y else 'wrong'}.")
        st.write(f"Model: {p:.0%} likely false → {'🚩' if ai else '✅'} ({'right' if ai == q.y else 'wrong'})")
        if q.justification:
            with st.expander("What the fact-checkers found (excerpt)"):
                st.write(q.justification[:600] + ("…" if len(q.justification) > 600 else ""))
        if st.button("Next claim ➡️"):
            ss.quiz_i += 1; ss.answered = False; st.rerun()
    if ss.n:
        st.metric("Score after %d claims" % ss.n, f"You {ss.you}/{ss.n}  ·  Model {ss.ai}/{ss.n}")
    st.caption("What the training data shows: claims containing precise numbers or percentages were rated false "
               "less often (31% vs 48% without numbers); predictions ('will ...') and claims spread via chain e-mails, "
               "Facebook posts or campaign mailers lean towards false. Patterns, not proof - always check the source.")

# ---------------- 4. insights
with tab4:
    st.header("How good is it, and where does it fail?")
    t = pd.read_csv(RES / "test_results.csv")
    st.subheader("Untouched test set (1,262 claims)")
    st.dataframe(t[["model", "pr_auc", "pr_auc_ci", "roc_auc", "precision_at_cap", "lift_at_cap", "extra_false_per_week"]]
                 .rename(columns={"precision_at_cap": "precision@20%", "lift_at_cap": "lift vs random",
                                  "extra_false_per_week": "extra false claims found / week"})
                 .style.format(precision=3), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "reports/figures/fig_capacity_curve.png"))
    c2.image(str(ROOT / "reports/figures/fig_model_comparison.png"))
    st.subheader("Fairness check by speaker's party")
    st.image(str(ROOT / "reports/figures/fig_fairness.png"))
    st.caption("Party is not a model input, but it is reflected indirectly (speaker record, job, state). True claims by "
               "Republican speakers are flagged for checking more often. A flag only means 'check first'; the desk reviews "
               "this table monthly (see docs/MODEL_CARD.md).")
    c3, c4 = st.columns(2)
    c3.image(str(ROOT / "reports/figures/fig_subjects.png"))
    c4.image(str(ROOT / "reports/figures/fig_top_words.png"))
    d = RES / "drift_report.csv"
    if d.exists():
        st.subheader("Drift monitor")
        st.dataframe(pd.read_csv(d).round(3), hide_index=True, width="stretch")
