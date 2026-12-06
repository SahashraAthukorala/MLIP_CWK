"""
streamlit_app.py - Web app for TNR operations staff, with two pages:
  1. Predict       - enter a train stop and get its incident risk
  2. Model health  - monitoring dashboard for the deployed model
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, monitor, registry  # noqa: E402
from src.data import load_processed  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GREEN, AMBER, RED, BLUE = "#16a34a", "#d97706", "#dc2626", "#2563eb"


# Styling

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 60%, #0ea5e9 100%);
       color: #fff; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;}
.hero h1 {color: #fff; margin: 0; font-size: 2rem; padding: 0;}
.hero p {color: #e0ecff; margin: .35rem 0 0 0; font-size: 1.02rem;}
.section {font-size: 1.05rem; font-weight: 600; margin: 0 0 .5rem 0; color: #1e3a8a;}
.card {border-radius: 14px; padding: 1.1rem 1.3rem; border: 1px solid #e5e7eb; background: #fff;
       box-shadow: 0 1px 3px rgba(0,0,0,.05); height: 100%;}
.card .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; color: #6b7280;}
.card .value {font-size: 1.7rem; font-weight: 700; color: #111827; margin-top: .15rem;}
.card .sub {font-size: .85rem; color: #6b7280; margin-top: .2rem;}
.risk {border-radius: 16px; padding: 1.5rem 1.8rem; color: #fff; margin-top: 1rem;}
.risk .pct {font-size: 3rem; font-weight: 800; line-height: 1;}
.risk .tag {display: inline-block; background: rgba(255,255,255,.22); padding: .2rem .7rem;
            border-radius: 999px; font-weight: 600; font-size: .85rem; margin-bottom: .6rem;}
.risk .msg {font-size: 1.05rem; margin-top: .6rem;}
.bar {position: relative; height: 14px; background: rgba(255,255,255,.3); border-radius: 999px;
      margin-top: 1rem;}
.bar .fill {height: 100%; background: #fff; border-radius: 999px;}
.bar .mark {position: absolute; top: -6px; width: 3px; height: 26px; background: #111827;
            border-radius: 2px;}
.bar-legend {display: flex; justify-content: space-between; font-size: .8rem; opacity: .9;
             margin-top: .35rem;}
.pill {display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem;
       font-weight: 600;}
</style>
"""


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(col, label: str, value: str, sub: str = ""):
    col.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def section(text: str):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


# Data and model

@st.cache_data
def training_data() -> pd.DataFrame:
    """Training split: gives the dropdown options and the drift reference."""
    return load_processed(check_raw=False)[0]


@st.cache_resource
def live_model():
    return registry.load()      # the live version (models/LATEST)


@st.cache_data
def options() -> dict:
    """Dropdown options come from the training data so users can only pick known values."""
    X = training_data()
    opts = {c: sorted(X[c].dropna().astype(str).unique())
            for c in ["origin", "dest", "location", "train_route_id", "origin_part_of_day"]}
    opts["month"] = sorted(X["month"].unique(), key=monitor.MONTH_NUM.get)
    opts["day"] = [d for d in DAYS if d in set(X["day"])]
    opts["train_service"] = sorted(int(s) for s in X["train_service"].unique())
    # Part of day at the station follows from the hour (e.g. 16-19 = Evening), so it is not asked
    opts["hour_to_part"] = X.groupby("location_hour")["location_part_of_day"].agg(lambda s: s.mode()[0]).to_dict()
    return opts


def get_prediction(event: dict) -> dict:
    """Ask the API; if it is not running, use the model file directly."""
    try:
        r = requests.post(f"{config.API_URL}/predict", json=event, timeout=5)
    except requests.RequestException:
        model, meta = live_model()
        row = pd.DataFrame([{c: event.get(c) for c in config.MODEL_INPUT_COLUMNS}])  # weather left blank
        p = float(model.predict_proba(row)[0, 1])
        return {"incident_probability": p, "is_incident": p >= meta["threshold"],
                "threshold": meta["threshold"], "model_version": meta["model_version"]}
    if not r.ok:
        st.error("Sorry, the prediction could not be made. Please check the inputs and try again.")
        st.stop()
    return r.json()


def pick(label: str, values: list, default=None):
    idx = values.index(default) if default in values else 0
    return st.selectbox(label, values, index=idx)


# Page 1: Predict

def show_result(res: dict):
    p, thr = res["incident_probability"], res["threshold"]
    high = res["is_incident"]
    colour = (f"linear-gradient(120deg, #991b1b, {RED})" if high
              else f"linear-gradient(120deg, #166534, {GREEN})")
    tag = "HIGH RISK" if high else "LOW RISK"
    msg = ("Consider proactive mitigation: extra platform staff and early boarding announcements."
           if high else "No action needed. This stop is unlikely to cause an avoidable delay.")
    html = f"""
    <div class="risk" style="background:{colour}">
      <span class="tag">{'⚠️' if high else '✅'} {tag}</span>
      <div class="pct">{p:.0%}</div>
      <div>chance of an avoidable delay incident</div>
      <div class="bar">
        <div class="fill" style="width:{p * 100:.1f}%"></div>
        <div class="mark" style="left:calc({thr * 100:.1f}% - 1px)"></div>
      </div>
      <div class="bar-legend"><span>0%</span><span>▲ alert level {thr:.0%}</span><span>100%</span></div>
      <div class="msg">{msg}</div>
    </div>"""
    st.markdown("".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


def predict_page():
    hero("🚆 Train Delay Incident Predictor",
         "Check how likely a train stop is to cause an avoidable delay incident "
         "— every delay minute costs around £250.")
    opts = options()

    with st.form("event", border=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1, st.container(border=True):
            section("🗺️ Journey")
            origin = pick("Origin", opts["origin"], "KGX")
            dest = pick("Destination", opts["dest"], "EDB")
            location = pick("Current station", opts["location"], "YRK")
            route = pick("Route", opts["train_route_id"])
            service = pick("Train service no.", opts["train_service"])
        with c2, st.container(border=True):
            section("🕒 Timing")
            month = pick("Month", opts["month"])
            day = pick("Day of week", opts["day"])
            hour = st.slider("Hour at station", 0, 23, 17, format="%d:00")
            opart = pick("Part of day at origin", opts["origin_part_of_day"])
            dpart = pick("Part of day at destination", opts["origin_part_of_day"])
        with c3, st.container(border=True):
            section("👥 Passengers")
            on_b = st.number_input("Boarding bookings", 0, 1000, 120)
            on_f = st.number_input("Boarding forecast", 0.0, 1000.0, 110.0)
            off_b = st.number_input("Alighting bookings", 0, 1000, 60)
            dwell = st.number_input("Planned dwell time (min)", 0.0, 30.0, 4.0)
        submitted = st.form_submit_button("Predict incident risk", type="primary", width="stretch")

    if submitted:
        event = dict(origin=origin, dest=dest, location=location, train_route_id=route,
                     train_service=service, month=month, day=day, location_hour=hour,
                     location_part_of_day=opts["hour_to_part"][hour], origin_part_of_day=opart,
                     dest_part_of_day=dpart, on_train_bookings=on_b, on_train_forecast=on_f,
                     off_train_bookings=off_b, dwell_time=dwell)
        with st.spinner("Calculating risk..."):
            res = get_prediction(event)
        show_result(res)
    else:
        st.info("Fill in the train stop details above and press **Predict incident risk**.", icon="💡")


# Page 2: Model health

STATUS_ICON = {"stable": "🟢 Stable", "watch": "🟡 Watch", "ALERT": "🔴 Alert", "no data": "⚪ No data"}


def monitoring_charts(summary: pd.DataFrame, baseline_recall: float):
    perf = summary.melt(id_vars="batch", value_vars=["recall", "pr_auc"], var_name="metric", value_name="score")
    perf["metric"] = perf["metric"].map({"recall": "Recall", "pr_auc": "PR-AUC"})
    order = summary["batch"].tolist()
    line = (alt.Chart(perf).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3)
            .encode(x=alt.X("batch:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                    color=alt.Color("metric:N", scale=alt.Scale(range=[BLUE, "#7c3aed"]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["batch", "metric", alt.Tooltip("score:Q", format=".3f")]))
    floor = (alt.Chart(pd.DataFrame({"y": [baseline_recall - config.RECALL_DROP_ALERT]}))
             .mark_rule(strokeDash=[6, 4], color=RED).encode(y="y:Q"))

    psi = summary.assign(level=pd.cut(summary["max_psi"], [-1, config.PSI_WARN, config.PSI_ALERT, 1e9],
                                      labels=["Stable", "Watch", "Alert"]))
    bars = (alt.Chart(psi).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(x=alt.X("batch:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("max_psi:Q", title="Largest drift (PSI)", scale=alt.Scale(type="symlog")),
                    color=alt.Color("level:N", scale=alt.Scale(domain=["Stable", "Watch", "Alert"],
                                                               range=[GREEN, AMBER, RED]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["batch", alt.Tooltip("max_psi:Q", format=".2f", title="PSI"),
                             alt.Tooltip("features_alert:N", title="Drifted features")]))
    alert = (alt.Chart(pd.DataFrame({"y": [config.PSI_ALERT]}))
             .mark_rule(strokeDash=[6, 4], color=RED).encode(y="y:Q"))

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        section("Model accuracy per period")
        st.altair_chart((line + floor).properties(height=300), width="stretch")
        st.caption("Dashed line: recall alert level.")
    with c2, st.container(border=True):
        section("Data drift per period")
        st.altair_chart((bars + alert).properties(height=300), width="stretch")
        st.caption(f"Dashed line: drift alert level (PSI {config.PSI_ALERT}).")


def health_page():
    hero("📊 Model Health", "How the incident prediction model is performing, and whether the data "
                           "it sees has changed since training.")
    model, meta = live_model()
    t = meta["test_metrics"]

    c = st.columns(4, gap="medium")
    card(c[0], "Live model", meta["model_name"].replace("_", " ").title(), f"Version {meta['model_version']}")
    card(c[1], "Trained on", f"{meta['train_rows']:,}", "train stops")
    card(c[2], "Last trained", meta["created_utc"][:10], "")
    card(c[3], "Alert level", f"{meta['threshold']:.0%}", "probability for a high-risk flag")

    st.write("")
    overview, monitoring, live = st.tabs(["🎯 Performance", "📈 Monitoring over time", "📡 Live usage"])

    with overview:
        st.write("")
        c = st.columns(4, gap="medium")
        card(c[0], "Recall", f"{t['recall']:.0%}", "of real incidents are caught")
        card(c[1], "Precision", f"{t['precision']:.0%}", "of flagged stops are real incidents")
        card(c[2], "PR-AUC", f"{t['pr_auc']:.2f}", "ranking quality for incidents")
        card(c[3], "ROC-AUC", f"{t['roc_auc']:.2f}", "overall ranking quality")
        st.write("")
        st.caption("Measured on held-out data the model never saw during training. The model favours "
                   "catching incidents (high recall), because a missed incident costs far more than a false alarm.")

    with monitoring:
        st.write("")
        summary_file = config.REPORTS / "monitoring_summary.csv"
        if not summary_file.exists():
            st.info("No monitoring results are available yet.", icon="ℹ️")
        else:
            summary = pd.read_csv(summary_file)
            monitoring_charts(summary, t["recall"])
            table = summary.assign(status=summary["alert"].map(lambda a: "🟢 OK" if a == "OK" else "🔴 Drift"))
            st.dataframe(
                table[["batch", "rows", "recall", "pr_auc", "flagged_rate", "actual_rate", "max_psi",
                       "features_alert", "status"]],
                hide_index=True, width="stretch",
                column_config={
                    "batch": "Period", "rows": st.column_config.NumberColumn("Stops", format="%d"),
                    "recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.2f"),
                    "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                    "flagged_rate": st.column_config.NumberColumn("Flagged", format="percent"),
                    "actual_rate": st.column_config.NumberColumn("Actual incidents", format="percent"),
                    "max_psi": st.column_config.NumberColumn("Largest drift", format="%.2f"),
                    "features_alert": "Drifted features", "status": "Status"})

    with live:
        st.write("")
        if not config.PREDICTION_LOG.exists():
            st.info("No predictions have been made yet.", icon="ℹ️")
            return
        log = pd.read_csv(config.PREDICTION_LOG)
        c = st.columns(3, gap="medium")
        card(c[0], "Predictions made", f"{len(log):,}")
        card(c[1], "Flagged high risk", f"{log['is_incident'].mean():.0%}")
        card(c[2], "Last prediction (UTC)", str(log["timestamp_utc"].iloc[-1])[:16].replace("T", " "))
        st.write("")

        drift = monitor.drift_report(training_data(), log)
        drift = drift[drift["status"] != "no data"]
        alerts = drift.loc[drift["status"] == "ALERT", "feature"].tolist()
        if alerts:
            st.warning(f"Incoming data has shifted noticeably for: **{', '.join(alerts)}**. "
                       "Consider reviewing or retraining the model.", icon="⚠️")
        else:
            st.success("Incoming data looks like the training data. No drift alerts.", icon="✅")

        drift = drift.assign(status=drift["status"].map(STATUS_ICON),
                             feature=drift["feature"].str.replace("_", " ").str.capitalize())
        with st.container(border=True):
            section("Drift by input")
            st.dataframe(drift, hide_index=True, width="stretch",
                         column_config={
                             "feature": "Input",
                             "psi": st.column_config.ProgressColumn(
                                 "Drift score (PSI)", min_value=0, format="%.3f",
                                 max_value=max(float(drift["psi"].max()), config.PSI_ALERT)),
                             "status": "Status"})
            st.caption(f"Below {config.PSI_WARN} = stable · {config.PSI_WARN}–{config.PSI_ALERT} = watch · "
                       f"above {config.PSI_ALERT} = alert.")


st.set_page_config(page_title="TNR Incident Predictor", page_icon="🚆", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.navigation([
    st.Page(predict_page, title="Predict", icon="🚆", url_path="predict", default=True),
    st.Page(health_page, title="Model health", icon="📊", url_path="health"),
]).run()
