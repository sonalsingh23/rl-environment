from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="RL Experiment Lab", layout="wide")
st.title("Reinforcement Learning Experiment Lab")
st.caption("Compare policy-gradient, actor-critic, continuous-control and multi-agent runs.")

root = Path(st.sidebar.text_input("Experiment directory", "outputs"))
files = sorted(root.glob("**/metrics.csv")) if root.exists() else []
if not files:
    st.info("No metrics.csv files found. Run an experiment, then refresh this page.")
    st.stop()

frames = []
for file in files:
    try:
        frame = pd.read_csv(file)
        if frame.empty:
            continue
        if "algorithm" not in frame.columns:
            parent = file.parent.name
            frame["algorithm"] = parent if parent not in {"outputs", "."} else "legacy"
        frame["run"] = str(file.parent)
        frames.append(frame)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.warning(f"Could not read {file}: {exc}")

if not frames:
    st.error("Experiment files exist but none contain readable rows.")
    st.stop()

all_runs = pd.concat(frames, ignore_index=True, sort=False)
algorithms = sorted(all_runs["algorithm"].dropna().astype(str).unique())
selected_algorithms = st.sidebar.multiselect("Algorithms", algorithms, default=algorithms)
filtered = all_runs[all_runs["algorithm"].astype(str).isin(selected_algorithms)].copy()
run_options = sorted(filtered["run"].unique())
selected_runs = st.sidebar.multiselect("Runs", run_options, default=run_options)
filtered = filtered[filtered["run"].isin(selected_runs)]

metric_candidates = ["episode_return", "team_return", "mean_reward", "return", "eval_mean_return"]
available_metrics = [metric for metric in metric_candidates if metric in filtered.columns]
if available_metrics:
    metric = st.selectbox("Primary comparison metric", available_metrics)
    x_candidates = [column for column in ["episode", "update", "total_steps", "step"] if column in filtered.columns]
    if x_candidates:
        x_axis = st.selectbox("X axis", x_candidates)
        chart_data = filtered.pivot_table(index=x_axis, columns="run", values=metric, aggfunc="mean")
        st.subheader(f"{metric.replace('_', ' ').title()} over {x_axis}")
        st.line_chart(chart_data)

c1, c2, c3 = st.columns(3)
c1.metric("Runs selected", filtered["run"].nunique())
c2.metric("Algorithms", filtered["algorithm"].nunique())
c3.metric("Records", len(filtered))

numeric_cols = [column for column in filtered.select_dtypes(include="number").columns]
if numeric_cols:
    x_axis_for_sort = next((column for column in ["episode", "update", "total_steps", "step"] if column in filtered.columns), None)
    latest = filtered.sort_values(x_axis_for_sort).groupby("run", as_index=False).tail(1) if x_axis_for_sort else filtered.groupby("run", as_index=False).tail(1)
    st.subheader("Latest recorded metrics")
    st.dataframe(latest[["algorithm", "run"] + numeric_cols], use_container_width=True)

st.subheader("Raw experiment records")
st.dataframe(filtered, use_container_width=True, height=420)
st.download_button("Download selected records", filtered.to_csv(index=False), "rl_experiment_comparison.csv", "text/csv")
