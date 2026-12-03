import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys
import json

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.demo_data import make_demo_data
from src.pipeline import prepare_dataset, train_models, predict_flows, evaluate_model
from src.storage import init_db, save_analysis, load_history
from src.reports import build_report

st.set_page_config(page_title="Tracker | Network Threat Analysis", page_icon="🛡️", layout="wide")
init_db()

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 14px; border-radius: 12px;}
.small-muted {color: #8b949e; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🛡️ TRACKER")
st.sidebar.caption("AI-based network traffic analysis")
page = st.sidebar.radio("Navigation", [
    "Overview", "Upload & Analyze", "Threat Detection", "Flow Explorer",
    "Model Performance", "Reports & History", "About"
])
st.sidebar.divider()
st.sidebar.caption("Educational prototype • Analyze only traffic you are authorized to use")

if "raw_df" not in st.session_state:
    st.session_state.raw_df = make_demo_data()
    st.session_state.source_name = "Built-in synthetic demonstration data"
if "prepared_df" not in st.session_state:
    st.session_state.prepared_df = None
if "model_bundle" not in st.session_state:
    st.session_state.model_bundle = None
if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "feature_names" not in st.session_state:
    st.session_state.feature_names = []

def json_bytes(payload) -> bytes:
    """Serialize an analysis report dictionary/object into UTF-8 JSON bytes."""
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)

if page == "Overview":
    header("Tracker Dashboard", "A practical workflow for inspecting network-flow records and highlighting unusual patterns.")
    df = st.session_state.results_df
    if df is None:
        st.info("Demo data is loaded. Open **Upload & Analyze** and run analysis to populate the dashboard.")
        source = st.session_state.raw_df
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Loaded records", f"{len(source):,}")
        c2.metric("Input columns", len(source.columns))
        c3.metric("Labeled classes", source["Label"].nunique() if "Label" in source else "—")
        c4.metric("Analysis status", "Not run")
        st.subheader("Preview")
        st.dataframe(source.head(10), use_container_width=True)
    else:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Analyzed flows", f"{len(df):,}")
        c2.metric("Predicted suspicious", f"{int((df['Prediction'] != 'BENIGN').sum()):,}")
        c3.metric("Anomalies", f"{int((df['Anomaly'] == 'Unusual').sum()):,}")
        c4.metric("Classes detected", df["Prediction"].nunique())
        left,right = st.columns(2)
        with left:
            st.subheader("Prediction distribution")
            pred_counts = df["Prediction"].value_counts().reset_index()
            pred_counts.columns = ["Prediction", "Count"]
            st.plotly_chart(px.bar(pred_counts, x="Prediction", y="Count", color="Prediction"), use_container_width=True)
        with right:
            st.subheader("Anomaly screening")
            anom_counts = df["Anomaly"].value_counts().reset_index()
            anom_counts.columns = ["Anomaly", "Count"]
            st.plotly_chart(px.pie(anom_counts, names="Anomaly", values="Count", hole=.45), use_container_width=True)
        st.subheader("Latest results")
        st.dataframe(df.head(15), use_container_width=True)
    st.markdown("---")
    st.markdown("**Workflow:** dataset → validation & cleaning → feature engineering → ML classification + anomaly screening → evidence summary → report.")

elif page == "Upload & Analyze":
    header("Upload & Analyze", "Load a labeled CSV or use the clearly marked synthetic demo dataset.")
    uploaded = st.file_uploader("Upload network-flow CSV", type=["csv"])
    col1,col2 = st.columns(2)
    with col1:
        if st.button("Load built-in demo dataset", use_container_width=True):
            st.session_state.raw_df = make_demo_data()
            st.session_state.source_name = "Built-in synthetic demonstration data"
            st.session_state.results_df = None
            st.session_state.metrics = None
            st.session_state.export_csv_bytes = None
            if uploaded is not None:
                st.session_state.uploaded_file_sig = (uploaded.name, uploaded.size)
            st.success("Synthetic demo data loaded.")
    if uploaded is not None:
        file_sig = (uploaded.name, uploaded.size)
        if file_sig != st.session_state.get("uploaded_file_sig"):
            try:
                data = pd.read_csv(uploaded, low_memory=False)
                st.session_state.raw_df = data
                st.session_state.source_name = uploaded.name
                st.session_state.uploaded_file_sig = file_sig
                st.session_state.results_df = None
                st.session_state.metrics = None
                st.session_state.export_csv_bytes = None
                st.success(f"Loaded {len(data):,} rows from {uploaded.name}")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    df = st.session_state.raw_df
    st.subheader("Dataset preview")
    st.write(f"Source: **{st.session_state.source_name}**")
    st.write(f"Rows: {len(df):,} • Columns: {len(df.columns)}")
    st.dataframe(df.head(12), use_container_width=True)
    st.subheader("Column mapping")
    st.caption("Tracker recognizes common CICIDS-style names and normalized names. Select the label column if it was not detected automatically.")
    label_candidates = ["(none / unlabeled)"] + list(df.columns)
    default_label = "Label" if "Label" in df.columns else ("label" if "label" in df.columns else "(none / unlabeled)")
    chosen_label = st.selectbox("Label column", label_candidates, index=label_candidates.index(default_label) if default_label in label_candidates else 0)
    st.session_state.label_column = None if chosen_label.startswith("(") else chosen_label
    st.info("For supervised model training, a label column with at least two classes is required. Unlabeled CSVs can still be screened using Isolation Forest.")
    if st.button("Validate, train and analyze", type="primary", use_container_width=True):
        with st.spinner("Preparing data and training models..."):
            try:
                prepared, feature_names, notes = prepare_dataset(
                    df, label_column=st.session_state.label_column
                )
                st.session_state.prepared_df = prepared
                st.session_state.feature_names = feature_names
                st.session_state.data_notes = notes
                bundle, metrics = train_models(prepared, feature_names)
                st.session_state.model_bundle = bundle
                st.session_state.metrics = metrics
                results = predict_flows(prepared, feature_names, bundle)
                st.session_state.results_df = results
                st.session_state.export_csv_bytes = None
                save_analysis(st.session_state.source_name, len(results), results)
                st.success("Analysis completed.")
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")
    if st.session_state.get("data_notes"):
        with st.expander("Preprocessing notes", expanded=True):
            for note in st.session_state.data_notes:
                st.write("• " + note)

elif page == "Threat Detection":
    header("Threat Detection", "Inspect model predictions and the traffic indicators associated with each flow.")
    df = st.session_state.results_df
    if df is None:
        st.warning("Run an analysis first from Upload & Analyze.")
    else:
        suspicious = df[df["Prediction"] != "BENIGN"]
        st.metric("Flows flagged by classifier", f"{len(suspicious):,}")
        classes = ["All"] + sorted(df["Prediction"].astype(str).unique().tolist())
        selected = st.selectbox("Filter prediction", classes)
        view = df if selected == "All" else df[df["Prediction"].astype(str) == selected]
        preview = view.head(500)
        if len(view) > len(preview):
            st.caption(f"Showing first {len(preview):,} of {len(view):,} matching flows.")
        st.dataframe(preview, use_container_width=True)
        if len(preview):
            idx = st.selectbox("Select a flow for evidence summary", preview.index.tolist(), format_func=lambda x: f"Row {x} — {preview.loc[x, 'Prediction']}")
            row = preview.loc[idx]
            st.subheader("Evidence summary")
            st.write(f"**Predicted category:** {row['Prediction']}")
            st.write(f"**Anomaly screening:** {row['Anomaly']}")
            st.write(f"**Model score:** {row['Model Score']:.3f}" if pd.notna(row["Model Score"]) else "**Model score:** unavailable")
            st.caption("The model score is not a calibrated probability and is not proof of malicious activity.")
            evidence = row.get("Evidence", "No feature evidence available.")
            st.info(evidence)
            st.caption("Investigate flagged records in context. Unusual behavior can also be legitimate.")

elif page == "Flow Explorer":
    header("Flow Explorer", "Search, filter and inspect individual flow records.")
    df = st.session_state.results_df
    if df is None:
        st.warning("Run an analysis first from Upload & Analyze.")
    else:
        q = st.text_input("Search source IP, destination IP, protocol or prediction")
        filtered = df
        if q:
            search_cols = [
                c for c in [
                    "source_ip", "destination_ip", "protocol", "Protocol",
                    "Prediction", "Anomaly", "source_port", "destination_port",
                ]
                if c in filtered.columns
            ]
            if not search_cols:
                search_cols = [c for c in filtered.columns if not pd.api.types.is_numeric_dtype(filtered[c])]
            if search_cols:
                mask = pd.Series(False, index=filtered.index)
                for col in search_cols:
                    mask |= filtered[col].astype(str).str.contains(q, case=False, na=False, regex=False)
                filtered = filtered[mask]
        proto_col = "protocol" if "protocol" in filtered.columns else ("Protocol" if "Protocol" in filtered.columns else None)
        if proto_col:
            protocols = ["All"] + sorted(filtered[proto_col].astype(str).unique().tolist())
            p = st.selectbox("Protocol", protocols)
            if p != "All":
                filtered = filtered[filtered[proto_col].astype(str) == p]
        st.write(f"{len(filtered):,} matching flows")
        explorer_view = filtered.head(1000)
        if len(filtered) > len(explorer_view):
            st.caption(f"Displaying first {len(explorer_view):,} rows for UI responsiveness.")
        st.dataframe(explorer_view, use_container_width=True, height=480)

elif page == "Model Performance":
    header("Model Performance", "Evaluate supervised classification and review the anomaly screening model.")
    metrics = st.session_state.metrics
    bundle = st.session_state.model_bundle
    if metrics is None:
        st.warning("Train a model from Upload & Analyze using a labeled dataset.")
    else:
        if metrics.get("status") == "unlabeled":
            st.info("No usable label column was supplied. Supervised metrics are unavailable; anomaly screening is still available.")
        else:
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            c2.metric("Precision (weighted)", f"{metrics['precision']:.3f}")
            c3.metric("Recall (weighted)", f"{metrics['recall']:.3f}")
            c4.metric("F1 (weighted)", f"{metrics['f1']:.3f}")
            st.subheader("Classification report")
            st.dataframe(pd.DataFrame(metrics["report"]).T, use_container_width=True)
            st.subheader("Confusion matrix")
            cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["class_names"], columns=metrics["class_names"])
            st.plotly_chart(px.imshow(cm, text_auto=True, aspect="auto", labels=dict(x="Predicted", y="Actual", color="Count")), use_container_width=True)
            st.caption("Metrics are calculated on a held-out test split. Results depend on dataset quality, class balance and split strategy.")
        if bundle and bundle.get("feature_importance"):
            st.subheader("Random Forest feature importance")
            fi = pd.DataFrame(bundle["feature_importance"], columns=["Feature","Importance"]).sort_values("Importance", ascending=True)
            st.plotly_chart(px.bar(fi, x="Importance", y="Feature", orientation="h"), use_container_width=True)
        st.subheader("Anomaly screening")
        st.write("Isolation Forest is fitted on the available feature records. Its output indicates unusualness, not a confirmed attack label.")

elif page == "Reports & History":
    header("Reports & History", "Export analysis results and view saved analysis summaries.")
    df = st.session_state.results_df
    if df is not None:
        if len(df) <= 50_000:
            csv_bytes = st.session_state.get("export_csv_bytes")
            if csv_bytes is None:
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.session_state.export_csv_bytes = csv_bytes
            st.download_button("Download predictions CSV", csv_bytes, "tracker_predictions.csv", "text/csv", use_container_width=True)
        else:
            if st.session_state.get("export_csv_bytes") is None:
                if st.button(f"Prepare predictions CSV ({len(df):,} rows)", use_container_width=True):
                    with st.spinner("Encoding CSV export..."):
                        st.session_state.export_csv_bytes = df.to_csv(index=False).encode("utf-8")
            if st.session_state.get("export_csv_bytes") is not None:
                st.download_button("Download predictions CSV", st.session_state.export_csv_bytes, "tracker_predictions.csv", "text/csv", use_container_width=True)
        report = build_report(st.session_state.source_name, df, st.session_state.metrics)
        st.download_button("Download analysis summary (JSON)", json_bytes(report), "tracker_report.json", "application/json", use_container_width=True)
    st.subheader("Recent analysis history")
    hist = load_history()
    if hist.empty:
        st.caption("No saved analyses yet.")
    else:
        st.dataframe(hist, use_container_width=True)

elif page == "About":
    header("About Tracker", "Project scope, assumptions and responsible-use notes.")
    st.markdown("""
**Purpose:** an educational prototype for analyzing authorized network-flow datasets and highlighting suspicious or unusual patterns.

**Scope**
- CSV-based network-flow analysis.
- Direction-aware representation where source and destination fields are available.
- Supervised classification when labels are supplied.
- Unsupervised anomaly screening.
- Evidence summaries and downloadable results.

**Important limitations**
- A prediction is a screening signal, not a security verdict.
- Model performance is dataset-dependent and may not generalize to live networks.
- CICIDS-style flow datasets may contain bidirectional aggregate features. They must not be described as strictly unidirectional packet captures unless their directionality is verified or transformed.
- Live packet capture is not enabled by default. Use only authorized datasets and environments.
""")

