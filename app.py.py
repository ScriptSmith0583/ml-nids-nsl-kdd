from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("model.pkl")
CAT_COLS = ["protocol_type", "service", "flag"]


@st.cache_resource
def load_pipeline(path: str):
    return joblib.load(path)


def main() -> None:
    st.set_page_config(page_title="ML-Based NIDS", layout="wide")
    st.title("ML-Based Network Intrusion Detection System")
    st.write(
        "Upload a CSV of NSL-KDD traffic records to classify each connection as "
        "**Normal** or **Attack** using the saved Random Forest pipeline."
    )

    if not MODEL_PATH.exists():
        st.error("Missing `model.pkl`. Run the training cells first.")
        st.stop()

    pipeline = load_pipeline(str(MODEL_PATH))
    expected_cols = list(pipeline.feature_names_in_)

    with st.expander("Expected CSV format"):
        st.write(
            "Include a header row with the NSL-KDD feature columns. "
            "Upload `sample_test.csv` for a quick test. Optional columns "
            "(`class`, `difficulty_level`, `num_outbound_cmds`) are safely ignored."
        )
        st.code(", ".join(expected_cols), language="text")

    uploaded_file = st.file_uploader("Upload network traffic CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file above to inspect traffic predictions.")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()

    raw_df.columns = raw_df.columns.astype(str).str.strip()
    if raw_df.empty:
        st.warning("The uploaded CSV has zero rows.")
        st.stop()

    missing_cols = [c for c in expected_cols if c not in raw_df.columns]
    if missing_cols:
        st.error("Missing required columns:\n\n" + ", ".join(missing_cols))
        st.stop()

    X_input = raw_df[expected_cols].copy()
    for col in expected_cols:
        if col not in CAT_COLS:
            X_input[col] = pd.to_numeric(X_input[col], errors="coerce")

    valid_mask = ~X_input.isna().any(axis=1)
    skipped = int((~valid_mask).sum())
    if skipped > 0:
        st.warning(f"Skipped {skipped} row(s) with missing or non-numeric values.")

    X_valid = X_input.loc[valid_mask].copy()
    if X_valid.empty:
        st.error("No valid rows remained after validation.")
        st.stop()

    for col in CAT_COLS:
        if col in X_valid.columns:
            X_valid[col] = X_valid[col].astype(str).str.strip()

    preds = pipeline.predict(X_valid)
    attack_idx = list(pipeline.classes_).index(1)
    attack_probs = pipeline.predict_proba(X_valid)[:, attack_idx]

    results_df = raw_df.loc[valid_mask].copy()
    results_df = results_df.drop(
        columns=["Prediction", "Attack_Probability"], errors="ignore"
    )
    results_df.insert(0, "Attack_Probability", attack_probs.round(4))
    results_df.insert(
        0, "Prediction", ["Attack" if p == 1 else "Normal" for p in preds]
    )

    total = len(results_df)
    normal_cnt = int((results_df["Prediction"] == "Normal").sum())
    attack_cnt = int((results_df["Prediction"] == "Attack").sum())
    attack_pct = (attack_cnt / total) * 100

    st.subheader("Detection Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records Analyzed", f"{total:,}")
    c2.metric("Normal Traffic", f"{normal_cnt:,}")
    c3.metric("Attacks Detected", f"{attack_cnt:,}", f"{attack_pct:.1f}% of total")

    chart_counts = (
        results_df["Prediction"]
        .value_counts()
        .reindex(["Normal", "Attack"], fill_value=0)
    )
    st.bar_chart(chart_counts)

    st.subheader("Inspect Predictions")
    choice = st.radio("Filter records", ["All", "Attack", "Normal"], horizontal=True)
    display_df = (
        results_df if choice == "All" else results_df[results_df["Prediction"] == choice]
    )
    st.dataframe(display_df)

    st.download_button(
        label="Download Labeled Results (CSV)",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="nids_predictions.csv",
        mime="text/csv",
    )
    st.caption(
        "Educational demo trained offline on NSL-KDD; not intended for live production defense."
    )


if __name__ == "__main__":
    main()
