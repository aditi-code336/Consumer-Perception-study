import streamlit as st
import numpy as np
import pandas as pd
import io
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
TARGET_COL = (
    "How would your perception of this startup change if it were not officially "
    "recognized under the Make in India initiative?"
)
TARGET_ORDER = [
    "It would significantly worsen my opinion",
    "It would slightly worsen my opinion",
    "It would not change my opinion",
    "It would slightly improve my opinion",
    "It would significantly improve my opinion",
]
AGE_COL = "Age"
AGE_ORDER = ["<18", "18-22", "23-30", "31-40", "40+"]
AGE_MAP = {label: i + 1 for i, label in enumerate(AGE_ORDER)}
FREE_TEXT_COL = "What factor most influences your trust in a startup?"
PROTECTED_COLS = {"Row_Type", "Timestamp", AGE_COL, "age_rank", "target_num", TARGET_COL}

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Make in India – Impact Predictor",
    page_icon="🇮🇳",
    layout="wide",
)

# ─────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
  .main { background: #f8f9fa; }
  .stButton>button {
      background: #FF6600; color: white; font-weight: 600;
      border-radius: 8px; border: none; padding: 0.5rem 1.5rem;
  }
  .stButton>button:hover { background: #cc5200; }
  .metric-card {
      background: white; border-radius: 10px; padding: 1rem 1.5rem;
      box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 1rem;
  }
  .pred-label {
      font-size: 1.1rem; font-weight: 700; color: #003580;
  }
  h1 { color: #003580; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Helper – clean & encode a dataframe
# ─────────────────────────────────────────────

def preprocess(raw: pd.DataFrame):
    """Clean raw uploaded CSV and return (X, y, df_clean, encoders_dict)."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # merge duplicated .1 columns
    for col in [c for c in df.columns if c.endswith(".1")]:
        base = col[:-2]
        if base in df.columns:
            df[base] = df[base].combine_first(df[col])
        else:
            df[base] = df[col]
    df = df.drop(columns=[c for c in df.columns if c.endswith(".1")])
    df = df.fillna(0)

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    # age feature
    df["age_rank"] = df[AGE_COL].astype(str).map(AGE_MAP).fillna(0)
    scaler_age = StandardScaler()
    df["age_std"] = scaler_age.fit_transform(df[["age_rank"]])

    # filter valid target rows
    if TARGET_COL not in df.columns:
        return None, None, None, None, "Target column not found in CSV."
    df = df[df[TARGET_COL].isin(TARGET_ORDER)].copy()
    if df.empty:
        return None, None, None, None, "No rows with valid target values found."
    df["target_num"] = df[TARGET_COL].map(
        {label: i for i, label in enumerate(TARGET_ORDER)}
    ).astype(int)

    # predictors
    predictor_cols = [c for c in df.columns if c not in PROTECTED_COLS]
    if FREE_TEXT_COL in predictor_cols:
        predictor_cols.remove(FREE_TEXT_COL)

    X_base = df[predictor_cols].copy()
    X_base["age_std"] = df["age_std"]

    cat_cols = list(X_base.select_dtypes(include=["object", "string"]).columns)
    binary_cols = [c for c in cat_cols if X_base[c].nunique(dropna=False) <= 2]
    multi_cols = [c for c in cat_cols if X_base[c].nunique(dropna=False) > 2]

    label_encoders = {}
    for col in binary_cols:
        le = LabelEncoder()
        X_base[col] = le.fit_transform(X_base[col].astype(str))
        label_encoders[col] = le

    if multi_cols:
        ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        X_multi = pd.DataFrame(
            ohe.fit_transform(X_base[multi_cols].astype(str)),
            columns=ohe.get_feature_names_out(multi_cols),
            index=X_base.index,
        )
    else:
        ohe = None
        X_multi = pd.DataFrame(index=X_base.index)

    X_num = X_base.drop(columns=multi_cols, errors="ignore")
    X_encoded = pd.concat([X_num, X_multi], axis=1)
    X_encoded = X_encoded.apply(pd.to_numeric, errors="coerce").fillna(0)

    encoders = {
        "label_encoders": label_encoders,
        "ohe": ohe,
        "binary_cols": binary_cols,
        "multi_cols": multi_cols,
        "predictor_cols": predictor_cols,
        "scaler_age": scaler_age,
    }
    return X_encoded, df["target_num"].to_numpy(), df, encoders, None


def vif_selection(X_encoded, force_keep=None, vif_limit=3.0):
    if force_keep is None:
        force_keep = {"age_std"}
    selected_cols = list(X_encoded.columns)
    while True:
        temp = X_encoded[selected_cols].loc[:, X_encoded[selected_cols].nunique() > 1].astype(float)
        vif_df = pd.DataFrame(
            {"feature": temp.columns,
             "VIF": [variance_inflation_factor(temp.values, i) for i in range(temp.shape[1])]}
        ).sort_values("VIF", ascending=False)
        removable = vif_df[(vif_df["VIF"] > vif_limit) & (~vif_df["feature"].isin(force_keep))]
        if removable.empty or len(selected_cols) <= 1:
            break
        selected_cols.remove(removable.iloc[0]["feature"])
    return selected_cols


def train_model(X_encoded, y):
    selected_cols = vif_selection(X_encoded)
    X = X_encoded[selected_cols].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    feat_scaler = StandardScaler()
    X_train_sc = feat_scaler.fit_transform(X_train)
    X_test_sc = feat_scaler.transform(X_test)

    model = LogisticRegression(max_iter=12000, solver="lbfgs", C=0.003)
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred, target_names=TARGET_ORDER, zero_division=0)
    return model, feat_scaler, selected_cols, acc, cm, cr, X_test_sc, y_test


def predict_new(df_new: pd.DataFrame, encoders, model, feat_scaler, selected_cols):
    """Predict Make-in-India impact for a new CSV (no target column required)."""
    df = df_new.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.fillna(0)

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    df["age_rank"] = df[AGE_COL].astype(str).map(AGE_MAP).fillna(0) if AGE_COL in df.columns else 0
    df["age_std"] = encoders["scaler_age"].transform(df[["age_rank"]])

    predictor_cols = encoders["predictor_cols"]
    present_cols = [c for c in predictor_cols if c in df.columns]
    X_base = df[present_cols].copy()
    # add missing cols
    for c in predictor_cols:
        if c not in X_base.columns:
            X_base[c] = 0
    X_base["age_std"] = df["age_std"]

    binary_cols = encoders["binary_cols"]
    multi_cols = encoders["multi_cols"]
    label_encoders = encoders["label_encoders"]
    ohe = encoders["ohe"]

    for col in binary_cols:
        if col in X_base.columns:
            le = label_encoders[col]
            X_base[col] = X_base[col].astype(str).apply(
                lambda v: le.transform([v])[0] if v in le.classes_ else 0
            )

    if multi_cols and ohe is not None:
        mc_present = [c for c in multi_cols if c in X_base.columns]
        X_multi = pd.DataFrame(
            ohe.transform(X_base[mc_present].astype(str)),
            columns=ohe.get_feature_names_out(multi_cols),
            index=X_base.index,
        )
        X_num = X_base.drop(columns=mc_present, errors="ignore")
        X_enc = pd.concat([X_num, X_multi], axis=1)
    else:
        X_enc = X_base

    X_enc = X_enc.apply(pd.to_numeric, errors="coerce").fillna(0)
    # align to training features
    for col in selected_cols:
        if col not in X_enc.columns:
            X_enc[col] = 0
    X_enc = X_enc[selected_cols]

    X_sc = feat_scaler.transform(X_enc)
    preds = model.predict(X_sc)
    probs = model.predict_proba(X_sc)
    return preds, probs


# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
for key in ["model", "feat_scaler", "selected_cols", "encoders", "trained"]:
    if key not in st.session_state:
        st.session_state[key] = None
if "trained" not in st.session_state:
    st.session_state["trained"] = False

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("🇮🇳  Make in India – Impact Predictor")
st.caption(
    "Upload your survey dataset, train the model, then upload new data to predict "
    "how consumers would perceive a startup **not** recognized under Make in India."
)

tab1, tab2, tab3 = st.tabs(["📂 Train Model", "🔮 Predict New Data", "📊 About"])

# ═══════════════════════════════
# TAB 1 – TRAIN
# ═══════════════════════════════
with tab1:
    st.subheader("Step 1 – Upload Training CSV")
    st.info(
        "Upload the **Consumer Perception Study** CSV. It must contain the survey "
        "columns including the target perception question and an `Age` column.",
        icon="ℹ️",
    )
    train_file = st.file_uploader("Choose CSV file", type=["csv"], key="train_upload")

    if train_file:
        try:
            raw_df = pd.read_csv(train_file, encoding="utf-8")
        except Exception:
            raw_df = pd.read_csv(train_file, encoding="cp1252")

        st.success(f"Loaded {raw_df.shape[0]} rows × {raw_df.shape[1]} columns")
        with st.expander("Preview raw data (first 5 rows)"):
            st.dataframe(raw_df.head())

        if st.button("🚀 Train Model", key="train_btn"):
            with st.spinner("Preprocessing & training..."):
                X_enc, y, df_clean, encoders, err = preprocess(raw_df)

            if err:
                st.error(err)
            else:
                st.success(f"Preprocessed: {df_clean.shape[0]} valid rows, "
                           f"{X_enc.shape[1]} encoded features")

                with st.spinner("Running VIF selection & fitting logistic regression..."):
                    model, feat_scaler, selected_cols, acc, cm, cr, X_test_sc, y_test = (
                        train_model(X_enc, y)
                    )

                st.session_state.update(
                    model=model,
                    feat_scaler=feat_scaler,
                    selected_cols=selected_cols,
                    encoders=encoders,
                    trained=True,
                )

                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                col1.metric("Test Accuracy", f"{acc:.1%}")
                col2.metric("Features after VIF", len(selected_cols))
                col3.metric("Training Rows", df_clean.shape[0])

                with st.expander("📋 Classification Report"):
                    st.text(cr)

                with st.expander("🔲 Confusion Matrix"):
                    fig, ax = plt.subplots(figsize=(7, 5))
                    sns.heatmap(
                        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=[t[:15] + "…" for t in TARGET_ORDER],
                        yticklabels=[t[:15] + "…" for t in TARGET_ORDER],
                    )
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    plt.tight_layout()
                    st.pyplot(fig)

                st.balloons()

# ═══════════════════════════════
# TAB 2 – PREDICT
# ═══════════════════════════════
with tab2:
    st.subheader("Step 2 – Upload New Data for Prediction")

    if not st.session_state.get("trained"):
        st.warning("⚠️ Please train the model first in the **Train Model** tab.")
    else:
        st.info(
            "Upload a CSV with the same survey columns (target column optional). "
            "The model will predict each person's perception category.",
            icon="ℹ️",
        )
        pred_file = st.file_uploader("Choose CSV file", type=["csv"], key="pred_upload")

        if pred_file:
            try:
                new_df = pd.read_csv(pred_file, encoding="utf-8")
            except Exception:
                new_df = pd.read_csv(pred_file, encoding="cp1252")

            st.success(f"Loaded {new_df.shape[0]} rows")
            with st.expander("Preview uploaded data"):
                st.dataframe(new_df.head())

            if st.button("🔮 Run Predictions", key="pred_btn"):
                with st.spinner("Predicting..."):
                    try:
                        preds, probs = predict_new(
                            new_df,
                            st.session_state["encoders"],
                            st.session_state["model"],
                            st.session_state["feat_scaler"],
                            st.session_state["selected_cols"],
                        )
                        pred_labels = [TARGET_ORDER[p] for p in preds]
                        conf_scores = probs.max(axis=1) * 100

                        result_df = new_df.copy()
                        result_df["Predicted_Perception"] = pred_labels
                        result_df["Confidence_%"] = conf_scores.round(1)

                        # Map to affected / not affected
                        def affected(label):
                            if label in [
                                "It would significantly worsen my opinion",
                                "It would slightly worsen my opinion",
                            ]:
                                return "✅ Affected (Negatively)"
                            elif label in [
                                "It would significantly improve my opinion",
                                "It would slightly improve my opinion",
                            ]:
                                return "🔼 Affected (Positively)"
                            else:
                                return "➖ Not Affected"

                        result_df["Make_in_India_Impact"] = result_df["Predicted_Perception"].apply(affected)

                        st.markdown("---")
                        st.subheader("🎯 Prediction Results")

                        # summary metrics
                        impact_counts = result_df["Make_in_India_Impact"].value_counts()
                        total = len(result_df)
                        c1, c2, c3 = st.columns(3)
                        c1.metric(
                            "Negatively Affected",
                            impact_counts.get("✅ Affected (Negatively)", 0),
                            f"{impact_counts.get('✅ Affected (Negatively)', 0)/total:.0%}",
                        )
                        c2.metric(
                            "Not Affected",
                            impact_counts.get("➖ Not Affected", 0),
                            f"{impact_counts.get('➖ Not Affected', 0)/total:.0%}",
                        )
                        c3.metric(
                            "Positively Affected",
                            impact_counts.get("🔼 Affected (Positively)", 0),
                            f"{impact_counts.get('🔼 Affected (Positively)', 0)/total:.0%}",
                        )

                        # pie chart
                        fig2, ax2 = plt.subplots(figsize=(5, 4))
                        impact_counts.plot.pie(
                            ax=ax2, autopct="%1.1f%%",
                            colors=["#e63946", "#457b9d", "#2a9d8f"],
                            startangle=90,
                        )
                        ax2.set_ylabel("")
                        ax2.set_title("Make in India Impact Distribution")
                        st.pyplot(fig2)

                        # full results table
                        st.markdown("#### Detailed Results")
                        display_cols = ["Make_in_India_Impact", "Predicted_Perception", "Confidence_%"]
                        if AGE_COL in result_df.columns:
                            display_cols = [AGE_COL] + display_cols
                        st.dataframe(result_df[display_cols], use_container_width=True)

                        # download
                        csv_out = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download Full Results CSV",
                            csv_out,
                            "make_in_india_predictions.csv",
                            "text/csv",
                        )

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

# ═══════════════════════════════
# TAB 3 – ABOUT
# ═══════════════════════════════
with tab3:
    st.subheader("About This App")
    st.markdown("""
**Objective**  
Predict whether consumers would be *negatively affected*, *positively affected*, 
or *not affected* in their startup perception if the startup were **not** recognized 
under the **Make in India** initiative.

**How it works**
1. A survey CSV is uploaded containing demographic and attitudinal questions.  
2. Features are automatically encoded (label encoding for binary, one-hot for multi-class).  
3. Highly correlated features are removed via **Variance Inflation Factor (VIF ≤ 3)**.  
4. A **Logistic Regression** model (C = 0.003, lbfgs solver) is trained on 80% of the data.  
5. Predictions on new data are mapped to one of five perception categories, then grouped into impact labels.

**Target Classes**
| Label | Meaning |
|---|---|
| ✅ Affected (Negatively) | Perception worsens without Make in India recognition |
| 🔼 Affected (Positively) | Perception improves without Make in India recognition |
| ➖ Not Affected | No change in perception |

**Required CSV columns**  
- `Age` – one of `<18`, `18-22`, `23-30`, `31-40`, `40+`  
- All other survey response columns from the Consumer Perception Study  
- Target column *(training only)*: *"How would your perception of this startup change if it were not officially recognized under the Make in India initiative?"*
""")
