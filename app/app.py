from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


DEFAULT_DATA = "data/model_doctor_dataset_churn.csv"
MODEL_PATH = "models/best_model.joblib"
REPORT_MD = "reports/model_report.md"
METRICS_JSON = "reports/metrics.json"

# Threshold padrão vindo do último treino (metrics.json)
DEFAULT_THRESHOLD_FALLBACK = 0.50
threshold_default = DEFAULT_THRESHOLD_FALLBACK

try:
    if Path(METRICS_JSON).exists():
        _m = json.loads(Path(METRICS_JSON).read_text(encoding="utf-8"))
        threshold_default = float(_m.get("recommended_threshold", DEFAULT_THRESHOLD_FALLBACK))
except Exception:
    threshold_default = DEFAULT_THRESHOLD_FALLBACK


st.set_page_config(page_title="Model Doctor", layout="wide")
st.title("🩺 Model Doctor — Avaliar e Melhorar Modelo")


def load_model():
    if not Path(MODEL_PATH).exists():
        st.error("Modelo não encontrado. Rode o treino antes: python src/train.py --data ...")
        st.stop()
    return joblib.load(MODEL_PATH)


def load_metrics():
    if Path(METRICS_JSON).exists():
        return json.loads(Path(METRICS_JSON).read_text(encoding="utf-8"))
    return None


def load_report_md():
    if Path(REPORT_MD).exists():
        return Path(REPORT_MD).read_text(encoding="utf-8")
    return None


with st.sidebar:
    threshold = st.slider("Threshold (limiar) para churn", 0.05, 0.95, threshold_default, 0.05)
    st.caption(f"Threshold padrão carregado do treino: {threshold_default:.2f}")


    uploaded = None
    if not threshold_default:
        uploaded = st.file_uploader("Upload de CSV", type=["csv"])

    st.divider()
    st.caption("Se não tiver modelo salvo, rode o treino primeiro.")


model = load_model()

# Colunas que o modelo espera (schema do treino)
expected_cols = None
try:
    expected_cols = list(model.named_steps["prep"].feature_names_in_)
except Exception:
    expected_cols = None

metrics = load_metrics()
report_md = load_report_md()

# Carregar dados
if threshold_default:
    if not Path(DEFAULT_DATA).exists():
        st.error(f"Dataset padrão não encontrado em: {DEFAULT_DATA}")
        st.stop()
    df = pd.read_csv(DEFAULT_DATA)
else:
    if uploaded is None:
        st.info("Faça upload de um CSV para prever.")
        st.stop()
    df = pd.read_csv(uploaded)

st.subheader("📄 Dataset")
st.write(f"Linhas: **{len(df)}** | Colunas: **{df.shape[1]}**")
st.dataframe(df.head(30), use_container_width=True)

st.divider()

# Métricas do último treino
st.subheader("📊 Último diagnóstico (treino anterior)")
if metrics:
    c1, c2, c3, c4 = st.columns(4)
    best = metrics.get("best_model", "-")
    hold = metrics.get("best_holdout", {})
    c1.metric("Melhor modelo", best)
    c2.metric("F1", f"{hold.get('f1', 0):.4f}")
    c3.metric("Recall", f"{hold.get('recall', 0):.4f}")
    c4.metric("Precision", f"{hold.get('precision', 0):.4f}")
else:
    st.info("Sem metrics.json ainda. Rode o treino para gerar.")

st.divider()

# Predição
st.subheader("🔮 Prever churn")

if "churn" in df.columns:
    st.warning("Esse CSV tem coluna 'churn'. Para prever, ela será ignorada (como feature).")

if st.button("Prever agora", type="primary"):
    X = df.drop(columns=["churn"], errors="ignore").copy()

    # ✅ Validar schema (colunas que o modelo espera)
    if expected_cols:
        missing = sorted(set(expected_cols) - set(X.columns))
        extra = sorted(set(X.columns) - set(expected_cols))

        if missing:
            st.error("Esse CSV não tem as colunas que o modelo espera (ele foi treinado em outro schema).")
            st.write("✅ Colunas esperadas:", expected_cols)
            st.write("❌ Colunas faltando:", missing)
            st.write("💡 Para usar esse CSV, você precisa TREINAR um modelo novo com ele.")
            st.stop()

        if extra:
            st.info(f"Colunas extras serão ignoradas: {extra}")

        # Reordenar e manter só o que o modelo espera
        X = X[expected_cols]

    out = df.copy()

    # ✅ Predição com threshold (se tiver predict_proba)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[:, 1]
        preds = (prob >= threshold).astype(int)
        out["prob_churn"] = prob
    else:
        preds = model.predict(X)

    out["pred_churn"] = preds

    st.success("Predição concluída.")
    st.dataframe(out.head(50), use_container_width=True)

    # ✅ Se existir churn no CSV, calcular métricas reais nesse threshold
    if "churn" in df.columns:
        y_true = df["churn"].astype(int).values
        y_pred = out["pred_churn"].astype(int).values

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
        c2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
        c3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
        c4.metric("F1", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")

    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Baixar resultado (CSV)",
        data=csv_bytes,
        file_name="predicoes_churn.csv",
        mime="text/csv",
    )

st.divider()

# Relatório
st.subheader("🧾 Relatório do Model Doctor")
if report_md:
    st.markdown(report_md)
else:
    st.info("Sem relatório ainda. Rode o treino para gerar reports/model_report.md")
