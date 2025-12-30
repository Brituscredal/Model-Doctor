# Projeto 2 — Model Doctor 🩺

O **Model Doctor** é um mini-sistema para **avaliar**, **explicar** e **melhorar** um modelo de Machine Learning de forma prática, como um “check-up”: mede métricas, compara algoritmos, salva o melhor modelo e entrega uma interface simples no Streamlit para prever no dia a dia.

## 🎯 Dor que resolve
“Meu modelo até roda, mas eu não sei se está bom e como melhorar.”

## ✅ O que o projeto faz
### 1) Script (treino e avaliação)
- Carrega um CSV
- Separa `X` (features) e `y` (target)
- Monta pipeline de preparo:
  - Numéricas: imputação (`median`) + escala (`StandardScaler`)
  - Categóricas: imputação (`most_frequent`) + one-hot (`OneHotEncoder`)
- Treina e compara 3 modelos:
  - Logistic Regression (baseline)
  - Random Forest
  - Gradient Boosting
- Calcula métricas e salva artefatos:
  - Melhor modelo: `models/best_model.joblib`
  - Relatório: `reports/model_report.md`
  - Métricas: `reports/metrics.json`

### 2) App Streamlit (uso do modelo)
- Carrega o modelo salvo
- Permite usar dataset padrão (`data/`) ou fazer upload de CSV
- Prediz churn e gera saída com:
  - `pred_churn`
  - `prob_churn` (quando o modelo suporta `predict_proba`)
- Ajusta `threshold` via slider para aumentar Recall
- Se o CSV tiver a coluna `churn`, mostra métricas reais (Accuracy/Precision/Recall/F1) diretamente na tela

## 📁 Estrutura do projeto
```text
model-doctor/
  data/
    model_doctor_dataset_churn.csv
  src/
    model_doctor.py
    train.py
  app/
    app.py
  models/
    best_model.joblib
  reports/
    model_report.md
    metrics.json
  requirements.txt
  .gitignore

## ✅ Requisitos

- **Python 3.9+** (recomendado **3.10+**)
- **VS Code** (opcional)

---

## 🚀 Como rodar

### 1) Criar e ativar venv

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

### 2) Rodar o app (Streamlit)

streamlit run app/app.py
