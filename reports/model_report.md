# Model Doctor — Relatório

- Dataset: `data/model_doctor_dataset_churn.csv`
- Target: `churn`
- Linhas: 8000 | Colunas (total): 14
- Features numéricas: 7 | categóricas: 6
- Split: 80/20 (train/test) estratificado
- CV: 5 folds
- Scoring principal (para ranking): `f1`

## Balanceamento do target (em %)

- 0: 71.18%
- 1: 28.82%

## Resultados por modelo


### logreg

- Holdout: accuracy=0.7037 | precision=0.4564 | recall=0.1475 | f1=0.2230
- Holdout: roc_auc=0.6094
- CV (f1): mean=0.2532 | std=0.0058

### rf

- Holdout: accuracy=0.7181 | precision=0.5781 | recall=0.0803 | f1=0.1410
- Holdout: roc_auc=0.6283
- CV (f1): mean=0.1450 | std=0.0203

### gb

- Holdout: accuracy=0.7131 | precision=0.5122 | recall=0.0911 | f1=0.1547
- Holdout: roc_auc=0.6466
- CV (f1): mean=0.1422 | std=0.0115

## Melhor modelo selecionado

- **logreg**
- Critério: CV mean (f1): 0.2532
- Holdout f1: 0.2230
