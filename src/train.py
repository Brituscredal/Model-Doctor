from __future__ import annotations

import argparse
from model_doctor import RunConfig, run_model_doctor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model Doctor — treina, avalia e salva o melhor modelo.")
    p.add_argument("--data", required=True, help="Caminho do CSV (ex: data/model_doctor_dataset_churn.csv)")
    p.add_argument("--target", default="churn", help="Coluna target (default: churn)")
    p.add_argument("--test-size", type=float, default=0.2, help="Proporção do teste (default: 0.2)")
    p.add_argument("--random-state", type=int, default=42, help="Seed (default: 42)")
    p.add_argument("--cv", type=int, default=5, help="Folds de CV (default: 5). Use 0 para desativar.")
    p.add_argument("--scoring", default="f1", choices=["f1", "precision", "recall", "accuracy"],
                   help="Métrica principal para ranking (default: f1)")
    p.add_argument("--models", default="logreg,rf,gb",
                   help="Modelos separados por vírgula: logreg,rf,gb (default: logreg,rf,gb)")
    p.add_argument("--out-model", default="models/best_model.joblib", help="Arquivo do modelo salvo")
    p.add_argument("--out-report", default="reports/model_report.md", help="Relatório markdown")
    p.add_argument("--out-metrics", default="reports/metrics.json", help="Métricas JSON")
    p.add_argument("--threshold-default", type=float, default=0.30,
                   help="Threshold padrão recomendado para o app (default: 0.30)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    models = tuple([m.strip() for m in args.models.split(",") if m.strip()])

    cfg = RunConfig(
        data_path=args.data,
        target=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
        cv_folds=int(args.cv),
        scoring=args.scoring,
        models=models,
        output_model_path=args.out_model,
        report_md_path=args.out_report,
        metrics_json_path=args.out_metrics,
        recommended_threshold=args.threshold_default,
    )

    payload = run_model_doctor(cfg)

    # saída curta (objetiva)
    best = payload["best_model"]
    holdout = payload["best_holdout"]
    print("\n✅ Model Doctor finalizado")
    print(f"🏆 Melhor modelo: {best}")
    print(f"📌 Holdout: acc={holdout['accuracy']:.4f} | prec={holdout['precision']:.4f} | rec={holdout['recall']:.4f} | f1={holdout['f1']:.4f}")
    if "roc_auc" in holdout:
        print(f"📌 Holdout: roc_auc={holdout['roc_auc']:.4f}")
    print("💾 Salvo em:")
    print(f"- models: {cfg.output_model_path}")
    print(f"- report: {cfg.report_md_path}")
    print(f"- metrics: {cfg.metrics_json_path}\n")


if __name__ == "__main__":
    main()
