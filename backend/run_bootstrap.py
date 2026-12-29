import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.ml.pipelines import prepare_synthetic_upi_pipeline
from app.ml.synthetic_data import generate_synthetic_upi_dataset
from app.ml.trainer import train_fraud_model_suite
from app.research.experiments import run_comparative_experiments
from app.services.bootstrap_service import (
    EXPERIMENT_CSV_PATH,
    EXPERIMENT_SUMMARY_PATH,
    SYNTHETIC_CSV_PATH,
    ensure_dataset_and_models,
)
import pandas as pd


def build_artifacts_only() -> None:
    if not SYNTHETIC_CSV_PATH.exists():
        df = generate_synthetic_upi_dataset(output_path=SYNTHETIC_CSV_PATH, seed=42)
    else:
        df = pd.read_csv(SYNTHETIC_CSV_PATH)
    prepared = prepare_synthetic_upi_pipeline(df)
    initial_artifact = settings.trained_models_dir / "fraud_bundle_v1_0_initial.joblib"
    if not initial_artifact.exists():
        train_fraud_model_suite(
            prepared=prepared,
            output_dir=settings.trained_models_dir,
            version_tag="v1_0_initial",
            train_fraction=0.70,
            seed=42,
        )
    if not EXPERIMENT_SUMMARY_PATH.exists() or not EXPERIMENT_CSV_PATH.exists():
        exp_summary = run_comparative_experiments(
            prepared=prepared,
            csv_output_path=EXPERIMENT_CSV_PATH,
            train_fraction=0.70,
            seed=42,
        )
        EXPERIMENT_SUMMARY_PATH.write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")
    print("ML artifacts ready in:", settings.trained_models_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-only", action="store_true")
    args = parser.parse_args()
    if args.artifacts_only:
        build_artifacts_only()
        return

    init_db()
    db = SessionLocal()
    try:
        predictor = ensure_dataset_and_models(db)
        print("Active model version:", predictor.version_tag)
        print("Primary classifier:", predictor.primary_model_name)
        print("Metrics:", json.dumps(predictor.bundle["primary_metrics"], indent=2))
        if EXPERIMENT_SUMMARY_PATH.exists():
            print("Experiment summary written to:", EXPERIMENT_SUMMARY_PATH)
            print("Experiment CSV written to:", EXPERIMENT_CSV_PATH)
            exp = json.loads(EXPERIMENT_SUMMARY_PATH.read_text(encoding="utf-8"))
            for row in exp["experiments"]:
                print(
                    f"  {row['experiment_id']}: {row['experiment_name']} | "
                    f"P={row['precision']} R={row['recall']} F1={row['f1_score']} "
                    f"PR-AUC={row['pr_auc']} ROC-AUC={row['roc_auc']} "
                    f"FPR={row['fpr']} Verify%={row['verification_required_pct']} "
                    f"CatchRate={row['catch_rate_with_verification']} "
                    f"LegitShiftFPR={row['legit_shift_false_positive_rate']} "
                    f"Lat={row['inference_latency_ms']}ms"
                )
    finally:
        db.close()


if __name__ == "__main__":
    main()
