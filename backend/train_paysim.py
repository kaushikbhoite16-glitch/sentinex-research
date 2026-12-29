import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings
from app.ml.paysim_research import find_paysim_csv, run_paysim_chronological_training


def main() -> None:
    csv_path = find_paysim_csv(settings.datasets_dir)
    if csv_path is None:
        print("PaySim CSV not found in", settings.datasets_dir)
        sys.exit(1)

    eda_path = settings.datasets_dir / "paysim_eda_report.json"
    eval_path = settings.datasets_dir / "paysim_evaluation_report.json"

    print(f"Starting PaySim Phase 4 pipeline on {csv_path} ...")
    report = run_paysim_chronological_training(
        csv_path=csv_path,
        trained_models_dir=settings.trained_models_dir,
        eda_output_path=eda_path,
        eval_output_path=eval_path,
    )
    print("PaySim training complete in", report["training_duration_sec"], "sec")
    print("Bundle:", report["bundle_path"], f"({report['bundle_size_mb']} MB)")
    print("Primary model:", report["primary_model_name"])
    print("Splits:", json.dumps(report["splits"], indent=2))
    print("Baseline Test Metrics:")
    for name, res in report["baseline_models"].items():
        print(f"  {name}: {res['test']}")
    print("Context-Aware Test Metrics:")
    for name, res in report["context_aware_models"].items():
        print(f"  {name}: {res['test']}")
    print("Isolation Forest Test:", report["isolation_forest_test"])
    print("Decision Control Test:", json.dumps(report["proposed_decision_control_test"], indent=2))


if __name__ == "__main__":
    main()
