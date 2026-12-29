"""Offline runner for Phase 5 Scientific Validation & Research Evaluation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings
from app.ml.paysim_research import find_paysim_csv
from app.research.phase5_validation import run_phase5_scientific_validation


def main() -> None:
    paysim_csv = find_paysim_csv(settings.datasets_dir)
    if paysim_csv is None:
        raise FileNotFoundError(f"PaySim CSV not found in {settings.datasets_dir}")

    synth_csv = settings.datasets_dir / "synthetic_upi_transactions.csv"
    if not synth_csv.exists():
        raise FileNotFoundError(f"Synthetic UPI dataset not found at {synth_csv}")

    out_path = settings.datasets_dir / "phase5_validation_report.json"
    print(f"Running Phase 5 Scientific Validation on {paysim_csv.name} and {synth_csv.name}...")
    report = run_phase5_scientific_validation(
        paysim_csv=paysim_csv,
        synth_csv=synth_csv,
        output_json_path=out_path,
        seed=42,
    )
    print(f"Completed in {report['duration_sec']}s -> {out_path}")
    print("PaySim Models:")
    for row in report["paysim_benchmark"]["model_comparison"]:
        t = row["test"]
        print(f"  {row['model']}: P={t['precision']} R={t['recall']} F1={t['f1_score']} ROC={t['roc_auc']} PR={t['pr_auc']} t_tr={row['train_time_sec']}s")
    print("PaySim Hardened (No-Drain-Shortcut):")
    for row in report["data_leakage_audit"]["hardened_no_drain_counterfactual"]:
        t = row["test"]
        print(f"  {row['model']}: P={t['precision']} R={t['recall']} F1={t['f1_score']} ROC={t['roc_auc']} PR={t['pr_auc']}")
    print("Synthetic Longitudinal Ablation Study:")
    for row in report["synthetic_longitudinal_benchmark"]["ablation_study"]:
        print(f"  {row['model_id']} ({row['name']}): P={row['precision']} R={row['recall']} F1={row['f1_score']} PR={row['pr_auc']} FPR={row['fpr']} ShiftFPR={row['legit_shift_fpr']} Verify={row['verification_rate_pct']}% Catch={row['catch_rate_with_verify']}")


if __name__ == "__main__":
    main()
