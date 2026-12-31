"""Offline runner for Phase 6 Statistical Validation, Multi-Seed & Prevalence Suite."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings
from app.ml.paysim_research import find_paysim_csv
from app.research.phase6_validation import run_phase6_statistical_validation


def main() -> None:
    paysim_csv = find_paysim_csv(settings.datasets_dir)
    if paysim_csv is None:
        raise FileNotFoundError(f"PaySim CSV not found in {settings.datasets_dir}")

    synth_csv = settings.datasets_dir / "synthetic_upi_transactions.csv"
    if not synth_csv.exists():
        raise FileNotFoundError(f"Synthetic UPI dataset not found at {synth_csv}")

    out_path = settings.datasets_dir / "phase6_validation_report.json"
    print(f"Running Phase 6 Statistical Validation on {paysim_csv.name} and {synth_csv.name}...")
    rep = run_phase6_statistical_validation(
        paysim_csv=paysim_csv,
        synth_csv=synth_csv,
        output_json_path=out_path,
    )
    print(f"Completed Phase 6 in {rep['duration_sec']}s -> {out_path}")
    print("Synthetic Multi-Seed (5 seeds) Aggregated:")
    for k, v in rep["synthetic_multi_seed_reproducibility"]["aggregated"].items():
        print(f"  {k}: {v['mean']} +/- {v['std']} (min={v['min']}, max={v['max']})")
    print("PaySim Multi-Seed (3 seeds) Aggregated:")
    for k, v in rep["paysim_multi_seed_reproducibility"]["aggregated"].items():
        print(f"  {k}: {v['mean']} +/- {v['std']}")
    print("PaySim Statistical Tests:")
    for st in rep["statistical_comparisons"]["paysim_test"]:
        print(f"  {st['comparison']}: McNemar p={st['mcnemar_exact_p_value']} sig={st['significant_at_0_05']} delta_PR={st['delta_pr_auc_mean']} {st['delta_pr_auc_ci_95']}")
    print("Synthetic Statistical Tests:")
    for st in rep["statistical_comparisons"]["synthetic_test"]:
        print(f"  {st['comparison']}: McNemar p={st['mcnemar_exact_p_value']} sig={st['significant_at_0_05']} delta_PR={st['delta_pr_auc_mean']} {st['delta_pr_auc_ci_95']}")


if __name__ == "__main__":
    main()
