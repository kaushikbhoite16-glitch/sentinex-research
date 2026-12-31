from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings, normalize_database_url, settings
from app.database import init_db as db_init_mod
from app.database import session as db_session_mod
from app.main import app
import app.main as app_main_mod
from app.ml.paysim_research import (
    PAYSIM_BASELINE_FEATURES,
    PAYSIM_CONTEXT_FEATURES,
    PAYSIM_EXCLUDED_LEAKAGE_COLUMNS,
    run_paysim_eda_and_cleaning,
)
from app.ml.pipelines import (
    prepare_banksim_pipeline,
    prepare_creditcard_pipeline,
    prepare_paysim_pipeline,
)


def test_separate_dataset_pipeline_adapters():
    # PaySim adapter validation & featurization
    paysim_df = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 1500.0,
                "nameOrig": "C100",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 3500.0,
                "nameDest": "C200",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 1500.0,
                "isFraud": 0,
            },
            {
                "step": 2,
                "type": "CASH_OUT",
                "amount": 4900.0,
                "nameOrig": "C100",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 100.0,
                "nameDest": "C300",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 4900.0,
                "isFraud": 1,
            },
        ]
    )
    prep_ps = prepare_paysim_pipeline(paysim_df)
    assert prep_ps.dataset_name == "paysim"
    assert len(prep_ps.feature_df) == 2

    # BankSim adapter
    banksim_df = pd.DataFrame(
        [
            {
                "step": 1,
                "customer": "'C1'",
                "age": "'2'",
                "gender": "'M'",
                "zipcodeOri": "'28007'",
                "merchant": "'M1'",
                "zipMerchant": "'28007'",
                "category": "'es_transportation'",
                "amount": 45.0,
                "fraud": 0,
            }
        ]
    )
    prep_bs = prepare_banksim_pipeline(banksim_df)
    assert prep_bs.dataset_name == "banksim"
    assert len(prep_bs.feature_df) == 1

    # Credit Card ULB adapter
    cc_row = {"Time": 120.0, "Amount": 250.0, "Class": 0}
    for i in range(1, 29):
        cc_row[f"V{i}"] = 0.1 * i
    prep_cc = prepare_creditcard_pipeline(pd.DataFrame([cc_row]))
    assert prep_cc.dataset_name == "creditcard"
    assert "V1" in prep_cc.full_feature_names

    # Invalid schema raises ValueError cleanly
    with pytest.raises(ValueError):
        prepare_paysim_pipeline(pd.DataFrame([{"wrong": 1}]))


def test_paysim_eda_cleaning_and_leakage_exclusion(tmp_path):
    for col in PAYSIM_EXCLUDED_LEAKAGE_COLUMNS:
        assert col not in PAYSIM_BASELINE_FEATURES
        assert col not in PAYSIM_CONTEXT_FEATURES

    sample_csv = tmp_path / "mini_paysim.csv"
    pd.DataFrame(
        [
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 0.0,  # invalid zero amount -> must be dropped
                "nameOrig": "C0",
                "oldbalanceOrg": 100.0,
                "newbalanceOrg": 100.0,
                "nameDest": "M0",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 1500.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrg": 3500.0,
                "nameDest": "C2",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 1500.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 2,
                "type": "CASH_OUT",
                "amount": 5000.0,
                "nameOrig": "C3",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrg": 0.0,
                "nameDest": "C2",
                "oldbalanceDest": 1500.0,
                "newbalanceDest": 6500.0,
                "isFraud": 1,
                "isFlaggedFraud": 0,
            },
        ]
    ).to_csv(sample_csv, index=False)

    eda = run_paysim_eda_and_cleaning(sample_csv)
    assert eda["total_raw_rows"] == 3
    assert eda["cleaned_rows"] == 2
    assert eda["dropped_invalid_rows"] == 1
    assert eda["total_fraud"] == 1
    assert eda["is_step_chronological"] is True


def test_paysim_saved_bundle_and_report_if_present():
    import joblib
    import numpy as np
    from app.config import settings as app_settings

    eval_path = app_settings.datasets_dir / "paysim_evaluation_report.json"
    bundle_path = app_settings.trained_models_dir / "paysim_bundle_v1.joblib"
    if eval_path.exists():
        import json

        rep = json.loads(eval_path.read_text(encoding="utf-8"))
        assert rep["eda_summary"]["cleaned_rows"] == 6362604
        assert rep["splits"]["validation_rows"] > 0
        assert rep["splits"]["test_rows"] > 0
        assert "xgboost" in rep["context_aware_models"]
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        assert bundle["version_tag"] == "paysim_v1"
        x_dummy = np.zeros((1, len(bundle["feature_names"])), dtype=np.float32)
        p = float(bundle["calibrated_models"][bundle["primary_model_name"]].predict_proba(x_dummy)[0, 1])
        assert 0.0 <= p <= 1.0


def test_postgres_url_normalization():
    assert (
        normalize_database_url("postgres://u:p@db.render.com:5432/app")
        == "postgresql+psycopg://u:p@db.render.com:5432/app"
    )
    assert (
        normalize_database_url("postgresql://u:p@db.render.com:5432/app")
        == "postgresql+psycopg://u:p@db.render.com:5432/app"
    )
    assert (
        normalize_database_url("sqlite:///./fraud_detection.db")
        == "sqlite:///./fraud_detection.db"
    )


def test_cors_env_string_parsing(monkeypatch):
    monkeypatch.setenv("FRAUD_CORS_ORIGINS", "https://sentinex-research.vercel.app/, https://preview.example.com")
    cfg = Settings()
    assert cfg.cors_origins == ["https://sentinex-research.vercel.app", "https://preview.example.com"]


def test_api_end_to_end_and_feedback_rules(tmp_path, monkeypatch):
    test_db_path = tmp_path / "test_fraud.db"
    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    monkeypatch.setattr(db_session_mod, "engine", test_engine)
    monkeypatch.setattr(db_session_mod, "SessionLocal", TestSessionLocal)
    monkeypatch.setattr(db_init_mod, "engine", test_engine)
    monkeypatch.setattr(app_main_mod, "SessionLocal", TestSessionLocal)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[db_session_mod.get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            # 1. Health & metrics
            h = client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["model_loaded"] is True

            m = client.get("/api/model/metrics")
            assert m.status_code == 200
            assert m.json()["active_version"]["test_size"] > 0

            exp = client.get("/api/experiments")
            assert exp.status_code == 200
            assert len(exp.json()["experiments"]) == 4

            # 2. Validation edge cases
            bad_amt = client.post(
                "/api/transactions",
                json={
                    "customer_id": "CUST_001",
                    "receiver_id": "RCV_1",
                    "amount": -50,
                    "transaction_type": "P2P",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert bad_amt.status_code == 422

            # 3. Unseen customer dry-run & live transaction submission
            unseen_id = f"UNSEEN_TEST_{uuid.uuid4().hex[:6]}"
            tx_res = client.post(
                "/api/transactions",
                json={
                    "customer_id": unseen_id,
                    "receiver_id": "MERCH_ALPHA",
                    "amount": 1200.0,
                    "transaction_type": "P2P",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "device_id": "AND-TEST-01",
                    "location": "Pune",
                },
            )
            assert tx_res.status_code == 200
            tx_body = tx_res.json()
            tx_uid = tx_body["transaction_uid"]
            assert tx_body["is_trusted_history"] is False
            assert tx_body["verification_status"] == "PENDING"
            assert tx_body["prediction"]["final_decision"] in (
                "LOW RISK",
                "HIGH RISK",
                "VERIFICATION REQUIRED",
            )

            # Verify profile was NOT mutated before feedback
            beh_before = client.get(f"/api/customers/{unseen_id}/behaviour")
            assert beh_before.status_code == 200
            assert beh_before.json()["profile"]["trusted_tx_count"] == 0

            # 3b. Unauthenticated feedback and audit-log access must be blocked (401)
            unauth_fb = client.post(
                "/api/feedback",
                json={"transaction_uid": tx_uid, "outcome": "UNRESOLVED"},
            )
            assert unauth_fb.status_code == 401
            assert client.get("/api/audit-logs").status_code == 401

            # Login as analyst and admin
            analyst_login = client.post(
                "/api/auth/login",
                json={"username": settings.analyst_username, "password": settings.analyst_password},
            )
            assert analyst_login.status_code == 200
            analyst_headers = {"Authorization": f"Bearer {analyst_login.json()['access_token']}"}

            admin_login = client.post(
                "/api/auth/login",
                json={"username": settings.admin_username, "password": settings.admin_password},
            )
            assert admin_login.status_code == 200
            admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

            # Analyst cannot invoke admin-only retrain/rollback (403)
            forbidden_retrain = client.post(
                "/api/model/retrain",
                json={"dataset_name": "synthetic_upi", "include_verified_feedback": True},
                headers=analyst_headers,
            )
            assert forbidden_retrain.status_code == 403

            # 4. Mark UNRESOLVED -> trusted_tx_count must stay 0
            fb_unres = client.post(
                "/api/feedback",
                json={
                    "transaction_uid": tx_uid,
                    "outcome": "UNRESOLVED",
                    "notes": "Customer unreachable",
                },
                headers=analyst_headers,
            )
            assert fb_unres.status_code == 200
            assert fb_unres.json()["profile_updated"] is False
            assert fb_unres.json()["trusted_tx_count"] == 0

            # 5. Mark VERIFIED_LEGITIMATE -> trusted_tx_count becomes 1
            fb_legit = client.post(
                "/api/feedback",
                json={
                    "transaction_uid": tx_uid,
                    "outcome": "VERIFIED_LEGITIMATE",
                    "notes": "OTP confirmed by customer",
                },
                headers=analyst_headers,
            )
            assert fb_legit.status_code == 200
            assert fb_legit.json()["profile_updated"] is True
            assert fb_legit.json()["trusted_tx_count"] == 1

            # 6. Subsequent fraud submission marked CONFIRMED_FRAUD -> must NOT increment trusted_tx_count
            tx2_res = client.post(
                "/api/transactions",
                json={
                    "customer_id": unseen_id,
                    "receiver_id": "MULE_999",
                    "amount": 55000.0,
                    "transaction_type": "BANK_TRANSFER",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert tx2_res.status_code == 200
            tx2_uid = tx2_res.json()["transaction_uid"]

            fb_fraud = client.post(
                "/api/feedback",
                json={
                    "transaction_uid": tx2_uid,
                    "outcome": "CONFIRMED_FRAUD",
                    "notes": "Confirmed account compromise",
                },
                headers=admin_headers,
            )
            assert fb_fraud.status_code == 200
            assert fb_fraud.json()["profile_updated"] is False
            assert fb_fraud.json()["trusted_tx_count"] == 1

            # 7. Dashboard summary, analytics, history filter, dry-run predict & 404 edge cases
            dash = client.get("/api/dashboard/summary")
            assert dash.status_code == 200
            assert dash.json()["total_transactions"] >= 2

            ana = client.get("/api/dashboard/analytics")
            assert ana.status_code == 200
            assert "risk_distribution" in ana.json()

            dry = client.post(
                "/api/predict",
                json={
                    "customer_id": "CUST_001",
                    "receiver_id": "RCV_001_1",
                    "amount": 900.0,
                    "transaction_type": "P2P",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert dry.status_code == 200
            assert dry.json()["dry_run"] is True

            hist_res = client.get(f"/api/transactions?search={tx_uid}")
            assert hist_res.status_code == 200
            assert hist_res.json()["total"] == 1

            not_found = client.get("/api/transactions/DOES_NOT_EXIST_999")
            assert not_found.status_code == 404

            empty_str = client.post(
                "/api/transactions",
                json={
                    "customer_id": "   ",
                    "receiver_id": "RCV_1",
                    "amount": 100.0,
                    "transaction_type": "P2P",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert empty_str.status_code == 422

            # Missing required fields -> 422
            missing_field = client.post(
                "/api/transactions",
                json={"customer_id": "CUST_001", "amount": 500.0},
            )
            assert missing_field.status_code == 422

            # Invalid transaction_type -> 422
            bad_type = client.post(
                "/api/transactions",
                json={
                    "customer_id": "CUST_001",
                    "receiver_id": "RCV_1",
                    "amount": 500.0,
                    "transaction_type": "INVALID_TYPE",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert bad_type.status_code == 422

            # Non-UTC offset timestamp normalization (+05:30 -> UTC)
            tz_res = client.post(
                "/api/transactions",
                json={
                    "customer_id": unseen_id,
                    "receiver_id": "MERCH_ALPHA",
                    "amount": 1150.0,
                    "transaction_type": "p2p",
                    "timestamp": "2026-12-29T19:30:00+05:30",
                },
            )
            assert tz_res.status_code == 200
            assert tz_res.json()["transaction_type"] == "P2P"
            assert tz_res.json()["timestamp"].startswith("2026-12-29T14:00:00")

            # Audit log contains recorded events (authorized)
            logs = client.get("/api/audit-logs?limit=10", headers=analyst_headers)
            assert logs.status_code == 200
            event_types = {item["event_type"] for item in logs.json()["items"]}
            assert "FEEDBACK_RECORDED" in event_types
            assert "TRANSACTION_EVALUATED" in event_types

            # PaySim benchmark report endpoint when present
            if (settings.datasets_dir / "paysim_evaluation_report.json").exists():
                ps_res = client.get("/api/model/paysim")
                assert ps_res.status_code == 200
                assert ps_res.json()["dataset_name"] == "paysim"

            # Phase 5 scientific validation report endpoint when present
            if (settings.datasets_dir / "phase5_validation_report.json").exists():
                p5_res = client.get("/api/research/phase5")
                assert p5_res.status_code == 200
                p5_body = p5_res.json()
                assert "data_leakage_audit" in p5_body
                assert "synthetic_longitudinal_benchmark" in p5_body
                assert len(p5_body["synthetic_longitudinal_benchmark"]["ablation_study"]) == 5

            # Phase 6 statistical validation report endpoint when present
            if (settings.datasets_dir / "phase6_validation_report.json").exists():
                p6_res = client.get("/api/research/phase6")
                assert p6_res.status_code == 200
                p6_body = p6_res.json()
                assert "bootstrap_confidence_intervals" in p6_body
                assert "statistical_comparisons" in p6_body
                assert "feature_availability_audit" in p6_body
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_phase5_scientific_validation_helpers():
    from app.research.phase5_validation import (
        PAYSIM_HARDENED_FEATURES,
        _calibration_and_brier,
        _evaluate_synthetic_longitudinal_benchmark,
        _sampled_pr_curve,
    )
    import numpy as np

    # Typo fix verification: both spellings excluded
    assert "newbalanceOrig" in PAYSIM_EXCLUDED_LEAKAGE_COLUMNS
    assert "newbalanceDest" in PAYSIM_EXCLUDED_LEAKAGE_COLUMNS
    assert "isFlaggedFraud" in PAYSIM_EXCLUDED_LEAKAGE_COLUMNS
    assert "amount_to_oldbalance_org_ratio" not in PAYSIM_HARDENED_FEATURES

    # PR curve & calibration helpers
    y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
    y_prob = np.array([0.05, 0.12, 0.25, 0.85, 0.91, 0.18, 0.65, 0.30, 0.78, 0.10])
    curve = _sampled_pr_curve(y_true, y_prob, num_points=11)
    assert len(curve) == 11
    cal = _calibration_and_brier(y_true, y_prob, n_bins=5)
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert 0.0 <= cal["ece"] <= 1.0

    # Controlled longitudinal synthetic ablation & stability run on real synthetic dataset
    synth_path = settings.datasets_dir / "synthetic_upi_transactions.csv"
    if synth_path.exists():
        sb = _evaluate_synthetic_longitudinal_benchmark(synth_path, seed=42)
        assert len(sb["ablation_study"]) == 5
        assert sb["three_way_and_uncertainty"]["uncertainty_error_audit"]["total_binary_errors"] >= 0


def test_phase6_statistical_validation_helpers():
    from app.research.phase6_validation import (
        _bootstrap_metric_ci,
        _feature_availability_audit,
        _mcnemar_and_paired_bootstrap,
        _validation_threshold_tradeoff_sweep,
    )
    import numpy as np

    y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 1] * 3)
    pa = np.array([0.1, 0.2, 0.6, 0.1, 0.4, 0.8, 0.1, 0.7, 0.2, 0.9] * 3)
    pb = np.array([0.05, 0.1, 0.15, 0.05, 0.7, 0.95, 0.08, 0.9, 0.1, 0.95] * 3)

    ci = _bootstrap_metric_ci(y, pb, n_boot=50, seed=42)
    assert 0.0 <= ci["pr_auc"]["ci_95_low"] <= ci["pr_auc"]["mean"] <= ci["pr_auc"]["ci_95_high"] <= 1.0

    cmp_res = _mcnemar_and_paired_bootstrap("A", "B", y, pa, pb, n_boot=50, seed=42)
    assert 0.0 <= cmp_res["mcnemar_exact_p_value"] <= 1.0

    sweep = _validation_threshold_tradeoff_sweep(
        y_val=y,
        primary_probs_val=pb,
        per_model_probs_val={"rf": pb, "lr": pa},
        anom_val=np.zeros_like(pb),
        history_counts_val=np.full(len(y), 10),
    )
    assert len(sweep) == 6
    assert all("verification_workload_pct" in row for row in sweep)

    avail = _feature_availability_audit()
    blocked = [r for r in avail if r["leakage_risk"] == "BLOCKED_AT_LOAD"]
    assert any(r["feature"] == "newbalanceOrig" for r in blocked)
