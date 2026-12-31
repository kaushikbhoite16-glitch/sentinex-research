import React from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Tooltip,
  Legend,
  Filler,
} from "chart.js";
import { Bar, Doughnut, Line } from "react-chartjs-2";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Tooltip,
  Legend,
  Filler
);

const commonOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      labels: { color: "#94a3b8", font: { size: 11 } },
    },
  },
  scales: {
    x: {
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.14)" },
    },
    y: {
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.14)" },
    },
  },
};

export function TransactionTrendChart({ trends }) {
  const labels = trends.map((t) => t.date.slice(5));
  const data = {
    labels,
    datasets: [
      {
        label: "Low Risk",
        data: trends.map((t) => t.low_risk),
        borderColor: "#10b981",
        backgroundColor: "rgba(16, 185, 129, 0.16)",
        fill: true,
        tension: 0.3,
      },
      {
        label: "Verification Required",
        data: trends.map((t) => t.verification_required),
        borderColor: "#f59e0b",
        backgroundColor: "rgba(245, 158, 11, 0.12)",
        fill: true,
        tension: 0.3,
      },
      {
        label: "High Risk",
        data: trends.map((t) => t.high_risk),
        borderColor: "#ef4444",
        backgroundColor: "rgba(239, 68, 68, 0.16)",
        fill: true,
        tension: 0.3,
      },
    ],
  };

  return (
    <div className="chart-box">
      <Line data={data} options={commonOptions} />
    </div>
  );
}

export function RiskDistributionDoughnut({ distribution }) {
  const data = {
    labels: ["LOW RISK", "VERIFICATION REQUIRED", "HIGH RISK"],
    datasets: [
      {
        data: [
          distribution["LOW RISK"] || 0,
          distribution["VERIFICATION REQUIRED"] || 0,
          distribution["HIGH RISK"] || 0,
        ],
        backgroundColor: [
          "rgba(16, 185, 129, 0.85)",
          "rgba(245, 158, 11, 0.85)",
          "rgba(239, 68, 68, 0.85)",
        ],
        borderColor: ["#10b981", "#f59e0b", "#ef4444"],
        borderWidth: 1,
      },
    ],
  };

  return (
    <div className="chart-box">
      <Doughnut
        data={data}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: {
              position: "bottom",
              labels: { color: "#cbd5e1", font: { size: 12 }, padding: 14 },
            },
          },
        }}
      />
    </div>
  );
}

export function AnomalyHistogramChart({ histogram }) {
  const data = {
    labels: histogram.map((h) => h.range),
    datasets: [
      {
        label: "Transactions",
        data: histogram.map((h) => h.count),
        backgroundColor: [
          "rgba(16, 185, 129, 0.7)",
          "rgba(59, 130, 246, 0.7)",
          "rgba(245, 158, 11, 0.7)",
          "rgba(249, 115, 22, 0.75)",
          "rgba(239, 68, 68, 0.8)",
        ],
        borderRadius: 6,
      },
    ],
  };
  return (
    <div className="chart-box">
      <Bar data={data} options={commonOptions} />
    </div>
  );
}

export function FeatureImportanceChart({ items }) {
  const top = items.slice(0, 10);
  const data = {
    labels: top.map((i) => i.label || i.feature),
    datasets: [
      {
        label: "Normalized Importance",
        data: top.map((i) => i.importance),
        backgroundColor: "rgba(59, 130, 246, 0.78)",
        borderRadius: 5,
      },
    ],
  };
  return (
    <div className="chart-box">
      <Bar
        data={data}
        options={{
          ...commonOptions,
          indexAxis: "y",
        }}
      />
    </div>
  );
}

export function ExperimentComparisonChart({ experiments }) {
  const data = {
    labels: experiments.map((e) => e.experiment_id),
    datasets: [
      {
        label: "Precision",
        data: experiments.map((e) => e.precision),
        backgroundColor: "rgba(59, 130, 246, 0.8)",
      },
      {
        label: "Recall / Auto",
        data: experiments.map((e) => e.recall),
        backgroundColor: "rgba(16, 185, 129, 0.8)",
      },
      {
        label: "PR-AUC",
        data: experiments.map((e) => e.pr_auc),
        backgroundColor: "rgba(245, 158, 11, 0.8)",
      },
      {
        label: "Catch Rate (w/ Verify)",
        data: experiments.map((e) => e.catch_rate_with_verification),
        backgroundColor: "rgba(168, 85, 247, 0.8)",
      },
    ],
  };
  return (
    <div className="chart-box">
      <Bar data={data} options={commonOptions} />
    </div>
  );
}

export function PrecisionRecallCurveChart({ models }) {
  const colors = ["#60a5fa", "#10b981", "#f59e0b", "#f87171"];
  const validModels = (models || []).filter((m) => Array.isArray(m.pr_curve) && m.pr_curve.length > 0);
  const labels = validModels[0]?.pr_curve.map((pt) => pt.recall.toFixed(2)) || [];
  const data = {
    labels,
    datasets: validModels.map((m, idx) => ({
      label: `${m.model} (PR-AUC ${m.test?.pr_auc})`,
      data: m.pr_curve.map((pt) => pt.precision),
      borderColor: colors[idx % colors.length],
      backgroundColor: "transparent",
      borderWidth: 2,
      pointRadius: 1.5,
      tension: 0.25,
    })),
  };
  return (
    <div className="chart-box">
      <Line
        data={data}
        options={{
          ...commonOptions,
          scales: {
            x: {
              ...commonOptions.scales.x,
              title: { display: true, text: "Recall", color: "#94a3b8", font: { size: 11 } },
            },
            y: {
              ...commonOptions.scales.y,
              min: 0,
              max: 1.02,
              title: { display: true, text: "Precision", color: "#94a3b8", font: { size: 11 } },
            },
          },
        }}
      />
    </div>
  );
}

export function CalibrationCurveChart({ series }) {
  const valid = (series || []).filter((s) => s.points && s.points.length > 0);
  const labels = ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"];
  const colors = ["#34d399", "#60a5fa", "#f59e0b"];
  const datasets = [
    {
      label: "Ideal Calibration",
      data: labels.map((v) => ({ x: Number(v), y: Number(v) })),
      borderColor: "rgba(148, 163, 184, 0.5)",
      borderDash: [5, 5],
      pointRadius: 0,
      fill: false,
    },
    ...valid.map((s, idx) => ({
      label: `${s.label} (Brier ${s.brier})`,
      data: s.points.map((p) => ({ x: p.mean_pred, y: p.fraction_pos })),
      borderColor: colors[idx % colors.length],
      backgroundColor: colors[idx % colors.length],
      borderWidth: 2,
      pointRadius: 3.5,
      tension: 0.15,
    })),
  ];

  return (
    <div className="chart-box">
      <Line
        data={{ datasets }}
        options={{
          ...commonOptions,
          scales: {
            x: {
              type: "linear",
              min: 0,
              max: 1,
              ticks: { color: "#94a3b8", font: { size: 11 } },
              grid: { color: "rgba(148, 163, 184, 0.08)" },
              title: { display: true, text: "Mean Predicted Fraud Probability", color: "#94a3b8", font: { size: 11 } },
            },
            y: {
              min: 0,
              max: 1.02,
              ticks: { color: "#94a3b8", font: { size: 11 } },
              grid: { color: "rgba(148, 163, 184, 0.08)" },
              title: { display: true, text: "Empirical Fraud Rate", color: "#94a3b8", font: { size: 11 } },
            },
          },
        }}
      />
    </div>
  );
}

export function AblationBarChart({ rows }) {
  const data = {
    labels: (rows || []).map((r) => r.model_id),
    datasets: [
      {
        label: "Auto Precision",
        data: (rows || []).map((r) => r.precision),
        backgroundColor: "rgba(59, 130, 246, 0.8)",
      },
      {
        label: "F1-Score",
        data: (rows || []).map((r) => r.f1_score),
        backgroundColor: "rgba(16, 185, 129, 0.8)",
      },
      {
        label: "PR-AUC",
        data: (rows || []).map((r) => r.pr_auc),
        backgroundColor: "rgba(245, 158, 11, 0.8)",
      },
      {
        label: "Catch Rate (w/ Verify)",
        data: (rows || []).map((r) => r.catch_rate_with_verify),
        backgroundColor: "rgba(168, 85, 247, 0.8)",
      },
      {
        label: "Legit-Shift FPR",
        data: (rows || []).map((r) => r.legit_shift_fpr),
        backgroundColor: "rgba(239, 68, 68, 0.8)",
      },
    ],
  };
  return (
    <div className="chart-box">
      <Bar data={data} options={commonOptions} />
    </div>
  );
}

export function ThresholdTradeoffChart({ rows }) {
  const sorted = [...(rows || [])].sort((a, b) => a.verification_workload_pct - b.verification_workload_pct);
  const data = {
    labels: sorted.map((r) => `${r.verification_workload_pct}%`),
    datasets: [
      {
        label: "Combined Catch Rate",
        data: sorted.map((r) => r.combined_catch_rate),
        borderColor: "#10b981",
        backgroundColor: "#10b981",
        tension: 0.2,
      },
      {
        label: "Auto Fraud Recall",
        data: sorted.map((r) => r.auto_fraud_recall),
        borderColor: "#3b82f6",
        backgroundColor: "#3b82f6",
        tension: 0.2,
      },
      {
        label: "Auto Precision",
        data: sorted.map((r) => r.auto_precision),
        borderColor: "#f59e0b",
        backgroundColor: "#f59e0b",
        tension: 0.2,
      },
    ],
  };
  return (
    <div className="chart-box">
      <Line
        data={data}
        options={{
          ...commonOptions,
          scales: {
            x: {
              ...commonOptions.scales.x,
              title: { display: true, text: "Verification Workload (%)", color: "#94a3b8", font: { size: 11 } },
            },
            y: {
              ...commonOptions.scales.y,
              min: 0,
              max: 1.05,
            },
          },
        }}
      />
    </div>
  );
}

export function PrevalenceShiftChart({ rows }) {
  const data = {
    labels: (rows || []).map((r) => `${r.prevalence_pct}%`),
    datasets: [
      {
        label: "ROC-AUC",
        data: (rows || []).map((r) => r.roc_auc),
        borderColor: "#60a5fa",
        tension: 0.2,
      },
      {
        label: "PR-AUC",
        data: (rows || []).map((r) => r.pr_auc),
        borderColor: "#f59e0b",
        tension: 0.2,
      },
      {
        label: "3-Way Auto Precision",
        data: (rows || []).map((r) => r.three_way_auto_precision),
        borderColor: "#10b981",
        tension: 0.2,
      },
      {
        label: "3-Way Catch Rate",
        data: (rows || []).map((r) => r.three_way_catch_rate),
        borderColor: "#a855f7",
        tension: 0.2,
      },
    ],
  };
  return (
    <div className="chart-box">
      <Line
        data={data}
        options={{
          ...commonOptions,
          scales: {
            x: {
              ...commonOptions.scales.x,
              title: { display: true, text: "Simulated Fraud Prevalence (%)", color: "#94a3b8", font: { size: 11 } },
            },
            y: {
              ...commonOptions.scales.y,
              min: 0,
              max: 1.05,
            },
          },
        }}
      />
    </div>
  );
}
