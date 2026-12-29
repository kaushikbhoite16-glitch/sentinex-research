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
      labels: { color: "#cbd5e1", font: { size: 11 } },
    },
  },
  scales: {
    x: {
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.08)" },
    },
    y: {
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.08)" },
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
