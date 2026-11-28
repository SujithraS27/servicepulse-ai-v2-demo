import React, { useEffect, useState } from "react";
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { api } from "../api/client";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";

interface ChurnIntelData {
  note: string;
  risk_tiers: { tier: string; count: number }[];
  risk_histogram: { bin: string; count: number }[];
  monthly_trends: { month: string; observed_skip_rate: number; predicted_risk: number }[];
  top_risk_drivers: { feature: string; label: string; importance: number }[];
  calibration_context: {
    primary_model: string;
    calibrator_selected: string;
    threshold_val_f1: number;
    test_5seed_metrics: Record<string, { mean: number; std: number }>;
  };
  high_risk_cohorts: {
    dealership_id: number;
    dealership_name: string;
    warranty_status: string;
    customers: number;
    high_risk_count: number;
    mean_churn_prob: number;
  }[];
}

export const ChurnIntelligencePage: React.FC = () => {
  const [data, setData] = useState<ChurnIntelData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    api.get<ChurnIntelData>("/churn-intelligence").then(setData).catch((e) => setError(e instanceof Error ? e.message : "Error"));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading churn intelligence..." />;

  const tm = data.calibration_context.test_5seed_metrics;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Churn Intelligence</h1>
          <p className="text-sm text-slate-400">{data.note}</p>
        </div>
        <div className="flex gap-2">
          <Badge variant="cyan">Calibrator: {data.calibration_context.calibrator_selected}</Badge>
          <Badge variant="teal">Val-F1 Thr: {data.calibration_context.threshold_val_f1.toFixed(2)}</Badge>
        </div>
      </div>

      {/* Tier Summary & Calibration Context */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        {data.risk_tiers.map((t) => (
          <Card key={t.tier} className="p-4">
            <p className="text-xs uppercase text-slate-400">{t.tier} Risk Tier</p>
            <p className="mt-1 text-2xl font-semibold text-slate-50">{t.count.toLocaleString()}</p>
          </Card>
        ))}
        <Card className="p-4">
          <p className="text-xs uppercase text-slate-400">CatBoost 5-Seed Test</p>
          <p className="mt-1 text-sm text-cyan-300 font-mono">
            ROC-AUC {tm.roc_auc_59?.mean.toFixed(4)} · PR-AUC {tm.pr_auc_59?.mean.toFixed(4)}
          </p>
          <p className="text-xs text-slate-400 mt-1">Cal Brier {tm.cal_brier_59?.mean.toFixed(4)} · ECE {tm.ece_59?.mean.toFixed(4)}</p>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Top Global Churn Risk Drivers (CatBoost)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[...data.top_risk_drivers].reverse()} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="label" type="category" stroke="#94a3b8" fontSize={10} width={175} interval={0} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="importance" fill="#22d3ee" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Monthly Risk Trend (Observed vs. Predicted)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.monthly_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[0.5, 0.85]} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Line type="monotone" dataKey="observed_skip_rate" name="Observed Skip" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="predicted_risk" name="Predicted Risk" stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* High-Risk Cohorts Table */}
      <Card className="overflow-hidden">
        <div className="px-5 py-3 border-b border-navy-600/70">
          <h2 className="text-sm font-semibold text-slate-200">Dealership × Warranty Risk Cohorts</h2>
        </div>
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="High Risk Cohorts">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-navy-600 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Dealership</th>
                <th className="px-4 py-2.5">Warranty Status</th>
                <th className="px-4 py-2.5 text-right">Customers</th>
                <th className="px-4 py-2.5 text-right">High-Risk Count</th>
                <th className="px-4 py-2.5 text-right">Mean P(skip)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-navy-700/60">
              {data.high_risk_cohorts.map((c, idx) => (
                <tr key={idx} className="hover:bg-navy-800/50">
                  <td className="px-4 py-2 text-slate-200">{c.dealership_name}</td>
                  <td className="px-4 py-2">
                    <Badge variant={c.warranty_status === "Active Warranty" ? "teal" : "medium"}>{c.warranty_status}</Badge>
                  </td>
                  <td className="px-4 py-2 text-right font-mono text-slate-300">{c.customers.toLocaleString()}</td>
                  <td className="px-4 py-2 text-right font-mono text-rose-300">{c.high_risk_count.toLocaleString()}</td>
                  <td className="px-4 py-2 text-right font-mono text-cyan-300">{(c.mean_churn_prob * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};
