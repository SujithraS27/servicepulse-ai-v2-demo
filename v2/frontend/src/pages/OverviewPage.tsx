import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { Users, AlertTriangle, DollarSign, TrendingUp, CheckCircle, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { Card, ErrorState, LoadingState, StatCard } from "../components/ui";

interface OverviewData {
  kpis: {
    total_customers: number;
    high_risk_customers: number;
    predicted_revenue_at_risk: number;
    potential_recoverable_revenue: number;
    simulated_won_back_customers: number;
    service_completion_rate: number;
  };
  churn_risk_distribution: { bin: string; count: number }[];
  monthly_churn_trends: { month: string; windows: number; observed_skip_rate: number; predicted_risk: number }[];
  service_category_leakage: { category: string; label: string; gap_customers: number; gap_share: number }[];
  retention_funnel: { stage: string; count: number }[];
  scaled_1000_funnel?: { stage: string; actual_count: number; scaled_per_1000: number }[];
  scaled_1000_label?: string;
  recovery_by_action: { action: string; label: string; customers: number; total_sim_net_value: number }[];
  segment_distribution: { segment: string; count: number; share: number }[];
  simulated_disclaimer: string;
}

const SEG_COLORS = ["#22d3ee", "#2dd4bf", "#64748b", "#f59e0b"];

export const OverviewPage: React.FC = () => {
  const [data, setData] = useState<OverviewData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    api
      .get<OverviewData>("/overview")
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load overview"));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading executive overview..." />;

  const { kpis } = data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Executive Overview</h1>
          <p className="text-sm text-slate-400">{data.simulated_disclaimer}</p>
        </div>
      </div>

      {/* 6 KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
        <StatCard label="Total Customers" value={kpis.total_customers.toLocaleString()} icon={<Users className="h-4 w-4" />} />
        <StatCard
          label="High-Risk Customers"
          value={kpis.high_risk_customers.toLocaleString()}
          sublabel={`${((kpis.high_risk_customers / Math.max(1, kpis.total_customers)) * 100).toFixed(1)}% of base`}
          icon={<AlertTriangle className="h-4 w-4 text-rose-400" />}
        />
        <StatCard
          label="Revenue at Risk"
          value={`$${Math.round(kpis.predicted_revenue_at_risk).toLocaleString()}`}
          sublabel="Risk-weighted invoice"
          icon={<DollarSign className="h-4 w-4 text-amber-400" />}
          simulated
        />
        <StatCard
          label="Recoverable Net Value"
          value={`$${Math.round(kpis.potential_recoverable_revenue).toLocaleString()}`}
          sublabel="Override-3 uplift policy"
          icon={<TrendingUp className="h-4 w-4 text-cyan-400" />}
          simulated
        />
        <StatCard
          label="Sim. Won-Back"
          value={kpis.simulated_won_back_customers.toLocaleString()}
          sublabel="Incremental completions"
          icon={<Sparkles className="h-4 w-4 text-teal-400" />}
          simulated
        />
        <StatCard
          label="Service Completion"
          value={`${(kpis.service_completion_rate * 100).toFixed(1)}%`}
          sublabel="Observed mature windows"
          icon={<CheckCircle className="h-4 w-4 text-emerald-400" />}
        />
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Churn-Risk Distribution (Calibrated P(skip))</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.churn_risk_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bin" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="count" fill="#06b6d4" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Monthly Churn Trends (Observed vs. Predicted)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.monthly_churn_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[0.5, 0.85]} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Line type="monotone" dataKey="observed_skip_rate" name="Observed Skip Rate" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="predicted_risk" name="Predicted Risk" stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-1">Customers with a 180-Day Gap Flag, by Category</h2>
          <p className="text-xs text-slate-400 mb-3">
            This chart counts customers with a binary 180-day gap flag by service category. Wallet Gap uses category-specific due intervals and therefore reports a different measure.
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.service_category_leakage} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="label" type="category" stroke="#94a3b8" fontSize={11} width={115} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="gap_customers" name="Customers w/ Gap" fill="#2dd4bf" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Simulated Recovery by Recommended Action</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.recovery_by_action} margin={{ bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} interval={0} angle={-12} textAnchor="end" />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="total_sim_net_value" name="Sim. Net Value ($)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Retention Funnel (Simulated Policy Flow)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.retention_funnel} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="stage" type="category" stroke="#94a3b8" fontSize={11} width={170} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="count" fill="#0891b2" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Customer Uplift Segment Distribution (Simulated)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data.segment_distribution} dataKey="count" nameKey="segment" cx="50%" cy="50%" outerRadius={85} label>
                  {data.segment_distribution.map((_, idx) => (
                    <Cell key={idx} fill={SEG_COLORS[idx % SEG_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-1">
            {data.scaled_1000_label ?? "Illustrative Population Breakdown (Scaled from 25,000 Customers)"}
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Separate population measures scaled per 1,000 customers — not sequential conversion stages (actual counts in parentheses).
          </p>
          <div className="space-y-2.5">
            {(data.scaled_1000_funnel ?? []).map((f) => {
              const pct = Math.max(4, Math.round((f.scaled_per_1000 / 1000) * 100));
              return (
                <div key={f.stage} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-200">{f.stage}</span>
                    <span className="font-mono text-cyan-300">
                      {f.scaled_per_1000.toLocaleString()} / 1,000{" "}
                      <span className="text-slate-400">({f.actual_count.toLocaleString()} actual)</span>
                    </span>
                  </div>
                  <div className="h-2 w-full rounded bg-navy-950">
                    <div className="h-2 rounded bg-gradient-to-r from-cyan-500 to-teal-400" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
      </div>
    </div>
  );
};
