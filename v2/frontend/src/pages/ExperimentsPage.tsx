import React, { useEffect, useState } from "react";
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { api } from "../api/client";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";

interface ExperimentsData {
  simulated_label: string;
  policies: {
    policy: string;
    eligible_windows: number;
    targeted_non_reminder: number;
    incremental_completions: number;
    gross_incremental_revenue: number;
    discount_cost: number;
    contact_cost: number;
    net_contribution: number;
    roi: number;
  }[];
  qini_summary: Record<string, { auqc_booked: { mean: number; std: number }; overall_gain_booked: { mean: number; std: number } }>;
  pred_vs_true_summary: Record<string, { pearson_r: { mean: number; std: number }; top_decile_true_uplift: { mean: number } }>;
  seed42_qini_curves: Record<string, { fractions: number[]; qini_values: number[]; random_values: number[] }>;
  xlearner_comparison?: {
    five_seed_summary?: Record<string, Record<string, { auqc_booked: { mean: number; std: number }; pearson_r: { mean: number; std: number }; top_decile_true_uplift: { mean: number; std: number } }>>;
    seed42_segment_agreement_pct?: number;
    seed42_uplift_targeted_replay?: {
      t_learner: { gt_inc_net_contribution: number; gt_inc_completed_services: number };
      x_learner: { gt_inc_net_contribution: number; gt_inc_completed_services: number };
    };
  };
}

interface ClosedLoopData {
  available?: boolean;
  disclosure: string;
  config?: {
    epsilon: number;
    holdout_rate: number;
    max_pr_auc_drop: number;
    max_brier_increase: number;
    min_val_rows: number;
    min_eff_sample_per_arm: number;
    seeds: number[];
  };
  aggregate?: {
    cumulative_incremental_completions_mean: number;
    cumulative_incremental_completions_std: number;
    cumulative_exploration_cost_mean: number;
    cumulative_exploration_cost_std: number;
    cumulative_incremental_net_value_mean: number;
    cumulative_incremental_net_value_std: number;
    total_promotions_across_seeds: number;
  };
  monthly_summary?: {
    month: string;
    policy_completion_rate_mean: number;
    holdout_completion_rate_mean: number;
    lift_mean: number;
    incremental_completions_mean: number;
    exploration_cost_mean: number;
    incremental_net_value_mean: number;
    promotions_across_seeds: number;
    representative_reason: string;
    challenger_val_pr_auc_mean: number;
    challenger_val_brier_mean: number;
    matured_feedback_mean: number;
  }[];
}

const POLICY_LABELS: Record<string, string> = {
  blanket_reminder: "Blanket Reminders",
  blanket_discount: "Blanket Discounts",
  risk_targeted: "Risk-Targeted (V2 >=0.65)",
  risk_targeted_v1_tiered: "Risk-Targeted (V1 Tiered)",
  uplift_targeted: "Uplift-Targeted (V2)",
};

function formatGateReason(raw: string): string {
  if (!raw || raw === "all_gates_passed") return "All promotion checks passed";
  const parts = raw.split(";").map((s) => s.trim()).filter(Boolean);
  const labels: string[] = [];
  for (const p of parts) {
    if (p.startsWith("insufficient_effective_sample_size")) labels.push("insufficient effective sample size");
    else if (p.startsWith("pr_auc_regression")) labels.push("challenger failed PR-AUC check");
    else if (p.startsWith("brier_regression")) labels.push("challenger failed calibration check");
    else if (p.startsWith("val_rows_below_min")) labels.push("insufficient validation rows");
    else if (p.startsWith("data_quality_failed")) labels.push("data quality check failed");
    else labels.push(p);
  }
  return `Blocked: ${labels.join("; ")}`;
}

export const ExperimentsPage: React.FC = () => {
  const [data, setData] = useState<ExperimentsData | null>(null);
  const [closedLoop, setClosedLoop] = useState<ClosedLoopData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    api.get<ExperimentsData>("/experiments").then(setData).catch((e) => setError(e instanceof Error ? e.message : "Error"));
    api.get<ClosedLoopData>("/closed-loop").then(setClosedLoop).catch(() => setClosedLoop(null));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading simulated policy-replay analytics..." />;

  const upliftDecileData = Object.entries(data.pred_vs_true_summary).map(([arm, stats]) => {
    const s = stats as Record<string, { mean: number }>;
    return {
      arm: arm.replace(/_/g, " "),
      top_decile: Number(((s.top_decile_true_uplift?.mean ?? 0) * 100).toFixed(2)),
      top_quintile: Number(((s.top_quintile_true_uplift?.mean ?? 0) * 100).toFixed(2)),
      bottom_quintile: Number(((s.bottom_quintile_true_uplift?.mean ?? 0) * 100).toFixed(2)),
    };
  });

  const qiniFractions = data.seed42_qini_curves?.discount?.fractions ?? [];
  const qiniChartData = qiniFractions.map((frac, idx) => ({
    pct: `${Math.round(frac * 100)}%`,
    discount: Number((data.seed42_qini_curves?.discount?.qini_values?.[idx] ?? 0).toFixed(1)),
    proof_flex_slot: Number((data.seed42_qini_curves?.proof_flex_slot?.qini_values?.[idx] ?? 0).toFixed(1)),
    advisor_call: Number((data.seed42_qini_curves?.advisor_call?.qini_values?.[idx] ?? 0).toFixed(1)),
    random_discount: Number((data.seed42_qini_curves?.discount?.random_values?.[idx] ?? 0).toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Experiment Analytics — 5-Policy Replay</h1>
          <p className="text-sm text-amber-300">{data.simulated_label}</p>
        </div>
        <Badge variant="cyan">5-Seed Mean Test Replay</Badge>
      </div>

      <Card className="overflow-hidden">
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="5-Policy Replay Comparison">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-navy-600 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Policy</th>
                <th className="px-3 py-3 text-right">Targeted</th>
                <th className="px-3 py-3 text-right">Inc. Completions</th>
                <th className="px-3 py-3 text-right">Gross Inc. Rev</th>
                <th className="px-3 py-3 text-right">Discount Cost</th>
                <th className="px-3 py-3 text-right">Contact Cost</th>
                <th className="px-3 py-3 text-right">Net Contribution</th>
                <th className="px-4 py-3 text-right">ROI</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-navy-700/60">
              {data.policies.map((p) => (
                <tr key={p.policy} className="hover:bg-navy-800/50">
                  <td className="px-4 py-2.5 font-medium text-slate-100">{POLICY_LABELS[p.policy] ?? p.policy}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-300">{p.targeted_non_reminder.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-emerald-300">+{p.incremental_completions.toFixed(1)}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-200">${p.gross_incremental_revenue.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-amber-300">${p.discount_cost.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-amber-300">${p.contact_cost.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono font-semibold text-cyan-300">
                    ${p.net_contribution.toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-teal-300">{(p.roi * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Net Contribution by Policy (Simulated $)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.policies.map((p) => ({ ...p, label: POLICY_LABELS[p.policy] ?? p.policy }))}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} interval={0} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Bar dataKey="net_contribution" name="Sim. Net Contribution ($)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">True Synthetic Uplift by Predicted Rank (5-Seed Mean, pp)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={upliftDecileData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="arm" stroke="#94a3b8" fontSize={11} interval={0} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Bar dataKey="top_decile" name="Top 10% True Uplift (pp)" fill="#22d3ee" />
                <Bar dataKey="top_quintile" name="Top 20% True Uplift (pp)" fill="#2dd4bf" />
                <Bar dataKey="bottom_quintile" name="Bottom 20% True Uplift (pp)" fill="#f59e0b" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {qiniChartData.length > 0 && (
        <Card className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <h2 className="text-sm font-semibold text-slate-200">
              Qini Uplift Curves (Seed 42 Test — Incremental Bookings vs. Random Targeting)
            </h2>
            <div className="flex flex-wrap gap-2 text-xs font-mono">
              <Badge variant="cyan">Discount AUQC: {(data.qini_summary?.discount?.auqc_booked?.mean ?? 0).toFixed(2)}</Badge>
              <Badge variant="teal">Proof+Slot AUQC: {(data.qini_summary?.proof_flex_slot?.auqc_booked?.mean ?? 0).toFixed(2)}</Badge>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={qiniChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="pct" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Line type="monotone" dataKey="discount" name="Discount ($25)" stroke="#22d3ee" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="proof_flex_slot" name="Proof + Flexible Slot" stroke="#2dd4bf" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="advisor_call" name="Advisor Call" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="random_discount" name="Random (Discount)" stroke="#64748b" strokeDasharray="4 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}

      {data.xlearner_comparison?.five_seed_summary && (
        <Card className="p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-200">
                Uplift Challenger Comparison: 5-Arm T-Learner vs. X-Learner (5-Seed Test Mean ± SD)
              </h2>
              <p className="text-xs text-amber-300 mt-0.5">
                Warning: Uplift estimates and segment assignments are simulation-based and are not validated causal effects.
              </p>
            </div>
            {data.xlearner_comparison.seed42_segment_agreement_pct !== undefined && (
              <Badge variant="teal">
                Seed 42 Segment Agreement: {data.xlearner_comparison.seed42_segment_agreement_pct}%
              </Badge>
            )}
          </div>
          <div className="rounded bg-navy-950/70 border border-navy-700/60 p-3 text-xs text-slate-300 space-y-1">
            <div>
              • <strong>Proof + Flexible Slot</strong> shows weak / near-zero Qini AUQC in both models (T-Learner: <span className="font-mono">-3.00 ± 9.39</span>; X-Learner: <span className="font-mono">-0.60 ± 4.77</span>).
            </div>
            <div>
              • <strong>Advisor Call</strong> diverges between estimators (X-Learner: <span className="font-mono text-cyan-300">+7.64 ± 4.59</span> AUQC vs. T-Learner: <span className="font-mono text-amber-300">-4.07 ± 2.95</span> AUQC), reflecting high variance on negative-mean arms.
            </div>
            {data.xlearner_comparison.seed42_uplift_targeted_replay && (
              <div>
                • <strong>Seed 42 Policy Replay Net Contribution</strong>: T-Learner <span className="font-mono">${data.xlearner_comparison.seed42_uplift_targeted_replay.t_learner.gt_inc_net_contribution.toLocaleString()}</span> vs. X-Learner <span className="font-mono">${data.xlearner_comparison.seed42_uplift_targeted_replay.x_learner.gt_inc_net_contribution.toLocaleString()}</span>. Although X-Learner has a higher simulated replay result in Seed 42, uplift estimates are simulation-based, show uncertainty, and share only 80.35% segment agreement; T-Learner remains the <strong>provisional primary model</strong> pending randomized real-world validation, not because it has proven superior.
              </div>
            )}
          </div>
          <div className="table-wrapper">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-navy-600 uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">Arm</th>
                  <th className="px-3 py-2 text-right">Qini AUQC</th>
                  <th className="px-3 py-2 text-right">Pearson r</th>
                  <th className="px-3 py-2 text-right">Top 10% True Uplift</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-700/60">
                {["t_learner", "x_learner"].flatMap((mName) =>
                  ["proof_flex_slot", "discount", "advisor_call"].map((arm) => {
                    const row = data.xlearner_comparison?.five_seed_summary?.[mName]?.[arm];
                    if (!row) return null;
                    return (
                      <tr key={`${mName}-${arm}`} className="hover:bg-navy-800/50">
                        <td className="px-3 py-2 font-medium text-slate-100">{mName}</td>
                        <td className="px-3 py-2 text-slate-300">{arm}</td>
                        <td className="px-3 py-2 text-right font-mono text-cyan-300">
                          {row.auqc_booked.mean.toFixed(2)} ± {row.auqc_booked.std.toFixed(2)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-slate-200">
                          {row.pearson_r.mean.toFixed(4)} ± {row.pearson_r.std.toFixed(4)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-teal-300">
                          {(row.top_decile_true_uplift.mean * 100).toFixed(2)} pp
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {closedLoop?.available && closedLoop.monthly_summary && closedLoop.aggregate && (
        <Card className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Closed-Loop Simulation (Score → Decide → Mature → Retrain)
              </h2>
              <p className="text-xs text-amber-300 mt-0.5">
                Simulated feedback cycle on synthetic data; outcomes are drawn from the simulator, not observed customers.
              </p>
            </div>
            <Badge variant="cyan">
              5-Seed Monthly Loop (ε={closedLoop.config?.epsilon ?? 0.05}, {Math.round((closedLoop.config?.holdout_rate ?? 0.1) * 100)}% Holdout)
            </Badge>
          </div>

          <p className="text-xs text-slate-300 leading-relaxed">
            The simulated feedback loop runs end to end, evaluates matured outcomes, blocks model updates that fail predefined quality or sample-size checks, and retains the incumbent model when promotion criteria are not met. The recommended policy remains above the holdout in all six displayed monthly cycles. February and March&apos;s positive lift occurred without any challenger model promotions.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-lg bg-navy-950/70 border border-navy-700/60 p-3">
              <div className="text-[11px] uppercase text-slate-400">Cumulative Inc. Completions</div>
              <div className="text-lg font-mono font-semibold text-teal-300 mt-1">
                +{closedLoop.aggregate.cumulative_incremental_completions_mean.toFixed(1)} ± {closedLoop.aggregate.cumulative_incremental_completions_std.toFixed(1)}
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/70 border border-navy-700/60 p-3">
              <div className="text-[11px] uppercase text-slate-400">Cumulative Exploration Cost</div>
              <div className="text-lg font-mono font-semibold text-amber-300 mt-1">
                ${closedLoop.aggregate.cumulative_exploration_cost_mean.toLocaleString(undefined, { maximumFractionDigits: 0 })} ± ${closedLoop.aggregate.cumulative_exploration_cost_std.toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/70 border border-navy-700/60 p-3">
              <div className="text-[11px] uppercase text-slate-400">Cumulative Inc. Net Value</div>
              <div className="text-lg font-mono font-semibold text-cyan-300 mt-1">
                ${closedLoop.aggregate.cumulative_incremental_net_value_mean.toLocaleString(undefined, { maximumFractionDigits: 0 })} ± ${closedLoop.aggregate.cumulative_incremental_net_value_std.toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                Positive on average across five simulation seeds, with wide variation.
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/70 border border-navy-700/60 p-3">
              <div className="text-[11px] uppercase text-slate-400">Promotion Gate Passes</div>
              <div className="text-lg font-mono font-semibold text-slate-100 mt-1">
                {closedLoop.aggregate.total_promotions_across_seeds} / {(closedLoop.config?.seeds?.length ?? 5) * closedLoop.monthly_summary.length} cycles
              </div>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={closedLoop.monthly_summary.map((m) => ({
                  month: m.month,
                  policy_pct: Number((m.policy_completion_rate_mean * 100).toFixed(2)),
                  holdout_pct: Number((m.holdout_completion_rate_mean * 100).toFixed(2)),
                }))}
                margin={{ left: 8, right: 16, top: 8, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="month" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                  domain={["auto", "auto"]}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", fontSize: 12 }}
                  formatter={(value: number) => `${value.toFixed(2)}%`}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="policy_pct" name="Policy Completion Rate (%)" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="holdout_pct" name="10% Holdout Baseline (%)" stroke="#94a3b8" strokeDasharray="4 4" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Monthly Closed-Loop Simulation Results">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-navy-600 uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Month</th>
                  <th className="px-3 py-2 text-right">Policy Rate</th>
                  <th className="px-3 py-2 text-right">Holdout Rate</th>
                  <th className="px-3 py-2 text-right">Lift (pp)</th>
                  <th className="px-3 py-2 text-right">Inc. Comp.</th>
                  <th className="px-3 py-2 text-right">Exp. Cost</th>
                  <th className="px-3 py-2 text-right">Matured Rows</th>
                  <th className="px-3 py-2 text-right">Promotions</th>
                  <th className="px-3 py-2">Gate Status / Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-700/60">
                {closedLoop.monthly_summary.map((m) => (
                  <tr key={m.month} className="hover:bg-navy-800/50">
                    <td className="px-3 py-2 font-mono text-slate-100">{m.month}</td>
                    <td className="px-3 py-2 text-right font-mono text-cyan-300">{(m.policy_completion_rate_mean * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-300">{(m.holdout_completion_rate_mean * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2 text-right font-mono text-teal-300">{(m.lift_mean * 100).toFixed(2)} pp</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-200">{m.incremental_completions_mean.toFixed(1)}</td>
                    <td className="px-3 py-2 text-right font-mono text-amber-300">${m.exploration_cost_mean.toFixed(0)}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-300">{m.matured_feedback_mean.toFixed(0)}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-200">{m.promotions_across_seeds}/5</td>
                    <td className="px-3 py-2 text-slate-300 text-xs" title={m.representative_reason}>
                      {formatGateReason(m.representative_reason)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded bg-navy-950/70 border border-navy-700/60 p-3 text-xs text-slate-300 space-y-1.5">
            <div className="font-semibold text-slate-200">Promotion Gate &amp; Guardrail Rules</div>
            <div>
              • Each monthly challenger is trained on an expanding window of matured outcomes only (<code className="text-cyan-300">due_date + 30d ≤ cycle_date</code>) and must pass all checks before replacing the active scorer: validation rows ≥ {(closedLoop.config?.min_val_rows ?? 2000).toLocaleString()}, effective sample size ≥ {closedLoop.config?.min_eff_sample_per_arm ?? 30} per arm, PR-AUC drop ≤ {closedLoop.config?.max_pr_auc_drop ?? 0.005}, and Brier increase ≤ {closedLoop.config?.max_brier_increase ?? 0.002}.
            </div>
            <div>
              • January–March had zero matured closed-loop outcomes, so promotion was blocked and the incumbent model was retained; exploration is strictly disabled on Sleeping Dogs, opted-out customers, and missing-consent channels.
            </div>
          </div>

          <div className="rounded bg-navy-950/70 border border-navy-700/60 p-3 text-xs text-slate-300 space-y-1.5">
            <div className="font-semibold text-slate-200">Comparing the Two Evaluation Setups (5-Policy Replay vs. Closed-Loop Simulation)</div>
            <div>
              • <strong>5-Policy Replay (+888.4 inc. completions, +$49.3K net contribution):</strong> Deterministic expected-probability evaluation on 100% of the 24,737 static test windows against a 100% Blanket Reminder baseline, with zero exploration (ε=0) and no holdout split.
            </div>
            <div>
              • <strong>Closed-Loop Simulation (+743.4 ± 144.0 inc. completions, +$35,931 ± $18,771 net value):</strong> Stochastic Monte Carlo draws across six monthly cohorts (2025-01 to 2025-06) and five seeds, comparing the 90% policy group (ε=0.05 exploration, IPW bandit blending, monthly promotion gate) against a 10% customer-clustered holdout.
            </div>
            <div>
              • <strong>Exploration-Cost Treatment:</strong> Realized net value in the closed-loop simulation already deducts the discount and contact costs of explored actions; the $5,579 ± $456 exploration cost is the incremental cost delta reported separately, not an unsubtracted charge. The difference between +$49.3K and +$35.9K reflects 90% vs. 100% coverage, stochastic draws vs. expected-value math, holdout variance, bandit/retraining dynamics, and embedded exploration costs.
            </div>
          </div>
        </Card>
      )}
    </div>
  );
};
