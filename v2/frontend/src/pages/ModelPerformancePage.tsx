import React, { useEffect, useState } from "react";
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, ReferenceLine } from "recharts";
import { api } from "../api/client";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";

interface ModelPerfData {
  evaluation_note: string;
  five_seed_models_59: Record<string, Record<string, { mean: number; std: number }>>;
  majority_baseline: Record<string, number>;
  warranty_baseline: Record<string, number>;
  seed42_confusion_matrix: { tn: number; fp: number; fn: number; tp: number; threshold: number };
  seed42_roc_curve: { fpr: number; tpr: number }[];
  seed42_pr_curve: { recall: number; precision: number }[];
  seed42_calibration_curve: { bin: number; pred_cal: number; obs_cal: number; pred_raw: number | null; obs_raw: number | null }[];
  v1_vs_v2_expanded59_ci: Record<string, Record<string, { mean: number; ci_low: number; ci_high: number }>>;
  v1_vs_v2_common22_corrected_ci: Record<string, Record<string, { mean: number; ci_low: number; ci_high: number }>>;
  controlled_22_vs_59_ci: Record<string, Record<string, { mean: number; ci_low: number; ci_high: number }>>;
  family_ablation_5seed: Record<string, Record<string, { delta_roc_auc: { mean: number }; delta_pr_auc: { mean: number } }>>;
  top_feature_importance: { feature: string; importance_norm: number }[];
  ranking_evaluation?: {
    test_n: number;
    test_prevalence: number;
    models_5seed_ranking: Record<string, Record<string, { mean: number; std: number }>>;
    seed42_catboost_deciles: {
      decile: number;
      customers: number;
      actual_skip_rate: number;
      predicted_avg_risk: number;
      precision: number;
      lift: number;
      cumulative_recall: number;
    }[];
  };
  business_cost_threshold?: {
    selection_split: string;
    validation_n: number;
    selected_threshold: number;
    val_f1_threshold: number;
    cost_assumptions: { c_fp_wasted_contact: number; c_fn_missed_recoverable: number; formula: string };
    validation_sweep: {
      threshold: number;
      tp: number;
      fp: number;
      tn: number;
      fn: number;
      precision: number;
      recall: number;
      f1: number;
      business_cost: number;
      net_value_proxy: number;
    }[];
  };
}

const MODELS = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"];

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<ModelPerfData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    api.get<ModelPerfData>("/model-performance").then(setData).catch((e) => setError(e instanceof Error ? e.message : "Error"));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading 5-seed model evaluation artifacts..." />;

  const cm = data.seed42_confusion_matrix;
  const ablData = Object.entries(data.family_ablation_5seed).map(([fam, mMap]) => ({
    family: fam.replace("_", " "),
    catboost_drop: mMap.catboost?.delta_roc_auc?.mean ?? 0,
    logreg_drop: mMap.logistic_regression?.delta_roc_auc?.mean ?? 0,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Model Performance &amp; Paired Evaluation</h1>
          <p className="text-sm text-slate-400">{data.evaluation_note}</p>
        </div>
        <Badge variant="cyan">5-Seed Test Evaluation</Badge>
      </div>

      {/* 5-Model Test Metrics Table */}
      <Card className="overflow-hidden">
        <div className="px-4 py-3 border-b border-navy-600/70">
          <h2 className="text-sm font-semibold text-slate-200">Five-Model Test Performance (59 Expanded Features, 5-Seed Mean ± SD)</h2>
        </div>
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="Five Model Comparison">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-navy-600 uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-2 py-3 text-right">PR-AUC</th>
                <th className="px-2 py-3 text-right">ROC-AUC</th>
                <th className="px-2 py-3 text-right">Acc</th>
                <th className="px-2 py-3 text-right">Prec</th>
                <th className="px-2 py-3 text-right">Rec</th>
                <th className="px-2 py-3 text-right">Rec@10%</th>
                <th className="px-2 py-3 text-right">Rec@20%</th>
                <th className="px-2 py-3 text-right">Spec</th>
                <th className="px-2 py-3 text-right">F1</th>
                <th className="px-2 py-3 text-right">Cal Brier</th>
                <th className="px-2 py-3 text-right">LogLoss</th>
                <th className="px-4 py-3 text-right">ECE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-navy-700/60">
              {data.majority_baseline && (
                <tr className="bg-navy-950/60 text-slate-300">
                  <td className="px-4 py-2 font-medium">majority_always_skip (baseline)</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.pr_auc?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.roc_auc?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.accuracy?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.precision?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.recall?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">0.1000</td>
                  <td className="px-2 py-2 text-right font-mono">0.2000</td>
                  <td className="px-2 py-2 text-right font-mono text-amber-300">{data.majority_baseline.specificity?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.majority_baseline.f1?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">—</td>
                  <td className="px-2 py-2 text-right font-mono">—</td>
                  <td className="px-4 py-2 text-right font-mono">—</td>
                </tr>
              )}
              {data.warranty_baseline && (
                <tr className="bg-navy-950/60 text-slate-300">
                  <td className="px-4 py-2 font-medium">warranty_only_logreg (baseline)</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.pr_auc?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.roc_auc?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.accuracy?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.precision?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.recall?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">—</td>
                  <td className="px-2 py-2 text-right font-mono">—</td>
                  <td className="px-2 py-2 text-right font-mono text-amber-300">{data.warranty_baseline.specificity?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.f1?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.brier?.toFixed(4)}</td>
                  <td className="px-2 py-2 text-right font-mono">{data.warranty_baseline.log_loss?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right font-mono">{data.warranty_baseline.ece_10bin?.toFixed(4)}</td>
                </tr>
              )}
              {MODELS.map((m) => {
                const row = data.five_seed_models_59[m];
                if (!row) return null;
                return (
                  <tr key={m} className="hover:bg-navy-800/50">
                    <td className="px-4 py-2.5 font-medium text-slate-100">{m}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-cyan-300">{row.pr_auc_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-cyan-300">{row.roc_auc_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-200">{row.acc_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-200">{row.prec_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-200">{row.rec_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-cyan-300">{row.recall_at_10?.mean.toFixed(4) ?? "—"}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-cyan-300">{row.recall_at_20?.mean.toFixed(4) ?? "—"}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-200">{row.spec_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-200">{row.f1_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-teal-300">{row.cal_brier_59?.mean.toFixed(4)}</td>
                    <td className="px-2 py-2.5 text-right font-mono text-teal-300">{row.logloss_59?.mean.toFixed(4)}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-300">{row.ece_59?.mean.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* ROC, PR, Calibration Curves */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Card className="p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">ROC Curve (Seed 42 CatBoost Test)</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.seed42_roc_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="fpr" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Line type="monotone" dataKey="tpr" stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">Precision-Recall Curve (Seed 42 CatBoost)</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.seed42_pr_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="recall" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={10} domain={[0.65, 1.0]} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Line type="monotone" dataKey="precision" stroke="#2dd4bf" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">Calibration Curve (Raw vs. Calibrated)</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.seed42_calibration_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="pred_cal" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Line type="monotone" dataKey="obs_cal" name="Calibrated" stroke="#22d3ee" strokeWidth={2} />
                <Line type="monotone" dataKey="obs_raw" name="Raw" stroke="#f59e0b" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Confusion Matrix + V1 vs V2 Paired CIs + Family Ablation */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-200">
            Seed-42 CatBoost Confusion Matrix (Test n=8,657, Val-F1 Thr={cm.threshold.toFixed(2)})
          </h3>
          <div className="grid grid-cols-2 gap-3 text-center text-sm">
            <div className="rounded-lg bg-navy-950 p-3 border border-navy-700">
              <div className="text-xs text-slate-400">True Negative (TN)</div>
              <div className="mt-1 font-mono text-xl text-teal-300">{cm.tn.toLocaleString()}</div>
            </div>
            <div className="rounded-lg bg-navy-950 p-3 border border-navy-700">
              <div className="text-xs text-slate-400">False Positive (FP)</div>
              <div className="mt-1 font-mono text-xl text-amber-300">{cm.fp.toLocaleString()}</div>
            </div>
            <div className="rounded-lg bg-navy-950 p-3 border border-navy-700">
              <div className="text-xs text-slate-400">False Negative (FN)</div>
              <div className="mt-1 font-mono text-xl text-rose-300">{cm.fn.toLocaleString()}</div>
            </div>
            <div className="rounded-lg bg-navy-950 p-3 border border-navy-700">
              <div className="text-xs text-slate-400">True Positive (TP)</div>
              <div className="mt-1 font-mono text-xl text-cyan-300">{cm.tp.toLocaleString()}</div>
            </div>
          </div>

          <div className="pt-2 border-t border-navy-700/60 space-y-2">
            <h4 className="text-xs font-semibold uppercase text-slate-400">Corrected Common-22 V1 vs. V2 Paired 95% CIs (V2 − V1)</h4>
            <div className="space-y-1 text-xs">
              {["logistic_regression", "xgboost", "catboost"].map((m) => {
                const c = data.v1_vs_v2_common22_corrected_ci[m];
                if (!c) return null;
                return (
                  <div key={m} className="flex justify-between rounded bg-navy-950/70 px-3 py-1">
                    <span className="font-medium text-slate-200">{m}</span>
                    <span className="font-mono text-teal-300">
                      ΔPR {c.delta_pr_auc.mean >= 0 ? "+" : ""}{c.delta_pr_auc.mean.toFixed(4)} [{c.delta_pr_auc.ci_low.toFixed(4)}, {c.delta_pr_auc.ci_high.toFixed(4)}]
                    </span>
                  </div>
                );
              })}
            </div>
            <h4 className="text-xs font-semibold uppercase text-slate-400 pt-1">V2 Controlled 59 vs. 22 Paired 95% CIs (59 − 22)</h4>
            <div className="space-y-1 text-xs">
              {["logistic_regression", "xgboost", "catboost"].map((m) => {
                const c = data.controlled_22_vs_59_ci[m];
                if (!c) return null;
                return (
                  <div key={m} className="flex justify-between rounded bg-navy-950/70 px-3 py-1">
                    <span className="font-medium text-slate-200">{m}</span>
                    <span className="font-mono text-cyan-300">
                      ΔPR {c.delta_pr_auc.mean >= 0 ? "+" : ""}{c.delta_pr_auc.mean.toFixed(4)} [{c.delta_pr_auc.ci_low.toFixed(4)}, {c.delta_pr_auc.ci_high.toFixed(4)}]
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="text-[11px] text-slate-400">
              Note: CatBoost V2 statistically ties V1 on Corrected Common-22 (ΔPR +0.0004) and ties 22-vs-59 ranking (ΔPR -0.0004).
            </p>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-slate-200 mb-3">6-Family Leave-One-Family-Out Ablation (Δ ROC-AUC, &lt;0 = Helps)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                <YAxis dataKey="family" type="category" stroke="#94a3b8" fontSize={10} width={145} />
                <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                <Legend />
                <Bar dataKey="catboost_drop" name="CatBoost ΔROC-AUC" fill="#22d3ee" />
                <Bar dataKey="logreg_drop" name="LogReg ΔROC-AUC" fill="#2dd4bf" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Priority 1.3: Ranking Evaluation (Precision@k, Recall@k, Lift@k, Decile Lift & Cumulative Gains) */}
      {data.ranking_evaluation && (
        <div className="space-y-5">
          <Card className="p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Ranking Evaluation: Precision@k, Recall@k &amp; Lift@k (5-Seed Test, Prev = {(data.ranking_evaluation.test_prevalence * 100).toFixed(2)}%)
                </h2>
                <p className="text-xs text-slate-400">
                  Lift@k = Precision@k / Positive Rate. Because overall skip prevalence is {(data.ranking_evaluation.test_prevalence * 100).toFixed(1)}%, the mathematical ceiling for Lift@10% is 1.43x (Recall@10% ceiling = 14.3%).
                </p>
              </div>
              <Badge variant="cyan">Held-Out Test Ranking</Badge>
            </div>
            <div className="table-wrapper">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-navy-600 uppercase text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2 text-right">Prec@10%</th>
                    <th className="px-3 py-2 text-right">Rec@10%</th>
                    <th className="px-3 py-2 text-right">Lift@10%</th>
                    <th className="px-3 py-2 text-right">Prec@20%</th>
                    <th className="px-3 py-2 text-right">Rec@20%</th>
                    <th className="px-3 py-2 text-right">Lift@20%</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-navy-700/60">
                  {MODELS.map((m) => {
                    const rm = data.ranking_evaluation?.models_5seed_ranking?.[m];
                    if (!rm) return null;
                    return (
                      <tr key={m} className="hover:bg-navy-800/50">
                        <td className="px-3 py-2 font-medium text-slate-100">{m}</td>
                        <td className="px-3 py-2 text-right font-mono text-cyan-300">{rm.precision_at_10.mean.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right font-mono text-slate-200">{rm.recall_at_10.mean.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right font-mono text-teal-300">{rm.lift_at_10.mean.toFixed(2)}x</td>
                        <td className="px-3 py-2 text-right font-mono text-cyan-300">{rm.precision_at_20.mean.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right font-mono text-slate-200">{rm.recall_at_20.mean.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right font-mono text-teal-300">{rm.lift_at_20.mean.toFixed(2)}x</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <Card className="p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Decile-Wise Lift Over Random Selection (Seed 42 CatBoost Test)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data.ranking_evaluation.seed42_catboost_deciles}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="decile" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={[0.4, 1.5]} />
                    <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
                    <ReferenceLine y={1.0} stroke="#64748b" strokeDasharray="4 4" label={{ value: "Random (1.00x)", fill: "#94a3b8", fontSize: 10 }} />
                    <Line type="monotone" dataKey="lift" name="Decile Lift (x)" stroke="#22d3ee" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="overflow-hidden">
              <div className="px-4 py-3 border-b border-navy-600/70">
                <h3 className="text-sm font-semibold text-slate-200">10-Decile Ranking Table (Seed 42 CatBoost Test)</h3>
              </div>
              <div className="table-wrapper max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-navy-600 uppercase text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Decile</th>
                      <th className="px-2 py-2 text-right">N</th>
                      <th className="px-2 py-2 text-right">Precision</th>
                      <th className="px-2 py-2 text-right">Actual Skip</th>
                      <th className="px-2 py-2 text-right">Pred Risk</th>
                      <th className="px-2 py-2 text-right">Lift</th>
                      <th className="px-3 py-2 text-right">Cum. Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-navy-700/60">
                    {data.ranking_evaluation.seed42_catboost_deciles.map((d) => (
                      <tr key={d.decile} className="hover:bg-navy-800/50">
                        <td className="px-3 py-1.5 font-mono text-slate-200">D{d.decile}</td>
                        <td className="px-2 py-1.5 text-right font-mono text-slate-300">{d.customers}</td>
                        <td className="px-2 py-1.5 text-right font-mono text-cyan-300">{d.precision.toFixed(4)}</td>
                        <td className="px-2 py-1.5 text-right font-mono text-slate-200">{(d.actual_skip_rate * 100).toFixed(1)}%</td>
                        <td className="px-2 py-1.5 text-right font-mono text-slate-300">{(d.predicted_avg_risk * 100).toFixed(1)}%</td>
                        <td className="px-2 py-1.5 text-right font-mono text-teal-300">{d.lift.toFixed(2)}x</td>
                        <td className="px-3 py-1.5 text-right font-mono text-slate-200">{(d.cumulative_recall * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        </div>
      )}

      {/* Priority 1.4: Business-Cost Threshold Sensitivity Analysis (Validation Split Only) */}
      {data.business_cost_threshold && (
        <Card className="overflow-hidden">
          <div className="px-4 py-3 border-b border-navy-600/70 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Business-Cost Threshold Sensitivity Analysis (Validation Split n={data.business_cost_threshold.validation_n.toLocaleString()})
              </h2>
              <p className="text-xs text-slate-400">
                Illustrative assumptions requiring dealer validation: Wasted-contact cost (FP) = ${data.business_cost_threshold.cost_assumptions.c_fp_wasted_contact.toFixed(2)}, Lost-service cost (FN) = ${data.business_cost_threshold.cost_assumptions.c_fn_missed_recoverable.toFixed(2)}. Net-value proxy is nearly flat between 0.25 and 0.42 ($79,008–$79,602) — not a proven improvement over the Val-F1 threshold ({data.business_cost_threshold.val_f1_threshold.toFixed(2)}).
              </p>
            </div>
            <Badge variant="teal">Sensitivity Min Cost: {data.business_cost_threshold.selected_threshold.toFixed(2)}</Badge>
          </div>
          <div className="table-wrapper">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-navy-600 uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Threshold</th>
                  <th className="px-2 py-2 text-right">TP</th>
                  <th className="px-2 py-2 text-right">FP</th>
                  <th className="px-2 py-2 text-right">TN</th>
                  <th className="px-2 py-2 text-right">FN</th>
                  <th className="px-2 py-2 text-right">Precision</th>
                  <th className="px-2 py-2 text-right">Recall</th>
                  <th className="px-2 py-2 text-right">Val Business Cost</th>
                  <th className="px-3 py-2 text-right">Net Value Proxy</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-700/60">
                {data.business_cost_threshold.validation_sweep.map((r) => {
                  const sel = r.threshold === data.business_cost_threshold?.selected_threshold;
                  return (
                    <tr key={r.threshold} className={sel ? "bg-cyan-500/10" : "hover:bg-navy-800/50"}>
                      <td className="px-3 py-1.5 font-mono text-slate-100">{r.threshold.toFixed(2)} {sel ? "★" : ""}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-300">{r.tp.toLocaleString()}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-amber-300">{r.fp.toLocaleString()}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-300">{r.tn.toLocaleString()}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-rose-300">{r.fn.toLocaleString()}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-200">{r.precision.toFixed(4)}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-200">{r.recall.toFixed(4)}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-cyan-300">${r.business_cost.toLocaleString()}</td>
                      <td className="px-3 py-1.5 text-right font-mono text-teal-300">${r.net_value_proxy.toLocaleString()}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
};
