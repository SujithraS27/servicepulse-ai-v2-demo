import React, { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { api } from "../api/client";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";

interface SegmentsData {
  methodology_note: string;
  segments: {
    segment: string;
    count: number;
    share: number;
    borderline_count?: number;
    borderline_share?: number;
    confidence_summary?: string;
    mean_churn_prob: number;
    mean_p_book_reminder: number;
    mean_best_uplift: number;
    mean_sim_net_value: number;
    top_action: string;
  }[];
  threshold_sensitivity: {
    uplift_threshold_pp: number;
    sure_thing_pbook_threshold_pct: number;
    Persuadables: number;
    "Sure Things": number;
    "Lost Causes": number;
    "Sleeping Dogs": number;
  }[];
}

export const SegmentsPage: React.FC = () => {
  const [data, setData] = useState<SegmentsData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    api.get<SegmentsData>("/segments").then(setData).catch((e) => setError(e instanceof Error ? e.message : "Error"));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading uplift segments..." />;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Customer Uplift Segments</h1>
          <p className="text-sm text-slate-400">{data.methodology_note}</p>
        </div>
        <Badge variant="cyan">Simulation-Based Uplift Segments</Badge>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {data.segments.map((s) => (
          <Card key={s.segment} className="p-4 space-y-2">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-slate-100">{s.segment}</h2>
              <Badge variant="teal">{(s.share * 100).toFixed(1)}%</Badge>
            </div>
            <p className="text-2xl font-semibold text-cyan-300">{s.count.toLocaleString()}</p>
            <div className="space-y-1 text-xs text-slate-300 pt-1 border-t border-navy-700/60">
              <div className="flex justify-between">
                <span className="text-slate-400">Mean Churn Risk</span>
                <span className="font-mono">{(s.mean_churn_prob * 100).toFixed(1)}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Baseline P(book|rem)</span>
                <span className="font-mono">{(s.mean_p_book_reminder * 100).toFixed(1)}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Mean Best Uplift</span>
                <span className="font-mono text-emerald-300">{(s.mean_best_uplift * 100).toFixed(1)} pp</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Mean Sim. Net Value</span>
                <span className="font-mono text-cyan-300">${s.mean_sim_net_value.toFixed(2)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Top Action</span>
                <span className="font-medium text-slate-100">{s.top_action}</span>
              </div>
              {s.borderline_count !== undefined && (
                <div className="flex justify-between pt-1 border-t border-navy-800/80">
                  <span className="text-slate-400">Borderline (±1.5 pp)</span>
                  <span className="font-mono text-amber-300">
                    {s.borderline_count.toLocaleString()} ({((s.borderline_share ?? 0) * 100).toFixed(1)}%)
                  </span>
                </div>
              )}
            </div>
          </Card>
        ))}
      </div>

      <Card className="p-5">
        <h2 className="text-sm font-semibold text-slate-200 mb-4">Mean Simulated Net Incremental Value by Segment ($)</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.segments}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="segment" stroke="#94a3b8" fontSize={12} interval={0} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: "#0a1124", borderColor: "#233258", color: "#f1f5f9" }} />
              <Bar dataKey="mean_sim_net_value" name="Mean Sim. Net Value ($)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {data.threshold_sensitivity && data.threshold_sensitivity.length > 0 && (
        <Card className="overflow-hidden">
          <div className="px-4 py-3 border-b border-navy-600/70">
            <h2 className="text-sm font-semibold text-slate-200">Segment Threshold Sensitivity (Share % of 25,000 Customers)</h2>
          </div>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Segment Threshold Sensitivity">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-navy-600 uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Uplift Threshold</th>
                  <th className="px-3 py-2.5">Sure Thing P(book) Thr</th>
                  <th className="px-3 py-2.5 text-right">Persuadables</th>
                  <th className="px-3 py-2.5 text-right">Sure Things</th>
                  <th className="px-3 py-2.5 text-right">Lost Causes</th>
                  <th className="px-4 py-2.5 text-right">Sleeping Dogs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-700/60">
                {data.threshold_sensitivity.map((r, i) => (
                  <tr key={i} className="hover:bg-navy-800/50">
                    <td className="px-4 py-2 font-mono text-slate-200">&ge; {r.uplift_threshold_pp} pp</td>
                    <td className="px-3 py-2 font-mono text-slate-300">&ge; {r.sure_thing_pbook_threshold_pct}%</td>
                    <td className="px-3 py-2 text-right font-mono text-cyan-300">{r.Persuadables.toFixed(1)}%</td>
                    <td className="px-3 py-2 text-right font-mono text-teal-300">{r["Sure Things"].toFixed(1)}%</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-300">{r["Lost Causes"].toFixed(1)}%</td>
                    <td className="px-4 py-2 text-right font-mono text-amber-300">{r["Sleeping Dogs"].toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
};
