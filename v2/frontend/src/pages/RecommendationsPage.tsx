import React, { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Download } from "lucide-react";
import { api } from "../api/client";
import type { CustomerDetailResponse } from "../types/api";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";
import { WhyActionPanel } from "../components/WhyActionPanel";

interface RecommendationsData {
  action_summary: { action: string; display_action: string; count: number; total_sim_net_value: number }[];
  total: number;
  page: number;
  page_size: number;
  simulated_note: string;
  items: {
    customer_id: number;
    name: string;
    dealership_name: string;
    churn_probability: number;
    segment: string;
    recommended_action: string;
    display_action: string;
    eligible: boolean;
    consent_summary: string;
    p_book_action: number;
    p_book_reminder: number;
    expected_attendance_rate: number;
    incremental_completions: number;
    expected_contribution: number;
    contact_cost: number;
    discount_cost: number;
    estimated_incremental_net_value: number;
  }[];
}

export const RecommendationsPage: React.FC = () => {
  const [data, setData] = useState<RecommendationsData | null>(null);
  const [actionFilter, setActionFilter] = useState("all");
  const [page, setPage] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<CustomerDetailResponse | null>(null);

  const load = () => {
    setError(null);
    const qs = new URLSearchParams({ page: String(page), page_size: "12" });
    if (actionFilter !== "all") qs.set("action", actionFilter);
    api
      .get<RecommendationsData>(`/recommendations?${qs.toString()}`)
      .then((res) => {
        setData(res);
        if (res.items.length > 0) {
          api.get<CustomerDetailResponse>(`/customers/${res.items[0].customer_id}`).then(setSelectedDetail).catch(() => {});
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Error"));
  };

  useEffect(() => {
    load();
  }, [actionFilter, page]);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState message="Loading win-back policy queue..." />;

  const totalPages = Math.max(1, Math.ceil(data.total / 12));

  const downloadWorklist = () => {
    const qs = actionFilter !== "all" ? `?action=${encodeURIComponent(actionFilter)}` : "";
    const link = document.createElement("a");
    link.href = `/api/v2/recommendations/worklist.csv${qs}`;
    link.download = "winback_worklist.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Win-Back Recommendations</h1>
          <p className="text-sm text-slate-400">{data.simulated_note}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={downloadWorklist}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20 transition-colors"
            title="Exports eligible, consent-compliant contact actions only (excludes Sleeping Dogs, opted-out, and >20/day advisor capacity; manager-review tags do not create tasks)."
          >
            <Download className="h-3.5 w-3.5" /> Download worklist (CSV)
          </button>
          <Badge variant="cyan">{data.total.toLocaleString()} eligible records</Badge>
        </div>
      </div>

      {/* Action Summary Filter Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {data.action_summary.map((a) => {
          const active = actionFilter === a.action;
          return (
            <button
              key={a.action}
              onClick={() => {
                setPage(1);
                setActionFilter(active ? "all" : a.action);
              }}
              className={`text-left rounded-xl border p-3.5 transition-colors ${
                active ? "border-cyan-400 bg-cyan-500/15" : "border-navy-600/70 bg-navy-900/80 hover:bg-navy-800"
              }`}
            >
              <div className="text-xs font-medium text-slate-400">{a.display_action}</div>
              <div className="mt-1 text-xl font-semibold text-slate-50">{a.count.toLocaleString()}</div>
              <div className="mt-1 text-xs font-mono text-teal-300">Sim. NV: ${Math.round(a.total_sim_net_value).toLocaleString()}</div>
            </button>
          );
        })}
      </div>

      <Card className="overflow-hidden">
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="Win-Back Recommendations Table">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-navy-600 uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Customer</th>
                <th className="px-3 py-3">Action</th>
                <th className="px-3 py-3">Consent</th>
                <th className="px-3 py-3 text-right">P(book|a)</th>
                <th className="px-3 py-3 text-right">Attend</th>
                <th className="px-3 py-3 text-right">Inc. Comp</th>
                <th className="px-3 py-3 text-right">Exp. Contrib</th>
                <th className="px-3 py-3 text-right">Contact / Disc</th>
                <th className="px-4 py-3 text-right">Sim. Net Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-navy-700/60">
              {data.items.map((r) => (
                <tr
                  key={r.customer_id}
                  onClick={() =>
                    api.get<CustomerDetailResponse>(`/customers/${r.customer_id}`).then(setSelectedDetail).catch(() => {})
                  }
                  className={`cursor-pointer transition-colors ${
                    selectedDetail?.customer_id === r.customer_id ? "bg-cyan-500/10" : "hover:bg-navy-800/50"
                  }`}
                >
                  <td className="px-4 py-2.5">
                    <div className="font-medium text-slate-100">{r.name}</div>
                    <div className="text-[11px] text-slate-400">
                      #{r.customer_id} · {r.dealership_name} · {r.segment}
                    </div>
                  </td>
                  <td className="px-3 py-2.5">
                    <Badge variant="teal">{r.display_action}</Badge>
                  </td>
                  <td className="px-3 py-2.5 text-slate-300">{r.consent_summary}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-200">{(r.p_book_action * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-300">{(r.expected_attendance_rate * 100).toFixed(0)}%</td>
                  <td className="px-3 py-2.5 text-right font-mono text-emerald-300">+{r.incremental_completions.toFixed(3)}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-200">${r.expected_contribution.toFixed(2)}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-amber-300">
                    ${r.contact_cost.toFixed(0)} / ${r.discount_cost.toFixed(0)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono font-semibold text-cyan-300">
                    ${r.estimated_incremental_net_value.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="flex items-center justify-between border-t border-navy-600/70 px-4 py-2.5 text-xs text-slate-400">
          <span>
            Page {page} of {totalPages}
          </span>
          <div className="flex gap-2">
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded border border-navy-600 px-2 py-1 hover:bg-navy-800 disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded border border-navy-600 px-2 py-1 hover:bg-navy-800 disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </Card>

      {selectedDetail && (
        <Card className="p-5 space-y-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">
              Selected Customer Explanation: {selectedDetail.name} (#{selectedDetail.customer_id})
            </h2>
            <span className="text-xs text-slate-400">Click any row above to inspect</span>
          </div>
          <WhyActionPanel detail={selectedDetail} />
        </Card>
      )}
    </div>
  );
};
