import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, FileSpreadsheet, ShieldCheck, Upload } from "lucide-react";
import { api } from "../api/client";
import { Badge, Card } from "../components/ui";

interface ReplayResult {
  demo_disclaimer: string;
  summary: {
    rows_submitted: number;
    rows_cleaned: number;
    rows_quarantined: number;
    duplicates_dropped: number;
    timestamps_clamped: number;
    categories_normalized: number;
    missing_or_erroneous_odometer_handled: number;
  };
  original_records: Record<string, unknown>[];
  cleaned_records: Record<string, unknown>[];
  quarantined_records: { row: number; ro_id: string | null; reason: string }[];
  warnings: string[];
}

const RISKS = [
  { risk: "Reminder fatigue", mitigation: "Suppress predicted Sleeping Dogs, enforce channel consent, and cap outreach frequency." },
  { risk: "Consent & privacy violations", mitigation: "Hard-gate every recommendation and policy replay on active SMS/Email/Call consent & opt-out." },
  { risk: "Advisor capacity overload", mitigation: "Enforce 20-call/day per-dealership cap and fall back to digital/reminder channels." },
  { risk: "Incorrect or stale customer data", mitigation: "Run Phase 3 deterministic quarantine, timestamp clamping, and missing-odometer flags before scoring." },
  { risk: "Data drift", mitigation: "Track monthly skip-rate vs. predicted-risk calibration curves and input missingness rates." },
  { risk: "Model degradation", mitigation: "Monitor rolling PR-AUC, ECE, and business-cost threshold performance against Warranty-Only baselines." },
  { risk: "Discount cannibalisation", mitigation: "Use net-value optimization (deducting $25 discount cost on predicted bookings) instead of blanket discounts." },
  { risk: "Incorrect treatment recommendations", mitigation: "Suppress Sleeping Dogs and keep standard reminders when net incremental value <= 0." },
  { risk: "Selection bias in observational data", mitigation: "Never treat observational booking rates as causal proof; validate via a 10% randomized pilot holdout." },
  { risk: "Churn risk vs. responsiveness mismatch", mitigation: "Separate P(skip) churn scoring from T-learner booking uplift so high-risk Lost Causes aren't over-discounted." },
];

export const GovernancePage: React.FC = () => {
  const [csvText, setCsvText] = useState("");
  const [result, setResult] = useState<ReplayResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadSample = async () => {
    setError(null);
    try {
      const res = await fetch("/api/v2/data-quality/sample-csv");
      const txt = await res.text();
      setCsvText(txt);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load sample CSV");
    }
  };

  const runReplay = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await api.post<ReplayResult>("/data-quality/replay", { csv_text: csvText });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Replay failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Data Quality Replay, Scope &amp; Risk Governance</h1>
          <p className="text-sm text-slate-400">
            Interactive messy-input pipeline demonstration, simulated vs. real boundary, and production risk mitigations.
          </p>
        </div>
        <Badge variant="cyan">Sandbox Demo · No DB Writes</Badge>
      </div>

      {/* Messy Input Replay */}
      <Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-cyan-400" /> Messy-Input Data-Quality Replay
            </h2>
            <p className="text-xs text-slate-400">
              Tests duplicate detection, reversed timestamps, synonym normalization, negative/missing odometers, and quarantine rules without touching production data or retraining models.
            </p>
          </div>
          <div className="flex gap-2">
            <button
              onClick={loadSample}
              className="rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-navy-800"
            >
              Load Sample Messy CSV
            </button>
            <button
              onClick={runReplay}
              disabled={!csvText.trim() || loading}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-navy-950 hover:bg-cyan-400 disabled:opacity-40"
            >
              <Upload className="h-3.5 w-3.5" /> {loading ? "Running..." : "Run Quality Pipeline"}
            </button>
          </div>
        </div>

        <textarea
          value={csvText}
          onChange={(e) => setCsvText(e.target.value)}
          rows={6}
          placeholder="Click 'Load Sample Messy CSV' or paste CSV rows with columns: ro_id,customer_id,event_ts,recorded_ts,category,odometer,quoted_price,final_price"
          className="w-full rounded-lg border border-navy-600 bg-navy-950 p-3 font-mono text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
        />

        {error && <div className="rounded border border-rose-500/40 bg-rose-950/30 p-2.5 text-xs text-rose-300">{error}</div>}

        {result && (
          <div className="space-y-4 pt-2 border-t border-navy-700/70">
            <p className="text-xs text-amber-300">{result.demo_disclaimer}</p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7 text-xs">
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Submitted</div>
                <div className="font-mono text-lg text-slate-100">{result.summary.rows_submitted}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Cleaned</div>
                <div className="font-mono text-lg text-emerald-300">{result.summary.rows_cleaned}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Quarantined</div>
                <div className="font-mono text-lg text-rose-300">{result.summary.rows_quarantined}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Duplicates</div>
                <div className="font-mono text-lg text-amber-300">{result.summary.duplicates_dropped}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">TS Clamped</div>
                <div className="font-mono text-lg text-cyan-300">{result.summary.timestamps_clamped}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Cats Norm.</div>
                <div className="font-mono text-lg text-teal-300">{result.summary.categories_normalized}</div>
              </div>
              <div className="rounded bg-navy-950 p-2.5 border border-navy-700">
                <div className="text-slate-400">Odo Handled</div>
                <div className="font-mono text-lg text-amber-300">{result.summary.missing_or_erroneous_odometer_handled}</div>
              </div>
            </div>

            {result.warnings.length > 0 && (
              <div className="rounded bg-amber-950/20 border border-amber-500/30 p-3 space-y-1 text-xs">
                <div className="font-semibold text-amber-300 flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5" /> Data-Quality Warnings ({result.warnings.length})
                </div>
                <ul className="list-disc pl-5 text-slate-300 space-y-0.5">
                  {result.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 text-xs">
              <div className="rounded border border-navy-700 bg-navy-950/60 p-3">
                <div className="font-semibold text-emerald-300 mb-2 flex items-center gap-1.5">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Cleaned Records ({result.cleaned_records.length})
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="text-slate-400 border-b border-navy-700">
                      <tr>
                        <th className="py-1 pr-2">RO</th>
                        <th className="py-1 pr-2">Category</th>
                        <th className="py-1 pr-2">Odometer</th>
                        <th className="py-1">Notes</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-navy-800">
                      {result.cleaned_records.map((r, i) => (
                        <tr key={i}>
                          <td className="py-1 pr-2 text-slate-200">{String(r.ro_id)}</td>
                          <td className="py-1 pr-2 text-cyan-300">{String(r.category)}</td>
                          <td className="py-1 pr-2 text-slate-300">{r.odometer === null ? "NULL" : String(r.odometer)}</td>
                          <td className="py-1 text-slate-400">{String(r.cleaning_notes)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded border border-navy-700 bg-navy-950/60 p-3">
                <div className="font-semibold text-rose-300 mb-2">Quarantined Records ({result.quarantined_records.length})</div>
                <ul className="space-y-1.5 font-mono text-[11px]">
                  {result.quarantined_records.map((q, i) => (
                    <li key={i} className="rounded bg-navy-900 px-2.5 py-1.5 text-slate-300">
                      Row {q.row} (ro_id={q.ro_id ?? "NULL"}): <span className="text-rose-300">{q.reason}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}
      </Card>

      {/* What is simulated vs what is real */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-teal-400" /> What Is Simulated vs. What Is Real?
          </h2>
          <div className="space-y-2 text-xs text-slate-300">
            <div className="rounded bg-navy-950/70 p-3 border border-navy-700/60">
              <div className="font-semibold text-cyan-300 mb-1">Real Engineering &amp; Software Pipeline</div>
              <p>
                14-table schema; 8 tables populated in this submission package. (Populated tables: customers, vehicles, dealerships, service_advisors, repair_orders, service_lines, payments_invoices, contact_preference_events.) Also includes deterministic Phase 3 data-quality cleaning, 59 point-in-time SQL/Python features,
                5 calibrated scikit-learn/GBDT models, exact CatBoost TreeSHAP values, 5-arm T-learner &amp; X-learner training,
                FastAPI serving, and React dashboard.
              </p>
            </div>
            <div className="rounded bg-navy-950/70 p-3 border border-navy-700/60">
              <div className="font-semibold text-amber-300 mb-1">Simulated Data &amp; Counterfactuals (Not Real Dealer Validation)</div>
              <p>
                All 25,000 customers, ROs, consent events, uplift segments, policy-replay ROI, and recoverable revenue ($140,105)
                are generated by a 5-dealership synthetic simulator. Real-world causal impact requires a live randomized dealership pilot.
              </p>
            </div>
          </div>
        </Card>

        <Card className="p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-amber-400" /> What Could Go Wrong? (Risks &amp; Mitigations)
          </h2>
          <div className="max-h-72 overflow-y-auto space-y-1.5 pr-1 text-xs">
            {RISKS.map((item) => (
              <div key={item.risk} className="rounded bg-navy-950/70 p-2.5 border border-navy-700/60">
                <span className="font-semibold text-slate-100">{item.risk}:</span>{" "}
                <span className="text-slate-300">{item.mitigation}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Pilot-Phase Roadmap */}
      <Card className="p-5 space-y-2.5">
        <h2 className="text-sm font-semibold text-slate-100">Pilot-Phase Roadmap (Planned, Not Implemented)</h2>
        <p className="text-xs text-amber-300">
          The current closed-loop simulation uses synthetic outcomes and does not learn from real dealership customers.
        </p>
        <ul className="list-disc pl-5 text-xs text-slate-300 space-y-1">
          <li>Real dealership data integration and outcome capture, including repair orders, reminder logs, consent and service-completion outcomes.</li>
          <li>CRM and advisor worklist integration, including manager review and task routing.</li>
          <li>Role-based access and operational permissions.</li>
          <li>Contact-timing recommendations and additional operational KPI monitoring.</li>
        </ul>
        <p className="text-xs text-slate-300">
          The current prototype demonstrates the architecture and promotion safeguards; these operational integrations require a real dealership pilot.
        </p>
        <p className="text-xs text-cyan-300">
          See Pilot Design for the planned shadow-mode and randomised 90:10 test.
        </p>
      </Card>
    </div>
  );
};
