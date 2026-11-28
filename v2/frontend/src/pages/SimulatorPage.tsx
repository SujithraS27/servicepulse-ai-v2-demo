import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import type { CustomerListItem } from "../types/api";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";

interface SimActionComparison {
  action: string;
  display_action: string;
  eligible: boolean;
  eligibility_reason: string;
  p_book_action: number;
  p_book_reminder: number;
  attend_rate: number;
  incremental_completions: number;
  discount_cost: number;
  contact_cost: number;
  expected_net_incremental_value: number;
}

interface SimulatorResponse {
  customer_id: number;
  customer_name: string;
  selected_action: string;
  selected_result: SimActionComparison;
  all_actions: SimActionComparison[];
  formula: string;
  simulated_label: string;
}

export const SimulatorPage: React.FC = () => {
  const [candidates, setCandidates] = useState<CustomerListItem[]>([]);
  const [customerId, setCustomerId] = useState<number>(1);
  const [action, setAction] = useState<string>("proof_flex_slot");
  const [discountCost, setDiscountCost] = useState<number>(25);
  const [attendRate, setAttendRate] = useState<number>(0.8);
  const [margin, setMargin] = useState<number>(120);
  const [res, setRes] = useState<SimulatorResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .customers({ page: 1, page_size: 25, risk_category: "High" })
      .then((d) => {
        setCandidates(d.items);
        if (d.items.length > 0) setCustomerId(d.items[0].customer_id);
      })
      .catch(() => {});
  }, []);

  const runSim = () => {
    setLoading(true);
    setError(null);
    api
      .post<SimulatorResponse>("/simulator/what-if", {
        customer_id: customerId,
        action,
        discount_cost: action === "discount" ? discountCost : undefined,
        attend_rate: attendRate,
        service_margin: margin,
      })
      .then(setRes)
      .catch((e) => setError(e instanceof Error ? e.message : "Simulation failed"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    if (customerId > 0) runSim();
  }, [customerId, action, discountCost, attendRate, margin]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-50">What-If Intervention Simulator</h1>
        <p className="text-sm text-slate-400">
          Evaluate Override-3 incremental net value across all 4 interventions. Booking probability is simulated by the T-learner and is not causal proof.
        </p>
      </div>

      <Card className="p-5">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-5">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Customer</label>
            <select
              value={customerId}
              onChange={(e) => setCustomerId(Number(e.target.value))}
              className="w-full truncate rounded-lg border border-navy-600 bg-navy-950 px-3 py-2 text-sm text-slate-100"
            >
              {candidates.map((c) => (
                <option key={c.customer_id} value={c.customer_id}>
                  #{c.customer_id} — {c.name} ({(c.churn_probability * 100).toFixed(0)}%)
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Intervention</label>
            <select
              value={action}
              onChange={(e) => setAction(e.target.value)}
              className="w-full rounded-lg border border-navy-600 bg-navy-950 px-3 py-2 text-sm text-slate-100"
            >
              <option value="reminder">Reminder Only</option>
              <option value="proof_flex_slot">Proof + Flexible Slot</option>
              <option value="discount">Discount</option>
              <option value="advisor_call">Advisor Call</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Discount Amount ($)</label>
            <input
              type="number"
              min={0}
              max={200}
              value={discountCost}
              disabled={action !== "discount"}
              onChange={(e) => setDiscountCost(Number(e.target.value))}
              className="w-full rounded-lg border border-navy-600 bg-navy-950 px-3 py-2 text-sm text-slate-100 disabled:opacity-40"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Expected Attendance ({(attendRate * 100).toFixed(0)}%)</label>
            <input
              type="range"
              min={0.4}
              max={1.0}
              step={0.05}
              value={attendRate}
              onChange={(e) => setAttendRate(Number(e.target.value))}
              className="w-full mt-2 accent-cyan-400"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Service Margin ($)</label>
            <input
              type="number"
              min={20}
              max={1000}
              value={margin}
              onChange={(e) => setMargin(Number(e.target.value))}
              className="w-full rounded-lg border border-navy-600 bg-navy-950 px-3 py-2 text-sm text-slate-100"
            />
          </div>
        </div>
      </Card>

      {error ? (
        <ErrorState message={error} onRetry={runSim} />
      ) : loading && !res ? (
        <LoadingState message="Running simulation..." />
      ) : res ? (
        <div className="space-y-4">
          <Card className="p-4 border-cyan-500/30 bg-cyan-950/15">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-medium text-slate-100">
                Customer: <span className="text-cyan-300">{res.customer_name}</span> · Selected:{" "}
                <span className="text-teal-300">{res.selected_result.display_action}</span>
              </div>
              <Badge variant="cyan">{res.simulated_label}</Badge>
            </div>
            <p className="mt-2 font-mono text-xs text-slate-400">Formula: {res.formula}</p>
          </Card>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
            {res.all_actions.map((a) => {
              const isSel = a.action === res.selected_action;
              return (
                <Card key={a.action} className={`p-4 space-y-2 ${isSel ? "border-cyan-400 bg-navy-800/90" : ""}`}>
                  <div className="flex items-center justify-between">
                    <h3 className="font-semibold text-slate-100">{a.display_action}</h3>
                    <Badge variant={a.eligible ? "teal" : "high"}>{a.eligible ? "Eligible" : "Blocked"}</Badge>
                  </div>
                  <p className="text-2xl font-mono font-semibold text-cyan-300">
                    ${a.expected_net_incremental_value.toFixed(2)}
                  </p>
                  <div className="space-y-1 text-xs text-slate-300 pt-2 border-t border-navy-700/60">
                    <div className="flex justify-between">
                      <span className="text-slate-400">P(book | action)</span>
                      <span className="font-mono">{(a.p_book_action * 100).toFixed(1)}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Attend Rate</span>
                      <span className="font-mono">{(a.attend_rate * 100).toFixed(0)}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Inc. Completions</span>
                      <span className="font-mono">{a.incremental_completions.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Discount / Contact</span>
                      <span className="font-mono">
                        ${a.discount_cost.toFixed(0)} / ${a.contact_cost.toFixed(0)}
                      </span>
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-400 pt-1">{a.eligibility_reason}</p>
                </Card>
              );
            })}
          </div>
        </div>
      ) : null}
    </div>
  );
};
