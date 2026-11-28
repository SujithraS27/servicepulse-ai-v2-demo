import React from "react";
import type { CustomerDetailResponse } from "../types/api";
import { Badge } from "./ui";

interface Props {
  detail: CustomerDetailResponse;
}

export const WhyActionPanel: React.FC<Props> = ({ detail }) => {
  const comps = detail.action_comparisons ?? [];
  const chosen = comps.find((c) => c.action === detail.recommendation.recommended_action) ?? comps[0];
  const margin = 120.0;

  return (
    <div className="rounded-lg border border-navy-600/80 bg-navy-950/70 p-4 space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-navy-700/70 pb-2">
        <h3 className="font-semibold uppercase tracking-wider text-cyan-300">
          Why This Action? — {detail.recommendation.display_action}
        </h3>
        {detail.segment_borderline ? (
          <Badge variant="medium">{detail.segment_confidence ?? "Borderline — low assignment certainty"}</Badge>
        ) : (
          <Badge variant="teal">{detail.segment_confidence ?? "Clear margin from threshold"}</Badge>
        )}
      </div>

      {/* A. Churn Risk */}
      <div className="space-y-1">
        <div className="font-semibold text-slate-200">
          A. Churn Risk: {(detail.churn_probability * 100).toFixed(1)}% ({detail.risk_category})
        </div>
        <p className="text-slate-400">
          Top CatBoost TreeSHAP signals:{" "}
          {detail.top_risk_factors
            .slice(0, 3)
            .map((f) => {
              const sv = (f as { shap_value?: number | null }).shap_value;
              const svTxt = sv !== undefined && sv !== null ? ` (${sv >= 0 ? "+" : ""}${sv.toFixed(3)})` : "";
              return `${f.label}${svTxt}`;
            })
            .join(", ")}
        </p>
      </div>

      {/* B. Treatment Uplift */}
      <div className="space-y-1">
        <div className="font-semibold text-slate-200">
          B. Treatment Uplift vs. Reminder (distinct from churn probability)
        </div>
        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          {comps.map((c) => {
            const up = (c.p_book_action - c.p_book_reminder) * 100;
            return (
              <div key={c.action} className="flex items-center justify-between rounded bg-navy-900/80 px-2.5 py-1 border border-navy-700/50">
                <span className={c.action === detail.recommendation.recommended_action ? "text-cyan-300 font-medium" : "text-slate-300"}>
                  {c.display_action}
                </span>
                <span className="font-mono text-slate-200">
                  {up >= 0 ? "+" : ""}{up.toFixed(1)} pp · ${c.expected_net_incremental_value.toFixed(2)}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* C. Exact Financial Calculation */}
      {chosen && (
        <div className="space-y-1 pt-1 border-t border-navy-700/70">
          <div className="font-semibold text-slate-200">C. Financial Calculation (Backend Net-Value Engine)</div>
          <div className="rounded bg-navy-900/90 p-2.5 font-mono text-[11px] text-slate-200 overflow-x-auto">
            {detail.recommendation.recommended_action === "none" ? (
              <span>
                All contact suppressed ({detail.recommendation.eligibility_reason}) → Net Value = $0.00
              </span>
            ) : (
              <span>
                ({chosen.p_book_action.toFixed(4)} × {chosen.attend_rate.toFixed(2)} × (${margin.toFixed(0)} − ${chosen.discount_cost.toFixed(0)}))
                {" − "}
                ({chosen.p_book_reminder.toFixed(4)} × {chosen.attend_rate.toFixed(2)} × ${margin.toFixed(0)})
                {" − "}
                ${chosen.contact_cost.toFixed(2)}
                {" = "}
                <strong className="text-cyan-300">${chosen.expected_net_incremental_value.toFixed(2)}</strong>
              </span>
            )}
          </div>
          <p className="text-[11px] text-slate-400">
            Eligibility &amp; constraints: {detail.recommendation.eligibility_reason} (Segment: {detail.segment}, threshold margin{" "}
            {((detail.segment_threshold_margin ?? 0) * 100).toFixed(2)} pp).
          </p>
        </div>
      )}
    </div>
  );
};
