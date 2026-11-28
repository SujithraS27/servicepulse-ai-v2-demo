import React, { useEffect, useState } from "react";
import { Search, ChevronLeft, ChevronRight, ShieldAlert, Car, CheckCircle2, XCircle } from "lucide-react";
import { api } from "../api/client";
import type { CustomerDetailResponse, CustomerListItem } from "../types/api";
import { Badge, Card, ErrorState, LoadingState } from "../components/ui";
import { WhyActionPanel } from "../components/WhyActionPanel";

const RISK_VARIANT: Record<string, "high" | "medium" | "low"> = {
  High: "high",
  Medium: "medium",
  Low: "low",
};

export const CustomerIntelligencePage: React.FC = () => {
  const [items, setItems] = useState<CustomerListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("all");
  const [dealerFilter, setDealerFilter] = useState("all");
  const [segmentFilter, setSegmentFilter] = useState("all");
  const [catFilter, setCatFilter] = useState("all");
  const [sortBy, setSortBy] = useState("churn_prob");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<CustomerDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const loadList = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.customers({
        search: search || undefined,
        risk_category: riskFilter,
        dealership_id: dealerFilter !== "all" ? Number(dealerFilter) : undefined,
        segment: segmentFilter,
        service_category: catFilter,
        sort_by: sortBy,
        sort_dir: sortDir,
        page,
        page_size: 12,
      });
      setItems(res.items);
      setTotal(res.total);
      if (res.items.length > 0 && selectedId === null) {
        setSelectedId(res.items[0].customer_id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load customers");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadList();
  }, [page, riskFilter, dealerFilter, segmentFilter, catFilter, sortBy, sortDir]);

  useEffect(() => {
    if (selectedId === null) return;
    let active = true;
    setDetailLoading(true);
    api
      .customerDetail(selectedId)
      .then((d) => {
        if (active) setDetail(d);
      })
      .catch(() => {
        if (active) setDetail(null);
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedId]);

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir(sortDir === "desc" ? "asc" : "desc");
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / 12));

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-50">Customer Intelligence</h1>
          <p className="text-sm text-slate-400">
            Live V2 database records scored with calibrated CatBoost churn risk &amp; 5-arm T-learner policy rules.
          </p>
        </div>
        <Badge variant="cyan">{total.toLocaleString()} customers matched</Badge>
      </div>

      {/* Filters */}
      <Card className="p-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-6">
          <div className="md:col-span-2 flex items-center gap-2 rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5">
            <Search className="h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && (setPage(1), void loadList())}
              placeholder="Search ID, name, make, model..."
              className="w-full bg-transparent text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
            />
            <button
              onClick={() => {
                setPage(1);
                void loadList();
              }}
              className="rounded bg-cyan-500/20 px-2.5 py-1 text-xs font-medium text-cyan-300 hover:bg-cyan-500/30"
            >
              Go
            </button>
          </div>
          <select
            value={riskFilter}
            onChange={(e) => {
              setPage(1);
              setRiskFilter(e.target.value);
            }}
            aria-label="Filter by Churn Risk"
            className="rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5 text-sm text-slate-200"
          >
            <option value="all">All Risk Tiers</option>
            <option value="High">High Risk (&ge;65%)</option>
            <option value="Medium">Medium Risk (45–64%)</option>
            <option value="Low">Low Risk (&lt;45%)</option>
          </select>
          <select
            value={dealerFilter}
            onChange={(e) => {
              setPage(1);
              setDealerFilter(e.target.value);
            }}
            aria-label="Filter by Dealership"
            className="rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5 text-sm text-slate-200"
          >
            <option value="all">All Dealerships</option>
            <option value="1">Dealership 1</option>
            <option value="2">Dealership 2</option>
            <option value="3">Dealership 3</option>
            <option value="4">Dealership 4</option>
            <option value="5">Dealership 5</option>
          </select>
          <select
            value={segmentFilter}
            onChange={(e) => {
              setPage(1);
              setSegmentFilter(e.target.value);
            }}
            aria-label="Filter by Segment"
            className="rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5 text-sm text-slate-200"
          >
            <option value="all">All Uplift Segments</option>
            <option value="Persuadables">Persuadables</option>
            <option value="Sure Things">Sure Things</option>
            <option value="Lost Causes">Lost Causes</option>
            <option value="Sleeping Dogs">Sleeping Dogs</option>
          </select>
          <select
            value={catFilter}
            onChange={(e) => {
              setPage(1);
              setCatFilter(e.target.value);
            }}
            aria-label="Filter by Service Category Gap"
            className="rounded-lg border border-navy-600 bg-navy-950 px-3 py-1.5 text-sm text-slate-200"
          >
            <option value="all">All Category Gaps</option>
            <option value="oil_filters">Oil &amp; Filters</option>
            <option value="brakes">Brakes</option>
            <option value="tyres">Tyres</option>
            <option value="battery">Battery</option>
            <option value="ac_service">Air Conditioning</option>
            <option value="belts_hoses">Belts &amp; Hoses</option>
          </select>
        </div>
      </Card>

      {error ? (
        <ErrorState message={error} onRetry={loadList} />
      ) : loading ? (
        <LoadingState message="Fetching scored customer records..." />
      ) : items.length === 0 ? (
        <Card className="p-10 text-center text-sm text-slate-400">
          No customers match the active filters. Try clearing one or more filter criteria.
        </Card>
      ) : (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* Customer Table */}
          <Card className="xl:col-span-7 overflow-hidden">
            <div className="table-wrapper max-h-[560px]" tabIndex={0} role="region" aria-label="Customer Intelligence Table">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-navy-600 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3 cursor-pointer hover:text-cyan-300" onClick={() => toggleSort("name")}>
                      Customer
                    </th>
                    <th className="px-3 py-3">Vehicle</th>
                    <th className="px-3 py-3 cursor-pointer hover:text-cyan-300" onClick={() => toggleSort("churn_prob")}>
                      Churn Risk
                    </th>
                    <th className="px-3 py-3">Segment</th>
                    <th className="px-3 py-3">Action</th>
                    <th className="px-3 py-3 text-right cursor-pointer hover:text-cyan-300" onClick={() => toggleSort("net_value")}>
                      Sim. Net Val
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-navy-700/70">
                  {items.map((c) => {
                    const active = c.customer_id === selectedId;
                    return (
                      <tr
                        key={c.customer_id}
                        onClick={() => setSelectedId(c.customer_id)}
                        className={`cursor-pointer transition-colors ${
                          active ? "bg-cyan-500/10" : "hover:bg-navy-800/60"
                        }`}
                      >
                        <td className="px-4 py-2.5">
                          <div className="font-medium text-slate-100">{c.name}</div>
                          <div className="text-xs text-slate-400">ID #{c.customer_id} · {c.dealership_name}</div>
                        </td>
                        <td className="px-3 py-2.5 text-xs text-slate-300">
                          {c.vehicle_year ?? "—"} {c.vehicle_make ?? ""} {c.vehicle_model ?? ""}
                        </td>
                        <td className="px-3 py-2.5">
                          <Badge variant={RISK_VARIANT[c.risk_category] ?? "default"}>
                            {(c.churn_probability * 100).toFixed(1)}% {c.risk_category}
                          </Badge>
                        </td>
                        <td className="px-3 py-2.5 text-xs text-slate-300">{c.segment}</td>
                        <td className="px-3 py-2.5">
                          <Badge variant="teal">{c.recommended_action}</Badge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-xs text-cyan-300">
                          ${c.estimated_incremental_net_value.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="flex items-center justify-between border-t border-navy-600/70 px-4 py-2.5 text-xs text-slate-400">
              <span>
                Page {page} of {totalPages}
              </span>
              <div className="flex items-center gap-2">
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

          {/* Customer Profile Drilldown */}
          <Card className="xl:col-span-5 p-5 space-y-4">
            {detailLoading || !detail ? (
              <LoadingState message="Loading customer profile & AI explanation..." />
            ) : (
              <>
                <div className="flex items-start justify-between border-b border-navy-600/70 pb-3">
                  <div>
                    <h2 className="text-lg font-semibold text-slate-50">{detail.name}</h2>
                    <p className="text-xs text-slate-400">
                      Customer #{detail.customer_id} · {detail.dealership_name} ({detail.dealership_region})
                    </p>
                  </div>
                  <Badge variant={RISK_VARIANT[detail.risk_category] ?? "default"}>
                    {(detail.churn_probability * 100).toFixed(1)}% Skip Risk
                  </Badge>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-lg bg-navy-950/70 p-3 border border-navy-700/60">
                    <div className="flex items-center gap-1.5 text-slate-400">
                      <Car className="h-3.5 w-3.5 text-cyan-400" /> Vehicle
                    </div>
                    <p className="mt-1 font-medium text-slate-100">
                      {detail.vehicle.year ?? "N/A"} {detail.vehicle.make ?? "Unknown"} {detail.vehicle.model ?? ""}
                    </p>
                    <p className="text-slate-400">
                      Odometer: {detail.vehicle.odometer_imputed ? `${detail.vehicle.odometer_imputed.toLocaleString()} km` : "Unavailable"} · Warranty:{" "}
                      {detail.vehicle.warranty_active ? "Active" : "Expired"}
                    </p>
                  </div>
                  <div className="rounded-lg bg-navy-950/70 p-3 border border-navy-700/60">
                    <div className="text-slate-400">Service Dates</div>
                    <p className="mt-1 text-slate-200">Last: {detail.last_service_date ?? "Unavailable"}</p>
                    <p className="text-slate-200">Next Due: {detail.next_due_date ?? "Unavailable"}</p>
                  </div>
                </div>

                {/* Recommended Intervention */}
                <div className="rounded-lg border border-cyan-500/30 bg-cyan-950/15 p-3.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                      Recommended Intervention
                    </span>
                    <Badge variant="cyan">{detail.recommendation.display_action}</Badge>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-xs">
                    <div>
                      <span className="text-slate-400">Est. Book Prob</span>
                      <p className="font-mono text-slate-100">{(detail.recommendation.p_book_action * 100).toFixed(1)}%</p>
                    </div>
                    <div>
                      <span className="text-slate-400">Sim. Net Value</span>
                      <p className="font-mono text-teal-300">
                        ${detail.recommendation.estimated_incremental_net_value.toFixed(2)}
                      </p>
                    </div>
                    <div>
                      <span className="text-slate-400">Segment</span>
                      <p className="text-slate-100">{detail.segment}</p>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px] text-slate-300">
                    {detail.recommendation.eligible ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <XCircle className="h-3.5 w-3.5 text-rose-400" />
                    )}
                    <span>{detail.recommendation.eligibility_reason}</span>
                    <span className="text-slate-500">· {detail.recommendation.simulated_label}</span>
                  </div>
                </div>

                <WhyActionPanel detail={detail} />

                {/* Consent */}
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-400">Consent:</span>
                  <Badge variant={detail.consent.sms_consent ? "teal" : "muted"}>SMS {detail.consent.sms_consent ? "Yes" : "No"}</Badge>
                  <Badge variant={detail.consent.email_consent ? "teal" : "muted"}>Email {detail.consent.email_consent ? "Yes" : "No"}</Badge>
                  <Badge variant={detail.consent.call_consent ? "teal" : "muted"}>Call {detail.consent.call_consent ? "Yes" : "No"}</Badge>
                  {detail.consent.opted_out && <Badge variant="high">Opted Out</Badge>}
                </div>

                {/* TreeSHAP Risk Drivers */}
                <div>
                  <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                    <ShieldAlert className="h-3.5 w-3.5 text-cyan-400" /> SHAP Churn Risk Drivers (CatBoost TreeSHAP)
                  </h3>
                  <div className="space-y-1.5">
                    {detail.top_risk_factors.map((f) => {
                      const sv = (f as { shap_value?: number | null }).shap_value;
                      return (
                        <div key={f.feature} className="flex items-center justify-between rounded bg-navy-950/60 px-2.5 py-1.5 text-xs">
                          <span className="text-slate-200">{f.label}</span>
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-slate-400">{f.value !== null ? f.value : "N/A"}</span>
                            {sv !== undefined && sv !== null && (
                              <span className="font-mono text-[11px] text-cyan-300">
                                {sv >= 0 ? `+${sv.toFixed(3)}` : sv.toFixed(3)}
                              </span>
                            )}
                            <Badge variant={f.direction === "increases_risk" ? "high" : f.direction === "reduces_risk" ? "low" : "muted"}>
                              {f.direction === "increases_risk" ? "↑ Risk" : f.direction === "reduces_risk" ? "↓ Risk" : "Neutral"}
                            </Badge>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Service History & Declined Jobs */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
                  <div>
                    <h3 className="font-semibold uppercase tracking-wider text-slate-400 mb-1.5">Recent ROs</h3>
                    {detail.service_history.length === 0 ? (
                      <p className="text-slate-500">No prior repair orders recorded.</p>
                    ) : (
                      <ul className="space-y-1">
                        {detail.service_history.slice(0, 4).map((ro) => (
                          <li key={ro.ro_id} className="flex justify-between rounded bg-navy-950/60 px-2 py-1 text-slate-300">
                            <span>{ro.event_ts} ({ro.status})</span>
                            <span className="font-mono">{ro.final_total !== null ? `$${ro.final_total.toFixed(0)}` : "—"}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <div>
                    <h3 className="font-semibold uppercase tracking-wider text-slate-400 mb-1.5">Declined Jobs</h3>
                    {detail.declined_jobs.length === 0 ? (
                      <p className="text-slate-500">No declined jobs recorded.</p>
                    ) : (
                      <ul className="space-y-1">
                        {detail.declined_jobs.slice(0, 4).map((dj, i) => (
                          <li key={`${dj.ro_id}-${i}`} className="flex justify-between rounded bg-navy-950/60 px-2 py-1 text-slate-300">
                            <span className="truncate pr-2">{dj.description}</span>
                            <span className="font-mono text-amber-300">${dj.quoted_price.toFixed(0)}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              </>
            )}
          </Card>
        </div>
      )}
    </div>
  );
};
