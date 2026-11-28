import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  Users,
  ShieldAlert,
  Wrench,
  Layers,
  Target,
  Sliders,
  FlaskConical,
  BarChart3,
  Activity,
} from "lucide-react";
import { api } from "./api/client";
import type { HealthResponse } from "./types/api";
import { OverviewPage } from "./pages/OverviewPage";
import { CustomerIntelligencePage } from "./pages/CustomerIntelligencePage";
import { ChurnIntelligencePage } from "./pages/ChurnIntelligencePage";
import { WalletGapPage } from "./pages/WalletGapPage";
import { SegmentsPage } from "./pages/SegmentsPage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { SimulatorPage } from "./pages/SimulatorPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { GovernancePage } from "./pages/GovernancePage";

type NavKey =
  | "overview"
  | "customers"
  | "churn"
  | "wallet-gap"
  | "segments"
  | "recommendations"
  | "simulator"
  | "experiments"
  | "model-performance"
  | "governance";

const NAV_ITEMS: { key: NavKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "customers", label: "Customers", icon: Users },
  { key: "churn", label: "Churn Intelligence", icon: ShieldAlert },
  { key: "wallet-gap", label: "Wallet Gap Analysis", icon: Wrench },
  { key: "segments", label: "Customer Segments", icon: Layers },
  { key: "recommendations", label: "Win-Back Recommendations", icon: Target },
  { key: "simulator", label: "What-If Simulator", icon: Sliders },
  { key: "experiments", label: "Experiment Analytics", icon: FlaskConical },
  { key: "model-performance", label: "Model Performance", icon: BarChart3 },
  { key: "governance", label: "Data Quality & Risks", icon: Activity },
];

export function App() {
  const [activeNav, setActiveNav] = useState<NavKey>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const renderPage = () => {
    switch (activeNav) {
      case "overview":
        return <OverviewPage />;
      case "customers":
        return <CustomerIntelligencePage />;
      case "churn":
        return <ChurnIntelligencePage />;
      case "wallet-gap":
        return <WalletGapPage />;
      case "segments":
        return <SegmentsPage />;
      case "recommendations":
        return <RecommendationsPage />;
      case "simulator":
        return <SimulatorPage />;
      case "experiments":
        return <ExperimentsPage />;
      case "model-performance":
        return <ModelPerformancePage />;
      case "governance":
        return <GovernancePage />;
    }
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="lg:w-64 shrink-0 border-b lg:border-b-0 lg:border-r border-navy-700/80 bg-navy-900/95 flex flex-col">
        <div className="px-5 py-4 border-b border-navy-700/80 flex items-center gap-2.5">
          <div className="rounded-lg bg-cyan-500/15 p-1.5 border border-cyan-500/30">
            <Activity className="h-5 w-5 text-cyan-400" />
          </div>
          <div>
            <div className="font-semibold tracking-tight text-slate-50 leading-tight">ServicePulse AI</div>
            <div className="text-[11px] text-cyan-300 font-medium">V2 Dealership Intelligence</div>
          </div>
        </div>

        <nav className="flex-1 p-3 flex lg:flex-col gap-1 overflow-x-auto" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.key;
            return (
              <button
                key={item.key}
                onClick={() => setActiveNav(item.key)}
                className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                    : "text-slate-300 hover:bg-navy-800 hover:text-slate-100 border border-transparent"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-400"}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="hidden lg:block p-4 border-t border-navy-700/80 text-[11px] text-slate-400 space-y-1">
          <div className="flex items-center gap-1.5">
            <span className={`h-2 w-2 rounded-full ${health?.status === "ok" ? "bg-emerald-400" : "bg-amber-400"}`} />
            <span>{health ? `${health.customers_count.toLocaleString()} Customers Ready` : "API Connecting..."}</span>
          </div>
          <p className="text-slate-500">Synthetic V2 Data · Simulation Only</p>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-5 lg:p-7 max-w-[1600px] w-full mx-auto space-y-5">
        <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 px-4 py-2 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
          <span>
            <strong>Simulated Demo Environment:</strong> All customer records, churn scores, uplift estimates, and intervention outcomes are synthetic V2 data.
          </span>
          <span className="font-mono text-[11px] text-amber-300/90">Synthetic V2 · No Real PII</span>
        </div>
        {renderPage()}
      </main>
    </div>
  );
}

export default App;
