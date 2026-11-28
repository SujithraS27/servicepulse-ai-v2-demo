import React from "react";
import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: (string | undefined | null | false)[]) {
  return twMerge(clsx(inputs));
}

export function Card({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-xl border border-navy-600/70 bg-navy-900/85 shadow-lg shadow-black/25",
        className
      )}
    >
      {children}
    </div>
  );
}

export function Badge({
  variant = "default",
  children,
  className,
}: {
  variant?: "default" | "high" | "medium" | "low" | "cyan" | "teal" | "muted";
  children: React.ReactNode;
  className?: string;
}) {
  const styles: Record<string, string> = {
    default: "bg-navy-700 text-slate-200 border-navy-600",
    high: "bg-rose-500/15 text-rose-300 border-rose-500/35",
    medium: "bg-amber-500/15 text-amber-300 border-amber-500/35",
    low: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
    cyan: "bg-cyan-500/15 text-cyan-300 border-cyan-500/35",
    teal: "bg-teal-500/15 text-teal-300 border-teal-500/35",
    muted: "bg-slate-800 text-slate-400 border-slate-700",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium",
        styles[variant],
        className
      )}
    >
      {children}
    </span>
  );
}

export function StatCard({
  label,
  value,
  sublabel,
  icon,
  simulated = false,
}: {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: React.ReactNode;
  simulated?: boolean;
}) {
  return (
    <Card className="p-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400 truncate">{label}</p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-50 truncate">{value}</p>
          {sublabel && <p className="mt-1 text-xs text-slate-400 truncate">{sublabel}</p>}
          {simulated && (
            <span className="mt-2 inline-block whitespace-nowrap rounded bg-cyan-500/10 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300 border border-cyan-500/20">
              Simulated Estimate
            </span>
          )}
        </div>
        {icon && (
          <div className="shrink-0 rounded-lg bg-navy-800 p-2 text-cyan-400 border border-navy-600/60">
            {icon}
          </div>
        )}
      </div>
    </Card>
  );
}

export function LoadingState({ message = "Loading intelligence data..." }: { message?: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-navy-600/60 bg-navy-900/60 p-12 text-center">
      <div className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
      <p className="mt-3 text-sm text-slate-300">{message}</p>
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-6 text-center">
      <p className="text-sm font-medium text-rose-300">Unable to load data: {message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-3 rounded-lg bg-rose-500/20 px-4 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/30 border border-rose-500/30"
        >
          Retry
        </button>
      )}
    </div>
  );
}
