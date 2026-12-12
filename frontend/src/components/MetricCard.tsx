import type { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: number | string;
  caption: string;
  icon: ReactNode;
  accent?: "blue" | "black" | "outline";
}

export function MetricCard({
  label,
  value,
  caption,
  icon,
  accent = "outline",
}: MetricCardProps) {
  const cardClass =
    accent === "blue"
      ? "border-[#1D4ED8] bg-[#EFF6FF]"
      : accent === "black"
        ? "border-[#0A0A0A] bg-white"
        : "border-[#DBEAFE] bg-white";

  const iconClass =
    accent === "black"
      ? "bg-[#0A0A0A] text-white"
      : "bg-[#1D4ED8] text-white";

  return (
    <article
      className={`flex flex-col justify-between rounded-xl border p-5 transition-colors ${cardClass}`}
    >
      <div className="flex items-start justify-between gap-3">
        <p className="text-sm font-semibold text-[#1E3A8A]">{label}</p>
        <span
          className={`inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${iconClass}`}
          aria-hidden="true"
        >
          {icon}
        </span>
      </div>
      <div className="mt-4">
        <p className="text-3xl font-bold tracking-tight text-[#0A0A0A]">
          {value}
        </p>
        <p className="mt-1 text-xs font-medium text-[#1E3A8A]">{caption}</p>
      </div>
    </article>
  );
}
