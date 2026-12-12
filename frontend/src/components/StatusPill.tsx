import { CheckCircle2, CircleDashed, AlertCircle, PowerOff } from "lucide-react";

interface StatusPillProps {
  status: string;
  label?: string;
}

export function StatusPill({ status, label }: StatusPillProps) {
  const normalized = status.toLowerCase();
  const display = label ?? status.replace(/_/g, " ");

  if (
    normalized === "healthy" ||
    normalized === "connected" ||
    normalized === "implemented" ||
    normalized === "ready"
  ) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-[#1D4ED8] px-2.5 py-0.5 text-xs font-semibold text-white">
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        <span className="capitalize">{display}</span>
      </span>
    );
  }

  if (normalized === "reconnecting" || normalized === "connecting") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-[#1D4ED8] bg-[#EFF6FF] px-2.5 py-0.5 text-xs font-semibold text-[#1D4ED8]">
        <CircleDashed className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
        <span className="capitalize">{display}</span>
      </span>
    );
  }

  if (normalized === "disconnected" || normalized === "unavailable" || normalized === "error") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-[#0A0A0A] bg-[#0A0A0A] px-2.5 py-0.5 text-xs font-semibold text-white">
        <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
        <span className="capitalize">{display}</span>
      </span>
    );
  }

  if (normalized === "disabled") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-[#0A0A0A] bg-white px-2.5 py-0.5 text-xs font-semibold text-[#0A0A0A]">
        <PowerOff className="h-3.5 w-3.5" aria-hidden="true" />
        <span className="capitalize">{display}</span>
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[#BFDBFE] bg-[#EFF6FF] px-2.5 py-0.5 text-xs font-semibold text-[#1E3A8A]">
      <CircleDashed className="h-3.5 w-3.5" aria-hidden="true" />
      <span className="capitalize">{display}</span>
    </span>
  );
}
