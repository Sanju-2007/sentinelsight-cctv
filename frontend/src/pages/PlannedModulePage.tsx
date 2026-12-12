import { Layers } from "lucide-react";
import { StatusPill } from "../components/StatusPill";
import type { NavSection } from "../types/api";

interface PlannedModulePageProps {
  title: string;
  phase: string;
  description: string;
  deliverables: string[];
  onNavigate: (section: NavSection) => void;
}

export function PlannedModulePage({
  title,
  phase,
  description,
  deliverables,
  onNavigate,
}: PlannedModulePageProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#DBEAFE] pb-4">
        <div>
          <h1
            id="main-content"
            tabIndex={-1}
            className="text-2xl font-bold tracking-tight text-[#0A0A0A]"
          >
            {title}
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">{description}</p>
        </div>
        <StatusPill status="not_configured" label={`Scheduled: ${phase}`} />
      </div>

      <section className="rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-6">
        <div className="flex items-start gap-3">
          <span
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[#1D4ED8] text-white"
            aria-hidden="true"
          >
            <Layers className="h-5 w-5" />
          </span>
          <div>
            <h2 className="text-base font-bold text-[#0A0A0A]">
              Module Ready for {phase} Integration
            </h2>
            <p className="mt-1 text-sm text-[#1E3A8A]">
              In accordance with the Phase 1 foundation architecture, no simulated camera frames, fabricated detections, or mock theft alerts are shown here. Relational tables for this module are already provisioned in PostgreSQL.
            </p>
          </div>
        </div>

        <ul className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          {deliverables.map((item) => (
            <li
              key={item}
              className="rounded-lg border border-[#DBEAFE] bg-white px-4 py-3 text-sm font-medium text-[#0A0A0A]"
            >
              {item}
            </li>
          ))}
        </ul>

        <div className="mt-6 flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => onNavigate("overview")}
            className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1E40AF]"
          >
            Back to Overview
          </button>
          <button
            type="button"
            onClick={() => onNavigate("cameras")}
            className="rounded-lg border border-[#0A0A0A] bg-white px-4 py-2 text-sm font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
          >
            Configure Cameras
          </button>
        </div>
      </section>
    </div>
  );
}
