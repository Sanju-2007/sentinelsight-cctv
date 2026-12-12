import {
  Bell,
  Camera,
  Film,
  MessageSquareText,
  ShieldAlert,
  Sliders,
  Users,
  Wifi,
  WifiOff,
} from "lucide-react";
import { MetricCard } from "../components/MetricCard";
import { StatusPill } from "../components/StatusPill";
import type { NavSection, OverviewMetricsResponse } from "../types/api";

interface OverviewPageProps {
  overview: OverviewMetricsResponse | null;
  error: string | null;
  onNavigate: (section: NavSection) => void;
}

export function OverviewPage({
  overview,
  error,
  onNavigate,
}: OverviewPageProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DBEAFE] pb-4">
        <div>
          <h1
            id="main-content"
            tabIndex={-1}
            className="text-2xl font-bold tracking-tight text-[#0A0A0A]"
          >
            Surveillance Overview
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">
            Summary of connected cameras, uploaded videos, active tracks, and alerts waiting for review.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("live")}
          className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1E40AF]"
        >
          Upload &amp; Watch Video
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#0A0A0A]"
        >
          Unable to load live metrics: {error}
        </div>
      )}

      <section aria-labelledby="kpi-heading">
        <h2 id="kpi-heading" className="visually-hidden">
          Key Surveillance Metrics
        </h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
          <MetricCard
            label="Total Cameras"
            value={overview?.total_cameras ?? 0}
            caption="Registered sources"
            icon={<Camera className="h-4 w-4" />}
            accent="blue"
          />
          <MetricCard
            label="Connected"
            value={overview?.connected_cameras ?? 0}
            caption="Active streams"
            icon={<Wifi className="h-4 w-4" />}
          />
          <MetricCard
            label="Disconnected"
            value={overview?.disconnected_cameras ?? 0}
            caption="Offline or idle"
            icon={<WifiOff className="h-4 w-4" />}
            accent="black"
          />
          <MetricCard
            label="Active Tracks"
            value={overview?.active_tracks ?? 0}
            caption="Temporary local IDs"
            icon={<Users className="h-4 w-4" />}
          />
          <MetricCard
            label="Pending Review"
            value={overview?.events_requiring_review ?? 0}
            caption="Candidate incidents"
            icon={<ShieldAlert className="h-4 w-4" />}
          />
          <MetricCard
            label="Uploaded Videos"
            value={overview?.total_videos ?? 0}
            caption="Decoded recordings"
            icon={<Film className="h-4 w-4" />}
          />
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section
          aria-labelledby="quick-actions-heading"
          className="rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-5 flex flex-col justify-between"
        >
          <div>
            <h2
              id="quick-actions-heading"
              className="text-base font-bold text-[#0A0A0A]"
            >
              Monitoring Summary
            </h2>

            <dl className="mt-4 space-y-3">
              <div className="flex items-center justify-between rounded-lg border border-[#DBEAFE] bg-white px-3.5 py-2.5">
                <div className="flex items-center gap-2">
                  <MessageSquareText
                    className="h-4 w-4 text-[#1D4ED8]"
                    aria-hidden="true"
                  />
                  <dt className="text-sm font-semibold text-[#0A0A0A]">
                    Active Smart Rules
                  </dt>
                </div>
                <dd className="font-mono text-sm font-bold text-[#1D4ED8]">
                  {overview?.active_rules ?? 0}
                </dd>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-[#DBEAFE] bg-white px-3.5 py-2.5">
                <div className="flex items-center gap-2">
                  <Bell className="h-4 w-4 text-[#1D4ED8]" aria-hidden="true" />
                  <dt className="text-sm font-semibold text-[#0A0A0A]">
                    Unread Alerts
                  </dt>
                </div>
                <dd className="font-mono text-sm font-bold text-[#1D4ED8]">
                  {overview?.unread_notifications ?? 0}
                </dd>
              </div>
            </dl>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2 border-t border-[#DBEAFE] pt-3">
            <button
              type="button"
              onClick={() => onNavigate("nlp")}
              className="rounded-lg border border-[#1D4ED8] bg-white px-3 py-2 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF]"
            >
              Smart Rules
            </button>
            <button
              type="button"
              onClick={() => onNavigate("incidents")}
              className="rounded-lg bg-[#0A0A0A] px-3 py-2 text-xs font-semibold text-white hover:opacity-90"
            >
              Review Alerts
            </button>
            <button
              type="button"
              onClick={() => onNavigate("cameras")}
              className="rounded-lg border border-[#DBEAFE] bg-white px-3 py-2 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
            >
              Cameras
            </button>
            <button
              type="button"
              onClick={() => onNavigate("system")}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-[#DBEAFE] bg-white px-3 py-2 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
            >
              <Sliders className="h-3.5 w-3.5 text-[#1D4ED8]" aria-hidden="true" />
              <span>Settings</span>
            </button>
          </div>
        </section>

        <section
          aria-labelledby="cameras-overview-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 lg:col-span-2"
        >
          <div className="flex items-center justify-between gap-2">
            <h2
              id="cameras-overview-heading"
              className="text-base font-bold text-[#0A0A0A]"
            >
              Camera Registry
            </h2>
            <span className="text-xs font-semibold text-[#1E3A8A]">
              {overview?.cameras.length ?? 0} configured
            </span>
          </div>

          {!overview || overview.cameras.length === 0 ? (
            <div className="mt-4 rounded-lg border border-dashed border-[#BFDBFE] bg-[#F4F8FF] p-8 text-center">
              <p className="text-sm font-semibold text-[#0A0A0A]">
                No cameras registered yet
              </p>
              <p className="mt-1 text-xs text-[#1E3A8A]">
                Add a camera in Cameras or upload a recording in Watch &amp; Track to begin.
              </p>
              <button
                type="button"
                onClick={() => onNavigate("cameras")}
                className="mt-4 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
              >
                Register First Camera
              </button>
            </div>
          ) : (
            <div
              tabIndex={0}
              role="region"
              aria-labelledby="cameras-overview-heading"
              className="table-wrapper mt-4"
            >
              <table className="cctv-table text-left text-sm">
                <caption className="visually-hidden">
                  Configured cameras and current stream statuses
                </caption>
                <thead>
                  <tr className="border-b border-[#DBEAFE] bg-[#EFF6FF] text-xs font-bold uppercase tracking-wider text-[#1E3A8A]">
                    <th scope="col" className="px-3 py-2.5">
                      Code
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Name
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Location
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Type
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Status
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DBEAFE]">
                  {overview.cameras.map((cam) => (
                    <tr key={cam.id} className="hover:bg-[#F4F8FF]">
                      <th
                        scope="row"
                        className="px-3 py-2.5 font-mono text-xs font-bold text-[#0A0A0A]"
                      >
                        {cam.camera_code}
                      </th>
                      <td data-label="Name" className="px-3 py-2.5 font-medium">
                        {cam.name}
                      </td>
                      <td data-label="Location" className="px-3 py-2.5 text-[#1E3A8A]">
                        {cam.location}
                      </td>
                      <td
                        data-label="Type"
                        className="px-3 py-2.5 font-mono text-xs uppercase"
                      >
                        {cam.stream_type}
                      </td>
                      <td data-label="Status" className="px-3 py-2.5">
                        <StatusPill status={cam.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>

      <section
        aria-labelledby="audit-heading"
        className="rounded-xl border border-[#DBEAFE] bg-white p-5"
      >
        <div className="flex items-center justify-between">
          <h2 id="audit-heading" className="text-base font-bold text-[#0A0A0A]">
            Recent Activity
          </h2>
          <span className="text-xs font-medium text-[#1E3A8A]">
            Audit log
          </span>
        </div>

        {!overview || overview.recent_audit_events.length === 0 ? (
          <p className="mt-3 text-sm text-[#1E3A8A]">
            No configuration or review events logged yet.
          </p>
        ) : (
          <ul className="mt-3 divide-y divide-[#DBEAFE]">
            {overview.recent_audit_events.map((item) => (
              <li
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-sm"
              >
                <div className="flex items-center gap-2">
                  <span className="rounded bg-[#EFF6FF] px-2 py-0.5 font-mono text-xs font-semibold text-[#1D4ED8]">
                    {item.action}
                  </span>
                  <span className="font-medium text-[#0A0A0A]">
                    {item.actor_label}
                  </span>
                  <span className="text-xs text-[#1E3A8A]">
                    ({item.resource_type})
                  </span>
                </div>
                <time className="font-mono text-xs text-[#1E3A8A]">
                  {new Date(item.created_at).toLocaleString()}
                </time>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
