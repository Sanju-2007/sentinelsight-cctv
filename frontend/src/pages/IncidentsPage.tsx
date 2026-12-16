import { useEffect, useId, useMemo, useState } from "react";
import { CheckCircle2, Eye, EyeOff, ShieldAlert, UserSquare2, XCircle } from "lucide-react";
import { StatusPill } from "../components/StatusPill";
import { apiClient } from "../services/apiClient";
import type {
  CameraRecord,
  IncidentDetail,
  IncidentSummary,
} from "../types/api";

interface IncidentsPageProps {
  cameras: CameraRecord[];
  incidents: IncidentSummary[];
  onRefresh: () => Promise<void>;
}

export function IncidentsPage({
  cameras,
  incidents,
  onRefresh,
}: IncidentsPageProps) {
  const catFilterId = useId();
  const statusFilterId = useId();
  const camFilterId = useId();
  const startFilterId = useId();
  const endFilterId = useId();
  const notesId = useId();

  const [categoryFilter, setCategoryFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [cameraFilter, setCameraFilter] = useState("");
  const [startTimeFilter, setStartTimeFilter] = useState("");
  const [endTimeFilter, setEndTimeFilter] = useState("");
  const [page, setPage] = useState(1);
  const PAGE_SIZE = 20;

  const [selectedId, setSelectedId] = useState<string>("");
  const [detailState, setDetailState] = useState<IncidentDetail | null>(null);
  const [reviewNotes, setReviewNotes] = useState("");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [revealedFaces, setRevealedFaces] = useState<Record<string, boolean>>({});

  const filteredIncidents = useMemo(() => {
    const startMs = startTimeFilter ? new Date(startTimeFilter).getTime() : null;
    const endMs = endTimeFilter ? new Date(endTimeFilter).getTime() : null;
    return incidents.filter((inc) => {
      if (categoryFilter && inc.event_category !== categoryFilter) return false;
      if (statusFilter && inc.review_status !== statusFilter) return false;
      if (cameraFilter && inc.camera_id !== cameraFilter) return false;
      const incMs = new Date(inc.started_at).getTime();
      if (startMs !== null && !Number.isNaN(startMs) && incMs < startMs) return false;
      if (endMs !== null && !Number.isNaN(endMs) && incMs > endMs) return false;
      return true;
    });
  }, [incidents, categoryFilter, statusFilter, cameraFilter, startTimeFilter, endTimeFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredIncidents.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pagedIncidents = useMemo(() => {
    const startIdx = (safePage - 1) * PAGE_SIZE;
    return filteredIncidents.slice(startIdx, startIdx + PAGE_SIZE);
  }, [filteredIncidents, safePage]);

  const activeSelectedId = useMemo(() => {
    if (selectedId && filteredIncidents.some((i) => i.id === selectedId)) {
      return selectedId;
    }
    return filteredIncidents[0]?.id ?? "";
  }, [selectedId, filteredIncidents]);

  const detail =
    activeSelectedId && detailState?.id === activeSelectedId ? detailState : null;

  useEffect(() => {
    if (!activeSelectedId) return;
    let cancelled = false;
    apiClient
      .getIncidentDetail(activeSelectedId)
      .then((res) => {
        if (!cancelled) setDetailState(res);
      })
      .catch(() => {
        if (!cancelled) setDetailState(null);
      });
    return () => {
      cancelled = true;
    };
  }, [activeSelectedId]);

  const handleReviewAction = async (
    action: "reviewed" | "escalated" | "needs_investigation" | "dismissed"
  ) => {
    if (!detail) return;
    setReviewBusy(true);
    setError(null);
    try {
      const updated =
        action === "dismissed"
          ? await apiClient.dismissIncident(detail.id, reviewNotes)
          : await apiClient.reviewIncident(detail.id, action, reviewNotes);
      setDetailState(updated);
      setReviewNotes("");
      await onRefresh();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to submit reviewer action"
      );
    } finally {
      setReviewBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DBEAFE] pb-4">
        <div>
          <h1
            id="main-content"
            tabIndex={-1}
            className="text-2xl font-bold tracking-tight text-[#0A0A0A]"
          >
            Alerts &amp; Review
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">
            Review flagged clips, snapshots, and decide whether an alert needs follow-up or was a false alarm.
          </p>
        </div>
        <span className="font-mono text-xs font-semibold text-[#1E3A8A]">
          {filteredIncidents.length} alert(s)
        </span>
      </div>

      {/* Filters */}
      <section
        aria-label="Incident Filters"
        className="grid grid-cols-1 gap-3 rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-4 sm:grid-cols-2 lg:grid-cols-6"
      >
        <div>
          <label htmlFor={catFilterId} className="block text-xs font-bold text-[#0A0A0A]">
            Event Category
          </label>
          <select
            id={catFilterId}
            value={categoryFilter}
            onChange={(e) => {
              setCategoryFilter(e.target.value);
              setPage(1);
            }}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-1.5 text-xs font-medium"
          >
            <option value="">All Categories</option>
            <option value="possible_item_concealment">Possible Item Concealment</option>
            <option value="possible_restricted_area_entry">Possible Restricted Entry</option>
            <option value="unattended_object_detected">Unattended Object</option>
            <option value="possible_person_fall">Possible Person Fall</option>
            <option value="unusual_shelf_interaction">Unusual Shelf Interaction</option>
            <option value="zone_dwell_detected">Extended Stay in Zone</option>
            <option value="holding_object_detected">Holding Object Detected</option>
            <option value="hand_raised_detected">Hand Raised / Waving</option>
            <option value="jumping_detected">Jumping Activity</option>
            <option value="running_detected">Running Activity</option>
            <option value="suspicious_activity_detected">Suspicious Activity</option>
            <option value="possible_physical_altercation">Possible Physical Altercation</option>
          </select>
        </div>

        <div>
          <label htmlFor={statusFilterId} className="block text-xs font-bold text-[#0A0A0A]">
            Review Status
          </label>
          <select
            id={statusFilterId}
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setPage(1);
            }}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-1.5 text-xs font-medium"
          >
            <option value="">All Statuses</option>
            <option value="pending_review">Pending Review</option>
            <option value="reviewed">Reviewed</option>
            <option value="dismissed">Dismissed (False Alert)</option>
            <option value="escalated">Escalated</option>
            <option value="needs_investigation">Needs Investigation</option>
          </select>
        </div>

        <div>
          <label htmlFor={camFilterId} className="block text-xs font-bold text-[#0A0A0A]">
            Camera
          </label>
          <select
            id={camFilterId}
            value={cameraFilter}
            onChange={(e) => {
              setCameraFilter(e.target.value);
              setPage(1);
            }}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-1.5 text-xs font-medium"
          >
            <option value="">All Cameras</option>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.camera_code} — {c.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor={startFilterId} className="block text-xs font-bold text-[#0A0A0A]">
            From Date &amp; Time
          </label>
          <input
            id={startFilterId}
            type="datetime-local"
            value={startTimeFilter}
            onChange={(e) => {
              setStartTimeFilter(e.target.value);
              setPage(1);
            }}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-2.5 py-1.5 text-xs font-medium"
          />
        </div>

        <div>
          <label htmlFor={endFilterId} className="block text-xs font-bold text-[#0A0A0A]">
            To Date &amp; Time
          </label>
          <input
            id={endFilterId}
            type="datetime-local"
            value={endTimeFilter}
            onChange={(e) => {
              setEndTimeFilter(e.target.value);
              setPage(1);
            }}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-2.5 py-1.5 text-xs font-medium"
          />
        </div>

        <div className="flex items-end">
          <button
            type="button"
            onClick={() => {
              setCategoryFilter("");
              setStatusFilter("");
              setCameraFilter("");
              setStartTimeFilter("");
              setEndTimeFilter("");
              setPage(1);
            }}
            className="w-full rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
          >
            Clear Filters
          </button>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#0A0A0A]"
        >
          {error}
        </div>
      )}

      {filteredIncidents.length === 0 ? (
        <section className="rounded-xl border border-dashed border-[#BFDBFE] bg-[#F4F8FF] p-10 text-center">
          <ShieldAlert className="mx-auto h-8 w-8 text-[#1D4ED8]" aria-hidden="true" />
          <p className="mt-3 text-sm font-bold text-[#0A0A0A]">
            No alerts match the current filters
          </p>
          <p className="mt-1 text-xs text-[#1E3A8A]">
            Upload a video in Watch &amp; Track and click &ldquo;Check for Alerts&rdquo; to inspect flagged moments.
          </p>
        </section>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
          {/* Incident List */}
          <section
            aria-label="Incident Queue"
            className="space-y-2.5 lg:col-span-2"
          >
            <ul className="space-y-2.5 max-h-[760px] overflow-y-auto pr-1">
              {pagedIncidents.map((inc) => {
                const isSelected = inc.id === detail?.id;
                return (
                  <li key={inc.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(inc.id)}
                      className={`w-full rounded-xl border p-3.5 text-left transition-colors ${
                        isSelected
                          ? "border-[#1D4ED8] bg-[#EFF6FF]"
                          : "border-[#DBEAFE] bg-white hover:bg-[#F4F8FF]"
                      }`}
                    >
                      <div className="flex items-start gap-3">
                        {inc.thumbnail_url ? (
                          <img
                            src={inc.thumbnail_url}
                            alt={`Snapshot for ${inc.incident_code}`}
                            className="h-14 w-20 shrink-0 rounded-md border border-[#DBEAFE] object-cover bg-[#0A0A0A]"
                          />
                        ) : (
                          <div className="flex h-14 w-20 shrink-0 items-center justify-center rounded-md bg-[#0A0A0A] text-[10px] font-bold text-white">
                            NO IMG
                          </div>
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center justify-between gap-1">
                            <span className="font-mono text-xs font-bold text-[#1D4ED8]">
                              {inc.incident_code}
                            </span>
                            <StatusPill status={inc.review_status} />
                          </div>
                          <p className="mt-1 truncate text-sm font-bold text-[#0A0A0A]">
                            {inc.event_category.replace(/_/g, " ")}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] text-[#1E3A8A]">
                            {inc.camera_code ?? "Uploaded Video"} •{" "}
                            {inc.local_track_label ?? "Scene"} •{" "}
                            {new Date(inc.started_at).toLocaleString()}
                            {inc.face_url ? " • Face Crop" : ""}
                          </p>
                        </div>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
            {totalPages > 1 && (
              <div className="flex items-center justify-between border-t border-[#DBEAFE] pt-2 text-xs">
                <button
                  type="button"
                  disabled={safePage <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="rounded-lg border border-[#0A0A0A] bg-white px-3 py-1 font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-40"
                >
                  Previous
                </button>
                <span className="font-mono text-[#1E3A8A]">
                  Page {safePage} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={safePage >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="rounded-lg border border-[#0A0A0A] bg-white px-3 py-1 font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            )}
          </section>

          {/* Incident Details */}
          {detail && (
            <section
              aria-labelledby="incident-detail-heading"
              className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-5 lg:col-span-3"
            >
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#DBEAFE] pb-3">
                <div>
                  <span className="font-mono text-xs font-bold text-[#1D4ED8]">
                    {detail.incident_code}
                  </span>
                  <h2
                    id="incident-detail-heading"
                    className="text-lg font-bold capitalize text-[#0A0A0A]"
                  >
                    {detail.event_category.replace(/_/g, " ")}
                  </h2>
                </div>
                <StatusPill status={detail.review_status} />
              </div>

              {/* Visual Evidence */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <p className="mb-1.5 text-xs font-bold text-[#0A0A0A]">
                    Evidence Snapshot
                  </p>
                  {detail.thumbnail_url ? (
                    <img
                      src={detail.thumbnail_url}
                      alt={`Evidence snapshot for ${detail.incident_code}`}
                      className="aspect-video w-full rounded-lg border border-[#0A0A0A] object-cover bg-[#0A0A0A]"
                    />
                  ) : (
                    <div className="flex aspect-video items-center justify-center rounded-lg bg-[#0A0A0A] text-xs text-white">
                      No snapshot captured
                    </div>
                  )}
                </div>

                <div>
                  <p className="mb-1.5 text-xs font-bold text-[#0A0A0A]">
                    Associated Evidence Clip
                  </p>
                  {detail.clip_url ? (
                    <video
                      key={detail.id}
                      controls
                      preload="metadata"
                      src={detail.clip_url}
                      className="aspect-video w-full rounded-lg border border-[#0A0A0A] bg-black"
                    >
                      Browser video playback unsupported.
                    </video>
                  ) : (
                    <div className="flex aspect-video items-center justify-center rounded-lg bg-[#0A0A0A] px-3 text-center text-xs text-white">
                      No clip available (or restricted to authorized reviewers)
                    </div>
                  )}
                </div>
              </div>

              {/* Authorized Person Face Crop (Detection Only, Audit Logged) */}
              {detail.face_url && (
                <div className="rounded-xl border border-[#1D4ED8] bg-[#F4F8FF] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <UserSquare2 className="h-4 w-4 text-[#1D4ED8]" aria-hidden="true" />
                      <div>
                        <p className="text-xs font-bold text-[#0A0A0A]">
                          Detected Person Face Capture
                        </p>
                        <p className="text-[11px] text-[#1E3A8A]">
                          {detail.confidence_breakdown?.face_crop_method === "scrfd_face_detector"
                            ? `SCRFD/RetinaFace detection (conf ${String(detail.confidence_breakdown.face_confidence ?? "n/a")}) — detection only, no biometric matching`
                            : "Upper-body head crop fallback (SCRFD face detector fallback) — audit-logged review access"}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        setRevealedFaces((prev) => ({
                          ...prev,
                          [detail.id]: !prev[detail.id],
                        }))
                      }
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#1D4ED8] bg-white px-3 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF]"
                    >
                      {revealedFaces[detail.id] ? (
                        <>
                          <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Hide Face</span>
                        </>
                      ) : (
                        <>
                          <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Reveal Face Capture</span>
                        </>
                      )}
                    </button>
                  </div>

                  {revealedFaces[detail.id] ? (
                    <div className="mt-3 flex flex-wrap items-center gap-4">
                      <img
                        src={detail.face_url}
                        alt={`Detected person face crop for ${detail.incident_code}`}
                        className="h-36 w-36 rounded-lg border border-[#0A0A0A] bg-[#0A0A0A] object-cover"
                      />
                      <div className="text-xs text-[#1E3A8A] space-y-1">
                        <p className="font-bold text-[#0A0A0A]">
                          Track: {detail.local_track_label ?? "Unknown"}
                        </p>
                        <p>
                          Extractor:{" "}
                          <span className="font-mono">
                            {String(detail.confidence_breakdown?.face_detector_version ?? "n/a")}
                          </span>
                        </p>
                        <p>Access is restricted to authorized reviewers and recorded in audit logs.</p>
                      </div>
                    </div>
                  ) : (
                    <p className="mt-2 text-xs text-[#1E3A8A]">
                      Hidden for privacy until an authorized reviewer clicks &ldquo;Reveal Face Capture&rdquo;.
                    </p>
                  )}
                </div>
              )}

              {/* Evidence Summary & Uncertainty */}
              <div className="rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-4 space-y-2 text-xs">
                <p className="font-bold text-[#0A0A0A]">
                  Evidence Summary:{" "}
                  <span className="font-normal">
                    {detail.evidence_summary ?? "No summary recorded."}
                  </span>
                </p>
                <p className="font-bold text-[#1E3A8A]">
                  Uncertainty &amp; Limitations:{" "}
                  <span className="font-normal">
                    {detail.uncertainty_notes ?? "None"}
                  </span>
                </p>
                <div className="flex flex-wrap gap-3 pt-1 font-mono text-[11px] text-[#0A0A0A]">
                  <span>Verification: {detail.verification_status}</span>
                  <span>Model: {detail.model_version ?? "n/a"}</span>
                  <span>Rule v{detail.rule_version ?? 1}</span>
                </div>
              </div>

              {/* Supporting Observations & Confidence Breakdown */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 text-xs">
                <div className="rounded-lg border border-[#DBEAFE] p-3">
                  <h3 className="font-bold text-[#0A0A0A]">
                    Supporting AI Observations ({detail.observations.length})
                  </h3>
                  <ul className="mt-2 space-y-1 font-mono text-[11px] text-[#1E3A8A]">
                    {detail.observations.map((obs) => (
                      <li key={obs.id}>• {obs.label}</li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg border border-[#DBEAFE] p-3">
                  <h3 className="font-bold text-[#0A0A0A]">
                    Model Confidence Breakdown
                  </h3>
                  <dl className="mt-2 space-y-1 font-mono text-[11px]">
                    {Object.entries(detail.confidence_breakdown).map(([k, v]) => (
                      <div key={k} className="flex justify-between">
                        <dt className="text-[#1E3A8A]">{k}</dt>
                        <dd className="font-bold text-[#0A0A0A]">{String(v)}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              </div>

              {/* Authorized Human Review Controls */}
              <div className="border-t border-[#DBEAFE] pt-4 space-y-3">
                <label
                  htmlFor={notesId}
                  className="block text-xs font-bold text-[#0A0A0A]"
                >
                  Reviewer Notes
                </label>
                <textarea
                  id={notesId}
                  rows={2}
                  placeholder="Enter review observations or false-alert rationale..."
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  className="w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-xs text-[#0A0A0A]"
                />

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleReviewAction("reviewed")}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Mark Reviewed</span>
                  </button>
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleReviewAction("needs_investigation")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#1D4ED8] bg-white px-3 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                  >
                    <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Needs Investigation</span>
                  </button>
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleReviewAction("escalated")}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#0A0A0A] px-3 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
                  >
                    <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Escalate</span>
                  </button>
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleReviewAction("dismissed")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-50"
                  >
                    <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Dismiss False Alert</span>
                  </button>
                </div>

                {detail.reviews.length > 0 && (
                  <div className="pt-2">
                    <h4 className="text-xs font-bold text-[#1E3A8A]">
                      Review History
                    </h4>
                    <ul className="mt-1.5 space-y-1 text-xs">
                      {detail.reviews.map((r) => (
                        <li
                          key={r.id}
                          className="rounded border border-[#DBEAFE] bg-[#F4F8FF] px-3 py-1.5"
                        >
                          <span className="font-mono font-bold text-[#1D4ED8]">
                            {r.action}
                          </span>
                          {r.notes && <span className="ml-2">— {r.notes}</span>}
                          <span className="ml-2 font-mono text-[11px] text-[#1E3A8A]">
                            ({new Date(r.reviewed_at).toLocaleString()})
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
