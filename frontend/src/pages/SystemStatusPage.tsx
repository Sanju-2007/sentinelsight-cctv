import { useState } from "react";
import { Box, ClipboardList, Gauge, Sliders } from "lucide-react";
import { StatusPill } from "../components/StatusPill";
import { apiClient } from "../services/apiClient";
import type {
  ActionModelHealthResponse,
  AuditSummaryItem,
  BenchmarkReport,
  DetectorHealthResponse,
  FaceDetectorHealthResponse,
  SystemSettings,
} from "../types/api";

interface SystemStatusPageProps {
  detectorHealth: DetectorHealthResponse | null;
  actionHealth: ActionModelHealthResponse | null;
  faceHealth: FaceDetectorHealthResponse | null;
  systemSettings: SystemSettings | null;
  error: string | null;
  onLoadDetector: () => Promise<DetectorHealthResponse>;
  onLoadAction: () => Promise<ActionModelHealthResponse>;
  onLoadFace: () => Promise<FaceDetectorHealthResponse>;
  onUpdateSettings: (
    payload: Partial<
      Pick<
        SystemSettings,
        | "detector_confidence_threshold"
        | "target_inference_fps"
        | "event_dedup_window_seconds"
        | "evidence_retention_days"
        | "face_blur_thumbnails"
      >
    >
  ) => Promise<void>;
  onRunBenchmark: () => Promise<BenchmarkReport>;
  onPurgeRetention: () => Promise<number>;
}

export function SystemStatusPage({
  detectorHealth,
  actionHealth,
  faceHealth,
  systemSettings,
  error,
  onLoadDetector,
  onLoadAction,
  onLoadFace,
  onUpdateSettings,
  onRunBenchmark,
  onPurgeRetention,
}: SystemStatusPageProps) {
  const [loadingWeights, setLoadingWeights] = useState(false);
  const [loadingAction, setLoadingAction] = useState(false);
  const [loadingFace, setLoadingFace] = useState(false);
  const [savingSettings, setSavingSettings] = useState(false);
  const [benchmarking, setBenchmarking] = useState(false);
  const [benchmarkReport, setBenchmarkReport] = useState<BenchmarkReport | null>(
    null
  );
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [auditOpen, setAuditOpen] = useState(false);
  const [auditLogs, setAuditLogs] = useState<AuditSummaryItem[]>([]);
  const [auditFilter, setAuditFilter] = useState("");
  const [auditBusy, setAuditBusy] = useState(false);

  const loadAuditLogs = async (prefix?: string) => {
    setAuditBusy(true);
    setLoadError(null);
    try {
      const rows = await apiClient.listAuditLogs({
        action_prefix: (prefix ?? auditFilter).trim() || undefined,
        limit: 50,
      });
      setAuditLogs(rows);
      setAuditOpen(true);
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Unable to load audit logs"
      );
    } finally {
      setAuditBusy(false);
    }
  };

  const [settingsDraft, setSettingsDraft] = useState<{
    confThresh?: number;
    fpsTarget?: number;
    dedupSec?: number;
    retentionDays?: number;
    blurFaces?: boolean;
  }>({});

  const confThresh =
    settingsDraft.confThresh ??
    systemSettings?.detector_confidence_threshold ??
    0.45;
  const fpsTarget =
    settingsDraft.fpsTarget ?? systemSettings?.target_inference_fps ?? 5;
  const dedupSec =
    settingsDraft.dedupSec ?? systemSettings?.event_dedup_window_seconds ?? 60;
  const retentionDays =
    settingsDraft.retentionDays ?? systemSettings?.evidence_retention_days ?? 30;
  const blurFaces =
    settingsDraft.blurFaces ?? systemSettings?.face_blur_thumbnails ?? true;

  const setConfThresh = (v: number) =>
    setSettingsDraft((prev) => ({ ...prev, confThresh: v }));
  const setFpsTarget = (v: number) =>
    setSettingsDraft((prev) => ({ ...prev, fpsTarget: v }));
  const setDedupSec = (v: number) =>
    setSettingsDraft((prev) => ({ ...prev, dedupSec: v }));
  const setRetentionDays = (v: number) =>
    setSettingsDraft((prev) => ({ ...prev, retentionDays: v }));
  const setBlurFaces = (v: boolean) =>
    setSettingsDraft((prev) => ({ ...prev, blurFaces: v }));

  const handleLoad = async () => {
    setLoadingWeights(true);
    setLoadError(null);
    try {
      await onLoadDetector();
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to initialize detection"
      );
    } finally {
      setLoadingWeights(false);
    }
  };

  const handleLoadAction = async () => {
    setLoadingAction(true);
    setLoadError(null);
    try {
      await onLoadAction();
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to initialize activity analysis"
      );
    } finally {
      setLoadingAction(false);
    }
  };

  const handleLoadFace = async () => {
    setLoadingFace(true);
    setLoadError(null);
    try {
      await onLoadFace();
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to initialize face detector"
      );
    } finally {
      setLoadingFace(false);
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingSettings(true);
    setLoadError(null);
    setStatusNotice(null);
    try {
      await onUpdateSettings({
        detector_confidence_threshold: confThresh,
        target_inference_fps: fpsTarget,
        event_dedup_window_seconds: dedupSec,
        evidence_retention_days: retentionDays,
        face_blur_thumbnails: blurFaces,
      });
      setSettingsDraft({});
      setStatusNotice("Saved detection sensitivity and privacy retention settings.");
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to save settings"
      );
    } finally {
      setSavingSettings(false);
    }
  };

  const handleRunBenchmark = async () => {
    setBenchmarking(true);
    setLoadError(null);
    try {
      const report = await onRunBenchmark();
      setBenchmarkReport(report);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Speed check failed");
    } finally {
      setBenchmarking(false);
    }
  };

  const handlePurge = async () => {
    setLoadError(null);
    try {
      const count = await onPurgeRetention();
      setStatusNotice(
        `Cleanup complete: ${count} expired clip(s) removed.`
      );
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Cleanup failed");
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#DBEAFE] pb-4">
        <h1
          id="main-content"
          tabIndex={-1}
          className="text-2xl font-bold tracking-tight text-[#0A0A0A]"
        >
          Settings
        </h1>
        <p className="mt-1 text-sm text-[#1E3A8A]">
          Adjust detection sensitivity, privacy face blurring, clip retention, and video tracking speed.
        </p>
      </div>

      {(error || loadError) && (
        <div
          role="alert"
          className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#0A0A0A]"
        >
          {loadError ?? error}
        </div>
      )}

      {statusNotice && (
        <div className="rounded-xl border border-[#1D4ED8] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#1E3A8A]">
          {statusNotice}
        </div>
      )}

      {systemSettings && (
        <section
          aria-labelledby="settings-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sliders className="h-5 w-5 text-[#1D4ED8]" aria-hidden="true" />
              <h2 id="settings-heading" className="text-base font-bold text-[#0A0A0A]">
                Detection Sensitivity &amp; Privacy Retention
              </h2>
            </div>
            <button
              type="button"
              onClick={() => void handlePurge()}
              className="rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
            >
              Clean Up Expired Clips
            </button>
          </div>

          <form
            onSubmit={handleSaveSettings}
            className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5 lg:items-end text-xs"
          >
            <div>
              <label htmlFor="set-conf" className="block font-bold text-[#0A0A0A]">
                Detection Sensitivity
              </label>
              <input
                id="set-conf"
                type="number"
                step="0.05"
                min="0.1"
                max="0.95"
                value={confThresh}
                onChange={(e) => setConfThresh(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-3 py-1.5"
              />
            </div>
            <div>
              <label htmlFor="set-fps" className="block font-bold text-[#0A0A0A]">
                Playback Tracking FPS
              </label>
              <input
                id="set-fps"
                type="number"
                min="1"
                max="30"
                value={fpsTarget}
                onChange={(e) => setFpsTarget(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-3 py-1.5"
              />
            </div>
            <div>
              <label htmlFor="set-dedup" className="block font-bold text-[#0A0A0A]">
                Alert Cooldown (sec)
              </label>
              <input
                id="set-dedup"
                type="number"
                min="5"
                max="3600"
                value={dedupSec}
                onChange={(e) => setDedupSec(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-3 py-1.5"
              />
            </div>
            <div>
              <label htmlFor="set-ret" className="block font-bold text-[#0A0A0A]">
                Keep Clips For (days)
              </label>
              <input
                id="set-ret"
                type="number"
                min="1"
                max="365"
                value={retentionDays}
                onChange={(e) => setRetentionDays(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-3 py-1.5"
              />
            </div>
            <div className="flex items-center justify-between gap-2">
              <label className="inline-flex items-center gap-1.5 font-semibold text-[#0A0A0A]">
                <input
                  type="checkbox"
                  checked={blurFaces}
                  onChange={(e) => setBlurFaces(e.target.checked)}
                />
                <span>Blur Faces</span>
              </label>
              <button
                type="submit"
                disabled={savingSettings}
                className="rounded-lg bg-[#1D4ED8] px-3 py-2 font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
              >
                {savingSettings ? "Saving..." : "Save"}
              </button>
            </div>
          </form>
        </section>
      )}

      {detectorHealth && (
        <section
          aria-labelledby="detector-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Box className="h-5 w-5 text-[#1D4ED8]" aria-hidden="true" />
              <div>
                <h2 id="detector-heading" className="text-base font-bold text-[#0A0A0A]">
                  Video Analysis Engine
                </h2>
                <p className="text-xs text-[#1E3A8A]">
                  Detects people, bags, backpacks, bottles, boxes, and store items ({detectorHealth.device.toUpperCase()} acceleration).
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <StatusPill status={detectorHealth.status} />
              <button
                type="button"
                disabled={benchmarking || detectorHealth.status !== "ready"}
                onClick={() => void handleRunBenchmark()}
                className="inline-flex items-center gap-1 rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-50"
              >
                <Gauge className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{benchmarking ? "Checking Speed..." : "Run Speed Check"}</span>
              </button>
              {detectorHealth.status !== "ready" && (
                <button
                  type="button"
                  disabled={loadingWeights}
                  onClick={handleLoad}
                  className="rounded-lg bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  {loadingWeights ? "Loading..." : "Enable Detection"}
                </button>
              )}
            </div>
          </div>

          {benchmarkReport && (
            <div className="rounded-lg border border-[#1D4ED8] bg-[#EFF6FF] p-3 text-xs">
              <p className="font-bold text-[#0A0A0A]">Speed Check Results</p>
              <p className="mt-1 font-mono text-[#1E3A8A]">
                Throughput: {benchmarkReport.end_to_end_fps} FPS •{" "}
                {benchmarkReport.avg_detector_latency_ms} ms/frame (
                {benchmarkReport.device.toUpperCase()})
              </p>
            </div>
          )}

          {actionHealth && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#DBEAFE] pt-3 text-xs">
              <div>
                <span className="font-bold text-[#0A0A0A]">
                  Optional Video Action Classifier
                </span>
                <span className="ml-2 text-[#1E3A8A]">
                  {actionHealth.status === "ready"
                    ? "Enabled for clip-level motion scoring."
                    : "Optional experimental add-on (not needed for standard tracking & smart alerts)."}
                </span>
              </div>
              {actionHealth.status !== "ready" ? (
                <button
                  type="button"
                  disabled={loadingAction}
                  onClick={handleLoadAction}
                  className="rounded-lg border border-[#1D4ED8] bg-white px-3 py-1.5 font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                >
                  {loadingAction ? "Loading..." : "Enable"}
                </button>
              ) : (
                <StatusPill status={actionHealth.status} />
              )}
            </div>
          )}

          {faceHealth && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#DBEAFE] pt-3 text-xs">
              <div>
                <span className="font-bold text-[#0A0A0A]">
                  Alert Face Capture (InsightFace SCRFD Detection Only)
                </span>
                <span className="ml-2 text-[#1E3A8A]">
                  {faceHealth.status === "ready"
                    ? `Active (${faceHealth.version}) — captures face crop on alerts without recognition matching.`
                    : "Not loaded yet (alerts fall back to upper-head person crop until enabled)."}
                </span>
              </div>
              {faceHealth.status !== "ready" ? (
                <button
                  type="button"
                  disabled={loadingFace}
                  onClick={handleLoadFace}
                  className="rounded-lg border border-[#1D4ED8] bg-white px-3 py-1.5 font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                >
                  {loadingFace ? "Loading..." : "Enable Face Capture"}
                </button>
              ) : (
                <StatusPill status={faceHealth.status} />
              )}
            </div>
          )}
        </section>
      )}

      <section
        aria-labelledby="audit-trail-heading"
        className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ClipboardList className="h-5 w-5 text-[#1D4ED8]" aria-hidden="true" />
            <div>
              <h2 id="audit-trail-heading" className="text-base font-bold text-[#0A0A0A]">
                Security Audit Trail
              </h2>
              <p className="text-xs text-[#1E3A8A]">
                Inspect recent evidence access, configuration updates, login activity, and retention purges.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              aria-label="Filter audit logs by action prefix"
              placeholder="Action filter (e.g. evidence, auth)"
              value={auditFilter}
              onChange={(e) => setAuditFilter(e.target.value)}
              className="rounded-lg border border-[#BFDBFE] bg-white px-2.5 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={auditBusy}
              onClick={() => void loadAuditLogs(auditFilter)}
              className="rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-50"
            >
              {auditBusy ? "Loading..." : auditOpen ? "Refresh Logs" : "View Audit Logs"}
            </button>
          </div>
        </div>

        {auditOpen && (
          <div className="overflow-x-auto border-t border-[#DBEAFE] pt-3">
            {auditLogs.length === 0 ? (
              <p className="text-xs text-[#1E3A8A]">No matching audit log entries found.</p>
            ) : (
              <table className="min-w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#DBEAFE] text-[#1E3A8A]">
                    <th className="py-1.5 pr-3 font-bold">Time</th>
                    <th className="py-1.5 pr-3 font-bold">Actor</th>
                    <th className="py-1.5 pr-3 font-bold">Action</th>
                    <th className="py-1.5 font-bold">Resource</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EFF6FF]">
                  {auditLogs.map((entry) => (
                    <tr key={entry.id}>
                      <td className="py-1.5 pr-3 font-mono text-[11px] text-[#1E3A8A]">
                        {new Date(entry.created_at).toLocaleString()}
                      </td>
                      <td className="py-1.5 pr-3 font-semibold text-[#0A0A0A]">
                        {entry.actor_label}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-[#1D4ED8]">
                        {entry.action}
                      </td>
                      <td className="py-1.5 font-mono text-[11px] text-[#0A0A0A]">
                        {entry.resource_type}
                        {entry.resource_id ? ` (${entry.resource_id.slice(0, 8)}...)` : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
