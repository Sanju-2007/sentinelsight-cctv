import { useEffect, useId, useRef, useState } from "react";
import {
  Activity,
  Camera,
  Eye,
  Film,
  Grid2x2,
  Maximize2,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
  Trash2,
  Upload,
  Users,
  Wifi,
} from "lucide-react";
import { StatusPill } from "../components/StatusPill";
import { apiClient } from "../services/apiClient";
import type {
  CameraConnectionTestResponse,
  CameraIngestionStatusResponse,
  CameraRecord,
  DetectorHealthResponse,
  TrackRecord,
  VideoFramesResponse,
  VideoLiveTrackingStatus,
  VideoRecord,
} from "../types/api";

interface LiveMonitorPageProps {
  cameras: CameraRecord[];
  videos: VideoRecord[];
  detectorHealth: DetectorHealthResponse | null;
  onRefresh: () => Promise<void>;
  onRefreshAlerts?: () => Promise<void>;
  onUploadVideo: (file: File, cameraId?: string) => Promise<VideoRecord>;
  onDeleteVideo: (videoId: string) => Promise<void>;
  onNavigateAlerts: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function LiveMonitorPage({
  cameras,
  videos,
  detectorHealth,
  onRefresh,
  onRefreshAlerts,
  onUploadVideo,
  onDeleteVideo,
  onNavigateAlerts,
}: LiveMonitorPageProps) {
  const fileInputId = useId();
  const cameraSelectId = useId();

  const [sourceTab, setSourceTab] = useState<"videos" | "cameras">("videos");

  // Uploaded Video & Live Tracking State
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadCameraId, setUploadCameraId] = useState<string>("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [selectedVideoId, setSelectedVideoId] = useState<string>("");
  const [playerMode, setPlayerMode] = useState<"live_tracking" | "replay">(
    "live_tracking"
  );
  const [streamPlaying, setStreamPlaying] = useState(false);
  const [streamNonce, setStreamNonce] = useState(0);
  const [liveStatus, setLiveStatus] =
    useState<VideoLiveTrackingStatus | null>(null);
  const [videoTracks, setVideoTracks] = useState<TrackRecord[]>([]);
  const [framesTimeline, setFramesTimeline] =
    useState<VideoFramesResponse | null>(null);
  const [checkingAlerts, setCheckingAlerts] = useState(false);
  const [alertNotice, setAlertNotice] = useState<string | null>(null);

  // Canvas overlay refs for synchronized HTML5 Replay mode
  const videoElRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Live IP Camera State
  const [camViewMode, setCamViewMode] = useState<"single" | "grid">("single");
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [ingestionStatus, setIngestionStatus] =
    useState<CameraIngestionStatusResponse | null>(null);
  const [probeResult, setProbeResult] =
    useState<CameraConnectionTestResponse | null>(null);
  const [camError, setCamError] = useState<string | null>(null);
  const [camBusy, setCamBusy] = useState(false);

  useEffect(() => {
    if (!selectedVideoId && videos.length > 0) {
      setSelectedVideoId(videos[0].id);
    } else if (
      selectedVideoId &&
      !videos.some((v) => v.id === selectedVideoId)
    ) {
      setSelectedVideoId(videos[0]?.id ?? "");
    }
  }, [videos, selectedVideoId]);

  useEffect(() => {
    if (!selectedCameraId && cameras.length > 0) {
      setSelectedCameraId(cameras[0].id);
    } else if (
      selectedCameraId &&
      !cameras.some((c) => c.id === selectedCameraId)
    ) {
      setSelectedCameraId(cameras[0]?.id ?? "");
    }
  }, [cameras, selectedCameraId]);

  const activeVideo =
    videos.find((v) => v.id === selectedVideoId) ?? videos[0] ?? null;
  const activeVideoId = activeVideo?.id ?? "";
  const activeCamera =
    cameras.find((c) => c.id === selectedCameraId) ?? cameras[0] ?? null;

  // Load saved tracks & thumbnails ONLY when the selected video ID changes (prevents alert-refresh flicker)
  useEffect(() => {
    if (!activeVideoId) {
      setVideoTracks([]);
      setFramesTimeline(null);
      setLiveStatus(null);
      return;
    }
    let cancelled = false;
    setAlertNotice(null);
    Promise.all([
      apiClient.listTracks(activeVideoId),
      apiClient.getVideoFrames(activeVideoId, 6),
    ])
      .then(([trks, frames]) => {
        if (!cancelled) {
          setVideoTracks(trks);
          setFramesTimeline(frames);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setVideoTracks([]);
          setFramesTimeline(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeVideoId]);

  // Keep latest alert refresh callback in a ref so polling interval never restarts
  const onRefreshRef = useRef(onRefreshAlerts ?? onRefresh);
  onRefreshRef.current = onRefreshAlerts ?? onRefresh;

  // Poll live tracking movement telemetry & live alerts while MJPEG tracking stream is playing
  useEffect(() => {
    if (!activeVideoId || !streamPlaying || playerMode !== "live_tracking") {
      return;
    }
    let cancelled = false;
    let notifiedSaved = false;
    const poll = async () => {
      try {
        const st = await apiClient.getVideoLiveTrackingStatus(activeVideoId);
        if (!cancelled) {
          setLiveStatus(st);
          if (st.incidents_saved > 0 && !notifiedSaved) {
            notifiedSaved = true;
            setAlertNotice(
              `Saved ${st.incidents_saved} alert(s) with snapshots & clips for review.`
            );
            void onRefreshRef.current();
          }
          if (st.completed && !st.is_playing) {
            const refreshedTracks = await apiClient.listTracks(activeVideoId);
            if (!cancelled) setVideoTracks(refreshedTracks);
          }
        }
      } catch {
        // Ignore transient polling hiccup
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), 500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeVideoId, streamPlaying, playerMode]);

  // Synchronized Canvas overlay over HTML5 <video> during Replay mode
  useEffect(() => {
    if (playerMode !== "replay" || !activeVideo) return;
    let rafId = 0;

    const renderOverlay = () => {
      const vid = videoElRef.current;
      const canvas = canvasRef.current;
      if (vid && canvas && activeVideo.width && activeVideo.height) {
        if (canvas.width !== activeVideo.width || canvas.height !== activeVideo.height) {
          canvas.width = activeVideo.width;
          canvas.height = activeVideo.height;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const nowT = vid.currentTime;

          for (const trk of videoTracks) {
            const pts = trk.trajectory_points ?? [];
            const pastPts = pts.filter((p) => p.timestamp_sec <= nowT + 0.15);
            if (pastPts.length === 0) continue;

            // Only show box if active near current time
            const latest = pastPts[pastPts.length - 1];
            if (Math.abs(latest.timestamp_sec - nowT) > 1.2) continue;

            // Draw movement trail
            if (pastPts.length >= 2) {
              ctx.beginPath();
              ctx.strokeStyle = "#1D4ED8";
              ctx.lineWidth = 3;
              pastPts.forEach((p, idx) => {
                if (idx === 0) ctx.moveTo(p.cx, p.cy);
                else ctx.lineTo(p.cx, p.cy);
              });
              ctx.stroke();
            }

            // Draw bounding box + Person ID tag
            if (latest.bbox && latest.bbox.length === 4) {
              const [x1, y1, x2, y2] = latest.bbox;
              ctx.strokeStyle = "#1D4ED8";
              ctx.lineWidth = 3;
              ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

              const label = trk.local_track_label;
              ctx.font = "bold 13px sans-serif";
              const tw = ctx.measureText(label).width;
              const tagY = Math.max(0, y1 - 22);
              ctx.fillStyle = "#1D4ED8";
              ctx.fillRect(x1, tagY, tw + 12, 22);
              ctx.fillStyle = "#FFFFFF";
              ctx.fillText(label, x1 + 6, tagY + 15);
            }
          }
        }
      }
      rafId = window.requestAnimationFrame(renderOverlay);
    };

    rafId = window.requestAnimationFrame(renderOverlay);
    return () => window.cancelAnimationFrame(rafId);
  }, [playerMode, activeVideo, videoTracks]);

  // Poll camera status when on Live IP Cameras tab
  useEffect(() => {
    if (sourceTab !== "cameras" || !activeCamera) {
      setIngestionStatus(null);
      return;
    }
    let cancelled = false;
    const fetchStatus = async () => {
      try {
        const res = await apiClient.getCameraIngestionStatus(activeCamera.id);
        if (!cancelled) setIngestionStatus(res);
      } catch {
        if (!cancelled) setIngestionStatus(null);
      }
    };
    void fetchStatus();
    const timer = window.setInterval(() => void fetchStatus(), 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [sourceTab, activeCamera]);

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setUploadError(null);
    setAlertNotice(null);
    setUploading(true);
    try {
      const created = await onUploadVideo(
        selectedFile,
        uploadCameraId || undefined
      );
      setSelectedVideoId(created.id);
      setSelectedFile(null);
      // Immediately start live visual tracking playback in front of the user!
      setPlayerMode("live_tracking");
      setStreamNonce(Date.now());
      setStreamPlaying(true);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Failed to upload video"
      );
    } finally {
      setUploading(false);
    }
  };

  const handleStartLiveTracking = () => {
    if (!activeVideo) return;
    setPlayerMode("live_tracking");
    setStreamNonce(Date.now());
    setStreamPlaying(true);
  };

  const handleCheckAlerts = async () => {
    if (!activeVideo) return;
    setCheckingAlerts(true);
    setAlertNotice(null);
    setUploadError(null);
    try {
      const res = await apiClient.detectVideoIncidents(activeVideo.id, 12, false);
      const refreshed = await apiClient.listTracks(activeVideo.id);
      setVideoTracks(refreshed);
      setAlertNotice(
        res.incidents_created > 0
          ? `Found ${res.incidents_created} alert(s) to review.`
          : "No unusual alerts found in this clip."
      );
      await onRefreshRef.current();
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Unable to check alerts"
      );
    } finally {
      setCheckingAlerts(false);
    }
  };

  const handleCamTest = async () => {
    if (!activeCamera) return;
    setCamError(null);
    setCamBusy(true);
    try {
      const res = await apiClient.testCameraConnection(activeCamera.id);
      setProbeResult(res);
      await onRefresh();
    } catch (err) {
      setCamError(err instanceof Error ? err.message : "Connection test failed");
    } finally {
      setCamBusy(false);
    }
  };

  const handleCamStart = async () => {
    if (!activeCamera) return;
    setCamError(null);
    setCamBusy(true);
    try {
      const res = await apiClient.startCameraIngestion(
        activeCamera.id,
        undefined,
        true,
        true
      );
      setIngestionStatus(res);
      await onRefresh();
    } catch (err) {
      setCamError(err instanceof Error ? err.message : "Unable to start camera");
    } finally {
      setCamBusy(false);
    }
  };

  const handleCamStop = async () => {
    if (!activeCamera) return;
    setCamError(null);
    setCamBusy(true);
    try {
      const res = await apiClient.stopCameraIngestion(activeCamera.id);
      setIngestionStatus(res);
      await onRefresh();
    } catch (err) {
      setCamError(err instanceof Error ? err.message : "Unable to stop camera");
    } finally {
      setCamBusy(false);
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
            Watch &amp; Track
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">
            Upload a video to watch live person tracking, movement trails, and object detection as it plays, or monitor live cameras.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] p-1">
          <button
            type="button"
            onClick={() => setSourceTab("videos")}
            aria-pressed={sourceTab === "videos"}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
              sourceTab === "videos"
                ? "bg-[#1D4ED8] text-white"
                : "text-[#0A0A0A] hover:bg-white"
            }`}
          >
            <Film className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Uploaded Videos</span>
          </button>
          <button
            type="button"
            onClick={() => setSourceTab("cameras")}
            aria-pressed={sourceTab === "cameras"}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
              sourceTab === "cameras"
                ? "bg-[#1D4ED8] text-white"
                : "text-[#0A0A0A] hover:bg-white"
            }`}
          >
            <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Live Cameras</span>
          </button>
        </div>
      </div>

      {sourceTab === "videos" ? (
        <div className="space-y-6">
          {/* Simple 1-Step Video Upload Bar */}
          <form
            onSubmit={handleUploadSubmit}
            className="grid grid-cols-1 gap-3 rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-4 md:grid-cols-4 md:items-end"
          >
            <div className="md:col-span-2">
              <label
                htmlFor={fileInputId}
                className="block text-xs font-bold text-[#0A0A0A]"
              >
                Upload a CCTV Video (MP4, MOV, AVI)
              </label>
              <input
                id={fileInputId}
                type="file"
                accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                required
                onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                className="mt-1 block w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-1.5 text-xs text-[#0A0A0A] file:mr-3 file:rounded file:border-0 file:bg-[#1D4ED8] file:px-3 file:py-1 file:text-xs file:font-semibold file:text-white"
              />
            </div>

            <div>
              <label
                htmlFor={cameraSelectId}
                className="block text-xs font-bold text-[#0A0A0A]"
              >
                Camera Location (Optional)
              </label>
              <select
                id={cameraSelectId}
                value={uploadCameraId}
                onChange={(e) => setUploadCameraId(e.target.value)}
                className="mt-1 block w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-xs font-medium text-[#0A0A0A]"
              >
                <option value="">General Upload</option>
                {cameras.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.camera_code} — {c.name}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="submit"
              disabled={uploading || !selectedFile}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>{uploading ? "Uploading..." : "Upload & Track Live"}</span>
            </button>
          </form>

          {uploadError && (
            <div
              role="alert"
              className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-3 text-xs font-semibold text-[#0A0A0A]"
            >
              {uploadError}
            </div>
          )}

          {videos.length === 0 ? (
            <section className="rounded-xl border border-dashed border-[#BFDBFE] bg-[#F4F8FF] p-10 text-center">
              <Users className="mx-auto h-8 w-8 text-[#1D4ED8]" aria-hidden="true" />
              <p className="mt-3 text-sm font-bold text-[#0A0A0A]">
                Upload a video above to see live person tracking
              </p>
              <p className="mt-1 text-xs text-[#1E3A8A]">
                As the video plays, you will see tracking IDs (Person #101), bounding boxes, and movement paths drawn live on screen.
              </p>
            </section>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-4">
              {/* Video Selector Sidebar */}
              <section aria-label="Uploaded Videos" className="space-y-2.5">
                <h2 className="text-xs font-bold uppercase tracking-wider text-[#1E3A8A]">
                  Your Videos ({videos.length})
                </h2>
                <ul className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
                  {videos.map((vid) => {
                    const selected = vid.id === activeVideo?.id;
                    return (
                      <li
                        key={vid.id}
                        className={`rounded-lg border p-3 transition-colors ${
                          selected
                            ? "border-[#1D4ED8] bg-[#EFF6FF]"
                            : "border-[#DBEAFE] bg-white hover:bg-[#F4F8FF]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedVideoId(vid.id);
                              setPlayerMode("live_tracking");
                              setStreamNonce(Date.now());
                              setStreamPlaying(true);
                            }}
                            className="text-left flex-1 min-w-0"
                          >
                            <p className="truncate text-sm font-bold text-[#0A0A0A]">
                              {vid.original_filename}
                            </p>
                            <p className="mt-0.5 font-mono text-[11px] text-[#1E3A8A]">
                              {vid.duration_seconds !== null
                                ? `${vid.duration_seconds}s`
                                : "clip"}{" "}
                              • {vid.width ?? "?"}×{vid.height ?? "?"} •{" "}
                              {formatBytes(vid.file_size_bytes)}
                            </p>
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              if (vid.id === activeVideo?.id) {
                                setStreamPlaying(false);
                              }
                              void onDeleteVideo(vid.id);
                            }}
                            aria-label={`Delete video ${vid.original_filename}`}
                            className="rounded border border-[#0A0A0A] p-1 text-[#0A0A0A] hover:bg-[#0A0A0A] hover:text-white"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </section>

              {/* Main Player + Live People & Movement Panel */}
              {activeVideo && (
                <section
                  aria-label="Video Tracking Player"
                  className="lg:col-span-3 space-y-4"
                >
                  {/* Simple Mode & Action Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DBEAFE] bg-white p-3">
                    <div className="inline-flex rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] p-1">
                      <button
                        type="button"
                        onClick={handleStartLiveTracking}
                        className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
                          playerMode === "live_tracking"
                            ? "bg-[#1D4ED8] text-white"
                            : "text-[#0A0A0A] hover:bg-white"
                        }`}
                      >
                        <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Live Tracking</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setStreamPlaying(false);
                          setPlayerMode("replay");
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
                          playerMode === "replay"
                            ? "bg-[#1D4ED8] text-white"
                            : "text-[#0A0A0A] hover:bg-white"
                        }`}
                      >
                        <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Video Replay</span>
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {playerMode === "live_tracking" && (
                        <>
                          {streamPlaying ? (
                            <button
                              type="button"
                              onClick={() => setStreamPlaying(false)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
                            >
                              <Square className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Stop</span>
                            </button>
                          ) : (
                            <button
                              type="button"
                              onClick={handleStartLiveTracking}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF]"
                            >
                              <Play className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Play Live Tracking</span>
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={handleStartLiveTracking}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] px-3 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#DBEAFE]"
                          >
                            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Restart</span>
                          </button>
                        </>
                      )}

                      <button
                        type="button"
                        disabled={checkingAlerts}
                        onClick={() => void handleCheckAlerts()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#0A0A0A] px-3 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
                      >
                        <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>
                          {checkingAlerts ? "Checking..." : "Check for Alerts"}
                        </span>
                      </button>
                    </div>
                  </div>

                  {/* Player + People & Movements Side-by-Side */}
                  <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
                    <div className="xl:col-span-2">
                      <div className="overflow-hidden rounded-xl border border-[#0A0A0A] bg-[#0A0A0A]">
                        {playerMode === "live_tracking" ? (
                          streamPlaying ? (
                            <img
                              key={`${activeVideo.id}-${streamNonce}`}
                              src={`/api/v1/videos/${activeVideo.id}/live-tracking-stream?loop=true&t=${streamNonce}`}
                              alt={`Live person tracking for ${activeVideo.original_filename}`}
                              className="aspect-video w-full object-contain bg-black"
                            />
                          ) : (
                            <div className="relative aspect-video w-full bg-black flex items-center justify-center">
                              {activeVideo.thumbnail_url && (
                                <img
                                  src={activeVideo.thumbnail_url}
                                  alt={`Preview of ${activeVideo.original_filename}`}
                                  className="h-full w-full object-contain opacity-45"
                                />
                              )}
                              <button
                                type="button"
                                onClick={handleStartLiveTracking}
                                className="absolute inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-5 py-3 text-sm font-bold text-white shadow-lg hover:bg-[#1E40AF]"
                              >
                                <Play className="h-5 w-5" aria-hidden="true" />
                                <span>Play With Live Tracking</span>
                              </button>
                            </div>
                          )
                        ) : (
                          <div className="relative aspect-video w-full bg-black">
                            <video
                              ref={videoElRef}
                              key={activeVideo.id}
                              controls
                              preload="metadata"
                              poster={activeVideo.thumbnail_url ?? undefined}
                              src={activeVideo.stream_url}
                              className="h-full w-full bg-black"
                            >
                              Your browser does not support video playback.
                            </video>
                            <canvas
                              ref={canvasRef}
                              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                            />
                          </div>
                        )}
                      </div>

                      {playerMode === "live_tracking" && (
                        <div className="mt-2 min-h-[46px] rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] px-3 py-2">
                          <div className="flex items-center justify-between text-xs font-semibold text-[#0A0A0A]">
                            <span>
                              Tracking Progress:{" "}
                              {liveStatus ? `${liveStatus.current_sec.toFixed(1)}s` : "0.0s"} /{" "}
                              {liveStatus
                                ? `${liveStatus.duration_sec.toFixed(1)}s`
                                : `${(activeVideo.duration_seconds ?? 0).toFixed(1)}s`}
                            </span>
                            <span className="font-mono text-[#1D4ED8]">
                              {liveStatus && liveStatus.processing_fps > 0
                                ? `${liveStatus.processing_fps} FPS`
                                : "Ready"}
                            </span>
                          </div>
                          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[#DBEAFE]">
                            <div
                              className="h-full bg-[#1D4ED8] transition-all duration-300"
                              style={{ width: `${liveStatus?.progress_pct ?? 0}%` }}
                            />
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Stable Side Panel: People & Movements + Alerts (fixed height container prevents page jumping) */}
                    <div className="flex flex-col rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-4 space-y-3 xl:max-h-[500px] xl:overflow-y-auto">
                      <div className="flex items-center justify-between">
                        <h2 className="text-sm font-bold text-[#0A0A0A]">
                          People &amp; Movements
                        </h2>
                        <span className="rounded-full bg-[#1D4ED8] px-2.5 py-0.5 text-xs font-bold text-white">
                          {playerMode === "live_tracking" && streamPlaying
                            ? (liveStatus?.people_count ?? 0)
                            : videoTracks.length}
                        </span>
                      </div>

                      {playerMode === "live_tracking" && streamPlaying ? (
                        liveStatus && liveStatus.people.length > 0 ? (
                          <ul className="space-y-2.5">
                            {liveStatus.people.map((person) => (
                              <li
                                key={person.track_label}
                                className="rounded-lg border border-[#1D4ED8] bg-white p-3 text-xs"
                              >
                                <div className="flex items-center justify-between">
                                  <span className="font-bold text-[#1D4ED8]">
                                    {person.track_label}
                                  </span>
                                  <span className="rounded bg-[#EFF6FF] px-2 py-0.5 font-semibold text-[#0A0A0A]">
                                    {person.movement}
                                  </span>
                                </div>
                                <p className="mt-1 text-[#1E3A8A]">
                                  Distance moved: {person.distance_px} px
                                </p>
                                {person.nearby_objects.length > 0 && (
                                  <p className="mt-0.5 font-semibold text-[#0A0A0A]">
                                    Near: {person.nearby_objects.join(", ")}
                                  </p>
                                )}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <p className="rounded-lg border border-[#DBEAFE] bg-white p-3 text-xs text-[#1E3A8A]">
                            Monitoring frame — waiting for person in view...
                          </p>
                        )
                      ) : videoTracks.length > 0 ? (
                        <ul className="space-y-2">
                          {videoTracks.map((trk) => (
                            <li
                              key={trk.id}
                              className="rounded-lg border border-[#DBEAFE] bg-white p-3 text-xs"
                            >
                              <div className="flex items-center justify-between">
                                <span className="font-bold text-[#1D4ED8]">
                                  {trk.local_track_label}
                                </span>
                                <span className="text-[#1E3A8A]">
                                  {trk.trajectory_points.length} tracked steps
                                </span>
                              </div>
                              <p className="mt-1 text-[#0A0A0A]">
                                Seen:{" "}
                                {new Date(trk.first_seen_at).toLocaleTimeString()} –{" "}
                                {new Date(trk.last_seen_at).toLocaleTimeString()}
                              </p>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-xs text-[#1E3A8A]">
                          Press Play Live Tracking to see people tracked with movement paths.
                        </p>
                      )}

                      {alertNotice && (
                        <div className="flex items-center justify-between gap-2 rounded-lg border border-[#1D4ED8] bg-white px-3 py-2 text-xs font-semibold text-[#1E3A8A]">
                          <span>{alertNotice}</span>
                          <button
                            type="button"
                            onClick={onNavigateAlerts}
                            className="shrink-0 rounded bg-[#1D4ED8] px-2 py-1 text-[11px] font-semibold text-white hover:bg-[#1E40AF]"
                          >
                            Alerts
                          </button>
                        </div>
                      )}

                      {liveStatus?.alerts && liveStatus.alerts.length > 0 && (
                        <div
                          role="alert"
                          className="rounded-lg border-2 border-[#1D4ED8] bg-white p-3 space-y-2"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 text-xs font-bold text-[#1D4ED8]">
                              <ShieldAlert className="h-4 w-4" aria-hidden="true" />
                              Live Alert Triggered ({liveStatus.alerts.length})
                            </span>
                            <button
                              type="button"
                              onClick={onNavigateAlerts}
                              className="rounded bg-[#1D4ED8] px-2 py-0.5 text-[11px] font-semibold text-white hover:bg-[#1E40AF]"
                            >
                              Open Alerts
                            </button>
                          </div>
                          <ul className="space-y-1.5">
                            {liveStatus.alerts.map((al, idx) => (
                              <li
                                key={`${al.category}-${al.track_label ?? idx}`}
                                className="rounded border border-[#DBEAFE] bg-[#F4F8FF] p-2 text-[11px]"
                              >
                                <p className="font-bold text-[#0A0A0A]">
                                  {al.title}{" "}
                                  <span className="font-mono text-[#1D4ED8]">
                                    ({al.timestamp_sec.toFixed(1)}s)
                                  </span>
                                </p>
                                {al.rule_name && (
                                  <p className="font-semibold text-[#1D4ED8]">
                                    Rule matched: {al.rule_name}
                                  </p>
                                )}
                                <p className="mt-0.5 text-[#1E3A8A]">{al.summary}</p>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {liveStatus?.error && (
                        <p className="rounded-lg border border-[#0A0A0A] bg-white p-2 text-xs font-semibold text-[#0A0A0A]">
                          {liveStatus.error}
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Key Moments Strip */}
                  {framesTimeline && framesTimeline.frames.length > 0 && (
                    <div className="rounded-xl border border-[#DBEAFE] bg-white p-4">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-[#1E3A8A]">
                        Captured Snapshots Across Clip
                      </h3>
                      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-6">
                        {framesTimeline.frames.map((frame) => (
                          <figure
                            key={frame.frame_index}
                            className="overflow-hidden rounded-lg border border-[#DBEAFE] bg-[#F4F8FF]"
                          >
                            <img
                              src={
                                videoTracks.length > 0
                                  ? `${frame.image_url}?annotate=true`
                                  : frame.image_url
                              }
                              alt={`Clip snapshot at ${frame.timestamp_seconds} seconds`}
                              loading="lazy"
                              className="aspect-video w-full object-cover bg-[#0A0A0A]"
                            />
                            <figcaption className="px-2 py-1 text-center font-mono text-[11px] font-semibold text-[#1D4ED8]">
                              {frame.timestamp_seconds.toFixed(1)}s
                            </figcaption>
                          </figure>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              )}
            </div>
          )}
        </div>
      ) : (
        /* Live IP Camera Streams Tab */
        <section
          aria-labelledby="stream-monitor-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#DBEAFE] pb-4">
            <h2
              id="stream-monitor-heading"
              className="text-base font-bold text-[#0A0A0A]"
            >
              Connected Security Cameras
            </h2>

            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] p-1">
                <button
                  type="button"
                  onClick={() => setCamViewMode("single")}
                  className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-semibold ${
                    camViewMode === "single"
                      ? "bg-[#1D4ED8] text-white"
                      : "text-[#0A0A0A]"
                  }`}
                >
                  <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Single</span>
                </button>
                <button
                  type="button"
                  onClick={() => setCamViewMode("grid")}
                  className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-semibold ${
                    camViewMode === "grid"
                      ? "bg-[#1D4ED8] text-white"
                      : "text-[#0A0A0A]"
                  }`}
                >
                  <Grid2x2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Grid</span>
                </button>
              </div>

              {cameras.length > 0 && camViewMode === "single" && (
                <>
                  <select
                    aria-label="Select camera"
                    value={activeCamera?.id ?? ""}
                    onChange={(e) => {
                      setSelectedCameraId(e.target.value);
                      setProbeResult(null);
                      setCamError(null);
                    }}
                    className="rounded-lg border border-[#BFDBFE] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A]"
                  >
                    {cameras.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.camera_code} — {c.name}
                      </option>
                    ))}
                  </select>

                  <button
                    type="button"
                    disabled={camBusy || !activeCamera}
                    onClick={() => void handleCamTest()}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#0A0A0A] bg-white px-3 py-1.5 text-xs font-semibold text-[#0A0A0A]"
                  >
                    <Wifi className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Test</span>
                  </button>

                  {ingestionStatus?.is_running ? (
                    <button
                      type="button"
                      disabled={camBusy}
                      onClick={() => void handleCamStop()}
                      className="inline-flex items-center gap-1 rounded-lg bg-[#0A0A0A] px-3 py-1.5 text-xs font-semibold text-white"
                    >
                      <Square className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={camBusy || !activeCamera}
                      onClick={() => void handleCamStart()}
                      className="inline-flex items-center gap-1 rounded-lg bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white"
                    >
                      <Play className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Start Live Feed</span>
                    </button>
                  )}
                </>
              )}
            </div>
          </div>

          {camError && (
            <div className="rounded-lg border border-[#0A0A0A] bg-[#EFF6FF] p-3 text-xs font-semibold">
              {camError}
            </div>
          )}
          {probeResult && (
            <div className="rounded-lg border border-[#1D4ED8] bg-[#EFF6FF] p-3 text-xs font-semibold text-[#1E3A8A]">
              {probeResult.detail}
            </div>
          )}

          {cameras.length === 0 ? (
            <p className="py-8 text-center text-sm text-[#1E3A8A]">
              No live IP cameras added yet. Add one in the Cameras tab, or use Uploaded Videos to test tracking right away.
            </p>
          ) : camViewMode === "grid" ? (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {cameras.map((cam) => (
                <article
                  key={cam.id}
                  className="overflow-hidden rounded-xl border border-[#DBEAFE]"
                >
                  <div className="flex items-center justify-between bg-[#F4F8FF] px-4 py-2 text-xs">
                    <span className="font-bold">
                      {cam.camera_code} — {cam.name}
                    </span>
                    <StatusPill status={cam.status} />
                  </div>
                  <div className="aspect-video bg-[#0A0A0A] flex items-center justify-center text-white text-xs">
                    {cam.status === "connected" ? (
                      <img
                        src={`/api/v1/cameras/${cam.id}/stream`}
                        alt={`Live feed ${cam.name}`}
                        className="h-full w-full object-contain"
                      />
                    ) : (
                      <span>{cam.last_error ?? "Camera offline"}</span>
                    )}
                  </div>
                </article>
              ))}
            </div>
          ) : (
            activeCamera && (
              <div className="overflow-hidden rounded-xl border border-[#0A0A0A] bg-[#0A0A0A]">
                <div className="flex items-center justify-between px-4 py-2 text-xs text-white">
                  <span className="font-bold">
                    {activeCamera.camera_code} — {activeCamera.location}
                  </span>
                  <StatusPill
                    status={ingestionStatus?.status ?? activeCamera.status}
                  />
                </div>
                <div className="aspect-video flex items-center justify-center text-xs text-white">
                  {ingestionStatus?.is_running &&
                  ingestionStatus.status === "connected" ? (
                    <img
                      src={`/api/v1/cameras/${activeCamera.id}/stream`}
                      alt={`Live feed ${activeCamera.name}`}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <span>
                      {ingestionStatus?.last_error ??
                        activeCamera.last_error ??
                        "Click Start Live Feed to connect."}
                    </span>
                  )}
                </div>
              </div>
            )
          )}
        </section>
      )}

      {detectorHealth && detectorHealth.status === "unavailable" && (
        <p className="text-xs font-medium text-[#0A0A0A]">
          Detection note: {detectorHealth.detail}
        </p>
      )}
    </div>
  );
}
