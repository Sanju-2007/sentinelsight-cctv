import type {
  ActionModelHealthResponse,
  AuditSummaryItem,
  AuthStatusResponse,
  AuthTokenResponse,
  BenchmarkReport,
  CameraConnectionTestResponse,
  CameraCreateInput,
  CameraIngestionStatusResponse,
  CameraRecord,
  CameraZoneCreateInput,
  CameraZoneRecord,
  DetectionRecord,
  DetectorHealthResponse,
  FaceDetectorHealthResponse,
  HealthResponse,
  IncidentDetail,
  IncidentSummary,
  ModelRegistryItem,
  MonitoringRule,
  NLPInterpretResponse,
  NLPSearchResponse,
  NotificationRecord,
  OverviewMetricsResponse,
  PoseHealthResponse,
  SystemSettings,
  SystemStatusResponse,
  TrackRecord,
  VideoActivityAnalyzeResponse,
  VideoDetectIncidentsResponse,
  VideoDetectResponse,
  VideoFramesResponse,
  VideoLiveTrackingStatus,
  VideoRecord,
  VideoTrackResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";
const TOKEN_KEY = "sentinelsight_auth_token";

export function getAuthToken(): string | null {
  try {
    return window.sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) {
      window.sessionStorage.setItem(TOKEN_KEY, token);
    } else {
      window.sessionStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // Ignore storage restriction in non-browser tests
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = init?.body instanceof FormData;
  const token = getAuthToken();
  const response = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    headers: {
      ...(isFormData ? {} : { "Content-Type": "application/json" }),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        message = errBody.detail;
      }
    } catch {
      // Ignore non-JSON error payloads
    }
    throw new Error(message);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getSystemStatus: () => requestJson<SystemStatusResponse>("/system/status"),
  getOverview: () => requestJson<OverviewMetricsResponse>("/overview"),
  listCameras: () => requestJson<CameraRecord[]>("/cameras"),
  createCamera: (payload: CameraCreateInput) =>
    requestJson<CameraRecord>("/cameras", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateCamera: (
    id: string,
    payload: Partial<Pick<CameraRecord, "name" | "location" | "is_enabled" | "fps_target">>
  ) =>
    requestJson<CameraRecord>(`/cameras/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteCamera: (id: string) =>
    requestJson<void>(`/cameras/${id}`, {
      method: "DELETE",
    }),
  testCameraConnection: (id: string) =>
    requestJson<CameraConnectionTestResponse>(`/cameras/${id}/test-connection`, {
      method: "POST",
    }),
  startCameraIngestion: (
    id: string,
    videoId?: string,
    detectObjects = false,
    trackPeople = false
  ) =>
    requestJson<CameraIngestionStatusResponse>(`/cameras/${id}/ingestion/start`, {
      method: "POST",
      body: JSON.stringify({
        video_id: videoId ?? null,
        loop_video: true,
        detect_objects: detectObjects,
        track_people: trackPeople,
      }),
    }),
  stopCameraIngestion: (id: string) =>
    requestJson<CameraIngestionStatusResponse>(`/cameras/${id}/ingestion/stop`, {
      method: "POST",
    }),
  getCameraIngestionStatus: (id: string) =>
    requestJson<CameraIngestionStatusResponse>(`/cameras/${id}/ingestion/status`),
  detectCameraSnapshot: (id: string) =>
    requestJson<DetectionRecord[]>(`/cameras/${id}/detect-snapshot`, {
      method: "POST",
    }),
  listVideos: (cameraId?: string) =>
    requestJson<VideoRecord[]>(
      cameraId ? `/videos?camera_id=${encodeURIComponent(cameraId)}` : "/videos"
    ),
  uploadVideo: (file: File, cameraId?: string) => {
    const formData = new FormData();
    formData.append("file", file);
    if (cameraId) {
      formData.append("camera_id", cameraId);
    }
    return requestJson<VideoRecord>("/videos/upload", {
      method: "POST",
      body: formData,
    });
  },
  getVideoFrames: (videoId: string, count = 8) =>
    requestJson<VideoFramesResponse>(`/videos/${videoId}/frames?count=${count}`),
  getVideoLiveTrackingStatus: (videoId: string) =>
    requestJson<VideoLiveTrackingStatus>(`/videos/${videoId}/live-tracking-status`),
  detectVideoObjects: (videoId: string, sampleCount = 8) =>
    requestJson<VideoDetectResponse>(`/videos/${videoId}/detect`, {
      method: "POST",
      body: JSON.stringify({ sample_count: sampleCount }),
    }),
  trackVideoPeople: (videoId: string, sampleCount = 12) =>
    requestJson<VideoTrackResponse>(`/videos/${videoId}/track`, {
      method: "POST",
      body: JSON.stringify({ sample_count: sampleCount }),
    }),
  listTracks: (videoId?: string, cameraId?: string) => {
    const params = new URLSearchParams();
    if (videoId) params.set("video_id", videoId);
    if (cameraId) params.set("camera_id", cameraId);
    const qs = params.toString();
    return requestJson<TrackRecord[]>(qs ? `/tracks?${qs}` : "/tracks");
  },
  listDetections: (videoId?: string, cameraId?: string) => {
    const params = new URLSearchParams();
    if (videoId) params.set("video_id", videoId);
    if (cameraId) params.set("camera_id", cameraId);
    const qs = params.toString();
    return requestJson<DetectionRecord[]>(qs ? `/detections?${qs}` : "/detections");
  },
  deleteVideo: (videoId: string) =>
    requestJson<void>(`/videos/${videoId}`, {
      method: "DELETE",
    }),
  listModels: () => requestJson<ModelRegistryItem[]>("/models"),
  getDetectorHealth: () => requestJson<DetectorHealthResponse>("/models/health"),
  loadDetectorWeights: () =>
    requestJson<DetectorHealthResponse>("/models/detector/load", {
      method: "POST",
    }),
  getPoseHealth: () => requestJson<PoseHealthResponse>("/models/pose/health"),
  getActionHealth: () => requestJson<ActionModelHealthResponse>("/models/action/health"),
  loadActionWeights: () =>
    requestJson<ActionModelHealthResponse>("/models/action/load", {
      method: "POST",
    }),
  getFaceHealth: () => requestJson<FaceDetectorHealthResponse>("/models/face/health"),
  loadFaceWeights: () =>
    requestJson<FaceDetectorHealthResponse>("/models/face/load", {
      method: "POST",
    }),
  listZones: (cameraId: string) =>
    requestJson<CameraZoneRecord[]>(`/cameras/${cameraId}/zones`),
  createZone: (cameraId: string, payload: CameraZoneCreateInput) =>
    requestJson<CameraZoneRecord>(`/cameras/${cameraId}/zones`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteZone: (cameraId: string, zoneId: string) =>
    requestJson<void>(`/cameras/${cameraId}/zones/${zoneId}`, {
      method: "DELETE",
    }),
  analyzeVideoActivities: (
    videoId: string,
    sampleCount = 12,
    runActionModel = false
  ) =>
    requestJson<VideoActivityAnalyzeResponse>(
      `/videos/${videoId}/analyze-activities`,
      {
        method: "POST",
        body: JSON.stringify({
          sample_count: sampleCount,
          run_action_model: runActionModel,
        }),
      }
    ),
  detectVideoIncidents: (
    videoId: string,
    sampleCount = 12,
    runActionModel = false
  ) =>
    requestJson<VideoDetectIncidentsResponse>(
      `/videos/${videoId}/detect-incidents`,
      {
        method: "POST",
        body: JSON.stringify({
          sample_count: sampleCount,
          run_action_model: runActionModel,
        }),
      }
    ),
  listIncidents: (filters?: {
    camera_id?: string;
    event_category?: string;
    review_status?: string;
    start_time?: string;
    end_time?: string;
    limit?: number;
    offset?: number;
  }) => {
    const params = new URLSearchParams();
    if (filters?.camera_id) params.set("camera_id", filters.camera_id);
    if (filters?.event_category) params.set("event_category", filters.event_category);
    if (filters?.review_status) params.set("review_status", filters.review_status);
    if (filters?.start_time) params.set("start_time", filters.start_time);
    if (filters?.end_time) params.set("end_time", filters.end_time);
    if (filters?.limit !== undefined) params.set("limit", String(filters.limit));
    if (filters?.offset !== undefined) params.set("offset", String(filters.offset));
    const qs = params.toString();
    return requestJson<IncidentSummary[]>(qs ? `/incidents?${qs}` : "/incidents");
  },
  getIncidentDetail: (id: string) =>
    requestJson<IncidentDetail>(`/incidents/${id}`),
  reviewIncident: (
    id: string,
    action: "reviewed" | "escalated" | "needs_investigation",
    notes?: string
  ) =>
    requestJson<IncidentDetail>(`/incidents/${id}/review`, {
      method: "POST",
      body: JSON.stringify({ action, notes: notes || null }),
    }),
  dismissIncident: (id: string, notes?: string) =>
    requestJson<IncidentDetail>(`/incidents/${id}/dismiss`, {
      method: "POST",
      body: JSON.stringify({ notes: notes || null }),
    }),
  listNotifications: (unreadOnly = false) =>
    requestJson<NotificationRecord[]>(
      unreadOnly ? "/notifications?unread_only=true" : "/notifications"
    ),
  markNotificationRead: (id: string) =>
    requestJson<NotificationRecord>(`/notifications/${id}/read`, {
      method: "POST",
    }),
  listRules: () => requestJson<MonitoringRule[]>("/rules"),
  activateRule: (id: string) =>
    requestJson<MonitoringRule>(`/rules/${id}/activate`, { method: "POST" }),
  updateRuleStatus: (id: string, status: "active" | "paused" | "archived") =>
    requestJson<MonitoringRule>(`/rules/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ status }),
    }),
  deleteRule: (id: string) =>
    requestJson<void>(`/rules/${id}`, { method: "DELETE" }),
  interpretNlpRule: (prompt: string, saveAsDraft = true) =>
    requestJson<NLPInterpretResponse>("/nlp/interpret", {
      method: "POST",
      body: JSON.stringify({ prompt, save_as_draft: saveAsDraft }),
    }),
  searchNlpIncidents: (query: string) =>
    requestJson<NLPSearchResponse>("/nlp/search", {
      method: "POST",
      body: JSON.stringify({ query }),
    }),
  getAuthStatus: () => requestJson<AuthStatusResponse>("/auth/status"),
  bootstrapAdmin: (email: string, fullName: string, password: string) =>
    requestJson<AuthTokenResponse>("/auth/bootstrap", {
      method: "POST",
      body: JSON.stringify({ email, full_name: fullName, password }),
    }),
  login: (email: string, password: string) =>
    requestJson<AuthTokenResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  logout: () => requestJson<void>("/auth/logout", { method: "POST" }),
  getSystemSettings: () => requestJson<SystemSettings>("/system/settings"),
  updateSystemSettings: (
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
  ) =>
    requestJson<SystemSettings>("/system/settings", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  purgeExpiredEvidence: () =>
    requestJson<{ purged_assets: number }>("/incidents/retention/purge", {
      method: "POST",
    }),
  listAuditLogs: (filters?: {
    action_prefix?: string;
    resource_type?: string;
    limit?: number;
    offset?: number;
  }) => {
    const params = new URLSearchParams();
    if (filters?.action_prefix) params.set("action_prefix", filters.action_prefix);
    if (filters?.resource_type) params.set("resource_type", filters.resource_type);
    if (filters?.limit !== undefined) params.set("limit", String(filters.limit));
    if (filters?.offset !== undefined) params.set("offset", String(filters.offset));
    const qs = params.toString();
    return requestJson<AuditSummaryItem[]>(
      qs ? `/system/audit-logs?${qs}` : "/system/audit-logs"
    );
  },
  runModelBenchmark: (videoId?: string, maxFrames = 8) =>
    requestJson<BenchmarkReport>("/models/benchmark", {
      method: "POST",
      body: JSON.stringify({ video_id: videoId ?? null, max_frames: maxFrames }),
    }),
};
