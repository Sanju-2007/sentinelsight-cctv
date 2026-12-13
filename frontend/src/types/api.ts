export type ComponentStatus =
  | "healthy"
  | "degraded"
  | "unavailable"
  | "not_configured";

export interface ComponentHealth {
  name: string;
  status: ComponentStatus;
  detail: string;
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  app_name: string;
  version: string;
  environment: string;
  timestamp_utc: string;
  database: ComponentHealth;
  storage: ComponentHealth;
}

export interface RuntimeCapabilities {
  python_version: string;
  platform: string;
  compute_device: string;
  cuda_available: boolean;
  ffmpeg_available: boolean;
  opencv_available: boolean;
  torch_available: boolean;
  llm_provider: string;
}

export interface PhaseReadiness {
  phase: number;
  name: string;
  status: "implemented" | "planned";
  summary: string;
}

export interface SystemStatusResponse {
  status: "healthy" | "degraded";
  timestamp_utc: string;
  display_timezone: string;
  runtime: RuntimeCapabilities;
  components: ComponentHealth[];
  phases: PhaseReadiness[];
}

export interface CameraRecord {
  id: string;
  camera_code: string;
  name: string;
  location: string;
  stream_type: "rtsp" | "upload" | "file";
  stream_url_masked: string | null;
  status: string;
  is_enabled: boolean;
  fps_target: number;
  resolution_width: number | null;
  resolution_height: number | null;
  last_heartbeat_at: string | null;
  last_error: string | null;
  created_at: string;
  updated_at: string;
}

export interface CameraCreateInput {
  camera_code: string;
  name: string;
  location: string;
  stream_type: "rtsp" | "upload" | "file";
  stream_url?: string;
  is_enabled: boolean;
  fps_target: number;
}

export interface AuditSummaryItem {
  id: string;
  actor_label: string;
  action: string;
  resource_type: string;
  resource_id: string | null;
  details?: Record<string, unknown>;
  created_at: string;
}

export interface OverviewMetricsResponse {
  total_cameras: number;
  connected_cameras: number;
  reconnecting_cameras: number;
  disconnected_cameras: number;
  total_videos: number;
  active_tracks: number;
  events_requiring_review: number;
  unread_notifications: number;
  active_rules: number;
  registered_models: number;
  cameras: Array<{
    id: string;
    camera_code: string;
    name: string;
    location: string;
    stream_type: string;
    status: string;
    is_enabled: boolean;
    fps_target: number;
    last_heartbeat_at: string | null;
    last_error: string | null;
  }>;
  recent_audit_events: AuditSummaryItem[];
}

export interface VideoRecord {
  id: string;
  camera_id: string | null;
  original_filename: string;
  mime_type: string;
  file_size_bytes: number;
  duration_seconds: number | null;
  fps: number | null;
  frame_count: number | null;
  width: number | null;
  height: number | null;
  codec: string | null;
  recorded_at: string | null;
  status: string;
  error_detail: string | null;
  uploaded_at: string;
  stream_url: string;
  thumbnail_url: string | null;
}

export interface ExtractedFrameInfo {
  frame_index: number;
  timestamp_seconds: number;
  image_url: string;
}

export interface VideoFramesResponse {
  video_id: string;
  total_frames: number;
  fps: number | null;
  duration_seconds: number | null;
  frames: ExtractedFrameInfo[];
}

export interface CameraConnectionTestResponse {
  camera_id: string;
  camera_code: string;
  reachable: boolean;
  status: string;
  latency_ms: number | null;
  resolution_width: number | null;
  resolution_height: number | null;
  fps: number | null;
  detail: string;
}

export interface CameraIngestionStatusResponse {
  camera_id: string;
  camera_code: string;
  is_running: boolean;
  status: string;
  detect_objects: boolean;
  track_people: boolean;
  last_detections_count: number;
  active_tracks_count: number;
  frames_ingested: number;
  frames_dropped: number;
  queue_depth: number;
  queue_capacity: number;
  reconnect_attempts: number;
  actual_fps: number;
  last_frame_at_utc: string | null;
  last_error: string | null;
}

export interface TrackRecord {
  id: string;
  camera_id: string | null;
  video_id: string | null;
  local_track_label: string;
  first_seen_at: string;
  last_seen_at: string;
  trajectory_points: Array<{
    frame_index: number;
    timestamp_sec: number;
    cx: number;
    cy: number;
    bbox: number[];
  }>;
  confidence_avg: number | null;
  interruption_count: number;
  is_active: boolean;
}

export interface VideoTrackResponse {
  video_id: string;
  frames_analyzed: number;
  tracks_created: number;
  detections_saved: number;
  tracker_version: string;
  detector_version: string;
  avg_frame_latency_ms: number;
  tracks: TrackRecord[];
}

export interface CameraZoneRecord {
  id: string;
  camera_id: string;
  zone_key: string;
  name: string;
  zone_type: "shelf" | "restricted_area" | "checkout" | "entrance" | "general";
  polygon_points: number[][];
  is_restricted: boolean;
  is_active: boolean;
  created_at: string;
}

export interface CameraZoneCreateInput {
  zone_key: string;
  name: string;
  zone_type: "shelf" | "restricted_area" | "checkout" | "entrance" | "general";
  polygon_points: number[][];
  is_restricted: boolean;
}

export interface PoseHealthResponse {
  name: string;
  provider: string;
  version: string;
  license_name: string;
  device: string;
  status: "ready" | "not_loaded" | "unavailable";
  detail: string;
}

export interface ActionModelHealthResponse {
  name: string;
  provider: string;
  version: string;
  license_name: string;
  device: string;
  status: "ready" | "not_loaded" | "unavailable";
  is_experimental: boolean;
  avg_latency_ms: number | null;
  detail: string;
  supported_actions: string[];
}

export interface FaceDetectorHealthResponse {
  name: string;
  provider: string;
  version: string;
  license_name: string;
  device: string;
  status: "ready" | "not_loaded" | "unavailable";
  avg_latency_ms: number | null;
  detail: string;
}

export interface ObservableActivityItem {
  activity_label: string;
  track_label: string | null;
  zone_key: string | null;
  start_sec: number;
  end_sec: number;
  state: string;
  is_normal: boolean;
  is_experimental: boolean;
  confidence: number | null;
  evidence_summary: string;
  uncertainty_notes: string;
  supporting_stages: string[];
}

export interface VideoActivityAnalyzeResponse {
  video_id: string;
  camera_id: string | null;
  zones_evaluated: number;
  tracks_analyzed: number;
  action_model_used: boolean;
  pose_model_used: boolean;
  activities: ObservableActivityItem[];
}

export interface EventObservation {
  id: string;
  observation_type: string;
  label: string;
  confidence: number | null;
  observed_at: string;
  payload: Record<string, unknown>;
}

export interface EvidenceAsset {
  id: string;
  asset_type: string;
  mime_type: string;
  face_blurred: boolean;
  duration_seconds: number | null;
  retention_until: string | null;
  created_at: string;
  file_url: string;
}

export interface IncidentReview {
  id: string;
  reviewer_id: string | null;
  action: string;
  notes: string | null;
  reviewed_at: string;
}

export interface IncidentSummary {
  id: string;
  incident_code: string;
  event_category: string;
  camera_id: string | null;
  camera_code: string | null;
  video_id: string | null;
  track_id: string | null;
  local_track_label: string | null;
  rule_id: string | null;
  rule_version: number | null;
  model_version: string | null;
  state: string;
  review_status: string;
  verification_status: string;
  uncertainty_notes: string | null;
  evidence_summary: string | null;
  confidence_breakdown: Record<string, unknown>;
  started_at: string;
  ended_at: string | null;
  created_at: string;
  thumbnail_url: string | null;
  clip_url: string | null;
  face_url: string | null;
}

export interface IncidentDetail extends IncidentSummary {
  observations: EventObservation[];
  evidence_assets: EvidenceAsset[];
  reviews: IncidentReview[];
}

export interface VideoDetectIncidentsResponse {
  video_id: string;
  frames_analyzed: number;
  tracks_created: number;
  incidents_created: number;
  incidents_deduplicated: number;
  incidents: IncidentSummary[];
}

export interface NotificationRecord {
  id: string;
  event_id: string | null;
  channel: string;
  title: string;
  message: string;
  severity: string;
  is_read: boolean;
  created_at: string;
}

export interface MonitoringRule {
  id: string;
  rule_name: string;
  description: string | null;
  event_type: string;
  target_class: string;
  camera_id: string | null;
  zone_id: string | null;
  schedule: { start: string; end: string; timezone: string };
  conditions: Record<string, unknown>;
  notification_enabled: boolean;
  human_review_required: boolean;
  status: string;
  source_prompt: string | null;
  rule_version: number;
  approved_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface NLPInterpretResponse {
  original_prompt: string;
  intent: string;
  interpreter_mode: "llm" | "deterministic_fallback";
  llm_available: boolean;
  proposed_rule: {
    rule_name: string;
    description: string | null;
    event_type: string;
    target: string;
    camera_code: string | null;
    zone_id: string | null;
    schedule: { start: string; end: string; timezone: string };
    conditions: Record<string, unknown>;
    notification_enabled: boolean;
    human_review_required: boolean;
  };
  matched_camera_id: string | null;
  matched_zone_id: string | null;
  validation_messages: string[];
  is_valid: boolean;
  requires_admin_approval: boolean;
  draft_rule: MonitoringRule | null;
}

export interface NLPSearchResponse {
  original_query: string;
  interpreter_mode: "llm" | "deterministic_fallback";
  parsed_query: {
    event_category: string | null;
    camera_code: string | null;
    review_status: string | null;
    start_time_utc: string | null;
    end_time_utc: string | null;
    keywords: string[];
  };
  total_matches: number;
  incidents: IncidentSummary[];
}

export interface AuthStatusResponse {
  auth_required: boolean;
  has_users: boolean;
  current_user: {
    email: string;
    full_name: string;
    role: string;
    is_authenticated: boolean;
  } | null;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user: {
    id: string;
    email: string;
    full_name: string;
    role: string;
    is_active: boolean;
    created_at: string;
  };
}

export interface SystemSettings {
  detector_confidence_threshold: number;
  target_inference_fps: number;
  event_dedup_window_seconds: number;
  pre_event_seconds: number;
  post_event_seconds: number;
  evidence_retention_days: number;
  face_blur_thumbnails: boolean;
  auth_required: boolean;
}

export interface LivePersonMovement {
  track_label: string;
  movement: string;
  distance_px: number;
  confidence: number;
  points_count: number;
  nearby_objects: string[];
}

export interface LiveAlertSummary {
  category: string;
  title: string;
  rule_name: string | null;
  track_label: string | null;
  summary: string;
  timestamp_sec: number;
}

export interface VideoLiveTrackingStatus {
  video_id: string;
  is_playing: boolean;
  completed: boolean;
  current_sec: number;
  duration_sec: number;
  progress_pct: number;
  frames_processed: number;
  processing_fps: number;
  people_count: number;
  objects_count: number;
  people: LivePersonMovement[];
  alerts: LiveAlertSummary[];
  incidents_saved: number;
  error: string | null;
}

export interface BenchmarkReport {
  detector_name: string;
  detector_version: string;
  tracker_name: string;
  tracker_version: string;
  device: string;
  frames_evaluated: number;
  total_detections: number;
  tracks_assigned: number;
  avg_detector_latency_ms: number;
  avg_tracker_latency_ms: number;
  end_to_end_fps: number;
  source_type: string;
}

export interface DetectorHealthResponse {
  name: string;
  provider: string;
  version: string;
  license_name: string;
  device: string;
  status: "ready" | "not_loaded" | "unavailable";
  avg_latency_ms: number | null;
  detail: string;
  supported_classes: string[];
}

export interface ModelRegistryItem {
  id: string;
  name: string;
  task_type: string;
  provider: string;
  version: string;
  device: string;
  status: string;
  is_experimental: boolean;
  license_name: string | null;
  avg_latency_ms: number | null;
  notes: string | null;
  updated_at: string;
}

export interface DetectionRecord {
  id: string;
  camera_id: string | null;
  video_id: string | null;
  track_id: string | null;
  frame_index: number | null;
  frame_timestamp: string;
  class_name: string;
  confidence: number;
  bbox: number[];
  model_version: string;
}

export interface VideoDetectResponse {
  video_id: string;
  frames_analyzed: number;
  detections_saved: number;
  model_version: string;
  avg_frame_latency_ms: number;
  detections: DetectionRecord[];
}

export type NavSection =
  | "overview"
  | "cameras"
  | "live"
  | "incidents"
  | "nlp"
  | "system";
