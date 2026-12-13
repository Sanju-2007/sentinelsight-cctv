import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/App";

const mockHealth = {
  status: "healthy",
  app_name: "SentinelSight AI CCTV Platform",
  version: "0.1.0",
  environment: "development",
  timestamp_utc: "2026-12-10T06:00:00Z",
  database: {
    name: "postgresql",
    status: "healthy",
    detail: "Connected to PostgreSQL and responding to queries.",
  },
  storage: {
    name: "storage",
    status: "healthy",
    detail: "Local development storage writable.",
  },
};

const mockSystemStatus = {
  status: "healthy",
  timestamp_utc: "2026-12-10T06:00:00Z",
  display_timezone: "Asia/Kolkata",
  runtime: {
    python_version: "3.14.4",
    platform: "Darwin arm64",
    compute_device: "cpu",
    cuda_available: false,
    ffmpeg_available: false,
    opencv_available: false,
    torch_available: false,
    llm_provider: "none",
  },
  components: [mockHealth.database, mockHealth.storage],
  phases: [
    {
      phase: 1,
      name: "Foundation",
      status: "implemented",
      summary: "FastAPI backend, PostgreSQL schema, and White/Blue/Black UI.",
    },
    {
      phase: 2,
      name: "CCTV Ingestion",
      status: "planned",
      summary: "Video upload and RTSP ingestion.",
    },
  ],
};

const mockCamera = {
  id: "11111111-1111-1111-1111-111111111111",
  camera_code: "CAM-AISLE-01",
  name: "Aisle 1 North",
  location: "Supermarket Aisle 1",
  stream_type: "rtsp",
  stream_url_masked: "rtsp://***:***@192.168.1.25:554/stream1",
  status: "disconnected",
  is_enabled: true,
  fps_target: 5,
  resolution_width: null,
  resolution_height: null,
  last_heartbeat_at: null,
  last_error: null,
  created_at: "2026-12-10T06:00:00Z",
  updated_at: "2026-12-10T06:00:00Z",
};

const mockOverview = {
  total_cameras: 1,
  connected_cameras: 0,
  reconnecting_cameras: 0,
  disconnected_cameras: 1,
  total_videos: 1,
  active_tracks: 0,
  events_requiring_review: 0,
  unread_notifications: 0,
  active_rules: 0,
  registered_models: 0,
  cameras: [mockCamera],
  recent_audit_events: [
    {
      id: "audit-1",
      actor_label: "system-operator",
      action: "camera.created",
      resource_type: "camera",
      resource_id: mockCamera.id,
      created_at: "2026-12-10T06:00:00Z",
    },
  ],
};

const mockVideo = {
  id: "22222222-2222-2222-2222-222222222222",
  camera_id: mockCamera.id,
  original_filename: "aisle_sample.mp4",
  mime_type: "video/mp4",
  file_size_bytes: 204800,
  duration_seconds: 2.0,
  fps: 6.0,
  frame_count: 12,
  width: 320,
  height: 240,
  codec: "mp4v",
  recorded_at: null,
  status: "ready",
  error_detail: null,
  uploaded_at: "2026-12-10T06:00:00Z",
  stream_url: "/api/v1/videos/22222222-2222-2222-2222-222222222222/stream",
  thumbnail_url: "/api/v1/videos/22222222-2222-2222-2222-222222222222/thumbnail",
};

const mockIncidentSummary = {
  id: "33333333-3333-3333-3333-333333333333",
  incident_code: "INC-20261212-AB12CD",
  event_category: "possible_item_concealment",
  camera_id: mockCamera.id,
  video_id: mockVideo.id,
  track_id: "44444444-4444-4444-4444-444444444444",
  track_label: "Person #101",
  rule_id: "55555555-5555-5555-5555-555555555555",
  state: "candidate",
  review_status: "pending_review",
  verification_status: "checkout_verification_unavailable",
  evidence_summary: "Person #101 moved PRODUCT toward pocket area.",
  uncertainty_notes: "Requires human verification.",
  started_at: "2026-12-10T06:00:01Z",
  ended_at: "2026-12-10T06:00:04Z",
  thumbnail_url: "/api/v1/evidence/snap-1/file",
  clip_url: "/api/v1/evidence/clip-1/file",
  face_url: "/api/v1/evidence/face-1/file",
  created_at: "2026-12-10T06:00:05Z",
};

const mockRule = {
  id: "55555555-5555-5555-5555-555555555555",
  rule_name: "Possible Item / Pocket Concealment",
  description: "Alert if someone puts an item in their pocket.",
  event_type: "possible_item_concealment",
  target: "person",
  camera_id: null,
  zone_id: null,
  schedule: { start: "00:00", end: "23:59", timezone: "Asia/Kolkata" },
  conditions: { require_temporal_confirmation: true, watched_objects: [], keywords: ["pocket"] },
  notification_enabled: true,
  human_review_required: true,
  status: "draft",
  rule_version: 1,
  source_prompt: "Alert me if someone puts an item in their pocket.",
  approved_by: null,
  approved_at: null,
  created_at: "2026-12-10T06:00:00Z",
};

let currentIncidentStatus = "pending_review";
let currentRuleStatus = "draft";

describe("SentinelSight Phase 1 & 2 Dashboard", () => {
  beforeEach(() => {
    window.location.hash = "";
    currentIncidentStatus = "pending_review";
    currentRuleStatus = "draft";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method ?? "GET").toUpperCase();
        if (url.endsWith("/models/health")) {
          return new Response(
            JSON.stringify({
              name: "RT-DETRv2 ResNet-18",
              provider: "huggingface_transformers",
              version: "PekingU/rtdetr_v2_r18vd",
              license_name: "Apache-2.0",
              device: "cpu",
              status: "not_loaded",
              avg_latency_ms: null,
              detail: "Weights not loaded yet.",
              supported_classes: ["PERSON", "BAG", "BACKPACK", "PRODUCT"],
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/models/pose/health")) {
          return new Response(
            JSON.stringify({
              name: "RTMPose (ONNX)",
              provider: "onnxruntime",
              version: "rtmpose-onnx-unconfigured",
              license_name: "Apache-2.0",
              device: "cpu",
              status: "not_loaded",
              detail: "POSE_MODEL_PATH not configured.",
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/models/action/health")) {
          return new Response(
            JSON.stringify({
              name: "VideoMAE Base",
              provider: "huggingface_transformers",
              version: "MCG-NJU/videomae-base-finetuned-kinetics",
              license_name: "CC-BY-NC-4.0",
              device: "cpu",
              status: "not_loaded",
              is_experimental: true,
              avg_latency_ms: null,
              detail: "Weights not loaded yet.",
              supported_actions: ["WALKING", "FALLING"],
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/models/face/health")) {
          return new Response(
            JSON.stringify({
              name: "InsightFace SCRFD-10GF (RetinaFace)",
              provider: "onnxruntime",
              version: "insightface-scrfd-det_10g",
              license_name: "MIT Code / Non-Commercial Research Weights (insightface)",
              device: "cpu",
              status: "ready",
              avg_latency_ms: 9.2,
              detail: "Loaded det_10g.onnx (detection-only, no recognition embeddings).",
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/models")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify(mockHealth), { status: 200 });
        }
        if (url.endsWith("/system/status")) {
          return new Response(JSON.stringify(mockSystemStatus), { status: 200 });
        }
        if (url.endsWith("/overview")) {
          return new Response(JSON.stringify(mockOverview), { status: 200 });
        }
        if (url.endsWith("/cameras")) {
          return new Response(JSON.stringify([mockCamera]), { status: 200 });
        }
        if (url.includes("/ingestion/status")) {
          return new Response(
            JSON.stringify({
              camera_id: mockCamera.id,
              camera_code: mockCamera.camera_code,
              is_running: false,
              status: "disconnected",
              frames_ingested: 0,
              frames_dropped: 0,
              queue_depth: 0,
              queue_capacity: 32,
              reconnect_attempts: 0,
              actual_fps: 0,
              last_frame_at_utc: null,
              last_error: null,
            }),
            { status: 200 }
          );
        }
        if (url.includes("/live-tracking-status")) {
          return new Response(
            JSON.stringify({
              video_id: mockVideo.id,
              is_playing: true,
              completed: false,
              current_sec: 1.0,
              duration_sec: 2.0,
              progress_pct: 50,
              frames_processed: 6,
              processing_fps: 8.5,
              people_count: 1,
              objects_count: 2,
              people: [
                {
                  track_label: "Person #101",
                  movement: "Moving Right",
                  distance_px: 35.0,
                  confidence: 0.91,
                  points_count: 4,
                  nearby_objects: [],
                },
              ],
              alerts: [
                {
                  category: "possible_item_concealment",
                  title: "Possible Item / Pocket Concealment",
                  rule_name: "Possible Item / Pocket Concealment",
                  track_label: "Person #101",
                  summary: "Person #101 moved PRODUCT toward pocket area.",
                  timestamp_sec: 1.0,
                },
              ],
              incidents_saved: 0,
              error: null,
            }),
            { status: 200 }
          );
        }
        if (url.includes("/videos/") && url.includes("/frames")) {
          return new Response(
            JSON.stringify({
              video_id: mockVideo.id,
              total_frames: 12,
              fps: 6.0,
              duration_seconds: 2.0,
              frames: [
                {
                  frame_index: 0,
                  timestamp_seconds: 0.0,
                  image_url: `/api/v1/videos/${mockVideo.id}/frames/0`,
                },
              ],
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/videos")) {
          return new Response(JSON.stringify([mockVideo]), { status: 200 });
        }
        if (url.includes("/detections")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes("/tracks")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes(`/incidents/${mockIncidentSummary.id}/dismiss`) && method === "POST") {
          currentIncidentStatus = "dismissed";
          return new Response(
            JSON.stringify({
              ...mockIncidentSummary,
              review_status: "dismissed",
              state: "cancelled",
              rule_version: 1,
              model_version: "PekingU/rtdetr_v2_r18vd",
              confidence_breakdown: {
                person_detector_avg: 0.91,
                experimental: true,
                face_crop_method: "scrfd_face_detector",
                face_detector_version: "insightface-scrfd-det_10g",
                face_confidence: 0.94,
              },
              observations: [],
              evidence_assets: [],
              reviews: [
                {
                  id: "rev-1",
                  reviewer_id: null,
                  action: "dismissed",
                  notes: "False alert - customer phone.",
                  reviewed_at: "2026-12-10T06:02:00Z",
                },
              ],
            }),
            { status: 200 }
          );
        }
        if (url.endsWith(`/incidents/${mockIncidentSummary.id}`)) {
          return new Response(
            JSON.stringify({
              ...mockIncidentSummary,
              review_status: currentIncidentStatus,
              rule_version: 1,
              model_version: "PekingU/rtdetr_v2_r18vd",
              confidence_breakdown: {
                person_detector_avg: 0.91,
                experimental: true,
                face_crop_method: "scrfd_face_detector",
                face_detector_version: "insightface-scrfd-det_10g",
                face_confidence: 0.94,
              },
              observations: [
                {
                  id: "obs-1",
                  observation_type: "temporal_state",
                  label: "STATE_4_ITEM_AT_POCKET_TORSO",
                  confidence: 0.91,
                  observed_at: "2026-12-10T06:00:02Z",
                  payload: {},
                },
              ],
              evidence_assets: [],
              reviews: [],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/system/audit-logs")) {
          return new Response(
            JSON.stringify([
              {
                id: "aud-1",
                actor_label: "admin@store.local",
                action: "evidence.accessed",
                resource_type: "evidence_asset",
                resource_id: "33333333-3333-3333-3333-333333333333",
                details: {},
                created_at: "2026-12-10T06:05:00Z",
              },
            ]),
            { status: 200 }
          );
        }
        if (url.endsWith("/incidents")) {
          return new Response(
            JSON.stringify([
              { ...mockIncidentSummary, review_status: currentIncidentStatus },
            ]),
            { status: 200 }
          );
        }
        if (url.endsWith("/nlp/interpret") && method === "POST") {
          const reqBody = init?.body ? JSON.parse(String(init.body)) : {};
          if (String(reqBody.prompt || "").toLowerCase().includes("unclear")) {
            return new Response(
              JSON.stringify({
                original_prompt: reqBody.prompt,
                intent: "Monitor 'zone_entry' for target 'person'",
                interpreter_mode: "deterministic_fallback",
                llm_available: false,
                is_valid: false,
                validation_messages: [
                  "The request did not match a supported event type.",
                ],
                requires_admin_approval: true,
                proposed_rule: {
                  rule_name: mockRule.rule_name,
                  description: reqBody.prompt,
                  event_type: "zone_entry",
                  target: "person",
                  camera_code: null,
                  zone_id: null,
                  schedule: mockRule.schedule,
                  conditions: mockRule.conditions,
                  notification_enabled: true,
                  human_review_required: true,
                },
                draft_rule: null,
              }),
              { status: 200 }
            );
          }
          return new Response(
            JSON.stringify({
              original_prompt: "Alert me if someone puts an item in their pocket.",
              intent: "create_monitoring_rule",
              interpreter_mode: "deterministic_fallback",
              is_valid: true,
              validation_messages: [],
              requires_admin_approval: true,
              proposed_rule: {
                rule_name: mockRule.rule_name,
                description: mockRule.description,
                event_type: mockRule.event_type,
                target: "person",
                camera_code: null,
                zone_id: null,
                schedule: mockRule.schedule,
                conditions: mockRule.conditions,
                notification_enabled: true,
                human_review_required: true,
              },
              draft_rule: { ...mockRule, status: currentRuleStatus },
            }),
            { status: 200 }
          );
        }
        if (url.endsWith(`/rules/${mockRule.id}/activate`) && method === "POST") {
          currentRuleStatus = "active";
          return new Response(
            JSON.stringify({ ...mockRule, status: "active" }),
            { status: 200 }
          );
        }
        if (url.endsWith("/nlp/search") && method === "POST") {
          return new Response(
            JSON.stringify({
              original_query: "Show all possible concealment events today.",
              interpreter_mode: "deterministic_fallback",
              parsed_filters: {
                event_category: "possible_item_concealment",
                camera_code: null,
                review_status: null,
                start_utc: null,
                end_utc: null,
                keywords: [],
              },
              total_matches: 1,
              incidents: [mockIncidentSummary],
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/rules")) {
          return new Response(
            JSON.stringify([{ ...mockRule, status: currentRuleStatus }]),
            { status: 200 }
          );
        }
        if (url.endsWith("/notifications")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith("/system/settings")) {
          return new Response(
            JSON.stringify({
              detector_confidence_threshold: 0.45,
              target_inference_fps: 5,
              event_dedup_window_seconds: 60,
              pre_event_seconds: 3.0,
              post_event_seconds: 3.0,
              evidence_retention_days: 30,
              face_blur_thumbnails: true,
              auth_required: false,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/auth/status")) {
          return new Response(
            JSON.stringify({
              auth_required: false,
              has_users: false,
              current_user: {
                email: "dev-operator@local",
                full_name: "Development Operator",
                role: "admin",
                is_authenticated: false,
              },
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      })
    );
  });

  it("renders overview metrics and live system health from backend API", async () => {
    render(<App />);

    expect(
      await screen.findByRole("heading", { name: /Surveillance Overview/i })
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("CAM-AISLE-01")).toBeInTheDocument();
    });
    expect(screen.getByText("System Online")).toBeInTheDocument();
    expect(screen.getByText("camera.created")).toBeInTheDocument();
  });

  it("navigates to Cameras, Watch & Track, Alerts, Smart Rules, and Settings views cleanly", async () => {
    render(<App />);

    await screen.findByText("CAM-AISLE-01");

    const camerasNav = screen.getAllByRole("link", { name: /^Cameras$/i })[0];
    fireEvent.click(camerasNav);
    expect(
      screen.getByRole("heading", { name: /Camera Management/i })
    ).toBeInTheDocument();
    expect(
      screen.getByText("rtsp://***:***@192.168.1.25:554/stream1")
    ).toBeInTheDocument();

    const liveNav = screen.getAllByRole("link", { name: /Watch & Track/i })[0];
    fireEvent.click(liveNav);
    expect(
      screen.getByRole("heading", { name: /Watch & Track/i })
    ).toBeInTheDocument();
    expect(await screen.findByText("aisle_sample.mp4")).toBeInTheDocument();
    expect(
      await screen.findByRole("heading", { name: /People & Movements/i })
    ).toBeInTheDocument();

    const playLiveBtn = await screen.findByRole("button", {
      name: /Play Live Tracking/i,
    });
    fireEvent.click(playLiveBtn);

    expect(await screen.findByText("Person #101")).toBeInTheDocument();
    expect(await screen.findByText("Moving Right")).toBeInTheDocument();
    expect(await screen.findByText(/Live Alert Triggered/i)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Check for Alerts/i })
    ).toBeInTheDocument();

    const alertsNav = screen.getAllByRole("link", { name: /^Alerts$/i })[0];
    fireEvent.click(alertsNav);
    expect(
      screen.getByRole("heading", { name: /Alerts & Review/i })
    ).toBeInTheDocument();

    const rulesNav = screen.getAllByRole("link", { name: /Smart Rules/i })[0];
    fireEvent.click(rulesNav);
    expect(
      screen.getByRole("heading", { name: /Smart Rules & Search/i })
    ).toBeInTheDocument();

    const settingsNav = screen.getAllByRole("link", { name: /Settings/i })[0];
    fireEvent.click(settingsNav);
    expect(
      screen.getByRole("heading", { name: /^Settings$/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: /Detection Sensitivity & Privacy Retention/i,
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: /Video Analysis Engine/i })
    ).toBeInTheDocument();
  });

  it("supports URL hash routing, direct deep links, and hashchange history sync", async () => {
    window.location.hash = "#nlp";
    render(<App />);

    expect(
      await screen.findByRole("heading", { name: /Smart Rules & Search/i })
    ).toBeInTheDocument();

    const camerasNav = screen.getAllByRole("link", { name: /^Cameras$/i })[0];
    fireEvent.click(camerasNav);
    expect(window.location.hash).toBe("#cameras");
    expect(
      screen.getByRole("heading", { name: /Camera Management/i })
    ).toBeInTheDocument();

    window.location.hash = "#incidents";
    fireEvent(window, new HashChangeEvent("hashchange"));
    expect(
      await screen.findByRole("heading", { name: /Alerts & Review/i })
    ).toBeInTheDocument();
  });

  it("supports reviewing and dismissing an incident on IncidentsPage", async () => {
    window.location.hash = "#incidents";
    render(<App />);

    expect(
      await screen.findByText("INC-20261212-AB12CD")
    ).toBeInTheDocument();
    expect(
      await screen.findByText(/Verification: checkout_verification_unavailable/i)
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Detected Person Face Capture/i)
    ).toBeInTheDocument();
    expect(
      screen.queryByAltText(/Detected person face crop for INC-20261212-AB12CD/i)
    ).not.toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: /Reveal Face Capture/i })
    );
    expect(
      screen.getByAltText(/Detected person face crop for INC-20261212-AB12CD/i)
    ).toBeInTheDocument();

    const notesBox = screen.getByLabelText("Reviewer Notes");
    fireEvent.change(notesBox, {
      target: { value: "False alert - customer phone." },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /Dismiss False Alert/i })
    );

    expect(await screen.findByText(/False alert - customer phone\./i)).toBeInTheDocument();
  });

  it("supports drafting, activating a Smart Rule, and searching past alerts on NlpAssistantPage", async () => {
    window.location.hash = "#nlp";
    render(<App />);

    const promptInput = await screen.findByLabelText("Describe Your Alert Rule");
    fireEvent.change(promptInput, {
      target: { value: "Alert me if someone puts an item in their pocket." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Preview Rule/i }));

    expect(
      await screen.findByText(/Rule Preview: Possible Item \/ Pocket Concealment/i)
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /Approve & Turn On Rule/i })
    );
    await waitFor(() => {
      expect(
        screen.queryByRole("button", { name: /Approve & Turn On Rule/i })
      ).not.toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Search Past Alerts/i }));
    const searchInput = screen.getByLabelText("Search alerts");
    fireEvent.change(searchInput, {
      target: { value: "Show all possible concealment events today." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Find Alerts/i }));

    expect(
      await screen.findByText("INC-20261212-AB12CD")
    ).toBeInTheDocument();
  });

  it("displays clear validation guidance when an NLP rule prompt cannot be resolved", async () => {
    window.location.hash = "#nlp";
    render(<App />);

    const promptInput = await screen.findByLabelText("Describe Your Alert Rule");
    fireEvent.change(promptInput, {
      target: { value: "unclear request around store" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Preview Rule/i }));

    expect(
      await screen.findByText(/Rule Needs Clarification \(Not Saved\)/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/did not match a supported event type/i)
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Approve & Turn On Rule/i })
    ).not.toBeInTheDocument();
  });

  it("prompts for sign in cleanly without error banner when AUTH_REQUIRED=true and unauthenticated", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
      if (url.endsWith("/auth/status")) {
        return new Response(
          JSON.stringify({
            auth_required: true,
            has_users: true,
            current_user: {
              email: null,
              full_name: null,
              role: null,
              is_authenticated: false,
            },
          }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ detail: "Authentication required." }), {
        status: 401,
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(
      await screen.findByText(/Authentication is required to view surveillance cameras/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: /Operator Sign In/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/Unable to load live metrics/i)
    ).not.toBeInTheDocument();

    const calledUrls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(calledUrls.some((u) => u.endsWith("/overview"))).toBe(false);
    expect(calledUrls.some((u) => u.endsWith("/incidents"))).toBe(false);
  });

  it("supports date/time filters and extended categories on Alerts and loads Security Audit Trail on Settings", async () => {
    window.location.hash = "#incidents";
    render(<App />);

    const catSelect = await screen.findByLabelText("Event Category");
    expect(
      screen.getByRole("option", { name: /Extended Stay in Zone/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("option", { name: /Possible Physical Altercation/i })
    ).toBeInTheDocument();

    const fromInput = screen.getByLabelText(/From Date & Time/i);
    fireEvent.change(fromInput, { target: { value: "2099-01-01T00:00" } });
    expect(
      await screen.findByText(/No alerts match the current filters/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Clear Filters/i }));
    expect(
      await screen.findByRole("heading", { name: /possible item concealment/i })
    ).toBeInTheDocument();
    expect(catSelect).toHaveValue("");

    fireEvent.click(screen.getAllByRole("link", { name: "Settings" })[0]);
    fireEvent.click(await screen.findByRole("button", { name: /View Audit Logs/i }));
    expect(await screen.findByText("evidence.accessed")).toBeInTheDocument();
    expect(screen.getByText("admin@store.local")).toBeInTheDocument();
  });
});
