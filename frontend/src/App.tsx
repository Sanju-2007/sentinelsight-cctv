import { useCallback, useEffect, useState } from "react";
import { AuthDialog } from "./components/AuthDialog";
import { DashboardShell } from "./layouts/DashboardShell";
import { CamerasPage } from "./pages/CamerasPage";
import { IncidentsPage } from "./pages/IncidentsPage";
import { LiveMonitorPage } from "./pages/LiveMonitorPage";
import { NlpAssistantPage } from "./pages/NlpAssistantPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SystemStatusPage } from "./pages/SystemStatusPage";
import { apiClient, getAuthToken, setAuthToken } from "./services/apiClient";
import { parseSectionFromLocation, pushSectionHash } from "./utils/routing";
import type {
  ActionModelHealthResponse,
  AuthStatusResponse,
  CameraCreateInput,
  CameraRecord,
  DetectorHealthResponse,
  FaceDetectorHealthResponse,
  HealthResponse,
  IncidentSummary,
  MonitoringRule,
  NavSection,
  NotificationRecord,
  OverviewMetricsResponse,
  SystemSettings,
  VideoRecord,
} from "./types/api";

const PAGE_TITLES: Record<NavSection, string> = {
  overview: "Overview | SentinelSight",
  cameras: "Cameras | SentinelSight",
  live: "Watch & Track | SentinelSight",
  incidents: "Alerts | SentinelSight",
  nlp: "Smart Rules | SentinelSight",
  system: "Settings | SentinelSight",
};

export function App() {
  const [activeSection, setActiveSection] = useState<NavSection>(() =>
    parseSectionFromLocation()
  );
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewMetricsResponse | null>(null);
  const [cameras, setCameras] = useState<CameraRecord[]>([]);
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [notifications, setNotifications] = useState<NotificationRecord[]>([]);
  const [rules, setRules] = useState<MonitoringRule[]>([]);
  const [detectorHealth, setDetectorHealth] =
    useState<DetectorHealthResponse | null>(null);
  const [actionHealth, setActionHealth] =
    useState<ActionModelHealthResponse | null>(null);
  const [faceHealth, setFaceHealth] =
    useState<FaceDetectorHealthResponse | null>(null);
  const [systemSettings, setSystemSettings] = useState<SystemSettings | null>(null);
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [liveToast, setLiveToast] = useState<{
    title: string;
    message: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);

  const clearProtectedState = useCallback(() => {
    setOverview(null);
    setCameras([]);
    setVideos([]);
    setIncidents([]);
    setNotifications([]);
    setRules([]);
    setDetectorHealth(null);
    setActionHealth(null);
    setFaceHealth(null);
    setSystemSettings(null);
  }, []);

  const fetchDashboardPayload = useCallback(async () => {
    const [healthRes, authRes] = await Promise.all([
      apiClient.getHealth(),
      apiClient.getAuthStatus(),
    ]);

    if (authRes.auth_required && !authRes.current_user?.is_authenticated) {
      return {
        healthRes,
        authRes,
        requiresLogin: true as const,
      };
    }

    const [
      overviewRes,
      camerasRes,
      videosRes,
      incidentsRes,
      notifsRes,
      rulesRes,
      detectorRes,
      actionRes,
      faceRes,
      settingsRes,
    ] = await Promise.all([
      apiClient.getOverview(),
      apiClient.listCameras(),
      apiClient.listVideos(),
      apiClient.listIncidents(),
      apiClient.listNotifications(),
      apiClient.listRules(),
      apiClient.getDetectorHealth(),
      apiClient.getActionHealth(),
      apiClient.getFaceHealth(),
      apiClient.getSystemSettings(),
    ]);
    return {
      healthRes,
      authRes,
      requiresLogin: false as const,
      overviewRes,
      camerasRes,
      videosRes,
      incidentsRes,
      notifsRes,
      rulesRes,
      detectorRes,
      actionRes,
      faceRes,
      settingsRes,
    };
  }, []);

  const loadData = useCallback(async () => {
    setIsRefreshing(true);
    setError(null);
    try {
      const payload = await fetchDashboardPayload();
      setHealth(payload.healthRes);
      setAuthStatus(payload.authRes);
      if (payload.requiresLogin) {
        clearProtectedState();
        setAuthOpen(true);
        return;
      }
      setOverview(payload.overviewRes);
      setCameras(payload.camerasRes);
      setVideos(payload.videosRes);
      setIncidents(payload.incidentsRes);
      setNotifications(payload.notifsRes);
      setRules(payload.rulesRes);
      setDetectorHealth(payload.detectorRes);
      setActionHealth(payload.actionRes);
      setFaceHealth(payload.faceRes);
      setSystemSettings(payload.settingsRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to SentinelSight backend"
      );
      setHealth(null);
    } finally {
      setIsRefreshing(false);
    }
  }, [clearProtectedState, fetchDashboardPayload]);

  const refreshAlertsSilent = useCallback(async () => {
    try {
      const [overviewRes, incidentsRes, notifsRes] = await Promise.all([
        apiClient.getOverview(),
        apiClient.listIncidents(),
        apiClient.listNotifications(),
      ]);
      setOverview(overviewRes);
      setIncidents(incidentsRes);
      setNotifications(notifsRes);
    } catch {
      // Ignore transient background refresh failures
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetchDashboardPayload()
      .then((payload) => {
        if (cancelled) return;
        setError(null);
        setHealth(payload.healthRes);
        setAuthStatus(payload.authRes);
        if (payload.requiresLogin) {
          clearProtectedState();
          setAuthOpen(true);
          return;
        }
        setOverview(payload.overviewRes);
        setCameras(payload.camerasRes);
        setVideos(payload.videosRes);
        setIncidents(payload.incidentsRes);
        setNotifications(payload.notifsRes);
        setRules(payload.rulesRes);
        setDetectorHealth(payload.detectorRes);
        setActionHealth(payload.actionRes);
        setFaceHealth(payload.faceRes);
        setSystemSettings(payload.settingsRes);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(
          err instanceof Error
            ? err.message
            : "Unable to connect to SentinelSight backend"
        );
        setHealth(null);
      });
    return () => {
      cancelled = true;
    };
  }, [clearProtectedState, fetchDashboardPayload]);

  useEffect(() => {
    document.title = PAGE_TITLES[activeSection];
  }, [activeSection]);

  const navigateSection = useCallback((section: NavSection) => {
    pushSectionHash(section);
    setActiveSection(section);
  }, []);

  useEffect(() => {
    const syncFromUrl = () => {
      setActiveSection(parseSectionFromLocation());
    };
    window.addEventListener("hashchange", syncFromUrl);
    window.addEventListener("popstate", syncFromUrl);
    return () => {
      window.removeEventListener("hashchange", syncFromUrl);
      window.removeEventListener("popstate", syncFromUrl);
    };
  }, []);

  const loginRequiredAndSignedOut = Boolean(
    authStatus?.auth_required && !authStatus.current_user?.is_authenticated
  );

  useEffect(() => {
    if (typeof WebSocket === "undefined" || loginRequiredAndSignedOut) return;
    let ws: WebSocket | null = null;
    let debounceTimer: number | null = null;
    try {
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const tok = getAuthToken();
      const wsQuery = tok ? `?token=${encodeURIComponent(tok)}` : "";
      ws = new WebSocket(
        `${proto}//${window.location.host}/api/v1/ws/notifications${wsQuery}`
      );
      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(String(event.data));
          if (data?.type === "incident_alert" && data?.title) {
            setLiveToast({
              title: String(data.title),
              message: String(data.message ?? ""),
            });
          }
        } catch {
          // Ignore non-JSON WS pings
        }
        if (debounceTimer !== null) {
          window.clearTimeout(debounceTimer);
        }
        debounceTimer = window.setTimeout(() => {
          void refreshAlertsSilent();
        }, 250);
      };
    } catch {
      // Ignore WS connection failures in test/headless environments
    }
    return () => {
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
      }
      if (ws) {
        ws.close();
      }
    };
  }, [loginRequiredAndSignedOut, refreshAlertsSilent]);

  useEffect(() => {
    if (!liveToast) return;
    const t = window.setTimeout(() => setLiveToast(null), 8000);
    return () => window.clearTimeout(t);
  }, [liveToast]);

  const handleCreateCamera = async (payload: CameraCreateInput) => {
    await apiClient.createCamera(payload);
    await loadData();
  };

  const handleToggleCamera = async (camera: CameraRecord) => {
    await apiClient.updateCamera(camera.id, { is_enabled: !camera.is_enabled });
    await loadData();
  };

  const handleDeleteCamera = async (cameraId: string) => {
    await apiClient.deleteCamera(cameraId);
    await loadData();
  };

  const handleTestCamera = async (cameraId: string) => {
    const res = await apiClient.testCameraConnection(cameraId);
    await loadData();
    return res;
  };

  const handleUploadVideo = async (file: File, cameraId?: string) => {
    const created = await apiClient.uploadVideo(file, cameraId);
    await loadData();
    return created;
  };

  const handleDeleteVideo = async (videoId: string) => {
    await apiClient.deleteVideo(videoId);
    await loadData();
  };

  const handleLoadDetector = async () => {
    const res = await apiClient.loadDetectorWeights();
    await loadData();
    return res;
  };

  const handleLoadAction = async () => {
    const res = await apiClient.loadActionWeights();
    await loadData();
    return res;
  };

  const handleLoadFace = async () => {
    const res = await apiClient.loadFaceWeights();
    await loadData();
    return res;
  };

  const handleMarkNotificationRead = async (id: string) => {
    await apiClient.markNotificationRead(id);
    await loadData();
  };

  const handleLogin = async (email: string, password: string) => {
    const res = await apiClient.login(email, password);
    setAuthToken(res.access_token);
    await loadData();
  };

  const handleBootstrap = async (
    email: string,
    fullName: string,
    password: string
  ) => {
    const res = await apiClient.bootstrapAdmin(email, fullName, password);
    setAuthToken(res.access_token);
    await loadData();
  };

  const handleLogout = async () => {
    setAuthToken(null);
    try {
      await apiClient.logout();
    } catch {
      // Ignore network hiccup on logout
    }
    await loadData();
  };

  const handleUpdateSettings = async (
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
  ) => {
    await apiClient.updateSystemSettings(payload);
    await loadData();
  };

  const systemHealthy =
    health === null ? (error ? false : null) : health.status === "healthy";

  return (
    <DashboardShell
      activeSection={activeSection}
      onNavigate={navigateSection}
      onRefresh={() => void loadData()}
      isRefreshing={isRefreshing}
      systemHealthy={systemHealthy}
      notifications={notifications}
      onMarkNotificationRead={handleMarkNotificationRead}
      authStatus={authStatus}
      onOpenAuth={() => setAuthOpen(true)}
      onLogout={handleLogout}
    >
      {loginRequiredAndSignedOut && (
        <div
          role="region"
          aria-label="Authentication Required"
          className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#1D4ED8] bg-[#EFF6FF] p-4"
        >
          <p className="text-sm font-semibold text-[#0A0A0A]">
            Authentication is required to view surveillance cameras, videos, and alerts.
          </p>
          <button
            type="button"
            onClick={() => setAuthOpen(true)}
            className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
          >
            {authStatus?.has_users ? "Sign In" : "Create Admin Account"}
          </button>
        </div>
      )}

      {activeSection === "overview" && (
        <OverviewPage
          overview={overview}
          error={error}
          onNavigate={navigateSection}
        />
      )}

      {activeSection === "cameras" && (
        <CamerasPage
          cameras={cameras}
          error={error}
          onCreateCamera={handleCreateCamera}
          onToggleCamera={handleToggleCamera}
          onDeleteCamera={handleDeleteCamera}
          onTestCamera={handleTestCamera}
        />
      )}

      {activeSection === "live" && (
        <LiveMonitorPage
          cameras={cameras}
          videos={videos}
          detectorHealth={detectorHealth}
          onRefresh={loadData}
          onRefreshAlerts={refreshAlertsSilent}
          onUploadVideo={handleUploadVideo}
          onDeleteVideo={handleDeleteVideo}
          onNavigateAlerts={() => navigateSection("incidents")}
        />
      )}

      {activeSection === "incidents" && (
        <IncidentsPage
          cameras={cameras}
          incidents={incidents}
          onRefresh={loadData}
        />
      )}

      {activeSection === "nlp" && (
        <NlpAssistantPage rules={rules} onRefresh={loadData} />
      )}

      {activeSection === "system" && (
        <SystemStatusPage
          detectorHealth={detectorHealth}
          actionHealth={actionHealth}
          faceHealth={faceHealth}
          systemSettings={systemSettings}
          error={error}
          onLoadDetector={handleLoadDetector}
          onLoadAction={handleLoadAction}
          onLoadFace={handleLoadFace}
          onUpdateSettings={handleUpdateSettings}
          onRunBenchmark={() => apiClient.runModelBenchmark(undefined, 6)}
          onPurgeRetention={async () => {
            const res = await apiClient.purgeExpiredEvidence();
            await loadData();
            return res.purged_assets;
          }}
        />
      )}

      <AuthDialog
        open={authOpen}
        hasUsers={authStatus?.has_users ?? false}
        onClose={() => setAuthOpen(false)}
        onLogin={handleLogin}
        onBootstrap={handleBootstrap}
      />

      {liveToast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 right-4 z-50 max-w-sm rounded-xl border-2 border-[#1D4ED8] bg-white p-4 shadow-xl"
        >
          <p className="text-xs font-bold uppercase tracking-wider text-[#1D4ED8]">
            New Security Alert
          </p>
          <p className="mt-1 text-sm font-bold text-[#0A0A0A]">{liveToast.title}</p>
          {liveToast.message && (
            <p className="mt-1 text-xs text-[#1E3A8A]">{liveToast.message}</p>
          )}
          <div className="mt-3 flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setLiveToast(null);
                navigateSection("incidents");
              }}
              className="rounded-lg bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF]"
            >
              Review Alert
            </button>
            <button
              type="button"
              onClick={() => setLiveToast(null)}
              className="rounded-lg border border-[#0A0A0A] px-3 py-1.5 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}
    </DashboardShell>
  );
}

export default App;
