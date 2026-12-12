import { useState } from "react";
import { MapPin, Plus, Power, Trash2, Wifi } from "lucide-react";
import { AddCameraDialog } from "../components/AddCameraDialog";
import { StatusPill } from "../components/StatusPill";
import { apiClient } from "../services/apiClient";
import type {
  CameraConnectionTestResponse,
  CameraCreateInput,
  CameraRecord,
  CameraZoneRecord,
} from "../types/api";

interface CamerasPageProps {
  cameras: CameraRecord[];
  error: string | null;
  onCreateCamera: (payload: CameraCreateInput) => Promise<void>;
  onToggleCamera: (camera: CameraRecord) => Promise<void>;
  onDeleteCamera: (cameraId: string) => Promise<void>;
  onTestCamera: (cameraId: string) => Promise<CameraConnectionTestResponse>;
}

export function CamerasPage({
  cameras,
  error,
  onCreateCamera,
  onToggleCamera,
  onDeleteCamera,
  onTestCamera,
}: CamerasPageProps) {
  const [dialogOpen, setDialogOpen] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [testNotice, setTestNotice] = useState<string | null>(null);

  const [zonesCam, setZonesCam] = useState<CameraRecord | null>(null);
  const [zones, setZones] = useState<CameraZoneRecord[]>([]);
  const [zoneKey, setZoneKey] = useState("");
  const [zoneName, setZoneName] = useState("");
  const [zoneType, setZoneType] = useState<
    "shelf" | "restricted_area" | "checkout" | "entrance" | "general"
  >("restricted_area");
  const [zonePolygon, setZonePolygon] = useState("0.1,0.1; 0.9,0.1; 0.9,0.9; 0.1,0.9");
  const [zoneBusy, setZoneBusy] = useState(false);

  const handleToggle = async (cam: CameraRecord) => {
    setActionError(null);
    setBusyId(cam.id);
    try {
      await onToggleCamera(cam);
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Failed to update camera"
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (cam: CameraRecord) => {
    setActionError(null);
    setBusyId(cam.id);
    try {
      await onDeleteCamera(cam.id);
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Failed to delete camera"
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleTest = async (cam: CameraRecord) => {
    setActionError(null);
    setTestNotice(null);
    setBusyId(cam.id);
    try {
      const res = await onTestCamera(cam.id);
      setTestNotice(`${res.camera_code}: ${res.detail}`);
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Connection test failed"
      );
    } finally {
      setBusyId(null);
    }
  };

  const openZonesPanel = async (cam: CameraRecord) => {
    setZonesCam(cam);
    setActionError(null);
    try {
      const list = await apiClient.listZones(cam.id);
      setZones(list);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to load zones");
    }
  };

  const handleCreateZone = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!zonesCam) return;
    setActionError(null);
    setZoneBusy(true);
    try {
      const points = zonePolygon
        .split(";")
        .map((pair) => pair.trim().split(",").map((n) => Number(n.trim())))
        .filter((pair) => pair.length === 2 && !Number.isNaN(pair[0]) && !Number.isNaN(pair[1]));
      if (points.length < 3) {
        throw new Error("Provide at least 3 'x,y' polygon vertices separated by ';'.");
      }
      await apiClient.createZone(zonesCam.id, {
        zone_key: zoneKey.trim().toLowerCase(),
        name: zoneName.trim(),
        zone_type: zoneType,
        polygon_points: points,
        is_restricted: zoneType === "restricted_area",
      });
      setZoneKey("");
      setZoneName("");
      const updated = await apiClient.listZones(zonesCam.id);
      setZones(updated);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to save zone");
    } finally {
      setZoneBusy(false);
    }
  };

  const handleDeleteZone = async (zoneId: string) => {
    if (!zonesCam) return;
    setZoneBusy(true);
    try {
      await apiClient.deleteZone(zonesCam.id, zoneId);
      setZones(await apiClient.listZones(zonesCam.id));
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to delete zone");
    } finally {
      setZoneBusy(false);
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
            Camera Management
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">
            Configure authorized RTSP streams and video inputs. Embedded stream credentials are redacted automatically.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setDialogOpen(true)}
          className="inline-flex items-center gap-2 rounded-lg bg-[#1D4ED8] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1E40AF]"
        >
          <Plus className="h-4 w-4" aria-hidden="true" />
          <span>Register Camera</span>
        </button>
      </div>

      {(error || actionError) && (
        <div
          role="alert"
          className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#0A0A0A]"
        >
          {actionError ?? error}
        </div>
      )}

      {testNotice && (
        <div className="rounded-xl border border-[#1D4ED8] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#1E3A8A]">
          {testNotice}
        </div>
      )}

      <section
        aria-labelledby="camera-table-heading"
        className="rounded-xl border border-[#DBEAFE] bg-white p-5"
      >
        <h2
          id="camera-table-heading"
          className="text-base font-bold text-[#0A0A0A]"
        >
          Configured Sources ({cameras.length})
        </h2>

        {cameras.length === 0 ? (
          <div className="mt-4 rounded-lg border border-dashed border-[#BFDBFE] bg-[#F4F8FF] p-8 text-center">
            <p className="text-sm font-semibold text-[#0A0A0A]">
              No cameras configured
            </p>
            <p className="mt-1 text-xs text-[#1E3A8A]">
              Click &ldquo;Register Camera&rdquo; to persist a camera configuration to PostgreSQL.
            </p>
          </div>
        ) : (
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="camera-table-heading"
            className="table-wrapper mt-4"
          >
            <table className="cctv-table text-left text-sm">
              <caption className="visually-hidden">
                Registered CCTV cameras and masked stream URLs
              </caption>
              <thead>
                <tr className="border-b border-[#DBEAFE] bg-[#EFF6FF] text-xs font-bold uppercase tracking-wider text-[#1E3A8A]">
                  <th scope="col" className="px-3 py-2.5">
                    Code
                  </th>
                  <th scope="col" className="px-3 py-2.5">
                    Name &amp; Location
                  </th>
                  <th scope="col" className="px-3 py-2.5">
                    Source
                  </th>
                  <th scope="col" className="px-3 py-2.5">
                    Masked URL
                  </th>
                  <th scope="col" className="px-3 py-2.5">
                    FPS
                  </th>
                  <th scope="col" className="px-3 py-2.5">
                    Status
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#DBEAFE]">
                {cameras.map((cam) => (
                  <tr key={cam.id} className="hover:bg-[#F4F8FF]">
                    <th
                      scope="row"
                      className="px-3 py-3 font-mono text-xs font-bold text-[#0A0A0A]"
                    >
                      {cam.camera_code}
                    </th>
                    <td data-label="Name" className="px-3 py-3">
                      <div className="font-semibold text-[#0A0A0A]">
                        {cam.name}
                      </div>
                      <div className="text-xs text-[#1E3A8A]">
                        {cam.location}
                      </div>
                    </td>
                    <td
                      data-label="Source"
                      className="px-3 py-3 font-mono text-xs uppercase text-[#0A0A0A]"
                    >
                      {cam.stream_type}
                    </td>
                    <td
                      data-label="Masked URL"
                      className="px-3 py-3 font-mono text-xs text-[#1E3A8A]"
                    >
                      {cam.stream_url_masked ?? "—"}
                    </td>
                    <td data-label="FPS" className="px-3 py-3 font-mono text-xs">
                      {cam.fps_target}
                    </td>
                    <td data-label="Status" className="px-3 py-3">
                      <StatusPill status={cam.status} />
                    </td>
                    <td data-label="Actions" className="px-3 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          disabled={busyId === cam.id}
                          onClick={() => void openZonesPanel(cam)}
                          className="inline-flex items-center gap-1 rounded-md border border-[#BFDBFE] bg-white px-2.5 py-1 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                        >
                          <MapPin className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Zones</span>
                        </button>
                        <button
                          type="button"
                          disabled={busyId === cam.id}
                          onClick={() => handleTest(cam)}
                          className="inline-flex items-center gap-1 rounded-md border border-[#BFDBFE] bg-[#EFF6FF] px-2.5 py-1 text-xs font-semibold text-[#1E3A8A] hover:bg-[#DBEAFE] disabled:opacity-50"
                        >
                          <Wifi className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Test</span>
                        </button>
                        <button
                          type="button"
                          disabled={busyId === cam.id}
                          onClick={() => handleToggle(cam)}
                          className="inline-flex items-center gap-1 rounded-md border border-[#1D4ED8] bg-white px-2.5 py-1 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                        >
                          <Power className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>{cam.is_enabled ? "Disable" : "Enable"}</span>
                        </button>
                        <button
                          type="button"
                          disabled={busyId === cam.id}
                          onClick={() => handleDelete(cam)}
                          aria-label={`Delete camera ${cam.camera_code}`}
                          className="inline-flex items-center gap-1 rounded-md border border-[#0A0A0A] bg-white px-2.5 py-1 text-xs font-semibold text-[#0A0A0A] hover:bg-[#0A0A0A] hover:text-white disabled:opacity-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Delete</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <AddCameraDialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        onSubmit={onCreateCamera}
      />

      {zonesCam && (
        <section
          aria-labelledby="zones-config-heading"
          className="rounded-xl border border-[#1D4ED8] bg-[#F4F8FF] p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#DBEAFE] pb-3">
            <div>
              <h2
                id="zones-config-heading"
                className="text-base font-bold text-[#0A0A0A]"
              >
                Configured Zones — {zonesCam.camera_code} ({zonesCam.name})
              </h2>
              <p className="text-xs text-[#1E3A8A]">
                Define normalized [0..1] or pixel polygon regions for restricted-entry, shelf, and checkout activity evaluation.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setZonesCam(null)}
              className="rounded-lg border border-[#0A0A0A] bg-white px-3 py-1 text-xs font-semibold text-[#0A0A0A]"
            >
              Close Zones
            </button>
          </div>

          <form
            onSubmit={handleCreateZone}
            className="grid grid-cols-1 gap-3 rounded-lg border border-[#DBEAFE] bg-white p-4 sm:grid-cols-2 lg:grid-cols-5 lg:items-end"
          >
            <div>
              <label htmlFor="zone-key" className="block text-xs font-bold text-[#0A0A0A]">
                Zone Key
              </label>
              <input
                id="zone-key"
                type="text"
                required
                pattern="[a-z0-9_-]+"
                placeholder="restricted_storage"
                value={zoneKey}
                onChange={(e) => setZoneKey(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-2.5 py-1.5 text-xs"
              />
            </div>
            <div>
              <label htmlFor="zone-name" className="block text-xs font-bold text-[#0A0A0A]">
                Zone Name
              </label>
              <input
                id="zone-name"
                type="text"
                required
                placeholder="Restricted Storage Room"
                value={zoneName}
                onChange={(e) => setZoneName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-2.5 py-1.5 text-xs"
              />
            </div>
            <div>
              <label htmlFor="zone-type" className="block text-xs font-bold text-[#0A0A0A]">
                Zone Type
              </label>
              <select
                id="zone-type"
                value={zoneType}
                onChange={(e) =>
                  setZoneType(
                    e.target.value as
                      | "shelf"
                      | "restricted_area"
                      | "checkout"
                      | "entrance"
                      | "general"
                  )
                }
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-2.5 py-1.5 text-xs"
              >
                <option value="restricted_area">Restricted Area</option>
                <option value="shelf">Product Shelf</option>
                <option value="checkout">Checkout Counter</option>
                <option value="entrance">Entrance</option>
                <option value="general">General</option>
              </select>
            </div>
            <div>
              <label htmlFor="zone-poly" className="block text-xs font-bold text-[#0A0A0A]">
                Polygon (x,y; ...)
              </label>
              <input
                id="zone-poly"
                type="text"
                required
                value={zonePolygon}
                onChange={(e) => setZonePolygon(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#BFDBFE] px-2.5 py-1.5 font-mono text-xs"
              />
            </div>
            <button
              type="submit"
              disabled={zoneBusy}
              className="rounded-lg bg-[#1D4ED8] px-3 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {zoneBusy ? "Saving..." : "Add Zone"}
            </button>
          </form>

          {zones.length === 0 ? (
            <p className="text-xs text-[#1E3A8A]">No zones configured for this camera yet.</p>
          ) : (
            <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {zones.map((z) => (
                <li
                  key={z.id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-[#DBEAFE] bg-white px-3 py-2 text-xs"
                >
                  <div>
                    <span className="font-mono font-bold text-[#1D4ED8]">
                      {z.zone_key}
                    </span>{" "}
                    <span className="font-semibold text-[#0A0A0A]">{z.name}</span>
                    <span className="ml-2 text-[#1E3A8A]">
                      ({z.zone_type}
                      {z.is_restricted ? " • restricted" : ""})
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={zoneBusy}
                    onClick={() => void handleDeleteZone(z.id)}
                    className="rounded border border-[#0A0A0A] px-2 py-0.5 font-semibold text-[#0A0A0A] hover:bg-[#0A0A0A] hover:text-white"
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </div>
  );
}
