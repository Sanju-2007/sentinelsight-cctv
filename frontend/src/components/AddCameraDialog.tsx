import { useEffect, useId, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CameraCreateInput } from "../types/api";

interface AddCameraDialogProps {
  open: boolean;
  onClose: () => void;
  onSubmit: (payload: CameraCreateInput) => Promise<void>;
}

export function AddCameraDialog({
  open,
  onClose,
  onSubmit,
}: AddCameraDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const codeId = useId();
  const nameId = useId();
  const locationId = useId();
  const typeId = useId();
  const urlId = useId();
  const urlHintId = useId();
  const fpsId = useId();

  const [cameraCode, setCameraCode] = useState("");
  const [name, setName] = useState("");
  const [location, setLocation] = useState("");
  const [streamType, setStreamType] = useState<"rtsp" | "upload" | "file">("rtsp");
  const [streamUrl, setStreamUrl] = useState("");
  const [fpsTarget, setFpsTarget] = useState(5);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const resetForm = () => {
    setCameraCode("");
    setName("");
    setLocation("");
    setStreamType("rtsp");
    setStreamUrl("");
    setFpsTarget(5);
    setError(null);
  };

  const handleCancel = () => {
    resetForm();
    onClose();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await onSubmit({
        camera_code: cameraCode.trim(),
        name: name.trim(),
        location: location.trim(),
        stream_type: streamType,
        stream_url: streamUrl.trim() || undefined,
        is_enabled: true,
        fps_target: fpsTarget,
      });
      resetForm();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to register camera");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onClose={onClose}
      className="cctv-dialog m-auto w-full max-w-lg rounded-xl border border-[#0A0A0A] bg-white p-6 text-[#0A0A0A] shadow-xl"
    >
      <div className="flex items-center justify-between border-b border-[#DBEAFE] pb-3">
        <h2 id={titleId} className="text-lg font-bold text-[#0A0A0A]">
          Register Authorized Camera
        </h2>
        <button
          type="button"
          onClick={handleCancel}
          aria-label="Close register camera dialog"
          className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[#DBEAFE] bg-white text-[#0A0A0A] hover:bg-[#EFF6FF]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-4">
        {error && (
          <div
            role="alert"
            className="rounded-lg border border-[#0A0A0A] bg-[#EFF6FF] px-3 py-2 text-sm font-medium text-[#0A0A0A]"
          >
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label
              htmlFor={codeId}
              className="block text-sm font-semibold text-[#0A0A0A]"
            >
              Camera Code
            </label>
            <input
              id={codeId}
              type="text"
              required
              pattern="[A-Za-z0-9_-]+"
              placeholder="CAM-AISLE-01"
              value={cameraCode}
              onChange={(e) => setCameraCode(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
            />
          </div>

          <div>
            <label
              htmlFor={fpsId}
              className="block text-sm font-semibold text-[#0A0A0A]"
            >
              Target Inference FPS
            </label>
            <input
              id={fpsId}
              type="number"
              min={1}
              max={30}
              required
              value={fpsTarget}
              onChange={(e) => setFpsTarget(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
            />
          </div>
        </div>

        <div>
          <label
            htmlFor={nameId}
            className="block text-sm font-semibold text-[#0A0A0A]"
          >
            Camera Name
          </label>
          <input
            id={nameId}
            type="text"
            required
            placeholder="Supermarket Aisle 1 North"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
          />
        </div>

        <div>
          <label
            htmlFor={locationId}
            className="block text-sm font-semibold text-[#0A0A0A]"
          >
            Physical Location
          </label>
          <input
            id={locationId}
            type="text"
            required
            placeholder="Ground Floor - Beverage Section"
            value={location}
            onChange={(e) => setLocation(e.target.value)}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
          />
        </div>

        <div>
          <label
            htmlFor={typeId}
            className="block text-sm font-semibold text-[#0A0A0A]"
          >
            Source Type
          </label>
          <select
            id={typeId}
            value={streamType}
            onChange={(e) =>
              setStreamType(e.target.value as "rtsp" | "upload" | "file")
            }
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
          >
            <option value="rtsp">Authorized RTSP Stream</option>
            <option value="upload">Recorded MP4 Upload</option>
            <option value="file">Local Staging File</option>
          </select>
        </div>

        <div>
          <label
            htmlFor={urlId}
            className="block text-sm font-semibold text-[#0A0A0A]"
          >
            Stream URL (Optional)
          </label>
          <p id={urlHintId} className="mt-0.5 text-xs text-[#1E3A8A]">
            Any embedded username or password is automatically redacted before API display or logging.
          </p>
          <input
            id={urlId}
            type="text"
            aria-describedby={urlHintId}
            placeholder="rtsp://192.168.1.50:554/stream1"
            value={streamUrl}
            onChange={(e) => setStreamUrl(e.target.value)}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A] focus:border-[#1D4ED8]"
          />
        </div>

        <div className="flex items-center justify-end gap-3 border-t border-[#DBEAFE] pt-4">
          <button
            type="button"
            onClick={handleCancel}
            className="rounded-lg border border-[#0A0A0A] bg-white px-4 py-2 text-sm font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-60"
          >
            {submitting ? "Saving..." : "Save Camera"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
