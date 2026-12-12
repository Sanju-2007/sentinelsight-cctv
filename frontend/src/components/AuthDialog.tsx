import { useEffect, useId, useRef, useState } from "react";
import { X } from "lucide-react";

interface AuthDialogProps {
  open: boolean;
  hasUsers: boolean;
  onClose: () => void;
  onLogin: (email: string, password: string) => Promise<void>;
  onBootstrap: (email: string, fullName: string, password: string) => Promise<void>;
}

export function AuthDialog({
  open,
  hasUsers,
  onClose,
  onLogin,
  onBootstrap,
}: AuthDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const emailId = useId();
  const nameId = useId();
  const passId = useId();

  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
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

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (hasUsers) {
        await onLogin(email.trim(), password);
      } else {
        await onBootstrap(email.trim(), fullName.trim(), password);
      }
      setPassword("");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onClose={onClose}
      className="cctv-dialog m-auto w-full max-w-md rounded-xl border border-[#0A0A0A] bg-white p-6 text-[#0A0A0A] shadow-xl"
    >
      <div className="flex items-center justify-between border-b border-[#DBEAFE] pb-3">
        <h2 id={titleId} className="text-lg font-bold text-[#0A0A0A]">
          {hasUsers ? "Operator Sign In" : "Create Initial Admin Account"}
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close authentication dialog"
          className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[#DBEAFE] bg-white text-[#0A0A0A] hover:bg-[#EFF6FF]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-4">
        {error && (
          <div
            role="alert"
            className="rounded-lg border border-[#0A0A0A] bg-[#EFF6FF] px-3 py-2 text-xs font-semibold text-[#0A0A0A]"
          >
            {error}
          </div>
        )}

        {!hasUsers && (
          <div>
            <label htmlFor={nameId} className="block text-xs font-bold text-[#0A0A0A]">
              Administrator Full Name
            </label>
            <input
              id={nameId}
              type="text"
              required
              autoComplete="name"
              placeholder="Security Administrator"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm"
            />
          </div>
        )}

        <div>
          <label htmlFor={emailId} className="block text-xs font-bold text-[#0A0A0A]">
            Email
          </label>
          <input
            id={emailId}
            type="email"
            required
            autoComplete="email"
            placeholder="admin@store.local"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm"
          />
        </div>

        <div>
          <label htmlFor={passId} className="block text-xs font-bold text-[#0A0A0A]">
            Password
          </label>
          <input
            id={passId}
            type="password"
            required
            minLength={hasUsers ? 1 : 8}
            autoComplete={hasUsers ? "current-password" : "new-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm"
          />
        </div>

        <div className="flex justify-end gap-2 border-t border-[#DBEAFE] pt-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-[#0A0A0A] bg-white px-4 py-2 text-xs font-semibold text-[#0A0A0A]"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
          >
            {submitting
              ? "Submitting..."
              : hasUsers
                ? "Sign In"
                : "Create Admin & Sign In"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
