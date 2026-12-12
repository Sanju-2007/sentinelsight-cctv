import { useState, type ReactNode } from "react";
import {
  Activity,
  Bell,
  Camera,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquareText,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
  Video,
} from "lucide-react";
import type { AuthStatusResponse, NavSection, NotificationRecord } from "../types/api";

interface DashboardShellProps {
  activeSection: NavSection;
  onNavigate: (section: NavSection) => void;
  onRefresh: () => void;
  isRefreshing: boolean;
  systemHealthy: boolean | null;
  notifications: NotificationRecord[];
  onMarkNotificationRead: (id: string) => Promise<void>;
  authStatus: AuthStatusResponse | null;
  onOpenAuth: () => void;
  onLogout: () => void;
  children: ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  icon: ReactNode;
}> = [
  {
    id: "overview",
    label: "Overview",
    icon: <LayoutDashboard className="h-4 w-4" aria-hidden="true" />,
  },
  {
    id: "live",
    label: "Watch & Track",
    icon: <Video className="h-4 w-4" aria-hidden="true" />,
  },
  {
    id: "incidents",
    label: "Alerts",
    icon: <ShieldAlert className="h-4 w-4" aria-hidden="true" />,
  },
  {
    id: "nlp",
    label: "Smart Rules",
    icon: <MessageSquareText className="h-4 w-4" aria-hidden="true" />,
  },
  {
    id: "cameras",
    label: "Cameras",
    icon: <Camera className="h-4 w-4" aria-hidden="true" />,
  },
  {
    id: "system",
    label: "Settings",
    icon: <Activity className="h-4 w-4" aria-hidden="true" />,
  },
];

export function DashboardShell({
  activeSection,
  onNavigate,
  onRefresh,
  isRefreshing,
  systemHealthy,
  notifications,
  onMarkNotificationRead,
  authStatus,
  onOpenAuth,
  onLogout,
  children,
}: DashboardShellProps) {
  const [notifOpen, setNotifOpen] = useState(false);
  const unreadCount = notifications.filter((n) => !n.is_read).length;
  const currentUser = authStatus?.current_user;

  return (
    <div className="min-h-dvh bg-white text-[#0A0A0A] flex flex-col">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="sticky top-0 z-30 border-b border-[#DBEAFE] bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <span
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#0A0A0A] text-white"
              aria-hidden="true"
            >
              <ShieldCheck className="h-5 w-5 text-[#60A5FA]" />
            </span>
            <div>
              <span className="block text-base font-bold tracking-tight text-[#0A0A0A]">
                SentinelSight
              </span>
              <span className="block text-xs font-medium text-[#1E3A8A]">
                Intelligent CCTV Surveillance
              </span>
            </div>
          </div>

          <nav aria-label="Primary" className="hidden lg:block">
            <ul className="flex items-center gap-1">
              {NAV_ITEMS.map((item) => {
                const isActive = activeSection === item.id;
                return (
                  <li key={item.id}>
                    <a
                      href={`#${item.id}`}
                      aria-current={isActive ? "page" : undefined}
                      onClick={(e) => {
                        e.preventDefault();
                        onNavigate(item.id);
                      }}
                      className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-semibold transition-colors ${
                        isActive
                          ? "bg-[#1D4ED8] text-white"
                          : "text-[#0A0A0A] hover:bg-[#EFF6FF] hover:text-[#1D4ED8]"
                      }`}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>

          <div className="relative flex items-center gap-2">
            <span
              className={`hidden xl:inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
                systemHealthy === true
                  ? "border-[#1D4ED8] bg-[#EFF6FF] text-[#1D4ED8]"
                  : systemHealthy === false
                    ? "border-[#0A0A0A] bg-[#0A0A0A] text-white"
                    : "border-[#BFDBFE] bg-white text-[#1E3A8A]"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  systemHealthy === true
                    ? "bg-[#1D4ED8]"
                    : systemHealthy === false
                      ? "bg-white"
                      : "bg-[#BFDBFE]"
                }`}
                aria-hidden="true"
              />
              {systemHealthy === true
                ? "System Online"
                : systemHealthy === false
                  ? "Connection Issue"
                  : "Checking..."}
            </span>

            {/* Notifications Drawer Toggle */}
            <button
              type="button"
              onClick={() => setNotifOpen((prev) => !prev)}
              aria-expanded={notifOpen}
              aria-label={`Notifications (${unreadCount} unread)`}
              className="relative inline-flex items-center gap-1.5 rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] px-2.5 py-2 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF]"
            >
              <Bell className="h-4 w-4" aria-hidden="true" />
              {unreadCount > 0 && (
                <span className="rounded-full bg-[#1D4ED8] px-1.5 py-0.5 text-[10px] font-bold text-white">
                  {unreadCount}
                </span>
              )}
            </button>

            {notifOpen && (
              <div
                role="region"
                aria-label="Recent Notifications"
                className="absolute right-0 top-12 z-40 w-80 rounded-xl border border-[#0A0A0A] bg-white p-3 shadow-xl"
              >
                <div className="flex items-center justify-between border-b border-[#DBEAFE] pb-2">
                  <span className="text-xs font-bold text-[#0A0A0A]">
                    Notifications ({unreadCount} unread)
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setNotifOpen(false);
                      onNavigate("incidents");
                    }}
                    className="text-xs font-semibold text-[#1D4ED8] underline"
                  >
                    View Alerts
                  </button>
                </div>
                {notifications.length === 0 ? (
                  <p className="py-4 text-center text-xs text-[#1E3A8A]">
                    No notifications yet.
                  </p>
                ) : (
                  <ul className="mt-2 max-h-64 space-y-2 overflow-y-auto">
                    {notifications.slice(0, 8).map((n) => (
                      <li
                        key={n.id}
                        className={`rounded-lg border p-2.5 text-xs ${
                          n.is_read
                            ? "border-[#DBEAFE] bg-white"
                            : "border-[#1D4ED8] bg-[#EFF6FF]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <p className="font-bold text-[#0A0A0A]">{n.title}</p>
                          {!n.is_read && (
                            <button
                              type="button"
                              onClick={() => void onMarkNotificationRead(n.id)}
                              className="shrink-0 text-[10px] font-bold text-[#1D4ED8] underline"
                            >
                              Mark read
                            </button>
                          )}
                        </div>
                        <p className="mt-1 text-[#1E3A8A]">{n.message}</p>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {/* Auth Session Control */}
            {currentUser?.is_authenticated ? (
              <button
                type="button"
                onClick={onLogout}
                title={`Signed in as ${currentUser.email} (${currentUser.role})`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#1D4ED8] bg-[#EFF6FF] px-2.5 py-2 text-xs font-semibold text-[#1D4ED8] hover:bg-[#DBEAFE]"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">{currentUser.role}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={onOpenAuth}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#DBEAFE] bg-white px-2.5 py-2 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF]"
              >
                <UserCheck className="h-3.5 w-3.5 text-[#1D4ED8]" aria-hidden="true" />
                <span className="hidden sm:inline">
                  {authStatus?.has_users ? "Sign In" : "Setup Admin"}
                </span>
              </button>
            )}

            <button
              type="button"
              onClick={onRefresh}
              disabled={isRefreshing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#0A0A0A] bg-white px-3 py-2 text-xs font-semibold text-[#0A0A0A] hover:bg-[#EFF6FF] disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span className="hidden sm:inline">Refresh</span>
            </button>

            <button
              type="button"
              popoverTarget="mobile-nav-menu"
              aria-controls="mobile-nav-menu"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DBEAFE] bg-[#EFF6FF] px-3 py-2 text-xs font-semibold text-[#1D4ED8] lg:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
              <span>Menu</span>
            </button>

            <ul
              id="mobile-nav-menu"
              popover="auto"
              className="m-0 w-64 rounded-xl border border-[#0A0A0A] bg-white p-2 shadow-xl"
            >
              {NAV_ITEMS.map((item) => {
                const isActive = activeSection === item.id;
                return (
                  <li key={item.id}>
                    <a
                      href={`#${item.id}`}
                      aria-current={isActive ? "page" : undefined}
                      onClick={(e) => {
                        e.preventDefault();
                        onNavigate(item.id);
                        const menuEl = document.getElementById("mobile-nav-menu");
                        if (menuEl && "hidePopover" in menuEl) {
                          (menuEl as HTMLElement & { hidePopover: () => void }).hidePopover();
                        }
                      }}
                      className={`flex items-center justify-between rounded-lg px-3 py-2 text-sm font-semibold ${
                        isActive
                          ? "bg-[#1D4ED8] text-white"
                          : "text-[#0A0A0A] hover:bg-[#EFF6FF]"
                      }`}
                    >
                      <span className="inline-flex items-center gap-2">
                        {item.icon}
                        {item.label}
                      </span>
                    </a>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        {children}
      </main>

      <footer className="border-t border-[#DBEAFE] bg-[#F4F8FF] py-4">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-[#1E3A8A] sm:px-6">
          <p className="font-medium">
            SentinelSight Surveillance — Privacy-First Monitoring (Anonymous Temporary Tracking IDs)
          </p>
          <p className="font-semibold text-[#0A0A0A]">
            All alerts require human review.
          </p>
        </div>
      </footer>
    </div>
  );
}
