import type { NavSection } from "../types/api";

const SECTION_ALIASES: Record<string, NavSection> = {
  overview: "overview",
  cameras: "cameras",
  live: "live",
  watch: "live",
  incidents: "incidents",
  alerts: "incidents",
  nlp: "nlp",
  rules: "nlp",
  system: "system",
  settings: "system",
};

/** Resolve active dashboard section from URL hash or pathname. */
export function parseSectionFromLocation(): NavSection {
  if (typeof window === "undefined") {
    return "overview";
  }
  const hashKey = window.location.hash.replace(/^#\/?/, "").trim().toLowerCase();
  if (hashKey && hashKey in SECTION_ALIASES) {
    return SECTION_ALIASES[hashKey];
  }
  const pathKey = window.location.pathname.replace(/^\/+|\/+$/g, "").toLowerCase();
  if (pathKey && pathKey in SECTION_ALIASES) {
    return SECTION_ALIASES[pathKey];
  }
  return "overview";
}

/** Update browser URL hash (creating a history entry for Back/Forward navigation). */
export function pushSectionHash(section: NavSection): void {
  if (typeof window === "undefined") return;
  const targetHash = `#${section}`;
  if (window.location.hash !== targetHash) {
    window.location.hash = targetHash;
  }
}
