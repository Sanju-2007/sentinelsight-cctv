import { useId, useState } from "react";
import { Check, MessageSquareText, Search, Trash2 } from "lucide-react";
import { StatusPill } from "../components/StatusPill";
import { apiClient } from "../services/apiClient";
import type {
  MonitoringRule,
  NLPInterpretResponse,
  NLPSearchResponse,
} from "../types/api";

interface NlpAssistantPageProps {
  rules: MonitoringRule[];
  onRefresh: () => Promise<void>;
}

const RULE_EXAMPLES = [
  "Alert me if someone takes an object and puts it in their pocket.",
  "Alert me if someone lifts a hand.",
  "Alert me if anyone is jumping or running.",
  "Alert me if someone enters the restricted storage room after 10 PM.",
  "Alert me when a bag or box is left unattended.",
];

const SEARCH_EXAMPLES = [
  "Show all possible concealment events today.",
  "Show unattended objects.",
  "Find restricted area entry alerts.",
];

const FRIENDLY_EVENT_LABELS: Record<string, string> = {
  zone_entry: "Restricted Area Entry",
  possible_item_concealment: "Possible Pocket / Bag Concealment",
  unattended_object: "Unattended Bag or Object",
  person_fall: "Possible Person Fall",
  zone_dwell: "Extended Stay in Area",
  unusual_shelf_interaction: "Unusual Shelf Activity",
  hand_raised: "Hand Raised / Waving",
  jumping: "Jumping Activity",
  running: "Running / Fast Movement",
  physical_altercation: "Possible Physical Altercation",
  suspicious_activity: "Suspicious Activity (All Cues)",
  custom_action: "Custom Observable Action",
};

export function NlpAssistantPage({ rules, onRefresh }: NlpAssistantPageProps) {
  const ruleInputId = useId();
  const searchInputId = useId();

  const [mode, setMode] = useState<"rule" | "search">("rule");
  const [rulePrompt, setRulePrompt] = useState("");
  const [interpretResult, setInterpretResult] =
    useState<NLPInterpretResponse | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResult, setSearchResult] = useState<NLPSearchResponse | null>(
    null
  );

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleInterpret = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rulePrompt.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.interpretNlpRule(rulePrompt.trim(), true);
      setInterpretResult(res);
      await onRefresh();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not understand that rule"
      );
    } finally {
      setBusy(false);
    }
  };

  const handleActivate = async (ruleId: string) => {
    setBusy(true);
    setError(null);
    try {
      await apiClient.activateRule(ruleId);
      await onRefresh();
      if (interpretResult?.draft_rule?.id === ruleId) {
        setInterpretResult({
          ...interpretResult,
          draft_rule: { ...interpretResult.draft_rule, status: "active" },
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to turn on rule");
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteRule = async (ruleId: string) => {
    setBusy(true);
    setError(null);
    try {
      await apiClient.deleteRule(ruleId);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete rule");
    } finally {
      setBusy(false);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.searchNlpIncidents(searchQuery.trim());
      setSearchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setBusy(false);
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
            Smart Rules &amp; Search
          </h1>
          <p className="mt-1 text-sm text-[#1E3A8A]">
            Type what you want the cameras to watch for in plain English, or search past alerts.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-[#DBEAFE] bg-[#F4F8FF] p-1">
          <button
            type="button"
            onClick={() => setMode("rule")}
            aria-pressed={mode === "rule"}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
              mode === "rule"
                ? "bg-[#1D4ED8] text-white"
                : "text-[#0A0A0A] hover:bg-white"
            }`}
          >
            <MessageSquareText className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Create Alert Rule</span>
          </button>
          <button
            type="button"
            onClick={() => setMode("search")}
            aria-pressed={mode === "search"}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
              mode === "search"
                ? "bg-[#1D4ED8] text-white"
                : "text-[#0A0A0A] hover:bg-white"
            }`}
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Search Past Alerts</span>
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-[#0A0A0A] bg-[#EFF6FF] p-4 text-sm font-semibold text-[#0A0A0A]"
        >
          {error}
        </div>
      )}

      {mode === "rule" ? (
        <section
          aria-labelledby="smart-rule-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-4"
        >
          <h2 id="smart-rule-heading" className="text-base font-bold text-[#0A0A0A]">
            Tell SentinelSight What to Watch For
          </h2>

          <div className="flex flex-wrap gap-2">
            {RULE_EXAMPLES.map((ex) => (
              <button
                key={ex}
                type="button"
                onClick={() => setRulePrompt(ex)}
                className="rounded-full border border-[#BFDBFE] bg-[#EFF6FF] px-3 py-1 text-xs font-medium text-[#1E3A8A] hover:bg-[#DBEAFE]"
              >
                {ex}
              </button>
            ))}
          </div>

          <form onSubmit={handleInterpret} className="space-y-3">
            <label
              htmlFor={ruleInputId}
              className="block text-xs font-bold text-[#0A0A0A]"
            >
              Describe Your Alert Rule
            </label>
            <textarea
              id={ruleInputId}
              rows={2}
              required
              placeholder='e.g. "Alert me if someone enters the restricted storage room after 10 PM."'
              value={rulePrompt}
              onChange={(e) => setRulePrompt(e.target.value)}
              className="w-full rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A]"
            />
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {busy ? "Creating Draft..." : "Preview Rule"}
            </button>
          </form>

          {interpretResult && (
            <div
              className={`rounded-xl border p-4 space-y-3 ${
                interpretResult.is_valid
                  ? "border-[#1D4ED8] bg-[#F4F8FF]"
                  : "border-[#0A0A0A] bg-[#EFF6FF]"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-bold text-[#0A0A0A]">
                  {interpretResult.is_valid
                    ? `Rule Preview: ${interpretResult.proposed_rule.rule_name}`
                    : "Rule Needs Clarification (Not Saved)"}
                </p>
                {interpretResult.draft_rule ? (
                  <StatusPill status={interpretResult.draft_rule.status} />
                ) : (
                  <StatusPill status={interpretResult.is_valid ? "draft" : "invalid"} />
                )}
              </div>

              {interpretResult.validation_messages.length > 0 && (
                <ul className="space-y-1 rounded-lg border border-[#DBEAFE] bg-white px-3 py-2 text-xs text-[#1E3A8A]">
                  {interpretResult.validation_messages.map((msg, idx) => (
                    <li key={idx}>• {msg}</li>
                  ))}
                </ul>
              )}

              {interpretResult.is_valid && (
                <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
                  <div className="rounded-lg border border-[#DBEAFE] bg-white p-3">
                    <dt className="font-semibold text-[#1E3A8A]">What to Watch</dt>
                    <dd className="mt-1 font-bold text-[#0A0A0A]">
                      {FRIENDLY_EVENT_LABELS[interpretResult.proposed_rule.event_type] ??
                        interpretResult.proposed_rule.event_type}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-[#DBEAFE] bg-white p-3">
                    <dt className="font-semibold text-[#1E3A8A]">Area / Camera</dt>
                    <dd className="mt-1 font-bold text-[#0A0A0A]">
                      {interpretResult.proposed_rule.zone_id ??
                        interpretResult.proposed_rule.camera_code ??
                        "All Cameras"}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-[#DBEAFE] bg-white p-3">
                    <dt className="font-semibold text-[#1E3A8A]">Active Hours</dt>
                    <dd className="mt-1 font-bold text-[#0A0A0A]">
                      {interpretResult.proposed_rule.schedule.start} –{" "}
                      {interpretResult.proposed_rule.schedule.end}
                    </dd>
                  </div>
                </dl>
              )}

              {interpretResult.is_valid &&
                interpretResult.draft_rule &&
                interpretResult.draft_rule.status === "draft" && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleActivate(interpretResult.draft_rule!.id)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
                  >
                    <Check className="h-4 w-4" aria-hidden="true" />
                    <span>Approve &amp; Turn On Rule</span>
                  </button>
                )}
            </div>
          )}
        </section>
      ) : (
        <section
          aria-labelledby="smart-search-heading"
          className="rounded-xl border border-[#DBEAFE] bg-white p-5 space-y-4"
        >
          <h2 id="smart-search-heading" className="text-base font-bold text-[#0A0A0A]">
            Search Recorded Alerts
          </h2>

          <div className="flex flex-wrap gap-2">
            {SEARCH_EXAMPLES.map((ex) => (
              <button
                key={ex}
                type="button"
                onClick={() => setSearchQuery(ex)}
                className="rounded-full border border-[#BFDBFE] bg-[#EFF6FF] px-3 py-1 text-xs font-medium text-[#1E3A8A] hover:bg-[#DBEAFE]"
              >
                {ex}
              </button>
            ))}
          </div>

          <form onSubmit={handleSearch} className="flex flex-wrap gap-3">
            <label htmlFor={searchInputId} className="sr-only">
              Search alerts
            </label>
            <input
              id={searchInputId}
              type="text"
              required
              placeholder='e.g. "Show all possible concealment events from today between 2 PM and 5 PM."'
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="flex-1 min-w-64 rounded-lg border border-[#BFDBFE] bg-white px-3 py-2 text-sm text-[#0A0A0A]"
            />
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {busy ? "Searching..." : "Find Alerts"}
            </button>
          </form>

          {searchResult && (
            <div className="rounded-xl border border-[#DBEAFE] bg-[#F4F8FF] p-4 space-y-3">
              <p className="text-xs font-bold text-[#0A0A0A]">
                Found {searchResult.total_matches} matching alert(s)
              </p>
              {searchResult.incidents.length > 0 && (
                <ul className="space-y-2">
                  {searchResult.incidents.map((inc) => (
                    <li
                      key={inc.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#DBEAFE] bg-white px-3 py-2 text-xs"
                    >
                      <div>
                        <span className="font-mono font-bold text-[#1D4ED8]">
                          {inc.incident_code}
                        </span>{" "}
                        <span className="font-semibold capitalize text-[#0A0A0A]">
                          {inc.event_category.replace(/_/g, " ")}
                        </span>
                        <p className="text-[#1E3A8A]">{inc.evidence_summary}</p>
                      </div>
                      <StatusPill status={inc.review_status} />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </section>
      )}

      {/* Monitoring Rules Table */}
      <section
        aria-labelledby="rules-table-heading"
        className="rounded-xl border border-[#DBEAFE] bg-white p-5"
      >
        <div className="flex items-center justify-between">
          <h2 id="rules-table-heading" className="text-base font-bold text-[#0A0A0A]">
            Your Alert Rules ({rules.length})
          </h2>
          <span className="text-xs text-[#1E3A8A]">
            Rules only monitor after you approve them
          </span>
        </div>

        {rules.length === 0 ? (
          <p className="mt-3 text-xs text-[#1E3A8A]">
            No alert rules created yet.
          </p>
        ) : (
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="rules-table-heading"
            className="table-wrapper mt-4"
          >
            <table className="cctv-table text-left text-xs">
              <caption className="visually-hidden">
                Draft and active alert rules
              </caption>
              <thead>
                <tr className="border-b border-[#DBEAFE] bg-[#EFF6FF] font-bold uppercase text-[#1E3A8A]">
                  <th scope="col" className="px-3 py-2">Rule Name</th>
                  <th scope="col" className="px-3 py-2">Condition</th>
                  <th scope="col" className="px-3 py-2">Hours</th>
                  <th scope="col" className="px-3 py-2">Status</th>
                  <th scope="col" className="px-3 py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#DBEAFE]">
                {rules.map((r) => (
                  <tr key={r.id} className="hover:bg-[#F4F8FF]">
                    <th scope="row" className="px-3 py-2.5 font-bold text-[#0A0A0A]">
                      {r.rule_name}{" "}
                      <span className="ml-1 font-mono text-[10px] font-normal text-[#1E3A8A]">
                        v{r.rule_version}
                      </span>
                    </th>
                    <td data-label="Condition" className="px-3 py-2.5 font-medium text-[#1D4ED8]">
                      {FRIENDLY_EVENT_LABELS[r.event_type] ?? r.event_type}
                    </td>
                    <td data-label="Hours" className="px-3 py-2.5 font-mono">
                      {r.schedule.start}–{r.schedule.end}
                    </td>
                    <td data-label="Status" className="px-3 py-2.5">
                      <StatusPill status={r.status} />
                    </td>
                    <td data-label="Actions" className="px-3 py-2.5 text-right">
                      <div className="inline-flex items-center gap-2">
                        {r.status !== "active" && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void handleActivate(r.id)}
                            className="rounded border border-[#1D4ED8] bg-[#EFF6FF] px-2.5 py-1 font-semibold text-[#1D4ED8] hover:bg-[#DBEAFE]"
                          >
                            Turn On
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void handleDeleteRule(r.id)}
                          aria-label={`Delete rule ${r.rule_name}`}
                          className="rounded border border-[#0A0A0A] px-2 py-1 font-semibold text-[#0A0A0A] hover:bg-[#0A0A0A] hover:text-white"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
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
    </div>
  );
}
