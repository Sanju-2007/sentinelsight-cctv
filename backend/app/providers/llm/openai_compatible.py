"""OpenAI-compatible LLM provider (Qwen3 / vLLM / Ollama) + deterministic fallback parser."""

from datetime import datetime, timedelta, tzinfo, UTC
import json
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from app.providers.llm.base import LLMUnavailableError

logger = logging.getLogger("sentinelsight.llm")

RULE_SYSTEM_PROMPT = (
    "You are a surveillance rule parser. Convert the user's request into a single JSON object "
    "with keys: rule_name, description, event_type (one of: zone_entry, possible_item_concealment, "
    "unattended_object, person_fall, zone_dwell, unusual_shelf_interaction, hand_raised, jumping, "
    "running, physical_altercation, suspicious_activity, custom_action), target (e.g. person or object), "
    "camera_code (string or null), zone_id (string or null), schedule ({start: HH:MM, end: HH:MM, timezone}), "
    "conditions ({require_temporal_confirmation: bool, watched_objects: list[str], "
    "watched_actions: list[str], keywords: list[str]}), notification_enabled (bool), "
    "human_review_required (bool). Use custom_action with watched_actions for arbitrary observable "
    "actions like clapping, crouching, climbing, etc. Never output SQL or code. Return JSON only."
)

SEARCH_SYSTEM_PROMPT = (
    "You are an incident search parser. Convert the user's request into a single JSON object "
    "with keys: event_category (possible_item_concealment, possible_restricted_area_entry, "
    "unattended_object_detected, possible_person_fall, unusual_shelf_interaction, "
    "hand_raised_detected, jumping_detected, running_detected, possible_physical_altercation, "
    "suspicious_activity, or null), camera_code (string or null), review_status "
    "(pending_review, reviewed, dismissed, escalated, or null), start_time_utc (ISO8601 string or null), "
    "end_time_utc (ISO8601 string or null), keywords (list of strings). Return JSON only."
)


def _to_24h(hour: int, minute: int, meridiem: str | None) -> str:
    h = hour
    if meridiem:
        mer = meridiem.lower()
        if mer == "pm" and h < 12:
            h += 12
        elif mer == "am" and h == 12:
            h = 0
    h = max(0, min(23, h))
    m = max(0, min(59, minute))
    return f"{h:02d}:{m:02d}"


def _extract_time_range(text: str) -> tuple[str, str]:
    between = re.search(
        r"between\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s+and\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?",
        text,
        re.IGNORECASE,
    )
    if between:
        s = _to_24h(int(between.group(1)), int(between.group(2) or 0), between.group(3))
        e = _to_24h(int(between.group(4)), int(between.group(5) or 0), between.group(6))
        return s, e

    after = re.search(
        r"after\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text, re.IGNORECASE
    )
    if after:
        s = _to_24h(int(after.group(1)), int(after.group(2) or 0), after.group(3))
        return s, "06:00"

    if "after closing" in text.lower():
        return "22:00", "06:00"
    return "00:00", "23:59"


def _matches_any(low_text: str, terms: tuple[str, ...]) -> bool:
    """Match multi-word phrases cleanly or single words on word boundaries."""
    for term in terms:
        if " " in term:
            if term in low_text:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", low_text):
            return True
    return False


_RULE_INTENT_TABLE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "possible_item_concealment",
        "Possible Item / Pocket Concealment",
        (
            "conceal",
            "concealment",
            "pocket",
            "hide",
            "hiding",
            "put it in",
            "puts it in",
            "inside a bag",
            "inside bag",
            "into bag",
            "into a bag",
            "takes an object",
            "take an object",
            "takes item",
            "stash",
            "slip",
            "tuck",
            "shoplift",
            "steal",
            "put a store product",
        ),
    ),
    (
        "unattended_object",
        "Unattended Object Alert",
        (
            "unattended",
            "left behind",
            "abandoned",
            "leaving an object",
            "left an object",
            "on the table",
            "on a table",
            "left on table",
            "puts on table",
        ),
    ),
    (
        "hand_raised",
        "Hand Raised / Waving Detection",
        (
            "hand raised",
            "hands raised",
            "hands up",
            "hand up",
            "arm raised",
            "arms up",
            "waving",
            "wave",
        ),
    ),
    (
        "jumping",
        "Jumping Activity Alert",
        ("jump", "jumping", "jumps", "jumped", "leap", "leaping", "hop", "hopping"),
    ),
    (
        "running",
        "Running / Fast Movement Alert",
        ("run", "running", "runs", "sprint", "sprinting", "jog", "jogging", "fleeing", "chasing"),
    ),
    (
        "physical_altercation",
        "Possible Physical Altercation",
        (
            "fight",
            "fighting",
            "altercation",
            "punch",
            "punching",
            "hit",
            "hitting",
            "slap",
            "slapping",
            "kick",
            "kicking",
            "assault",
            "wrestling",
            "brawl",
            "scuffle",
        ),
    ),
    (
        "person_fall",
        "Person Fall Detection",
        ("fall", "falling", "collapsed", "slipped", "fell down"),
    ),
    (
        "suspicious_activity",
        "Suspicious Activity Alert",
        ("suspicious", "unusual", "strange", "suspect", "anything wrong", "weird"),
    ),
    (
        "zone_dwell",
        "Zone Dwell Monitoring",
        ("dwell", "loiter", "loitering", "lingering", "stays too long", "hanging around"),
    ),
    (
        "unusual_shelf_interaction",
        "Shelf / Object Holding Monitoring",
        (
            "shelf",
            "product interaction",
            "picks up",
            "picking up",
            "holding",
            "carrying",
            "carries",
        ),
    ),
)


_HAND_RAISE_RE = re.compile(
    r"\b(?:lift(?:s|ing|ed)?|rais(?:e|es|ing|ed)?|put(?:s|ting)?)\s+"
    r"(?:their|his|her|a|the|an|both|one)?\s*(?:up\s+)?(?:hands?|arms?)\b"
)

_ACTION_STOPWORDS = frozenset(
    {
        "alert",
        "alerts",
        "notify",
        "notification",
        "detect",
        "detection",
        "watch",
        "monitor",
        "check",
        "find",
        "show",
        "tell",
        "give",
        "warn",
        "keep",
        "eye",
        "everything",
        "around",
        "here",
        "there",
        "something",
        "anything",
        "someone",
        "somebody",
        "anyone",
        "anybody",
        "everyone",
        "person",
        "people",
        "customer",
        "customers",
        "user",
        "whenever",
        "when",
        "where",
        "while",
        "if",
        "that",
        "this",
        "those",
        "these",
        "near",
        "close",
        "from",
        "with",
        "into",
        "onto",
        "inside",
        "outside",
        "about",
        "after",
        "before",
        "between",
        "during",
        "closing",
        "today",
        "yesterday",
        "tomorrow",
        "camera",
        "zone",
        "area",
        "room",
        "please",
        "also",
        "just",
        "only",
        "like",
        "doing",
        "appears",
        "appeared",
        "seem",
        "seems",
        "start",
        "starts",
        "started",
        "begin",
        "begins",
        "their",
        "them",
        "they",
        "his",
        "her",
        "she",
        "have",
        "has",
        "had",
        "does",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "may",
        "might",
    }
)


def _extract_custom_action_terms(prompt: str) -> list[str]:
    """Extract specific observable action terms for open-ended custom_action prompts."""
    cleaned = prompt.lower()
    cleaned = re.sub(r"\bcamera\s+#?\d+\b", " ", cleaned)
    cleaned = re.sub(r"\bcam-[a-z0-9_-]+\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:zone|restricted)_[a-z0-9_]+\b", " ", cleaned)
    cleaned = re.sub(
        r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", " ", cleaned
    )
    tokens = re.findall(r"[a-z]{3,}", cleaned)
    result: list[str] = []
    for tok in tokens:
        if tok in _ACTION_STOPWORDS or tok in result:
            continue
        result.append(tok)
    return result[:6]


def deterministic_parse_rule(prompt: str, context: dict[str, Any]) -> dict[str, Any]:
    """Deterministic safe fallback parser producing schema-valid rule JSON."""
    low = prompt.lower()
    tz_name = str(context.get("timezone") or "Asia/Kolkata")

    event_type = "zone_entry"
    rule_name = "Restricted Zone Entry"
    matched_builtin = False
    if _HAND_RAISE_RE.search(low):
        event_type = "hand_raised"
        rule_name = "Hand Raised / Waving Detection"
        matched_builtin = True
    else:
        for candidate_type, candidate_name, terms in _RULE_INTENT_TABLE:
            if _matches_any(low, terms):
                event_type = candidate_type
                rule_name = candidate_name
                matched_builtin = True
                break

    watched_objects: list[str] = []
    # Match concrete object classes only; generic nouns ('item', 'object') stay unconstrained
    object_aliases = {
        "bag": "BAG",
        "handbag": "BAG",
        "backpack": "BACKPACK",
        "bottle": "BOTTLE",
        "box": "BOX",
        "product": "PRODUCT",
        "phone": "PRODUCT",
    }
    for word, canonical in object_aliases.items():
        if re.search(rf"\b{word}\b", low) and canonical not in watched_objects:
            watched_objects.append(canonical)

    # Match camera by code/name/location
    matched_cam_code: str | None = None
    for cam in context.get("cameras", []):
        code = str(cam.get("camera_code", ""))
        name = str(cam.get("name", ""))
        if code.lower() in low or (name and name.lower() in low):
            matched_cam_code = code
            break
    if not matched_cam_code:
        cam_num = re.search(r"\bcamera\s+#?(\d+)\b", low)
        if cam_num:
            num = cam_num.group(1)
            for cam in context.get("cameras", []):
                if num in str(cam.get("camera_code", "")) or num in str(cam.get("name", "")):
                    matched_cam_code = str(cam["camera_code"])
                    break
            if not matched_cam_code:
                matched_cam_code = f"Camera #{num}"
        else:
            explicit_code = re.search(r"\b(CAM-[A-Z0-9_-]+)\b", prompt, re.IGNORECASE)
            if explicit_code:
                matched_cam_code = explicit_code.group(1)

    # Match zone by key/name or explicit zone_key / common phrase
    matched_zone_key: str | None = None
    for z in context.get("zones", []):
        zk = str(z.get("zone_key", ""))
        zn = str(z.get("name", ""))
        if zk.lower() in low or (zn and zn.lower() in low):
            matched_zone_key = zk
            break
    if not matched_zone_key:
        explicit_zone = re.search(r"\b(zone_[a-z0-9_]+|restricted_[a-z0-9_]+)\b", low)
        if explicit_zone:
            matched_zone_key = explicit_zone.group(1)
        elif "storage" in low:
            matched_zone_key = "restricted_storage"
            rule_name = "Restricted Storage Entry"
        elif "warehouse" in low:
            matched_zone_key = "warehouse"
            rule_name = "Warehouse After-Hours Entry"
        elif "restricted" in low:
            matched_zone_key = "restricted_area"
        elif "shelf" in low:
            matched_zone_key = "shelf_area"

    start_hm, end_hm = _extract_time_range(prompt)
    watched_actions: list[str] = []
    zone_terms = ("restricted", "zone", "area", "storage", "warehouse", "enter", "enters", "entering", "trespass")
    has_zone_intent = _matches_any(low, zone_terms) or matched_zone_key is not None
    if not matched_builtin and not has_zone_intent:
        custom_terms = _extract_custom_action_terms(prompt)
        if custom_terms:
            event_type = "custom_action"
            watched_actions = custom_terms
            rule_name = f"Custom Action: {', '.join(t.title() for t in custom_terms[:3])}"[:160]

    extra_keywords = [
        w
        for w in ("pocket", "bag", "suspicious", "object", "restricted", "fall", "hand", "jump", "run")
        if w in low
    ]
    keywords = list(dict.fromkeys([*watched_actions, *extra_keywords]))

    return {
        "rule_name": rule_name,
        "description": prompt.strip()[:450],
        "event_type": event_type,
        "target": "object" if event_type == "unattended_object" else "person",
        "camera_code": matched_cam_code,
        "zone_id": matched_zone_key,
        "schedule": {"start": start_hm, "end": end_hm, "timezone": tz_name},
        "conditions": {
            "require_temporal_confirmation": True,
            "watched_objects": watched_objects,
            "watched_actions": watched_actions,
            "keywords": keywords,
        },
        "notification_enabled": True,
        "human_review_required": True,
    }


def deterministic_parse_search(query: str, context: dict[str, Any]) -> dict[str, Any]:
    """Deterministic safe fallback parser for natural-language PostgreSQL searches."""
    low = query.lower()
    tz_name = str(context.get("timezone") or "Asia/Kolkata")
    tz: tzinfo
    try:
        tz = ZoneInfo(tz_name)
    except Exception as exc:
        logger.warning("Invalid search timezone '%s', falling back to UTC: %s", tz_name, exc)
        tz = UTC

    event_category: str | None = None
    if any(w in low for w in ("conceal", "pocket", "bag", "put it in", "takes an object")):
        event_category = "possible_item_concealment"
    elif "restricted" in low or "storage" in low or "zone entry" in low:
        event_category = "possible_restricted_area_entry"
    elif "unattended" in low or "object" in low:
        event_category = "unattended_object_detected"
    elif "fall" in low:
        event_category = "possible_person_fall"
    elif "hand" in low or "waving" in low:
        event_category = "hand_raised_detected"
    elif "jump" in low:
        event_category = "jumping_detected"
    elif "run" in low or "sprint" in low:
        event_category = "running_detected"
    elif "fight" in low or "punch" in low or "altercation" in low:
        event_category = "possible_physical_altercation"
    elif "shelf" in low:
        event_category = "unusual_shelf_interaction"
    elif "suspicious" in low or "unusual" in low:
        event_category = None  # Return all suspicious/reviewable alerts

    review_status: str | None = None
    if "pending" in low or "unreviewed" in low:
        review_status = "pending_review"
    elif "dismissed" in low or "false alert" in low:
        review_status = "dismissed"
    elif "escalated" in low:
        review_status = "escalated"
    elif "reviewed" in low:
        review_status = "reviewed"

    matched_cam_code: str | None = None
    cam_num = re.search(r"camera\s+#?(\d+)", low)
    for cam in context.get("cameras", []):
        code = str(cam.get("camera_code", ""))
        name = str(cam.get("name", ""))
        if code.lower() in low or (name and name.lower() in low):
            matched_cam_code = code
            break
        if cam_num and (cam_num.group(1) in code or cam_num.group(1) in name):
            matched_cam_code = code
            break

    now_local = datetime.now(tz)
    base_date = now_local.date()
    has_date = False
    if "yesterday" in low:
        base_date = base_date - timedelta(days=1)
        has_date = True
    elif "today" in low:
        has_date = True

    start_hm, end_hm = _extract_time_range(query)
    start_time_utc: str | None = None
    end_time_utc: str | None = None
    if has_date or start_hm != "00:00" or end_hm != "23:59":
        sh, sm = [int(x) for x in start_hm.split(":")]
        eh, em = [int(x) for x in end_hm.split(":")]
        s_dt = datetime(base_date.year, base_date.month, base_date.day, sh, sm, tzinfo=tz)
        e_dt = datetime(base_date.year, base_date.month, base_date.day, eh, em, 59, tzinfo=tz)
        start_time_utc = s_dt.astimezone(UTC).isoformat()
        end_time_utc = e_dt.astimezone(UTC).isoformat()

    return {
        "event_category": event_category,
        "camera_code": matched_cam_code,
        "review_status": review_status,
        "start_time_utc": start_time_utc,
        "end_time_utc": end_time_utc,
        "keywords": [],
    }


class OpenAICompatibleLLMProvider:
    """Connects to Qwen3 / vLLM / Ollama / OpenAI-compatible HTTP chat endpoints."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        return bool(self.base_url and self.model_name)

    async def _chat_json(
        self, system_prompt: str, user_payload: dict[str, Any]
    ) -> dict[str, Any]:
        if not self.is_available():
            raise LLMUnavailableError("LLM_BASE_URL is not configured.")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = {
            "model": self.model_name,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=body
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)

    async def interpret_rule_json(
        self, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._chat_json(
            RULE_SYSTEM_PROMPT, {"request": prompt, "context": context}
        )

    async def interpret_search_json(
        self, query: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._chat_json(
            SEARCH_SYSTEM_PROMPT, {"query": query, "context": context}
        )
