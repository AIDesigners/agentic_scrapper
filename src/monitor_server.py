"""
Lightweight streaming pipeline monitor.

A standalone single-process (FastAPI + Uvicorn) service that accepts
document-processing stage events from the local pipeline agents
(crawler_agent_yahoo / scrapper_agent / rolling_ingester), aggregates
them in memory over a strict 7-day sliding window, and serves a live
web dashboard with throughput charts and error/warning logs.

The module doubles as the agents' monitor client: MonitorLogger (the
lightweight fire-and-forget event emitter) is importable from here
cheaply - the web stack (fastapi / matplotlib / numpy / uvicorn) is
imported lazily, only when the server actually runs or renders a
chart.

In-memory model:
  * stage_buckets - hourly stage-event counters, per channel and status
      (plus the score sums that back the trend chart), keyed
      by the hour epoch.
  * doc_buckets   - hourly DOCUMENT-level counters: a document's final
      classification is the WORST status across its stages
      (Failure > Warning > OK); the open documents (open_docs) close
      after DOC_CLOSE_GRACE_S of no new stage event.
  * the eviction priority queue - a heapq of hour epochs (lazy
      deletion) over the bucket dicts: hours older than
      RETENTION_SECONDS are popped and dropped (O(log n) per hour,
      both on ingestion and by the 60s background task).
  * recent_issues - per-channel deques (maxlen 200) of the most recent
    warning / failure events with full context.

Endpoints:
  GET  /                          the live dashboard (KPI cards, the
                                  server-rendered matplotlib PNG charts,
                                  the recent-issues table)
  GET  /api/stats                 the JSON stats: 168 gap-filled hours at
                                  BOTH levels (docs / stages) + summary
                                  + recent_issues + meta
  GET  /api/chart_docs.png        documents per hour (final classification)
  GET  /api/chart_stages.png      stage events per hour
  GET  /api/chart_trends.png      per-hour avg score (ppl per word)
                                  (all three take ?hours=24|168)
  POST /stream                    a persistent chunked NDJSON ingest
                                  stream (one per agent process;
                                  malformed lines are counted and never
                                  drop the stream)
  POST /event                     single-event fallback
  GET  /healthz

Zero external storage: the state (including the still-open documents)
is atomically snapshotted to state_snapshot.json every 5 minutes and on
SIGINT/SIGTERM (write .tmp + os.replace), and reloaded at startup with
the expired hours filtered.

Bind: 127.0.0.1:8009 by default (MONITOR_HOST / MONITOR_PORT
env-overridable). The port map of the local pipeline is: 8000 = the
base LLM, 8001 = the jina-v3 embedding servitor, 8002 = the perplexity
servitor - all on ifo4 - so the monitor keeps its own free port.
"""

import asyncio
import heapq
import io
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import httpx

logger = logging.getLogger("monitor_server")
logger.propagate = False
logger.handlers.clear()
logger.setLevel(logging.INFO)
_formatter = logging.Formatter('(%(funcName)s:%(lineno)d) %(message)s')
_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.INFO)
_console_handler.setFormatter(_formatter)
logger.addHandler(_console_handler)


# --- Configuration -------------------------------------------------------------

MONITOR_HOST = os.environ.get("MONITOR_HOST", "127.0.0.1")
MONITOR_PORT = int(os.environ.get("MONITOR_PORT", "8009"))
# The retention window of the sliding window (7 days).
RETENTION_SECONDS = 7 * 24 * 3600
HOUR_SECONDS = 3600
# The stats / charts timeline length (168 = 7 days of hours).
STATS_HOURS = 168
# The background task period (eviction, the chart refresh for an active
# viewer, the snapshot-due check).
EVICT_INTERVAL_S = 60.0
# The snapshot period (seconds; also saved on shutdown).
SNAPSHOT_INTERVAL_S = float(os.environ.get("MONITOR_SNAPSHOT_INTERVAL", "300"))
SNAPSHOT_PATH = os.environ.get(
    "MONITOR_SNAPSHOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_snapshot.json"))
# A document (channel + doc_url) with no new stage event for this long
# is CLOSED: its worst-of-stage status lands in the doc bucket of the
# hour of its last stage event.
DOC_CLOSE_GRACE_S = float(os.environ.get("DOC_CLOSE_GRACE", "1800"))
# The recent-issues ring buffer length (per channel).
ISSUES_MAXLEN = 200
# The chart cache TTL (a re-render is due after this, or on new data).
CHART_TTL_S = 60.0
# The chart refresh only runs while a viewer was active in this window.
VIEWER_WINDOW_S = 120.0

WORKER_TYPES = ("crawler_agent_yahoo", "scrapper_agent", "rolling_ingester")
STATUSES = ("OK", "Warning", "Failure")
SEVERITY = {"OK": 0, "Warning": 1, "Failure": 2}
# The legacy int status encoding of the spec's payload variant
# (+1 success / -1 warning / 0 failure).
LEGACY_VALUE_STATUS = {1: "OK", -1: "Warning", 0: "Failure"}


# --- Monitor client (imported by the pipeline agents) ---------------------------
# The agents import ONLY this part of the module (`from monitor_server
# import MonitorLogger`): the web stack (fastapi / matplotlib / numpy /
# uvicorn) is imported lazily (create_app / the chart renderers /
# __main__), so importing this module is cheap - stdlib + httpx only,
# no port binding.
#
# Each agent process probes the monitor server once at start
# (MonitorLogger.connect): a live /healthz returns a MonitorLogger bound
# to the agent's worker_type, a dead / unreachable monitor comes back as
# None and the agent simply skips the stage events (the guarded emit
# sites are safe no-ops). While the logger is alive, emit() is one
# fire-and-forget POST /event per stage event (loopback HTTP - the "fast
# IPC" of the local pipeline, ~1 ms). Every network error is swallowed:
# monitoring never blocks, fails or slows the agent.

# The monitor URL (from the host / port above - the agents' probe target).
MONITOR_URL = f"http://{MONITOR_HOST}:{MONITOR_PORT}"
# The startup probe timeout (connect(): a dead monitor must not delay
# the agent's start).
CONNECT_TIMEOUT_S = 1.0
# The per-event report timeout (emit(): one loopback POST, ~1 ms).
POST_TIMEOUT_S = 1.0


class MonitorLogger:
    """
    A fire-and-forget monitor-event emitter bound to one worker_type.

    Usage (in an agent's bootstrap run function):
        monitor_logger = MonitorLogger.connect("scrapper_agent")
        if monitor_logger :
            monitor_logger.emit("harness", "OK", doc_url=path)

    connect() returns None when the monitor server is unavailable (the
    emits are skipped). emit() never raises: monitoring must not
    affect the agent.
    """

    def __init__(self, worker_type: str, url: str = MONITOR_URL) -> None:
        self.worker_type = str(worker_type)
        self.url = url.rstrip("/")

    @classmethod
    def connect(cls, worker_type: str, url: str = MONITOR_URL) -> "MonitorLogger | None":
        """
        Probe the monitor server once at the agent's start: a live
        /healthz returns the logger, a dead / unreachable monitor
        comes back as None (the emits are skipped).
        """
        try:
            httpx.get(f"{url}/healthz", timeout=CONNECT_TIMEOUT_S)
        except Exception as e:
            logger.info(f"Monitor server unavailable at {url} ({e.__class__.__name__}); "
                        f"the stage events will be skipped")
            return None
        return cls(worker_type, url=url)

    def emit(self, stage: str, status: str, doc_url: str,
             score: float | None = None, message: str | None = None) -> None:
        """
        Report one stage event to the monitor (fire-and-forget).
          stage   - the stage name (web_access / harness / ingest / ...).
          status  - "OK" | "Warning" | "Failure".
          doc_url - the document key (web url / raw file path / story path).
          score   - optional float (the scrapper's ppl_per_word).
          message - optional short context (truncated to 500 chars).
        Never raises: monitoring must not affect the agent (a failed
        POST is dropped silently).
        """
        try:
            event = {"worker_type": self.worker_type,
                     "stage": str(stage),
                     "status": str(status),
                     "doc_url": str(doc_url)}
            if score is not None:
                event["score"] = float(score)
            if message:
                event["message"] = str(message)[:500]
            httpx.post(f"{self.url}/event", json=event, timeout=POST_TIMEOUT_S)
        except Exception:
            # The monitoring client must never break the agent.
            pass


# --- State ----------------------------------------------------------------------

class MonitorState:
    """All the in-memory aggregates (touched only from the event loop)."""

    def __init__(self) -> None:
        self.stage_buckets: dict = {}    # hour -> {channel: stage bucket}
        self.doc_buckets: dict = {}      # hour -> {channel: doc bucket}
        self.open_docs: dict = {}        # "channel|doc_url" -> open doc
        self.hour_heap: list = []        # the eviction priority queue
        self.recent_issues = {c: deque(maxlen=ISSUES_MAXLEN) for c in WORKER_TYPES}
        self.events_total = 0
        self.docs_closed = 0
        self.parse_errors = 0
        self.rejected = 0


STATE = MonitorState()
_viewer = {"last": 0.0}
_last_snapshot_at = 0.0
_chart_cache = {24: {"png": None, "rendered_at": 0.0, "events": -1, "docs": -1},
                168: {"png": None, "rendered_at": 0.0, "events": -1, "docs": -1}}


def _new_stage_bucket() -> dict:
    return {"OK": 0, "Warning": 0, "Failure": 0,
            "score_sum": 0.0, "score_n": 0}


def _new_doc_bucket() -> dict:
    return {"OK": 0, "Warning": 0, "Failure": 0}


def evict(now: float | None = None) -> None:
    """Drop every hour older than the retention window (the heap + dict
    lazy-deletion priority queue: only the expired hours are popped)."""
    now = time.time() if now is None else now
    cutoff = int((now - RETENTION_SECONDS) // HOUR_SECONDS)
    while STATE.hour_heap and STATE.hour_heap[0] < cutoff:
        hour = heapq.heappop(STATE.hour_heap)
        STATE.stage_buckets.pop(hour, None)
        STATE.doc_buckets.pop(hour, None)


def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def ingest_event(raw: dict, now: float) -> tuple[bool, str]:
    """
    Validate + aggregate one event dict (the canonical payload:
    worker_type / stage / status / doc_url / timestamp? / score? /
    message?; the legacy "service_name" + the int
    "value" variants are accepted too). Returns (ok, reason).
    """
    worker = raw.get("worker_type") or raw.get("service_name")
    if worker not in WORKER_TYPES:
        return False, f"unknown worker_type: {worker!r}"
    status = raw.get("status", raw.get("value"))
    if isinstance(status, bool):
        status = "OK" if status else "Failure"
    elif isinstance(status, int):
        status = LEGACY_VALUE_STATUS.get(status)
    if status not in STATUSES:
        return False, f"bad status: {raw.get('status')!r}"
    doc_url = str(raw.get("doc_url") or "").strip()
    if not doc_url:
        return False, "empty doc_url"
    ts = raw.get("timestamp", now)
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        ts = now
    if not math.isfinite(ts) or ts < 0 or ts > now + 300:
        ts = now  # a default / a clamped receive time
    stage = str(raw.get("stage") or "unknown").strip() or "unknown"
    score = _to_float(raw.get("score"))
    message = str(raw.get("message") or "")[:500]

    # The stage-level aggregation (per hour, per channel, per status).
    hour = int(ts // HOUR_SECONDS)
    channels = STATE.stage_buckets.get(hour)
    if channels is None:
        channels = STATE.stage_buckets[hour] = {}
        heapq.heappush(STATE.hour_heap, hour)
    bucket = channels.get(worker)
    if bucket is None:
        bucket = channels[worker] = _new_stage_bucket()
    bucket[status] += 1
    if score is not None:
        bucket["score_sum"] += score
        bucket["score_n"] += 1
    STATE.events_total += 1

    # The document-level tracking (the worst status across the stages).
    key = f"{worker}|{doc_url}"
    doc = STATE.open_docs.get(key)
    if doc is None:
        STATE.open_docs[key] = {"channel": worker, "doc_url": doc_url,
                                "status": status, "last_ts": ts, "events": 1}
    else:
        doc["events"] += 1
        doc["last_ts"] = max(doc["last_ts"], ts)
        if SEVERITY[status] > SEVERITY[doc["status"]]:
            doc["status"] = status

    # The recent-issues ring buffer (warnings / failures only).
    if status != "OK":
        STATE.recent_issues[worker].append({
            "ts": ts,
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts)),
            "worker_type": worker,
            "doc_url": doc_url,
            "stage": stage,
            "status": status,
            "score": score,
            "message": message})
    return True, "ok"


def close_due_docs(now: float | None = None) -> None:
    """Close every open document past its inactivity grace: its
    worst-of-stage status lands in the doc bucket of the hour of its
    LAST stage event."""
    now = time.time() if now is None else now
    due = [key for key, doc in STATE.open_docs.items()
           if now - doc["last_ts"] >= DOC_CLOSE_GRACE_S]
    for key in due:
        doc = STATE.open_docs.pop(key)
        hour = int(doc["last_ts"] // HOUR_SECONDS)
        channels = STATE.doc_buckets.get(hour)
        if channels is None:
            channels = STATE.doc_buckets[hour] = {}
            heapq.heappush(STATE.hour_heap, hour)
        bucket = channels.get(doc["channel"])
        if bucket is None:
            bucket = channels[doc["channel"]] = _new_doc_bucket()
        bucket[doc["status"]] += 1
        STATE.docs_closed += 1


def issues_list(limit: int = ISSUES_MAXLEN) -> list:
    issues = []
    for c in WORKER_TYPES:
        issues.extend(STATE.recent_issues[c])
    issues.sort(key=lambda e: e["ts"], reverse=True)
    return issues[:limit]


def compute_arrays(n_hours: int) -> dict:
    """The gap-filled per-hour series (both levels + the trends) for the
    last n_hours hours."""
    now = time.time()
    last_hour = int(now // HOUR_SECONDS)
    hours = [last_hour - (n_hours - 1 - i) for i in range(n_hours)]
    labels = [time.strftime("%m-%d %H:%M", time.gmtime(h * HOUR_SECONDS)) for h in hours]
    docs = {s: [] for s in STATUSES}
    stages = {s: [] for s in STATUSES}
    avg_score = []
    for hour in hours:
        channels = STATE.stage_buckets.get(hour, {})
        doc_channels = STATE.doc_buckets.get(hour, {})
        for s in STATUSES:
            stages[s].append(sum(channels.get(c, {}).get(s, 0) for c in WORKER_TYPES))
            docs[s].append(sum(doc_channels.get(c, {}).get(s, 0) for c in WORKER_TYPES))
        score_sum = sum(channels.get(c, {}).get("score_sum", 0.0) for c in WORKER_TYPES)
        score_n = sum(channels.get(c, {}).get("score_n", 0) for c in WORKER_TYPES)
        avg_score.append(round(score_sum / score_n, 3) if score_n else None)
    return {"labels": labels, "docs": docs, "stages": stages,
            "avg_score": avg_score}


# --- Charts (matplotlib, server-rendered) ---------------------------------------

def _format_x_ticks(ax, labels: list) -> None:
    n = len(labels)
    step = 3 if n <= 24 else 24
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[t] for t in ticks], rotation=45, ha="right", fontsize=8)


def _render_stack_chart(title: str, series: dict, labels: list) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, ax = plt.subplots(figsize=(14, 4.5), dpi=110)
    x = list(range(len(labels)))
    ok = series["OK"]
    warn = series["Warning"]
    fail = series["Failure"]
    ax.bar(x, ok, color="#43a047", label="OK")
    ax.bar(x, warn, bottom=ok, color="#fdd835", label="Warning")
    ax.bar(x, fail, bottom=[o + w for o, w in zip(ok, warn)], color="#e53935", label="Failure")
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("count")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _format_x_ticks(ax, labels)
    ax.legend(fontsize=9, framealpha=0.6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _render_trends_chart(avg_score: list, labels: list) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(14, 4.5), dpi=110)
    x = list(range(len(labels)))
    score = np.array([v if v is not None else float("nan") for v in avg_score], dtype=float)
    line1, = ax.plot(x, score, color="#1565c0", linewidth=1.2,
                     label="avg score (ppl per word)")
    ax.set_ylabel("avg score", color="#1565c0")
    ax.tick_params(axis="y", labelcolor="#1565c0")
    ax.set_title("Per-hour trends", fontsize=12)
    _format_x_ticks(ax, labels)
    ax.legend(handles=[line1], fontsize=9, framealpha=0.6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def render_charts(n_hours: int) -> dict:
    """Render (or serve from the cache) the three PNG charts of the
    requested range; stale after CHART_TTL_S or on any new data."""
    entry = _chart_cache[n_hours]
    now = time.time()
    if (entry["png"] is not None
            and now - entry["rendered_at"] < CHART_TTL_S
            and entry["events"] == STATE.events_total
            and entry["docs"] == STATE.docs_closed):
        return entry["png"]
    data = compute_arrays(n_hours)
    entry["png"] = {
        "docs": _render_stack_chart("Documents per hour - final classification (worst stage)",
                                    data["docs"], data["labels"]),
        "stages": _render_stack_chart("Stage events per hour",
                                      data["stages"], data["labels"]),
        "trends": _render_trends_chart(data["avg_score"], data["labels"]),
    }
    entry["rendered_at"] = now
    entry["events"] = STATE.events_total
    entry["docs"] = STATE.docs_closed
    return entry["png"]


# --- Snapshot persistence ---------------------------------------------------------

def save_snapshot() -> None:
    now = time.time()
    cutoff = int((now - RETENTION_SECONDS) // HOUR_SECONDS)
    data = {
        "saved_at": now,
        "stage_buckets": {str(h): b for h, b in STATE.stage_buckets.items() if h >= cutoff},
        "doc_buckets": {str(h): b for h, b in STATE.doc_buckets.items() if h >= cutoff},
        "open_docs": {k: d for k, d in STATE.open_docs.items()
                      if now - float(d.get("last_ts", 0)) < DOC_CLOSE_GRACE_S * 2},
        "recent_issues": {c: list(STATE.recent_issues[c]) for c in WORKER_TYPES},
        "counters": {"events_total": STATE.events_total,
                     "docs_closed": STATE.docs_closed,
                     "parse_errors": STATE.parse_errors,
                     "rejected": STATE.rejected},
    }
    tmp = SNAPSHOT_PATH + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, SNAPSHOT_PATH)
    except Exception as e:
        logger.warning(f"Snapshot save failed: {e}")


def load_snapshot() -> None:
    if not os.path.exists(SNAPSHOT_PATH):
        return
    try:
        with open(SNAPSHOT_PATH) as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"Snapshot load failed (starting fresh): {e}")
        return
    now = time.time()
    cutoff = int((now - RETENTION_SECONDS) // HOUR_SECONDS)
    for map_name in ("stage_buckets", "doc_buckets"):
        for h_str, channels in data.get(map_name, {}).items():
            try:
                hour = int(h_str)
            except (TypeError, ValueError):
                continue
            if hour >= cutoff:
                getattr(STATE, map_name)[hour] = channels
                heapq.heappush(STATE.hour_heap, hour)
    for key, doc in data.get("open_docs", {}).items():
        if isinstance(doc, dict) and now - float(doc.get("last_ts", 0)) < DOC_CLOSE_GRACE_S * 2:
            STATE.open_docs[key] = doc
    for c in WORKER_TYPES:
        for entry in data.get("recent_issues", {}).get(c, []):
            STATE.recent_issues[c].append(entry)
    counters = data.get("counters", {})
    STATE.events_total = int(counters.get("events_total", 0))
    STATE.docs_closed = int(counters.get("docs_closed", 0))
    STATE.parse_errors = int(counters.get("parse_errors", 0))
    STATE.rejected = int(counters.get("rejected", 0))
    logger.info(f"Snapshot loaded: {len(STATE.stage_buckets)} stage hour(s), "
                f"{len(STATE.doc_buckets)} doc hour(s), {len(STATE.open_docs)} open doc(s), "
                f"{STATE.events_total} event(s) so far")


# --- The dashboard -----------------------------------------------------------------

HTML_DASHBOARD = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Pipeline monitor</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #fafafa; color: #212121; }
  h1 { font-size: 20px; }
  h1 span { color: #757575; font-size: 12px; font-weight: normal; }
  .cards { display: flex; gap: 12px; margin: 12px 0; flex-wrap: wrap; }
  .card { background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 10px 16px; min-width: 130px; }
  .card .label { font-size: 11px; color: #757575; text-transform: uppercase; }
  .card .value { font-size: 22px; font-weight: 600; margin-top: 2px; }
  .toggle button { margin-right: 6px; padding: 4px 12px; cursor: pointer; }
  .toggle button.active { background: #1565c0; color: #fff; border-color: #1565c0; }
  img { max-width: 100%; background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; margin: 8px 0; }
  table { border-collapse: collapse; width: 100%; background: #fff; font-size: 12px; }
  th, td { border: 1px solid #e0e0e0; padding: 4px 8px; text-align: left; }
  th { background: #f5f5f5; }
  .OK { color: #2e7d32; font-weight: 600; }
  .Warning { color: #b26a00; font-weight: 600; }
  .Failure { color: #c62828; font-weight: 600; }
</style>
</head>
<body>
<h1>Pipeline Monitor <span id="updated"></span></h1>
<div class="cards">
  <div class="card"><div class="label">Documents 1h</div><div class="value" id="docs1h">-</div></div>
  <div class="card"><div class="label">Documents 24h</div><div class="value" id="docs24h">-</div></div>
  <div class="card"><div class="label">Error rate 24h</div><div class="value" id="errrate">-</div></div>
  <div class="card"><div class="label">Warning rate 24h</div><div class="value" id="warnrate">-</div></div>
  <div class="card"><div class="label">Avg score 24h</div><div class="value" id="avgscore">-</div></div>
</div>
<div class="toggle">
  <button id="btn24" class="active" onclick="setRange(24)">Last 24h</button>
  <button id="btn168" onclick="setRange(168)">Last 7d</button>
</div>
<img id="img_docs" alt="documents per hour">
<img id="img_stages" alt="stage events per hour">
<img id="img_trends" alt="trends">
<h2>Recent issues</h2>
<table>
  <tr><th>time</th><th>channel</th><th>stage</th><th>status</th><th>doc_url</th>
     <th>score</th><th>message</th></tr>
  <tbody id="issues"></tbody>
</table>
<script>
let range = 24;
function setRange(r) {
  range = r;
  document.getElementById('btn24').classList.toggle('active', r === 24);
  document.getElementById('btn168').classList.toggle('active', r === 168);
  refreshImages();
}
function refreshImages() {
  const t = Date.now();
  for (const name of ['docs', 'stages', 'trends']) {
    document.getElementById('img_' + name).src = `/api/chart_${name}.png?hours=${range}&t=${t}`;
  }
}
async function refresh() {
  try {
    const d = await (await fetch(`/api/stats?t=${Date.now()}`)).json();
    document.getElementById('docs1h').textContent = d.summary.docs_1h;
    document.getElementById('docs24h').textContent = d.summary.docs_24h;
    document.getElementById('errrate').textContent = (100 * d.summary.doc_error_rate_24h).toFixed(2) + '%';
    document.getElementById('warnrate').textContent = (100 * d.summary.doc_warning_rate_24h).toFixed(2) + '%';
    document.getElementById('avgscore').textContent =
      d.summary.avg_score_24h == null ? '-' : d.summary.avg_score_24h;
    const rows = d.recent_issues.slice(0, 100).map(e =>
      `<tr><td>${e.time}</td><td>${e.worker_type}</td><td>${e.stage}</td>` +
      `<td class="${e.status}">${e.status}</td><td>${e.doc_url}</td>` +
      `<td>${e.score == null ? '' : e.score}</td>` +
      `<td>${e.message || ''}</td></tr>`).join('');
    document.getElementById('issues').innerHTML = rows || '<tr><td colspan="7">none</td></tr>';
    document.getElementById('updated').textContent = 'updated ' + new Date().toLocaleTimeString();
    refreshImages();
  } catch (err) {
    document.getElementById('updated').textContent = 'monitor unreachable';
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


# --- The app ------------------------------------------------------------------------


def create_app():
    """Build the FastAPI app (the web-stack imports are local to this
    function so that `import monitor_server` from the agents stays
    cheap - stdlib + httpx only; the app exists only while the
    server runs)."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    def _png_response(png: bytes) -> Response:
        return Response(content=png, media_type="image/png",
                        headers={"Cache-Control": "no-store"})


    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_snapshot()
        task = asyncio.create_task(_background_loop())
        logger.info(f"Monitor started (bind={MONITOR_HOST}:{MONITOR_PORT}, "
                    f"retention={RETENTION_SECONDS // 3600}h, snapshot={SNAPSHOT_PATH})")
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        save_snapshot()
        logger.info("Monitor stopped (snapshot saved)")


    app = FastAPI(title="pipeline monitor", lifespan=lifespan)


    async def _background_loop() -> None:
        """The 60s tick: the eviction, the chart refresh (only while a viewer
        was active in the last VIEWER_WINDOW_S), the snapshot-due check."""
        global _last_snapshot_at
        while True:
            await asyncio.sleep(EVICT_INTERVAL_S)
            now = time.time()
            evict(now)
            close_due_docs(now)
            if now - _viewer["last"] < VIEWER_WINDOW_S:
                await asyncio.to_thread(render_charts, 24)
                await asyncio.to_thread(render_charts, 168)
            if now - _last_snapshot_at >= SNAPSHOT_INTERVAL_S:
                _last_snapshot_at = now
                save_snapshot()


    def _ingest_line(line: bytes) -> bool:
        line = line.strip()
        if not line:
            return False
        try:
            raw = json.loads(line)
        except Exception:
            STATE.parse_errors += 1
            return False
        if not isinstance(raw, dict):
            STATE.parse_errors += 1
            return False
        now = time.time()
        evict(now)
        ok, reason = ingest_event(raw, now)
        if not ok:
            STATE.rejected += 1
            logger.debug(f"Event rejected: {reason}")
        return ok


    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        _viewer["last"] = time.time()
        return HTML_DASHBOARD


    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True,
                "events_total": STATE.events_total,
                "docs_closed": STATE.docs_closed,
                "open_docs": len(STATE.open_docs),
                "now": round(time.time(), 3)}


    @app.post("/stream")
    async def post_stream(request: Request) -> JSONResponse:
        """A persistent chunked NDJSON stream (one per agent process): the
        lines are parsed and aggregated as they arrive; malformed lines are
        counted without dropping the stream; the response comes back when
        the client closes the body."""
        accepted = 0
        errors = 0
        buf = b""
        async for chunk in request.stream():
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if _ingest_line(line):
                    accepted += 1
                else:
                    errors += 1
        if buf.strip():
            if _ingest_line(buf):
                accepted += 1
            else:
                errors += 1
        return JSONResponse({"ok": True, "accepted": accepted, "errors": errors})


    @app.post("/event")
    async def post_event(request: Request):
        """A single-event fallback (fire-and-forget JSON object)."""
        try:
            raw = await request.json()
        except Exception:
            STATE.parse_errors += 1
            raise HTTPException(status_code=400, detail="malformed JSON")
        if not isinstance(raw, dict):
            STATE.parse_errors += 1
            raise HTTPException(status_code=400, detail="not a JSON object")
        now = time.time()
        evict(now)
        ok, reason = ingest_event(raw, now)
        if ok:
            return {"ok": True}
        STATE.rejected += 1
        return JSONResponse({"ok": False, "reason": reason}, status_code=422)


    @app.get("/api/stats")
    async def api_stats() -> dict:
        now = time.time()
        _viewer["last"] = now
        evict(now)
        close_due_docs(now)
        data = compute_arrays(STATS_HOURS)
        docs, stages = data["docs"], data["stages"]

        def tail(series: list, n: int) -> int:
            return sum(series[-n:])

        docs_24h = tail(docs["OK"], 24) + tail(docs["Warning"], 24) + tail(docs["Failure"], 24)
        docs_1h = tail(docs["OK"], 1) + tail(docs["Warning"], 1) + tail(docs["Failure"], 1)
        stages_24h = tail(stages["OK"], 24) + tail(stages["Warning"], 24) + tail(stages["Failure"], 24)
        stages_1h = tail(stages["OK"], 1) + tail(stages["Warning"], 1) + tail(stages["Failure"], 1)
        # The weighted 24h average score (straight from the buckets).
        last_hour = int(now // HOUR_SECONDS)
        score_sum = 0.0
        score_n = 0
        for h in range(last_hour - 23, last_hour + 1):
            channels = STATE.stage_buckets.get(h, {})
            for c in WORKER_TYPES:
                b = channels.get(c, {})
                score_sum += b.get("score_sum", 0.0)
                score_n += b.get("score_n", 0)
        return {
            "now": round(now, 3),
            "timestamps": data["labels"],
            "docs": docs,
            "stages": stages,
            "avg_score": data["avg_score"],
            "summary": {
                "docs_1h": docs_1h,
                "docs_24h": docs_24h,
                "doc_error_rate_24h": round(tail(docs["Failure"], 24) / docs_24h, 4) if docs_24h else 0.0,
                "doc_warning_rate_24h": round(tail(docs["Warning"], 24) / docs_24h, 4) if docs_24h else 0.0,
                "stages_1h": stages_1h,
                "stages_24h": stages_24h,
                "current_rate_per_hour": stages_1h,
                "avg_score_24h": round(score_sum / score_n, 3) if score_n else None,
            },
            "recent_issues": issues_list(),
            "meta": {
                "events_total": STATE.events_total,
                "docs_closed": STATE.docs_closed,
                "open_docs": len(STATE.open_docs),
                "parse_errors": STATE.parse_errors,
                "rejected": STATE.rejected,
                "retention_seconds": RETENTION_SECONDS,
                "doc_close_grace_s": DOC_CLOSE_GRACE_S,
            },
        }


    def _validate_hours(hours: int) -> int:
        return hours if hours in (24, 168) else 24


    @app.get("/api/chart_docs.png")
    async def chart_docs(hours: int = 24) -> Response:
        _viewer["last"] = time.time()
        png = (await asyncio.to_thread(render_charts, _validate_hours(hours)))["docs"]
        return _png_response(png)


    @app.get("/api/chart_stages.png")
    async def chart_stages(hours: int = 24) -> Response:
        _viewer["last"] = time.time()
        png = (await asyncio.to_thread(render_charts, _validate_hours(hours)))["stages"]
        return _png_response(png)


    @app.get("/api/chart_trends.png")
    async def chart_trends(hours: int = 24) -> Response:
        _viewer["last"] = time.time()
        png = (await asyncio.to_thread(render_charts, _validate_hours(hours)))["trends"]
        return _png_response(png)

    return app


# --- Entry point ---------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host=MONITOR_HOST, port=MONITOR_PORT,
                log_level="info", access_log=False)
