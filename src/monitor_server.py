"""
Lightweight streaming pipeline monitor.

A standalone single-process (FastAPI + Uvicorn) service that consumes
the pipeline agents' terminal document events from the broker's
monitor_json_queue (one per document: the crawler's per-story outcome +
the per-run summary, the scrapper's extraction outcome, the ingester's
indexing outcome), aggregates them in memory over a strict 7-day
sliding window, and serves a live web dashboard with throughput charts,
a failure-by-stage breakdown and the recent crawler run reports.

The agents' publish path is the broker itself (each role user has write
access to the queue - see docker/init_rabbitmq.sh), so a down monitor
never matters to the agents: the queue buffers and the consumer catches
up. The monitor consumes and acknowledges every event as the dedicated
read-only "${USERNAME}_monitor" user (credentials composed by
app_conf.read_app_credentials(service="monitor")).

The module doubles as the agents' monitor client: MonitorLogger (the
lightweight fire-and-forget event publisher, bound to the agent's own
connected RabbitMQClient) is importable from here cheaply - the web
stack (fastapi / matplotlib / numpy / uvicorn) is imported lazily, only
when the server actually runs or renders a chart.

In-memory model:
  * doc_buckets   - hourly DOCUMENT-level counters per channel and status
      (plus the score sums that back the trend chart and the per-
      fail_stage Failure breakdown), keyed by the hour epoch. A
      document's terminal status is known on arrival (one event per
      document), so there is no open-document grace period.
  * recent_runs   - the crawler's run_summary events (the per-run report
      of the periodically-relaunched batch agent).
  * the eviction priority queue - a heapq of hour epochs (lazy
      deletion) over the bucket dicts: hours older than
      RETENTION_SECONDS are popped and dropped (O(log n) per hour,
      both on ingestion and by the consume loop's idle tick).
  * recent_issues - per-channel deques (maxlen 200) of the most recent
    warning / failure events with full context.

Endpoints:
  GET  /                          the live dashboard (KPI cards, the
                                  server-rendered matplotlib PNG charts,
                                  the failure-by-stage table, the recent
                                  crawler runs, the recent-issues table)
  GET  /api/stats                 the JSON stats: 168 gap-filled hours
                                  (documents level) + summary +
                                  fail_stages_24h + runs + recent_issues
                                  + meta
  GET  /api/chart_docs.png        documents per hour (terminal outcome)
  GET  /api/chart_trends.png      per-hour avg score (ppl per word)
                                  (both take ?hours=24|168)
  GET  /healthz

Zero external storage: the state is atomically snapshotted to
state_snapshot.json every 5 minutes and on SIGINT/SIGTERM (write .tmp +
os.replace), and reloaded at startup with the expired hours filtered
(an old pre-migration snapshot is tolerated best-effort).

Bind: 127.0.0.1:8009 by default (MONITOR_HOST / MONITOR_PORT
env-overridable; the docker/start.sh daemon launch binds 0.0.0.0). The
port map of the local pipeline is: 8000 = the base LLM, 8001 = the
jina-v3 embedding servitor, 8002 = the perplexity servitor - all on
ifo4 - so the monitor keeps its own free port.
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

from rabbit_driver import MONITOR_JSON_QUEUE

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
# The broker connection of the queue consumer (the agents' events arrive
# over the broker's monitor_json_queue, not over HTTP).
MONITOR_RABBIT_HOST = os.environ.get("MONITOR_RABBIT_HOST", "rabbitmq")
MONITOR_RABBIT_PORT = int(os.environ.get("MONITOR_RABBIT_PORT", "5672"))
# The consumer's broker-reconnect period (the outer loop of _consume_loop,
# when the broker itself is unreachable - a dead CHANNEL is handled
# transparently inside the driver's blocking receive).
CONSUME_RETRY_S = 5.0
# The retention window of the sliding window (7 days).
RETENTION_SECONDS = 7 * 24 * 3600
HOUR_SECONDS = 3600
# The stats / charts timeline length (168 = 7 days of hours).
STATS_HOURS = 168
# The consume loop's idle-tick period: the wait_timeout of the queue read
# (the broker's push consumer wakes the receive instantly on a delivered
# event; an idle of this length returns and the loop runs the tick - the
# eviction, the chart refresh for an active viewer, the snapshot-due
# check).
EVICT_INTERVAL_S = 60.0
# The snapshot period (seconds; also saved on shutdown).
SNAPSHOT_INTERVAL_S = float(os.environ.get("MONITOR_SNAPSHOT_INTERVAL", "300"))
SNAPSHOT_PATH = os.environ.get(
    "MONITOR_SNAPSHOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_snapshot.json"))
# The recent crawler run summaries ring length (the crawler is the
# periodically-relaunched batch agent; its run_summary events land here).
RUNS_MAXLEN = 50
# The recent-issues ring buffer length (per channel).
ISSUES_MAXLEN = 200
# The chart cache TTL (a re-render is due after this, or on new data).
CHART_TTL_S = 60.0
# The chart refresh only runs while a viewer was active in this window.
VIEWER_WINDOW_S = 120.0

WORKER_TYPES = ("crawler_agent_yahoo", "scrapper_agent", "rolling_ingester")
STATUSES = ("OK", "Warning", "Failure")
# The legacy int status encoding of the spec's payload variant
# (+1 success / -1 warning / 0 failure).
LEGACY_VALUE_STATUS = {1: "OK", -1: "Warning", 0: "Failure"}


# --- Monitor client (imported by the pipeline agents) ---------------------------
# The agents import ONLY this part of the module (`from monitor_server
# import MonitorLogger`): the web stack (fastapi / matplotlib / numpy /
# uvicorn) is imported lazily (create_app / the chart renderers /
# __main__), so importing this module is cheap - stdlib + the rabbit
# driver's queue constant only, no port binding.
#
# Each agent process binds the logger to its OWN connected RabbitMQClient
# (MonitorLogger.connect, after the client's connect()): a connected
# client returns a MonitorLogger bound to the agent's worker_type, an
# unconnected one comes back as None and the agent simply skips the
# events (the guarded emit sites are safe no-ops). While the logger is
# alive, emit() is one fire-and-forget publish of the event to the
# broker's monitor_json_queue (every role user has write access to it -
# see docker/init_rabbitmq.sh). There is no liveness probe: a down
# monitor no longer matters to the agents - the queue buffers. Every
# publish error is swallowed: monitoring never blocks, fails or slows
# the agent. In DEBUG (readonly) mode the agent's client buffers the
# event in memory (the real queue is never touched) - the driver's
# non-destructive semantics apply.

class MonitorLogger:
    """
    A fire-and-forget monitor-event publisher bound to one worker_type
    and the agent's own RabbitMQClient.

    Usage (in an agent's bootstrap run function, AFTER the RabbitMQ
    client is connected):
        monitor_logger = MonitorLogger.connect("scrapper_agent", rabbit_manager)
        ...
        if monitor_logger :
            await monitor_logger.emit("document", "OK", doc_url=..., score=...)

    connect() returns None when the client is not connected (the emits
    are skipped). emit() never raises: monitoring must not affect the
    agent.
    """

    def __init__(self, worker_type: str, rabbit_manager) -> None:
        self.worker_type = str(worker_type)
        self.rabbit_manager = rabbit_manager

    @classmethod
    def connect(cls, worker_type: str, rabbit_manager) -> "MonitorLogger | None":
        """
        Bind the logger to the agent's RabbitMQClient: a connected
        client returns the logger, an unconnected one (or None) comes
        back as None (the emits are skipped). No liveness probe: the
        queue buffers while the monitor is down.
        """
        if rabbit_manager is None or not getattr(rabbit_manager, "connected", False):
            logger.info(f"MonitorLogger unavailable for {worker_type} (the RabbitMQ client "
                        f"is not connected); the document events will be skipped")
            return None
        return cls(worker_type, rabbit_manager=rabbit_manager)

    async def emit(self, stage: str, status: str, doc_url: str,
                   score: float | None = None, message: str | None = None,
                   fields: dict | None = None) -> None:
        """
        Publish one event to the monitor queue (fire-and-forget).
          stage   - "document" (one terminal event per document) or
                    "run_summary" (the crawler's per-run report).
          status  - "OK" | "Warning" | "Failure".
          doc_url - the document key (the web url).
          score   - optional float (the scrapper's ppl_per_word).
          message - optional short context (truncated to 500 chars).
          fields  - optional extra payload fields (the run summary).
        Never raises: monitoring must not affect the agent (a failed
        publish is dropped silently).
        """
        try:
            event = {"worker_type": self.worker_type,
                     "stage": str(stage),
                     "status": str(status),
                     "doc_url": str(doc_url),
                     "timestamp": time.time()}
            if score is not None:
                event["score"] = float(score)
            if message:
                event["message"] = str(message)[:500]
            if fields:
                event.update(fields)
            await self.rabbit_manager.publish_json(event, queue_name=MONITOR_JSON_QUEUE)
        except Exception:
            # The monitoring client must never break the agent.
            pass


# --- State ----------------------------------------------------------------------

class MonitorState:
    """All the in-memory aggregates (touched only from the event loop)."""

    def __init__(self) -> None:
        self.doc_buckets: dict = {}      # hour -> {channel: doc bucket}
        self.hour_heap: list = []        # the eviction priority queue
        self.recent_issues = {c: deque(maxlen=ISSUES_MAXLEN) for c in WORKER_TYPES}
        self.recent_runs: deque = deque(maxlen=RUNS_MAXLEN)
        self.events_total = 0
        self.docs_ingested = 0
        self.parse_errors = 0
        self.rejected = 0


STATE = MonitorState()
_viewer = {"last": 0.0}
_last_snapshot_at = 0.0
_chart_cache = {24: {"png": None, "rendered_at": 0.0, "events": -1, "docs": -1},
                168: {"png": None, "rendered_at": 0.0, "events": -1, "docs": -1}}


def _new_doc_bucket() -> dict:
    return {"OK": 0, "Warning": 0, "Failure": 0,
            "score_sum": 0.0, "score_n": 0,
            "fail_stages": {}}


def evict(now: float | None = None) -> None:
    """Drop every hour older than the retention window (the heap + dict
    lazy-deletion priority queue: only the expired hours are popped)."""
    now = time.time() if now is None else now
    cutoff = int((now - RETENTION_SECONDS) // HOUR_SECONDS)
    while STATE.hour_heap and STATE.hour_heap[0] < cutoff:
        hour = heapq.heappop(STATE.hour_heap)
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
    message? / fail_stage? + the run_summary extras; the legacy
    "service_name" + the int "value" variants are accepted too).
    stage=document    -> the hourly doc bucket (the terminal outcome of
                         one document: counted immediately, no grace
                         period - the status is final on arrival).
    stage=run_summary -> the recent_runs ring (the crawler's per-run
                         report; NOT counted as a document).
    Any other stage is rejected (the monitor aggregates document-level
    events only - the HTTP stage-event channel is retired). Returns
    (ok, reason).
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

    # The crawler's per-run report: a rolling ring, not a document.
    if stage == "run_summary":
        STATE.events_total += 1
        run = {"ts": ts,
               "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts)),
               "worker_type": worker,
               "status": status,
               "root_url": doc_url,
               "message": message}
        for key in ("start_ts", "end_ts", "duration_s", "retrieved",
                    "browser_failed", "llm_failed", "discarded",
                    "published", "skipped_visited", "error_code"):
            if key in raw:
                run[key] = raw[key]
        STATE.recent_runs.append(run)
        if status != "OK":
            STATE.recent_issues[worker].append({
                "ts": ts,
                "time": run["time"],
                "worker_type": worker,
                "doc_url": doc_url,
                "stage": stage,
                "status": status,
                "score": None,
                "message": message or f"crawl finished with error code {raw.get('error_code', '?')}"})
        return True, "ok"

    if stage != "document":
        return False, f"unknown stage: {stage!r} (document / run_summary only)"

    # The document-level aggregation (per hour, per channel, per status).
    hour = int(ts // HOUR_SECONDS)
    channels = STATE.doc_buckets.get(hour)
    if channels is None:
        channels = STATE.doc_buckets[hour] = {}
        heapq.heappush(STATE.hour_heap, hour)
    bucket = channels.get(worker)
    if bucket is None:
        bucket = channels[worker] = _new_doc_bucket()
    bucket[status] += 1
    if score is not None:
        bucket["score_sum"] += score
        bucket["score_n"] += 1
    # The failure breakdown by pipeline part (the dashboard's answer to
    # 'how many failures come from the harness part').
    if status == "Failure":
        fail_stage = str(raw.get("fail_stage") or "unknown").strip() or "unknown"
        bucket["fail_stages"][fail_stage] = bucket["fail_stages"].get(fail_stage, 0) + 1
    STATE.events_total += 1
    STATE.docs_ingested += 1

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


def issues_list(limit: int = ISSUES_MAXLEN) -> list:
    issues = []
    for c in WORKER_TYPES:
        issues.extend(STATE.recent_issues[c])
    issues.sort(key=lambda e: e["ts"], reverse=True)
    return issues[:limit]


def compute_arrays(n_hours: int) -> dict:
    """The gap-filled per-hour series (the documents level + the score
    trend) for the last n_hours hours."""
    now = time.time()
    last_hour = int(now // HOUR_SECONDS)
    hours = [last_hour - (n_hours - 1 - i) for i in range(n_hours)]
    labels = [time.strftime("%m-%d %H:%M", time.gmtime(h * HOUR_SECONDS)) for h in hours]
    docs = {s: [] for s in STATUSES}
    avg_score = []
    for hour in hours:
        channels = STATE.doc_buckets.get(hour, {})
        for s in STATUSES:
            docs[s].append(sum(channels.get(c, {}).get(s, 0) for c in WORKER_TYPES))
        score_sum = sum(channels.get(c, {}).get("score_sum", 0.0) for c in WORKER_TYPES)
        score_n = sum(channels.get(c, {}).get("score_n", 0) for c in WORKER_TYPES)
        avg_score.append(round(score_sum / score_n, 3) if score_n else None)
    return {"labels": labels, "docs": docs, "avg_score": avg_score}


def fail_stages_breakdown(n_hours: int) -> dict:
    """The per-fail_stage Failure counts of the last n_hours hours (the
    dashboard's answer to 'how many failures come from which part')."""
    now = time.time()
    last_hour = int(now // HOUR_SECONDS)
    total: dict = {}
    for h in range(last_hour - (n_hours - 1), last_hour + 1):
        for c in WORKER_TYPES:
            for fail_stage, n in STATE.doc_buckets.get(h, {}).get(c, {}).get("fail_stages", {}).items():
                total[fail_stage] = total.get(fail_stage, 0) + n
    return total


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
    """Render (or serve from the cache) the two PNG charts of the
    requested range; stale after CHART_TTL_S or on any new data."""
    entry = _chart_cache[n_hours]
    now = time.time()
    if (entry["png"] is not None
            and now - entry["rendered_at"] < CHART_TTL_S
            and entry["events"] == STATE.events_total
            and entry["docs"] == STATE.docs_ingested):
        return entry["png"]
    data = compute_arrays(n_hours)
    entry["png"] = {
        "docs": _render_stack_chart("Documents per hour (terminal outcome)",
                                    data["docs"], data["labels"]),
        "trends": _render_trends_chart(data["avg_score"], data["labels"]),
    }
    entry["rendered_at"] = now
    entry["events"] = STATE.events_total
    entry["docs"] = STATE.docs_ingested
    return entry["png"]


# --- Snapshot persistence ---------------------------------------------------------

def save_snapshot() -> None:
    now = time.time()
    cutoff = int((now - RETENTION_SECONDS) // HOUR_SECONDS)
    data = {
        "saved_at": now,
        "doc_buckets": {str(h): b for h, b in STATE.doc_buckets.items() if h >= cutoff},
        "recent_issues": {c: list(STATE.recent_issues[c]) for c in WORKER_TYPES},
        "recent_runs": list(STATE.recent_runs),
        "counters": {"events_total": STATE.events_total,
                     "docs_ingested": STATE.docs_ingested,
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
    # An old pre-migration snapshot is tolerated best-effort: only the
    # doc_buckets survive (the old shape's stage_buckets / open_docs
    # sections are dropped).
    for h_str, channels in data.get("doc_buckets", {}).items():
        try:
            hour = int(h_str)
        except (TypeError, ValueError):
            continue
        if hour >= cutoff:
            STATE.doc_buckets[hour] = channels
            heapq.heappush(STATE.hour_heap, hour)
    for c in WORKER_TYPES:
        for entry in data.get("recent_issues", {}).get(c, []):
            STATE.recent_issues[c].append(entry)
    for entry in data.get("recent_runs", []):
        STATE.recent_runs.append(entry)
    counters = data.get("counters", {})
    STATE.events_total = int(counters.get("events_total", 0))
    STATE.docs_ingested = int(counters.get("docs_ingested", counters.get("docs_closed", 0)))
    STATE.parse_errors = int(counters.get("parse_errors", 0))
    STATE.rejected = int(counters.get("rejected", 0))
    logger.info(f"Snapshot loaded: {len(STATE.doc_buckets)} doc hour(s), "
                f"{len(STATE.recent_runs)} crawler run(s), {STATE.events_total} event(s) so far")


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
  table { border-collapse: collapse; width: 100%; background: #fff; font-size: 12px; margin-bottom: 20px; }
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
<img id="img_trends" alt="trends">
<h2>Failures by stage (24h)</h2>
<table>
  <tr><th>fail_stage</th><th>failures</th></tr>
  <tbody id="failstages"></tbody>
</table>
<h2>Recent crawler runs</h2>
<table>
  <tr><th>time</th><th>status</th><th>root url</th><th>duration</th><th>retrieved</th>
      <th>browser failed</th><th>llm failed</th><th>discarded</th><th>published</th><th>skipped</th></tr>
  <tbody id="runs"></tbody>
</table>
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
  for (const name of ['docs', 'trends']) {
    document.getElementById('img_' + name).src = `/api/chart_${name}.png?hours=${range}&t=${t}`;
  }
}
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g,
    c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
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
    const fs = Object.entries(d.fail_stages_24h || {});
    document.getElementById('failstages').innerHTML = fs.length
      ? fs.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('')
      : '<tr><td colspan="2">none</td></tr>';
    const runs = (d.runs || []).map(r =>
      `<tr><td>${esc(r.time)}</td><td class="${r.status}">${esc(r.status)}</td><td>${esc(r.root_url)}</td>` +
      `<td>${r.duration_s == null ? '' : Math.round(r.duration_s) + 's'}</td>` +
      `<td>${r.retrieved == null ? '' : r.retrieved}</td><td>${r.browser_failed == null ? '' : r.browser_failed}</td>` +
      `<td>${r.llm_failed == null ? '' : r.llm_failed}</td><td>${r.discarded == null ? '' : r.discarded}</td>` +
      `<td>${r.published == null ? '' : r.published}</td><td>${r.skipped_visited == null ? '' : r.skipped_visited}</td></tr>`).join('');
    document.getElementById('runs').innerHTML = runs || '<tr><td colspan="10">no runs reported</td></tr>';
    const rows = (d.recent_issues || []).slice(0, 100).map(e =>
      `<tr><td>${esc(e.time)}</td><td>${esc(e.worker_type)}</td><td>${esc(e.stage)}</td>` +
      `<td class="${e.status}">${esc(e.status)}</td><td>${esc(e.doc_url)}</td>` +
      `<td>${e.score == null ? '' : esc(e.score)}</td>` +
      `<td>${esc(e.message || '')}</td></tr>`).join('');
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
    cheap - stdlib + the rabbit driver only; the app exists only while
    the server runs). The dashboard's GET endpoints stay HTTP; the
    ingest path is the broker's monitor_json_queue (the consumer task
    below)."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response

    def _png_response(png: bytes) -> Response:
        return Response(content=png, media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    # The queue-consumer state (shared with /healthz and /api/stats).
    consumer_state = {"state": "down"}

    async def _consume_loop(rabbit, cs: dict) -> None:
        """The queue consumer: connect (retrying until the broker is
        up), then wait on the queue with the PUSH consumer (the broker
        delivers the events the moment they arrive - the receive HANGS
        on the read, no polling) and settle EVERY event after ingestion
        (or after counting a rejected payload - undecodable JSON is
        acked by the driver itself as a poison message), so the queue
        always drains and a down monitor merely delays the aggregation,
        never the agents. The read carries wait_timeout=EVICT_INTERVAL_S:
        an idle of that length returns (0, None) and the loop runs the
        periodic tick (the eviction, the chart re-render for an active
        viewer, the snapshot-due check - the work the separate 60s
        background task used to own); a dead channel is transparently
        reconnected by the driver (the receive re-establishes the push
        consumer and keeps waiting). The snapshot-due check runs on every
        event as well, so a busy queue never starves the snapshot."""
        global _last_snapshot_at
        last_tick = 0.0
        while True:
            if not rabbit.connected:
                cs["state"] = "down"
                await rabbit.connect()
                if not rabbit.connected:
                    logger.info(f"Monitor consumer: the broker at {rabbit.host}:{rabbit.port} is "
                                f"unreachable; retrying every {CONSUME_RETRY_S:g}s")
                    await asyncio.sleep(CONSUME_RETRY_S)
                    continue
            cs["state"] = "up"
            while rabbit.connected:
                try:
                    status, payload = await rabbit.receive_json(blocking=True, wait_timeout=EVICT_INTERVAL_S)
                except Exception as e:
                    logger.warning(f"Monitor consumer: receive failed ({e.__class__.__name__}): {e}")
                    break
                if status == 1:
                    try:
                        now = time.time()
                        evict(now)
                        ok, reason = ingest_event(payload, now)
                        if not ok:
                            STATE.rejected += 1
                            logger.debug(f"Monitor event rejected: {reason}")
                        # The snapshot-due check runs on every event too:
                        # a busy queue (no idle tick) must not starve it.
                        if now - _last_snapshot_at >= SNAPSHOT_INTERVAL_S:
                            _last_snapshot_at = now
                            save_snapshot()
                    except Exception as e:
                        # An aggregation bug must never wedge the queue:
                        # count it and settle the message anyway.
                        STATE.parse_errors += 1
                        logger.error(f"Monitor consumer: ingest crashed ({e.__class__.__name__}): {e}")
                    await rabbit.ack_pending()
                elif status == 0:
                    # The idle wait timed out (no events for
                    # EVICT_INTERVAL_S): the periodic tick - the
                    # eviction, the chart re-render while a viewer is
                    # active, the snapshot-due check (time-guarded, so
                    # it stays 60s-periodic even after a long ingest
                    # burst).
                    now = time.time()
                    if now - last_tick >= EVICT_INTERVAL_S:
                        last_tick = now
                        evict(now)
                        if now - _viewer["last"] < VIEWER_WINDOW_S:
                            await asyncio.to_thread(render_charts, 24)
                            await asyncio.to_thread(render_charts, 168)
                        if now - _last_snapshot_at >= SNAPSHOT_INTERVAL_S:
                            _last_snapshot_at = now
                            save_snapshot()
                else:
                    break  # -1: the fetch failed (the driver re-opened the channel if it could)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_snapshot()
        # The consumer client: the dedicated read-only "${USERNAME}_monitor"
        # user (credentials composed from the per-user ~/app.conf base
        # pair); readonly=False always - the monitor is the queue's
        # consumer even while the agents run in DEBUG mode (their buffered
        # events simply never reach the real queue).
        from app_conf import read_app_credentials
        from rabbit_driver import RabbitMQClient
        rabbit_username, rabbit_password = read_app_credentials(service="monitor")
        rabbit = RabbitMQClient(host=MONITOR_RABBIT_HOST, port=MONITOR_RABBIT_PORT,
                                receive_queue_name=MONITOR_JSON_QUEUE,
                                username=rabbit_username, password=rabbit_password,
                                readonly=False)
        tasks = [asyncio.create_task(_consume_loop(rabbit, consumer_state))]
        logger.info(f"Monitor started (bind={MONITOR_HOST}:{MONITOR_PORT}, "
                    f"retention={RETENTION_SECONDS // 3600}h, snapshot={SNAPSHOT_PATH}, "
                    f"consumer={MONITOR_RABBIT_HOST}:{MONITOR_RABBIT_PORT} / {MONITOR_JSON_QUEUE})")
        yield
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        await rabbit.close()
        save_snapshot()
        logger.info("Monitor stopped (snapshot saved)")


    app = FastAPI(title="pipeline monitor", lifespan=lifespan)


    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        _viewer["last"] = time.time()
        return HTML_DASHBOARD


    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True,
                "events_total": STATE.events_total,
                "docs_ingested": STATE.docs_ingested,
                "consumer": consumer_state["state"],
                "now": round(time.time(), 3)}


    @app.get("/api/stats")
    async def api_stats() -> dict:
        now = time.time()
        _viewer["last"] = now
        evict(now)
        data = compute_arrays(STATS_HOURS)
        docs = data["docs"]

        def tail(series: list, n: int) -> int:
            return sum(series[-n:])

        docs_24h = tail(docs["OK"], 24) + tail(docs["Warning"], 24) + tail(docs["Failure"], 24)
        docs_1h = tail(docs["OK"], 1) + tail(docs["Warning"], 1) + tail(docs["Failure"], 1)
        # The weighted 24h average score (straight from the buckets).
        last_hour = int(now // HOUR_SECONDS)
        score_sum = 0.0
        score_n = 0
        for h in range(last_hour - 23, last_hour + 1):
            channels = STATE.doc_buckets.get(h, {})
            for c in WORKER_TYPES:
                b = channels.get(c, {})
                score_sum += b.get("score_sum", 0.0)
                score_n += b.get("score_n", 0)
        return {
            "now": round(now, 3),
            "timestamps": data["labels"],
            "docs": docs,
            "avg_score": data["avg_score"],
            "summary": {
                "docs_1h": docs_1h,
                "docs_24h": docs_24h,
                "doc_error_rate_24h": round(tail(docs["Failure"], 24) / docs_24h, 4) if docs_24h else 0.0,
                "doc_warning_rate_24h": round(tail(docs["Warning"], 24) / docs_24h, 4) if docs_24h else 0.0,
                "current_rate_per_hour": docs_1h,
                "avg_score_24h": round(score_sum / score_n, 3) if score_n else None,
            },
            "fail_stages_24h": fail_stages_breakdown(24),
            "recent_issues": issues_list(),
            "runs": list(STATE.recent_runs)[-20:][::-1],
            "meta": {
                "events_total": STATE.events_total,
                "docs_ingested": STATE.docs_ingested,
                "consumer": consumer_state["state"],
                "parse_errors": STATE.parse_errors,
                "rejected": STATE.rejected,
                "retention_seconds": RETENTION_SECONDS,
            },
        }


    def _validate_hours(hours: int) -> int:
        return hours if hours in (24, 168) else 24


    @app.get("/api/chart_docs.png")
    async def chart_docs(hours: int = 24) -> Response:
        _viewer["last"] = time.time()
        png = (await asyncio.to_thread(render_charts, _validate_hours(hours)))["docs"]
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
