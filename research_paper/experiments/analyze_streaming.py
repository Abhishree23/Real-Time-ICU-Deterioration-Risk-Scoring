"""
Summarises the streaming benchmark runs produced by stream_benchmark.py.

For every run directory it derives, over the steady-state interval
[producer_start + 60 s, producer_end]:
  * Kafka ingestion rate (messages/s actually produced, from producer log ticks),
  * per-query micro-batch statistics from StreamingQueryProgress
    (trigger execution time, effective batch interval, rows per batch,
    processing rate, phase breakdown),
  * end-to-end latency of the Parquet feature sink:
        file modification time - window.end   (per scored window),
  * end-to-end latency of the Kafka alert sink:
        Kafka record timestamp - window_end   (per alert),
  * CPU / RSS of each component.

Usage: python analyze_streaming.py <runs_dir> <results_dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WARMUP_S = 60


def q(series, p):
    return float(np.percentile(series, p)) if len(series) else float("nan")


def sink_kind(desc):
    d = desc.lower()
    if d.startswith("filesink"):
        return "parquet"
    if "kafka" in d:
        return "kafka_alerts"
    return "console"


def analyse_run(run_dir):
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    t_start = meta["producer_start_ts"] + WARMUP_S
    t_end = meta["producer_end_ts"]
    out = {"name": meta["name"], "patients": meta["patients"], "trigger_s": meta["trigger_s"],
           "duration_s": meta["duration_s"]}

    # --- producer ingestion rate ---
    ticks = [int(m.group(1)) for m in re.finditer(r"Tick #(\d+)", open(os.path.join(run_dir, "producer.log")).read())]
    prod_wall = meta["producer_end_ts"] - meta["producer_start_ts"]
    total_ticks = max(ticks) if ticks else 0
    out["producer_msgs_per_s"] = total_ticks * meta["patients"] / prod_wall
    out["offered_msgs_per_s"] = float(meta["patients"])

    # --- streaming progress ---
    prog = [json.loads(l) for l in open(os.path.join(run_dir, "progress.jsonl"))]
    rows = []
    for p in prog:
        ts = pd.Timestamp(p["timestamp"]).timestamp()
        d = p["durationMs"]
        rows.append({"sink": sink_kind(p["sink"]["description"]), "batch": p["batchId"], "ts": ts,
                     "rows": p["numInputRows"], "proc_rps": p.get("processedRowsPerSecond", 0.0),
                     "trigger_ms": d.get("triggerExecution", np.nan), "addBatch_ms": d.get("addBatch", np.nan),
                     "walCommit_ms": d.get("walCommit", np.nan), "commitOffsets_ms": d.get("commitOffsets", np.nan),
                     "queryPlanning_ms": d.get("queryPlanning", np.nan), "latestOffset_ms": d.get("latestOffset", np.nan),
                     "getBatch_ms": d.get("getBatch", np.nan),
                     "state_rows": p["stateOperators"][0]["numRowsTotal"] if p["stateOperators"] else 0,
                     "state_mem_b": p["stateOperators"][0]["memoryUsedBytes"] if p["stateOperators"] else 0,
                     "state_commit_ms": p["stateOperators"][0].get("commitTimeMs", 0) if p["stateOperators"] else 0,
                     "lag_max": float(p["sources"][0].get("metrics", {}).get("maxOffsetsBehindLatest", 0) or 0)})
    pr = pd.DataFrame(rows).sort_values(["sink", "ts"])
    pr["interval_s"] = pr.groupby("sink")["ts"].diff()
    ss = pr[(pr.ts >= t_start) & (pr.ts <= t_end) & (pr.rows > 0)]
    for sink, g in ss.groupby("sink"):
        out[f"{sink}_batches"] = int(len(g))
        out[f"{sink}_trigger_ms_mean"] = float(g.trigger_ms.mean())
        out[f"{sink}_trigger_ms_p50"] = q(g.trigger_ms, 50)
        out[f"{sink}_trigger_ms_p95"] = q(g.trigger_ms, 95)
        out[f"{sink}_interval_s_mean"] = float(g.interval_s.mean())
        out[f"{sink}_rows_per_batch_mean"] = float(g.rows.mean())
        out[f"{sink}_proc_rps_mean"] = float(g.proc_rps.mean())
        out[f"{sink}_rows_per_s"] = float(g.rows.sum() / (g.ts.max() - g.ts.min() + g.interval_s.iloc[0])) if len(g) > 1 else float("nan")
        for c in ["addBatch_ms", "walCommit_ms", "commitOffsets_ms", "queryPlanning_ms", "latestOffset_ms", "getBatch_ms", "state_commit_ms"]:
            out[f"{sink}_{c}_mean"] = float(g[c].mean())
        out[f"{sink}_state_rows_mean"] = float(g.state_rows.mean())
        out[f"{sink}_state_mem_kb_mean"] = float(g.state_mem_b.mean() / 1024)
        out[f"{sink}_lag_max"] = float(g.lag_max.max())
    all_ss = pr[(pr.ts >= t_start) & (pr.ts <= t_end)]
    out["max_offsets_behind_any"] = float(all_ss.lag_max.max()) if len(all_ss) else float("nan")

    # --- Parquet sink end-to-end latency ---
    lat = []
    for f in glob.glob(os.path.join(run_dir, "features", "**", "*.parquet"), recursive=True):
        mt = os.path.getmtime(f)
        tb = pq.read_table(f, columns=["window"]).to_pandas()
        ends = pd.to_datetime(tb["window"].apply(lambda w: w["end"]))
        if ends.dt.tz is None:
            ends = ends.dt.tz_localize("UTC")
        e = ends.map(lambda x: x.timestamp()).values
        lat.extend(list(np.c_[e, mt - e]))
    lat = np.array(lat) if lat else np.zeros((0, 2))
    lat_ss = lat[(lat[:, 0] >= t_start) & (lat[:, 0] <= t_end - 20)] if len(lat) else lat
    out["parquet_windows_written"] = int(len(lat))
    if len(lat_ss):
        out["e2e_parquet_s_mean"] = float(lat_ss[:, 1].mean())
        out["e2e_parquet_s_p50"] = q(lat_ss[:, 1], 50)
        out["e2e_parquet_s_p95"] = q(lat_ss[:, 1], 95)
        out["e2e_parquet_s_min"] = float(lat_ss[:, 1].min())
        out["e2e_parquet_s_max"] = float(lat_ss[:, 1].max())

    # --- Kafka alert sink latency ---
    al = [json.loads(l) for l in open(os.path.join(run_dir, "alerts_topic.jsonl"))]
    out["alerts_total"] = len(al)
    if al:
        a = pd.DataFrame(al)
        we = pd.to_datetime(a["window_end"], utc=True).map(lambda x: x.timestamp())
        a["lat"] = a["_kafka_ts_ms"] / 1000.0 - we
        a["we"] = we
        a_ss = a[(a.we >= t_start) & (a.we <= t_end - 20)]
        out["alerts_steady"] = int(len(a_ss))
        if len(a_ss):
            out["e2e_alert_s_mean"] = float(a_ss.lat.mean())
            out["e2e_alert_s_p50"] = q(a_ss.lat, 50)
            out["e2e_alert_s_p95"] = q(a_ss.lat, 95)
        out["alerts_by_type"] = a.alert_type.value_counts().to_dict()
        out["alerts_by_severity"] = a.severity.value_counts().to_dict()

    # --- resources ---
    r = pd.read_csv(os.path.join(run_dir, "resources.csv"))
    r = r[(r.t >= t_start) & (r.t <= t_end)]
    for comp, g in r.groupby("component"):
        out[f"cpu_{comp}_mean"] = float(g.cpu_percent.mean())
        out[f"cpu_{comp}_max"] = float(g.cpu_percent.max())
        out[f"rss_{comp}_mean_mb"] = float(g.rss_mb.mean())
        out[f"rss_{comp}_max_mb"] = float(g.rss_mb.max())
    return out, pr, lat


def main():
    runs_dir, res_dir = sys.argv[1], sys.argv[2]
    os.makedirs(res_dir, exist_ok=True)
    summaries = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if not os.path.isfile(os.path.join(d, "meta.json")):
            continue
        s, pr, lat = analyse_run(d)
        summaries.append(s)
        pr.to_csv(os.path.join(res_dir, f"progress_{s['name']}.csv"), index=False)
        pd.DataFrame(lat, columns=["window_end_epoch", "latency_s"]).to_csv(
            os.path.join(res_dir, f"parquet_latency_{s['name']}.csv"), index=False)
    with open(os.path.join(res_dir, "streaming_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2, default=str)
    flat = pd.DataFrame([{k: v for k, v in s.items() if not isinstance(v, dict)} for s in summaries])
    flat.to_csv(os.path.join(res_dir, "streaming_summary.csv"), index=False)
    cols = ["name", "patients", "trigger_s", "producer_msgs_per_s", "parquet_trigger_ms_mean", "parquet_interval_s_mean",
            "parquet_rows_per_s", "e2e_parquet_s_p50", "e2e_parquet_s_p95", "e2e_alert_s_p50", "alerts_total",
            "max_offsets_behind_any", "cpu_spark_jvm_mean", "rss_spark_jvm_mean_mb", "cpu_kafka_jvm_mean", "cpu_system_mean"]
    print(flat[[c for c in cols if c in flat.columns]].to_string())


if __name__ == "__main__":
    main()
