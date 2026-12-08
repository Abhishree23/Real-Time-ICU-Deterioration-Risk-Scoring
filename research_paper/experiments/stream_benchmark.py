"""
Streaming benchmark harness for the Kafka-Spark ICU risk prediction pipeline.

The harness does NOT re-implement the pipeline. It runs the project's own
`streaming.pipeline.run_streaming_pipeline()` in a background thread, starts the
project's own `generator.producer` as a subprocess, and, while both run, records:

  * Spark StreamingQueryProgress events of every query (batch duration, input
    and processing rates, per-phase durations),
  * CPU / resident memory of the Kafka broker JVM, the Spark driver JVM, the
    producer process and the harness (PySpark driver) process (psutil),
  * the records written to the `vitals-alerts` topic during the run (Kafka
    record timestamps), used later for alert latency.

Run from a copy of the project root (so that config/config.yaml resolves):
    python stream_benchmark.py --name t5_n100 --patients 100 --trigger 5 --duration 300 --out <dir>
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def write_run_config(base_cfg_path, run_dir, trigger):
    with open(base_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["spark"]["trigger_interval_seconds"] = trigger
    cfg["paths"]["parquet_features_dir"] = os.path.join(run_dir, "features").replace("\\", "/")
    cfg["paths"]["parquet_alerts_dir"] = os.path.join(run_dir, "alerts").replace("\\", "/")
    cfg["paths"]["checkpoints_dir"] = os.path.join(run_dir, "checkpoints").replace("\\", "/")
    cfg["paths"]["ground_truth_dir"] = os.path.join(run_dir, "ground_truth").replace("\\", "/")
    with open("config/config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg


def alerts_end_offsets(bootstrap, topic):
    from kafka import KafkaConsumer, TopicPartition
    c = KafkaConsumer(bootstrap_servers=bootstrap)
    parts = [TopicPartition(topic, p) for p in c.partitions_for_topic(topic)]
    ends = c.end_offsets(parts)
    c.close()
    return {tp.partition: off for tp, off in ends.items()}


def read_alerts(bootstrap, topic, start_offsets, out_path):
    from kafka import KafkaConsumer, TopicPartition
    c = KafkaConsumer(bootstrap_servers=bootstrap, enable_auto_commit=False,
                      consumer_timeout_ms=5000)
    parts = [TopicPartition(topic, p) for p in start_offsets]
    c.assign(parts)
    for tp in parts:
        c.seek(tp, start_offsets[tp.partition])
    n = 0
    with open(out_path, "w") as f:
        for msg in c:
            rec = json.loads(msg.value.decode("utf-8"))
            rec["_kafka_ts_ms"] = msg.timestamp
            f.write(json.dumps(rec) + "\n")
            n += 1
    c.close()
    return n


class ResourceSampler(threading.Thread):
    def __init__(self, out_path, producer_proc, interval=2.0):
        super().__init__(daemon=True)
        import psutil
        self.psutil = psutil
        self.out_path = out_path
        self.producer_proc = producer_proc
        self.interval = interval
        self.stop_flag = threading.Event()

    def _targets(self):
        ps = self.psutil
        me = ps.Process(os.getpid())
        targets = {"pyspark_driver_py": me}
        for ch in me.children(recursive=True):
            try:
                if ch.name().lower().startswith("java"):
                    targets["spark_jvm"] = ch
            except ps.Error:
                pass
        for p in ps.process_iter(["name", "cmdline"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                if p.info["name"] and p.info["name"].lower().startswith("java") and "kafka.Kafka" in cmd:
                    targets["kafka_jvm"] = p
            except ps.Error:
                pass
        if self.producer_proc is not None:
            try:
                # On Windows a venv python.exe is a launcher that spawns the real
                # interpreter as a child; sample the deepest python process.
                pp = ps.Process(self.producer_proc.pid)
                kids = [k for k in pp.children(recursive=True) if k.name().lower().startswith("python")]
                targets["producer_py"] = kids[-1] if kids else pp
            except ps.Error:
                pass
        return targets

    def run(self):
        ps = self.psutil
        targets = self._targets()
        for p in targets.values():
            try:
                p.cpu_percent(None)
            except ps.Error:
                pass
        ps.cpu_percent(None)
        with open(self.out_path, "w") as f:
            f.write("t,component,cpu_percent,rss_mb\n")
            while not self.stop_flag.wait(self.interval):
                now = time.time()
                for name, p in list(targets.items()):
                    try:
                        f.write(f"{now:.3f},{name},{p.cpu_percent(None):.2f},{p.memory_info().rss / 2**20:.1f}\n")
                    except ps.Error:
                        targets.pop(name, None)
                vm = ps.virtual_memory()
                f.write(f"{now:.3f},system,{ps.cpu_percent(None):.2f},{(vm.total - vm.available) / 2**20:.1f}\n")
                f.flush()

    def stop(self):
        self.stop_flag.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--patients", type=int, default=100)
    ap.add_argument("--trigger", type=int, default=5)
    ap.add_argument("--duration", type=int, default=300, help="producer run time (s)")
    ap.add_argument("--drain", type=int, default=60, help="extra seconds after producer stops")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-config", default="config/config.base.yaml")
    args = ap.parse_args()

    run_dir = os.path.abspath(os.path.join(args.out, args.name))
    os.makedirs(run_dir, exist_ok=True)
    cfg = write_run_config(args.base_config, run_dir, args.trigger)
    bootstrap = cfg["kafka"]["bootstrap_servers"]
    alerts_topic = cfg["kafka"]["topics"]["alerts"]["name"]

    meta = {"name": args.name, "patients": args.patients, "trigger_s": args.trigger,
            "duration_s": args.duration, "drain_s": args.drain}

    start_offsets = alerts_end_offsets(bootstrap, alerts_topic)

    sys.path.insert(0, os.getcwd())
    from streaming import pipeline as project_pipeline
    from pyspark.sql import SparkSession

    pipe_err = {}

    def run_pipe():
        try:
            project_pipeline.run_streaming_pipeline()
        except Exception as e:  # recorded, not swallowed silently
            pipe_err["error"] = repr(e)

    t_pipe = threading.Thread(target=run_pipe, daemon=True)
    meta["pipeline_launch_ts"] = time.time()
    t_pipe.start()

    spark = None
    for _ in range(600):
        time.sleep(1)
        if pipe_err:
            raise RuntimeError(pipe_err["error"])
        inst = SparkSession._instantiatedSession
        if inst is not None and len(inst.streams.active) >= 3:
            spark = inst
            break
    if spark is None:
        raise RuntimeError("streaming queries did not start")
    meta["queries_active_ts"] = time.time()
    time.sleep(5)

    gen_log = open(os.path.join(run_dir, "producer.log"), "w")
    meta["producer_start_ts"] = time.time()
    producer = subprocess.Popen(
        [sys.executable, "-u", "-m", "generator.producer", "--patients", str(args.patients),
         "--speed", "1.0", "--duration", str(args.duration)],
        stdout=gen_log, stderr=subprocess.STDOUT, cwd=os.getcwd())

    time.sleep(2)  # let the venv launcher spawn the real interpreter
    sampler = ResourceSampler(os.path.join(run_dir, "resources.csv"), producer)
    sampler.start()

    progress_seen = {}
    prog_f = open(os.path.join(run_dir, "progress.jsonl"), "w")

    def collect():
        for q in spark.streams.active:
            for p in q.recentProgress:
                d = p if isinstance(p, dict) else json.loads(p.json)
                key = (d["id"], d["batchId"])
                if key not in progress_seen:
                    progress_seen[key] = True
                    prog_f.write(json.dumps(d) + "\n")
        prog_f.flush()

    while producer.poll() is None:
        collect()
        time.sleep(5)
    meta["producer_end_ts"] = time.time()
    t_end = time.time() + args.drain
    while time.time() < t_end:
        collect()
        time.sleep(5)
    collect()
    sampler.stop()

    for q in spark.streams.active:
        q.stop()
    meta["stop_ts"] = time.time()
    t_pipe.join(timeout=60)
    prog_f.close()
    gen_log.close()

    meta["alerts_read"] = read_alerts(bootstrap, alerts_topic, start_offsets,
                                      os.path.join(run_dir, "alerts_topic.jsonl"))
    meta["pipeline_error"] = pipe_err.get("error")
    meta["progress_events"] = len(progress_seen)
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    try:
        spark.stop()
    except Exception:
        pass


if __name__ == "__main__":
    main()
