"""
Builds results/paper_numbers.json: every measured number that appears in the paper,
formatted, plus the two result tables. Hand-written prose (build/results_text.json)
is merged in; it refers to these numbers only through {{KEY}} placeholders.
Usage: python make_paper_numbers.py <results_dir> <runs_dir> <results_text.json>
"""
import json
import os
import sys

import pandas as pd


def f(x, nd=1):
    return f"{x:,.{nd}f}"


def main():
    res, runs, text_path = sys.argv[1], sys.argv[2], sys.argv[3]
    S = {s["name"]: s for s in json.load(open(os.path.join(res, "streaming_summary.json")))}
    ML = json.load(open(os.path.join(res, "ml_metrics.json")))
    N = {}

    # ---------------- dataset
    ds, sp = ML["dataset"], ML["split"]
    main = S["main_n100_t5"]
    meta = json.load(open(os.path.join(runs, "main_n100_t5", "meta.json")))
    gt = pd.read_csv(os.path.join(runs, "main_n100_t5", "ground_truth", "ground_truth_labels.csv"))
    ticks = gt.groupby("patient_id").size()
    N.update({
        "MAIN_MIN": f(meta["duration_s"] / 60, 0),
        "MAIN_TICKS": f(ticks.median(), 0),
        "GT_ROWS": f(len(gt), 0),
        "GT_POS_PCT": f(100 * gt.risk_label.mean(), 1),
        "N_WINDOWS": f(ds["windows"], 0),
        "N_PATIENTS": f(ds["patients"], 0),
        "POS_PCT": f(100 * ds["positive_rate"], 1),
        "IMB_RATIO": f(ds["imbalance_ratio_neg_per_pos"], 1),
        "SBP_DISTINCT": f(ds["distinct_systolic_bp_values"], 0),
        "WIN_NULL_PCT": f(100 * ds["windows_with_nulls"] / ds["windows"], 1),
        "REC_PER_WIN": f(ds["mean_records_per_window"], 1),
        "TRAIN_WINDOWS": f(sp["train_windows"], 0), "TRAIN_POS": f(sp["train_pos"], 0),
        "TEST_WINDOWS": f(sp["test_windows"], 0), "TEST_POS": f(sp["test_pos"], 0),
        "N_EPISODES": f(ML["episodes_total"]["all_patients"], 0),
        "N_EPISODES_TEST": f(ML["episodes_total"]["test_patients"], 0),
        "EP_MEDIAN_S": f(ML["episodes_total"]["median_duration_s"], 0),
        "W0": f(ML["class_weights"]["w0"], 2), "W1": f(ML["class_weights"]["w1"], 2),
        "SYS_MEM_USED_GB": f(main["rss_system_mean_mb"] / 1024, 1),
    })
    bys = ML["episodes_total"]["by_scenario_all"]
    names = {"hypoxia": "hypoxia", "tachycardia": "tachycardia", "hypotension": "hypotension", "sepsis_like": "sepsis-like"}
    N["EPISODES_BY_SCENARIO"] = ", ".join(f"{bys.get(k, 0)} {v}" for k, v in names.items())

    # ---------------- model metrics
    M = ML["models"]
    def mrow(label, k):
        m = M[k]
        return [label, f(m["precision"], 3), f(m["recall"], 3), f(m["f1"], 3),
                f(m["roc_auc"], 3) if "roc_auc" in m else "–", f(m["pr_auc"], 3) if "pr_auc" in m else "–"]
    N["ML_TABLE"] = [
        mrow("Rule engine (score for AUC)", "rule_engine_test"),
        mrow("Shipped LR, p ≥ 0.5", "deployed_lr_p0.5_test"),
        mrow("Shipped LR, p ≥ 0.7 (HIGH)", "deployed_lr_high0.7_test"),
        mrow("Retrained LR, p ≥ 0.5", "LogisticRegression_retrained_p0.5_test"),
        mrow("Retrained RF, p ≥ 0.5", "RandomForest_retrained_p0.5_test"),
        mrow("Retrained RF, p ≥ 0.7", "RandomForest_retrained_high0.7_test"),
    ]
    short = {"rule_engine_test": "RULE", "deployed_lr_p0.5_test": "SLR", "deployed_lr_high0.7_test": "SLR7",
             "LogisticRegression_retrained_p0.5_test": "LR", "RandomForest_retrained_p0.5_test": "RF",
             "LogisticRegression_retrained_high0.7_test": "LR7", "RandomForest_retrained_high0.7_test": "RF7"}
    for k, s in short.items():
        m = M[k]
        for met in ["precision", "recall", "f1", "roc_auc", "pr_auc", "specificity"]:
            if met in m:
                N[f"{s}_{met.upper()}"] = f(m[met], 3)
        for met in ["tp", "fp", "fn", "tn"]:
            N[f"{s}_{met.upper()}"] = f(m[met], 0)
    for k in ["rule_engine_all", "deployed_lr_p0.5_all"]:
        m = M[k]
        N[f"{short.get(k.replace('_all', '_test'), k)}_ALL_RECALL"] = f(m["recall"], 3)
        N[f"{short.get(k.replace('_all', '_test'), k)}_ALL_PREC"] = f(m["precision"], 3)
    tm = ML["timing"]
    N["LR_TRAIN_S"] = f(tm["LogisticRegression"]["train_s"], 1)
    N["RF_TRAIN_S"] = f(tm["RandomForest"]["train_s"], 1)
    N["LR_SCORE_MS"] = f(tm["LogisticRegression"]["score_100_rows_ms_median"], 0)
    N["RF_SCORE_MS"] = f(tm["RandomForest"]["score_100_rows_ms_median"], 0)
    N["SLR_SCORE_MS"] = f(tm["deployed_LogisticRegression"]["score_100_rows_ms_median"], 0)
    fi = pd.read_csv(os.path.join(res, "feature_importance.csv"), index_col=0)["RandomForest"].sort_values(ascending=False)
    for i, (name, v) in enumerate(fi.head(5).items()):
        N[f"RF_TOP{i + 1}"] = name.replace("_", "\\_") if False else name
        N[f"RF_TOP{i + 1}_V"] = f(v, 3)
    N["RF_SLOPE_IMP"] = f(fi[["hr_slope", "spo2_slope", "rr_slope"]].sum(), 3)
    N["RF_BP_IMP"] = f(fi[["systolic_bp", "diastolic_bp", "mean_arterial_pressure", "pulse_pressure"]].sum(), 3)

    # ---------------- episodes
    det = ML["detection_test"]
    for k, s in {"rule_alert": "RULE", "deployed_high": "SLR7", "LR_p05": "LR", "RF_p05": "RF", "LR_high": "LR7", "RF_high": "RF7"}.items():
        d = det[k]
        N[f"EP_{s}_N"] = f(d["episodes"], 0)
        N[f"EP_{s}_DET"] = f(d["detected"], 0)
        N[f"EP_{s}_RATE"] = f(100 * d["detection_rate"], 0)
        N[f"EP_{s}_MED"] = f(d["median_delay_s"], 0) if d["detected"] else "–"
        for sc, v in d.get("by_scenario", {}).items():
            N[f"EP_{s}_{sc.upper()}_DET"] = f(v["detected"], 0)
            N[f"EP_{s}_{sc.upper()}_N"] = f(v["episodes"], 0)

    # ---------------- streaming
    order_T = [("trig_n100_t2", 2), ("main_n100_t5", 5), ("trig_n100_t10", 10), ("trig_n100_t15", 15)]
    order_N = [("load_n25_t5", 25), ("load_n50_t5", 50), ("main_n100_t5", 100), ("load_n200_t5", 200), ("load_n400_t5", 400)]
    for name, t in order_T:
        s = S[name]
        p = f"T{t}"
        N[f"{p}_LAT50"] = f(s["e2e_parquet_s_p50"], 1)
        N[f"{p}_LAT95"] = f(s["e2e_parquet_s_p95"], 1)
        N[f"{p}_LATMIN"] = f(s["e2e_parquet_s_min"], 1)
        N[f"{p}_ALAT50"] = f(s["e2e_alert_s_p50"], 1) if "e2e_alert_s_p50" in s else "–"
        N[f"{p}_EXEC"] = f(s["parquet_trigger_ms_mean"] / 1000, 1)
        N[f"{p}_INT"] = f(s["parquet_interval_s_mean"], 1)
        N[f"{p}_ROWS"] = f(s["parquet_rows_per_batch_mean"], 0)
        N[f"{p}_STATECOMMIT"] = f(s["parquet_state_commit_ms_mean"] / 1000, 2)
    for name, n in order_N:
        s = S[name]
        p = f"N{n}"
        N[f"{p}_PROD"] = f(s["producer_msgs_per_s"], 1)
        N[f"{p}_CONS"] = f(s["parquet_rows_per_s"], 1)
        N[f"{p}_EXEC"] = f(s["parquet_trigger_ms_mean"] / 1000, 1)
        N[f"{p}_INT"] = f(s["parquet_interval_s_mean"], 1)
        N[f"{p}_LAT50"] = f(s["e2e_parquet_s_p50"], 1)
        N[f"{p}_LAT95"] = f(s["e2e_parquet_s_p95"], 1)
        N[f"{p}_LAG"] = f(s["max_offsets_behind_any"], 0)
        N[f"{p}_ROWSB"] = f(s["parquet_rows_per_batch_mean"], 0)
        N[f"{p}_SPARKCPU"] = f(s["cpu_spark_jvm_mean"], 0)
        N[f"{p}_SYSCPU"] = f(s["cpu_system_mean"], 0)
    m = main
    for comp, key in [("spark_jvm", "SPARK"), ("kafka_jvm", "KAFKA"), ("producer_py", "PROD"), ("pyspark_driver_py", "PYDRV"), ("system", "SYS")]:
        if f"cpu_{comp}_mean" in m:
            N[f"CPU_{key}"] = f(m[f"cpu_{comp}_mean"], 0)
            N[f"CPU_{key}_MAX"] = f(m[f"cpu_{comp}_max"], 0)
            N[f"RSS_{key}"] = f(m[f"rss_{comp}_mean_mb"], 0)
            N[f"RSS_{key}_MAX"] = f(m[f"rss_{comp}_max_mb"], 0)
    for ph in ["addBatch", "walCommit", "commitOffsets", "queryPlanning", "latestOffset", "state_commit"]:
        N[f"PH_{ph.upper()}"] = f(m[f"parquet_{ph}_ms_mean"] / 1000, 2)
    N["MAIN_STATE_KB"] = f(m["parquet_state_mem_kb_mean"], 0)
    N["MAIN_STATE_ROWS"] = f(m["parquet_state_rows_mean"], 0)
    N["MAIN_ALERTS"] = f(m["alerts_total"], 0)
    for q in ["console", "kafka_alerts"]:
        if f"{q}_trigger_ms_mean" in m:
            N[f"MAIN_{q.upper()}_EXEC"] = f(m[f"{q}_trigger_ms_mean"] / 1000, 1)

    N["STREAM_TABLE"] = [
        ["Records produced (s^{−1})"] + [f(S[n]["producer_msgs_per_s"], 1) for n, t in order_T],
        ["Records consumed, Parquet query (s^{−1})"] + [f(S[n]["parquet_rows_per_s"], 1) for n, t in order_T],
        ["Batch execution time, mean (s)"] + [N[f"T{t}_EXEC"] for n, t in order_T],
        ["Batch interval, mean (s)"] + [N[f"T{t}_INT"] for n, t in order_T],
        ["Event-to-Parquet latency, median (s)"] + [N[f"T{t}_LAT50"] for n, t in order_T],
        ["Event-to-Parquet latency, p95 (s)"] + [N[f"T{t}_LAT95"] for n, t in order_T],
        ["Event-to-alert latency, median (s)"] + [N[f"T{t}_ALAT50"] for n, t in order_T],
        ["Max. Kafka lag (records)"] + [f(S[n]["max_offsets_behind_any"], 0) for n, t in order_T],
        ["Spark JVM CPU, mean (% of a core)"] + [f(S[n]["cpu_spark_jvm_mean"], 0) for n, t in order_T],
        ["Spark JVM resident memory (MB)"] + [f(S[n]["rss_spark_jvm_mean_mb"], 0) for n, t in order_T],
    ]

    # derived values used in the prose
    N["EP_RF_WALL"] = f(det["RF_p05"]["median_delay_s"] + main["e2e_parquet_s_p50"], 0)
    N["N400_CONS_R"] = f(S["load_n400_t5"]["parquet_rows_per_s"], 0)
    N["T5_LATMAX"] = f(main["e2e_parquet_s_max"], 1)
    N["EP_RULE_MISS"] = f(det["rule_alert"]["episodes"] - det["rule_alert"]["detected"], 0)
    N["N400_PRODCPU_MAX"] = f(S["load_n400_t5"]["cpu_producer_py_max"], 0)
    N["N400_SYSCPU"] = f(S["load_n400_t5"]["cpu_system_mean"], 0)
    N["T15_RSS_SPARK"] = f(S["trig_n100_t15"]["rss_spark_jvm_mean_mb"], 0)

    # slope features as streamed (main run)
    import glob
    import pyarrow.parquet as pq
    files = glob.glob(os.path.join(runs, "main_n100_t5", "features", "**", "*.parquet"), recursive=True)
    sl = pd.concat([pq.read_table(x, columns=["hr_slope", "spo2_slope", "rr_slope", "record_count"]).to_pandas() for x in files])
    N["SLOPE_ZERO_PCT"] = f(100 * (sl[["hr_slope", "spo2_slope", "rr_slope"]] == 0).all(axis=1).mean(), 0)
    N["SLOPE_ZERO_FULL_PCT"] = f(100 * (sl[sl.record_count >= 25][["hr_slope", "spo2_slope", "rr_slope"]] == 0).all(axis=1).mean(), 0)
    import numpy as np
    t = np.arange(30) + 1.79485e9
    y = 75 + 0.5 * np.arange(30)
    N["SLOPE_TEST_DEN"] = f(30 * (t * t).sum() - t.sum() ** 2, 0)
    N["SLOPE_TRUE_DEN"] = f(30 * 30 * np.var(t), 0)

    text = json.load(open(text_path, encoding="utf-8"))
    N.update(text)
    out = os.path.join(res, "paper_numbers.json")
    json.dump(N, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in N.items() if not isinstance(v, list) and k not in text}, indent=0))


if __name__ == "__main__":
    main()
