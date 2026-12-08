"""
Offline evaluation of the risk models on features produced by the streaming pipeline.

Inputs  : Parquet feature lake written by streaming/pipeline.py during the main
          benchmark run, and the generator's ground-truth CSV of the same run.
Outputs : JSON metrics, per-window test-set scores (for ROC/PR plots),
          feature importances and episode-level detection statistics.

The training procedure deliberately mirrors ml/train.py (same feature pipeline,
patient-stratified split P0001-P0075 / P0076-P0100, inverse-frequency class
weights, LR maxIter=30, RF numTrees=40 maxDepth=6 seed=42). The project model
on disk is NOT overwritten; models are kept in memory only.

Usage (from a copy of the project root, with the project venv):
    python ml_evaluation.py --run <runs/main_n100_t5> --out <results_dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def binary_metrics(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    acc = (tp + tn) / max(1, len(y))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": f1, "specificity": spec, "accuracy": acc}


def auc_scores(y, score):
    """Rank-based ROC-AUC and step-wise average precision (PR-AUC), numpy only."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    P, N = y.sum(), len(y) - y.sum()
    # ROC-AUC via Mann-Whitney U with average ranks for ties
    ranks = pd.Series(s).rank(method="average").values
    roc = (ranks[y == 1].sum() - P * (P + 1) / 2) / (P * N) if P and N else float("nan")
    # Average precision over distinct thresholds
    distinct = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / P if P else np.zeros_like(tps, dtype=float)
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return float(roc), ap


def episodes_from_ground_truth(gt_path):
    gt = pd.read_csv(gt_path)
    gt["event_time"] = pd.to_datetime(gt["event_time"], format="ISO8601", utc=True)
    gt = gt.sort_values(["patient_id", "event_time"])
    eps = []
    for pid, g in gt.groupby("patient_id"):
        lab = g["risk_label"].values
        t = g["event_time"].values
        sc = g["scenario"].values
        start = None
        for i in range(len(lab)):
            if lab[i] == 1 and start is None:
                start = i
            if start is not None and (lab[i] == 0 or i == len(lab) - 1):
                end = i - 1 if lab[i] == 0 else i
                eps.append({"patient_id": pid, "start": pd.Timestamp(t[start], tz="UTC"),
                            "end": pd.Timestamp(t[end], tz="UTC"), "scenario": sc[start],
                            "duration_s": (t[end] - t[start]) / np.timedelta64(1, "s")})
                start = None
    return pd.DataFrame(eps)


def detection_stats(eps, windows, flag_col, t0, t1):
    """For each episode fully inside the observed span, time from episode onset
    until the first window flagged positive whose end lies within the episode
    (window_end is the earliest instant the result could exist)."""
    rows = []
    w = windows[windows[flag_col] == 1]
    for e in eps.itertuples():
        if e.start < t0 or e.end > t1:
            continue
        cand = w[(w.patient_id == e.patient_id) & (w.window_end > e.start) & (w.window_end <= e.end + pd.Timedelta(seconds=30))]
        if len(cand):
            rows.append({"scenario": e.scenario, "detected": 1,
                         "delay_s": (cand.window_end.min() - e.start).total_seconds()})
        else:
            rows.append({"scenario": e.scenario, "detected": 0, "delay_s": np.nan})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"episodes": 0}
    out = {"episodes": int(len(r)), "detected": int(r.detected.sum()),
           "detection_rate": float(r.detected.mean()),
           "median_delay_s": float(r.delay_s.median()), "mean_delay_s": float(r.delay_s.mean())}
    out["by_scenario"] = {k: {"episodes": int(len(g)), "detected": int(g.detected.sum()),
                              "median_delay_s": float(g.delay_s.median()) if g.detected.sum() else None}
                          for k, g in r.groupby("scenario")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    os.environ.setdefault("HADOOP_HOME", r"C:\hadoop-3.4.1")
    os.environ["PATH"] = os.path.join(os.environ["HADOOP_HOME"], "bin") + os.pathsep + os.environ["PATH"]
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    sys.path.insert(0, os.getcwd())

    from pyspark.sql import SparkSession
    import pyspark.sql.functions as F
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.functions import vector_to_array
    from ml.feature_pipeline import build_feature_pipeline, FEATURE_COLS

    spark = (SparkSession.builder.appName("paper-ml-eval").master("local[2]")
             .config("spark.driver.memory", "1536m").config("spark.sql.shuffle.partitions", "4")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    res = {}
    df = spark.read.parquet(os.path.join(args.run, "features"))
    df = df.withColumn("window_start", F.col("window.start")).withColumn("window_end", F.col("window.end"))
    df = df.cache()
    pdf_all = df.select("patient_id", "window_start", "window_end", "risk_label", "news_score", "hr_mean", "spo2_mean",
                        "rr_mean", "systolic_bp", "shock_index", "record_count", "null_count",
                        "ml_risk_score", "ml_risk_level", "prediction").toPandas()
    pdf_all["window_end"] = pd.to_datetime(pdf_all["window_end"]).dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC") \
        if pdf_all["window_end"].dt.tz is None else pdf_all["window_end"].dt.tz_convert("UTC")

    n = len(pdf_all)
    pos = int(pdf_all.risk_label.sum())
    res["dataset"] = {
        "windows": n, "patients": int(pdf_all.patient_id.nunique()), "positive_windows": pos,
        "negative_windows": n - pos, "positive_rate": pos / n,
        "imbalance_ratio_neg_per_pos": (n - pos) / max(1, pos),
        "windows_with_nulls": int((pdf_all.null_count > 0).sum()),
        "mean_records_per_window": float(pdf_all.record_count.mean()),
        "distinct_systolic_bp_values": int(pdf_all.systolic_bp.nunique()),
        "time_span_min": float((pdf_all.window_end.max() - pdf_all.window_end.min()).total_seconds() / 60),
    }
    test_mask = pdf_all.patient_id > "P0075"
    res["split"] = {"train_windows": int((~test_mask).sum()), "test_windows": int(test_mask.sum()),
                    "train_pos": int(pdf_all[~test_mask].risk_label.sum()),
                    "test_pos": int(pdf_all[test_mask].risk_label.sum())}

    # Rule-based baseline exactly as streaming/alert_rules.evaluate_clinical_alerts()
    rule = ((pdf_all.spo2_mean < 90) | (pdf_all.hr_mean > 120) | (pdf_all.hr_mean < 50) | (pdf_all.rr_mean > 25)
            | (pdf_all.systolic_bp < 90) | (pdf_all.shock_index >= 1.0) | (pdf_all.news_score >= 7)).astype(int)
    pdf_all["rule_alert"] = rule
    pdf_all["deployed_high"] = (pdf_all.ml_risk_score >= 0.70).astype(int)
    pdf_all["deployed_pred"] = pdf_all["prediction"].astype(int)

    def summarize(name, y, pred, score=None):
        m = binary_metrics(y, pred)
        if score is not None:
            m["roc_auc"], m["pr_auc"] = auc_scores(y, score)
        res.setdefault("models", {})[name] = m

    t = pdf_all[test_mask]
    summarize("rule_engine_test", t.risk_label, t.rule_alert, t.news_score)
    summarize("deployed_lr_p0.5_test", t.risk_label, t.deployed_pred, t.ml_risk_score)
    summarize("deployed_lr_high0.7_test", t.risk_label, t.deployed_high, t.ml_risk_score)
    summarize("rule_engine_all", pdf_all.risk_label, pdf_all.rule_alert, pdf_all.news_score)
    summarize("deployed_lr_p0.5_all", pdf_all.risk_label, pdf_all.deployed_pred, pdf_all.ml_risk_score)

    # ---- Retrain LR and RF exactly as ml/train.py, on the streamed features ----
    train_df = df.filter(F.col("patient_id") <= "P0075")
    test_df = df.filter(F.col("patient_id") > "P0075")
    pc = train_df.filter(F.col("risk_label") == 1).count()
    nc = train_df.filter(F.col("risk_label") == 0).count()
    tot = pc + nc
    w0, w1 = tot / (2.0 * nc), tot / (2.0 * pc)
    res["class_weights"] = {"w0": w0, "w1": w1}
    drop_cols = ["prediction", "ml_risk_score", "ml_risk_level"] + [c + "_imp" for c in FEATURE_COLS]
    train_w = train_df.drop(*[c for c in drop_cols if c in train_df.columns]) \
        .withColumn("class_weight", F.when(F.col("risk_label") == 1, F.lit(w1)).otherwise(F.lit(w0)))
    test_c = test_df.drop(*[c for c in drop_cols if c in test_df.columns])

    models = {
        "LogisticRegression": LogisticRegression(featuresCol="features", labelCol="risk_label",
                                                 weightCol="class_weight", maxIter=30),
        "RandomForest": RandomForestClassifier(featuresCol="features", labelCol="risk_label",
                                               weightCol="class_weight", numTrees=40, maxDepth=6, seed=42),
    }
    scores = t[["patient_id", "window_end", "risk_label", "news_score", "rule_alert", "ml_risk_score"]].copy()
    scores = scores.rename(columns={"ml_risk_score": "deployed_lr"})
    timing = {}
    importances = {}
    for name, est in models.items():
        t0 = time.perf_counter()
        model = Pipeline(stages=[build_feature_pipeline(), est]).fit(train_w)
        timing[name] = {"train_s": time.perf_counter() - t0}
        pred = (model.transform(test_c)
                .withColumn("p1", vector_to_array("probability")[1])
                .select("patient_id", F.col("window.end").alias("window_end"), "risk_label", "p1", "prediction")
                .toPandas())
        pred["window_end"] = pd.to_datetime(pred["window_end"]).dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC") \
            if pred["window_end"].dt.tz is None else pred["window_end"].dt.tz_convert("UTC")
        summarize(f"{name}_retrained_p0.5_test", pred.risk_label, pred.prediction)
        res["models"][f"{name}_retrained_p0.5_test"]["roc_auc"], res["models"][f"{name}_retrained_p0.5_test"]["pr_auc"] = \
            auc_scores(pred.risk_label, pred.p1)
        summarize(f"{name}_retrained_high0.7_test", pred.risk_label, (pred.p1 >= 0.7).astype(int), pred.p1)
        scores = scores.merge(pred[["patient_id", "window_end", "p1"]].rename(columns={"p1": name}),
                              on=["patient_id", "window_end"], how="left")
        # scoring time for one ward snapshot (100 rows) and for the whole test set
        snap = test_c.limit(100).cache(); snap.count()
        lat = []
        for _ in range(7):
            t0 = time.perf_counter(); model.transform(snap).select("probability").collect(); lat.append(time.perf_counter() - t0)
        timing[name]["score_100_rows_ms_median"] = float(np.median(lat[2:]) * 1000)
        stage = model.stages[-1]
        if name == "RandomForest":
            importances[name] = dict(zip(FEATURE_COLS, stage.featureImportances.toArray().tolist()))
        else:
            importances[name] = dict(zip(FEATURE_COLS, stage.coefficients.toArray().tolist()))

    # deployed model scoring time for comparison
    deployed = PipelineModel.load("ml/models/risk_pipeline_model")
    snap = test_c.limit(100).cache(); snap.count()
    lat = []
    for _ in range(7):
        t0 = time.perf_counter(); deployed.transform(snap).select("probability").collect(); lat.append(time.perf_counter() - t0)
    timing["deployed_LogisticRegression"] = {"score_100_rows_ms_median": float(np.median(lat[2:]) * 1000)}
    res["timing"] = timing
    res["deployed_lr_coefficients"] = dict(zip(FEATURE_COLS, deployed.stages[-1].coefficients.toArray().tolist()))

    # ---- Episode-level detection on test patients ----
    gt_path = os.path.join(args.run, "ground_truth", "ground_truth_labels.csv")
    eps = episodes_from_ground_truth(gt_path)
    eps_test = eps[eps.patient_id > "P0075"]
    t0w, t1w = scores.window_end.min(), scores.window_end.max()
    scores["LR_high"] = (scores["LogisticRegression"] >= 0.7).astype(int)
    scores["RF_high"] = (scores["RandomForest"] >= 0.7).astype(int)
    scores["LR_p05"] = (scores["LogisticRegression"] >= 0.5).astype(int)
    scores["RF_p05"] = (scores["RandomForest"] >= 0.5).astype(int)
    scores["deployed_high"] = (scores["deployed_lr"] >= 0.7).astype(int)
    res["episodes_total"] = {"all_patients": int(len(eps)), "test_patients": int(len(eps_test)),
                             "by_scenario_all": eps.scenario.value_counts().to_dict(),
                             "median_duration_s": float(eps.duration_s.median())}
    res["detection_test"] = {c: detection_stats(eps_test, scores, c, t0w, t1w)
                             for c in ["rule_alert", "deployed_high", "LR_p05", "RF_p05", "LR_high", "RF_high"]}

    scores.to_csv(os.path.join(args.out, "test_window_scores.csv"), index=False)
    pd.DataFrame(importances).to_csv(os.path.join(args.out, "feature_importance.csv"))
    pdf_all.to_csv(os.path.join(args.out, "streamed_feature_windows_summary.csv"), index=False)
    with open(os.path.join(args.out, "ml_metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(json.dumps(res, indent=2, default=str))
    spark.stop()


if __name__ == "__main__":
    main()
