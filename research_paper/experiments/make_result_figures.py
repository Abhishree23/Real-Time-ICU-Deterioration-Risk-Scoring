"""
Result figures for the paper, drawn only from files produced by
analyze_streaming.py and ml_evaluation.py.
Usage: python make_result_figures.py <results_dir> <figures_dir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, MUTED, GRID = "#1f1f1e", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.2,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_trigger(summ, out):
    d = summ[(summ.patients == 100) & (summ.name.str.startswith(("trig_", "main_")))].sort_values("trigger_s")
    T = d.trigger_s.values
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75))
    a.plot(T, d.e2e_parquet_s_p50, "-o", color=S1, label="median")
    a.fill_between(T, d.e2e_parquet_s_min, d.e2e_parquet_s_p95, color=S1, alpha=0.15, lw=0, label="min to p95")
    a.set_xlabel("trigger interval T (s)"); a.set_ylabel("event-to-Parquet latency (s)")
    a.set_title("(a) end-to-end latency", loc="left")
    a.set_xticks(T); a.set_ylim(0, 72); a.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4); clean(a)
    b.plot(T, d.parquet_interval_s_mean, "-o", color=S2, label="actual batch interval")
    b.plot(T, d.parquet_trigger_ms_mean / 1000, "-s", color=S3, label="batch execution time")
    lim = max(T.max(), np.nanmax(d.parquet_interval_s_mean)) * 1.08
    ylim = lim * 1.55
    b.plot([0, lim], [0, lim], color=MUTED, lw=0.8, ls=(0, (3, 2)), label="interval = T")
    b.set_xlabel("trigger interval T (s)"); b.set_ylabel("seconds")
    b.set_title("(b) Parquet query batches", loc="left")
    b.set_xticks(T); b.set_xlim(0, lim); b.set_ylim(0, ylim); b.legend(loc="upper left", handlelength=1.4); clean(b)
    fig.tight_layout(w_pad=1.2)
    save(fig, os.path.join(out, "fig4_latency_vs_trigger.png"))


def fig_load(summ, out):
    d = summ[(summ.trigger_s == 5) & (summ.name.str.startswith(("load_", "main_")))].sort_values("patients")
    N = d.patients.values
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75))
    a.plot(N, d.producer_msgs_per_s, "-o", color=S1, label="produced to Kafka")
    a.plot(N, d.parquet_rows_per_s, "-s", color=S2, label="consumed by Spark")
    a.set_xlabel("patients N"); a.set_ylabel("records per second")
    a.set_title("(a) ingestion vs. processing", loc="left"); a.set_xticks(N); a.set_ylim(0, 470)
    a.tick_params(axis="x", labelrotation=0); a.legend(loc="upper left"); clean(a)
    b.plot(N, d.parquet_trigger_ms_mean / 1000, "-s", color=S3, label="batch execution time")
    b.plot(N, d.e2e_parquet_s_p50, "-o", color=S1, label="median latency")
    b.set_xlabel("patients N"); b.set_ylabel("seconds"); b.set_xticks(N)
    b.set_title("(b) time per batch, latency", loc="left"); b.set_ylim(0, 175); b.legend(loc="upper left", handlelength=1.4); clean(b)
    for ax in (a, b):
        ax.set_xscale("log", base=2); ax.set_xticks(N); ax.set_xticklabels([str(n) for n in N]); ax.minorticks_off()
    fig.tight_layout(w_pad=1.2)
    save(fig, os.path.join(out, "fig5_load_scaling.png"))


def fig_confusion(ml, out):
    M = ml["models"]
    sel = [("rule_engine_test", "Rule engine"), ("deployed_lr_p0.5_test", "Shipped LR"),
           ("LogisticRegression_retrained_p0.5_test", "Retrained LR"), ("RandomForest_retrained_p0.5_test", "Retrained RF")]
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.15))
    for ax, (k, title) in zip(axes, sel):
        m = M[k]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
        rown = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=6.3,
                        color="white" if rown[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["0", "1"]); ax.set_yticklabels(["0", "1"])
        ax.set_title(title, fontsize=6.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, labelsize=6)
    axes[0].set_ylabel("true", fontsize=6.5)
    for ax in axes:
        ax.set_xlabel("predicted", fontsize=6.5)
    fig.tight_layout(w_pad=0.4)
    save(fig, os.path.join(out, "fig6_confusion_matrices.png"))


def curves(y, s):
    o = np.argsort(-s, kind="mergesort"); y = y[o]; s = s[o]
    idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[idx]; fp = idx + 1 - tp
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.r_[0, tp / P]; fpr = np.r_[0, fp / N]
    prec = np.r_[1, tp / (tp + fp)]; rec = np.r_[0, tp / P]
    return fpr, tpr, rec, prec


def fig_roc_pr(res_dir, ml, out):
    sc = pd.read_csv(os.path.join(res_dir, "test_window_scores.csv"))
    y = sc.risk_label.values.astype(int)
    M = ml["models"]
    series = [("news_score", "NEWS", S4, "rule_engine_test"),
              ("deployed_lr", "Shipped LR", S3, "deployed_lr_p0.5_test"),
              ("LogisticRegression", "Retr. LR", S1, "LogisticRegression_retrained_p0.5_test"),
              ("RandomForest", "Retr. RF", S2, "RandomForest_retrained_p0.5_test")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.05))
    handles, labels = [], []
    for col, lab, c, k in series:
        s = sc[col].values.astype(float)
        fpr, tpr, rec, prec = curves(y, s)
        h, = a.plot(fpr, tpr, color=c, lw=1.2)
        b.step(rec, prec, where="post", color=c, lw=1.2)
        handles.append(h)
        labels.append(f"{lab}: ROC-AUC {M[k]['roc_auc']:.3f}, PR-AUC {M[k]['pr_auc']:.3f}")
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)))
    b.axhline(y.mean(), color=MUTED, lw=0.7, ls=(0, (3, 2)))
    a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate"); a.set_title("(a) ROC", loc="left")
    b.set_xlabel("recall"); b.set_ylabel("precision"); b.set_title("(b) precision–recall", loc="left")
    for ax in (a, b):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); clean(ax)
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=5.3, handlelength=1.4,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.17, 1, 1))
    save(fig, os.path.join(out, "fig7_roc_pr_curves.png"))


def fig_resources(summ, out):
    d = summ[summ.name == "main_n100_t5"].iloc[0]
    comps = [("spark_jvm", "Spark JVM"), ("kafka_jvm", "Kafka JVM"), ("producer_py", "Producer"), ("pyspark_driver_py", "PySpark driver")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.5))
    y = np.arange(len(comps))
    a.barh(y, [d[f"cpu_{c}_mean"] for c, _ in comps], color=S1, height=0.55)
    a.set_yticks(y); a.set_yticklabels([l for _, l in comps]); a.invert_yaxis()
    a.set_xlabel("CPU (% of one core)"); a.set_title("(a) mean CPU", loc="left"); clean(a)
    b.barh(y, [d[f"rss_{c}_mean_mb"] for c, _ in comps], color=S2, height=0.55)
    b.set_yticks(y); b.set_yticklabels([]); b.invert_yaxis()
    b.set_xlabel("resident memory (MB)"); b.set_title("(b) mean RSS", loc="left"); clean(b)
    for ax, key in ((a, "cpu"), (b, "rss")):
        for i, (c, _) in enumerate(comps):
            v = d[f"{key}_{c}_mean" if key == "cpu" else f"rss_{c}_mean_mb"]
            ax.text(v, i, f" {v:.0f}", va="center", ha="left", fontsize=6, color=INK)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
    fig.tight_layout(w_pad=0.6)
    save(fig, os.path.join(out, "fig8_resource_utilisation.png"))


def fig_importance(res_dir, out):
    fi = pd.read_csv(os.path.join(res_dir, "feature_importance.csv"), index_col=0)
    r = fi["RandomForest"].sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.barh(range(len(r)), r.values, color=S2, height=0.6)
    ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index)
    ax.set_xlabel("Gini importance (RF)"); clean(ax)
    save(fig, os.path.join(out, "fig9_rf_feature_importance.png"))


def fig_example(res_dir, out):
    sc = pd.read_csv(os.path.join(res_dir, "test_window_scores.csv"), parse_dates=["window_end"])
    pid = sc.groupby("patient_id").risk_label.sum().sort_values(ascending=False).index[0]
    p = sc[sc.patient_id == pid].sort_values("window_end")
    t = (p.window_end - p.window_end.min()).dt.total_seconds() / 60
    fig, ax = plt.subplots(figsize=(3.5, 1.5))
    ax.fill_between(t, 0, p.risk_label, step="mid", color="#c3c2b7", alpha=0.5, lw=0, label="ground-truth deterioration")
    ax.plot(t, p.RandomForest, color=S2, lw=1.1, label="RF probability")
    ax.plot(t, p.LogisticRegression, color=S1, lw=1.1, label="LR probability")
    ax.axhline(0.7, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("time (min)"); ax.set_ylabel("P(deterioration)"); ax.set_ylim(0, 1.05)
    ax.set_title(f"test patient {pid}", loc="left"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=5.6, ncol=3); clean(ax)
    save(fig, os.path.join(out, "fig10_example_patient_trace.png"))


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    summ = pd.read_csv(os.path.join(res, "streaming_summary.csv"))
    fig_trigger(summ, out)
    fig_load(summ, out)
    fig_resources(summ, out)
    mlp = os.path.join(res, "ml_metrics.json")
    if os.path.exists(mlp):
        ml = json.load(open(mlp))
        fig_confusion(ml, out)
        fig_roc_pr(res, ml, out)
        fig_importance(res, out)
        fig_example(res, out)
    print("ok")
