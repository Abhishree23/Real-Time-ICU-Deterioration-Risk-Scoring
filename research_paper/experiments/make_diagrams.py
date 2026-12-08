"""
Draws the three architecture diagrams of the paper (original artwork, matplotlib).
Every element corresponds to code in the repository; dashed elements exist in the
code base but are not wired into the streaming path (see paper, Sec. III).

Coordinates are in hundredths of an inch, so font sizes map directly to space.
Usage: python make_diagrams.py <figures_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans"})

INK, MUTED = "#1f1f1e", "#52514e"
C_GEN = ("#eaf2fc", "#2a78d6")   # generator (blue)
C_KAF = ("#fdefe8", "#eb6834")   # Kafka (orange)
C_SPK = ("#e7f7f0", "#1a9e6e")   # Spark (aqua)
C_ML = ("#f0eefc", "#6250d6")    # ML (violet)
C_OUT = ("#f4f4f2", "#6b6a66")   # sinks (neutral)

PT = 100 / 72.0                  # units per point
T_SIZE, B_SIZE = 6.6, 5.7


def canvas(w_in, h_in):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_in * 100); ax.set_ylim(0, h_in * 100); ax.axis("off")
    return fig, ax


def box_h(lines, tsize=T_SIZE, bsize=B_SIZE):
    return 5 + tsize * 1.25 * PT + len(lines) * bsize * 1.22 * PT + 4


def box(ax, x, ytop, w, title, lines=(), col=C_OUT, dashed=False, h=None, tsize=T_SIZE, bsize=B_SIZE, bold=True):
    hh = h if h is not None else box_h(lines, tsize, bsize)
    fc, ec = col
    ax.add_patch(FancyBboxPatch((x, ytop - hh), w, hh, boxstyle="round,pad=0,rounding_size=4",
                                fc=fc, ec=ec, lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    y = ytop - 4
    ax.text(x + w / 2, y, title, ha="center", va="top", fontsize=tsize, color=INK, fontweight="bold" if bold else "normal")
    y -= tsize * 1.25 * PT
    for ln in lines:
        ax.text(x + w / 2, y, ln, ha="center", va="top", fontsize=bsize, color=MUTED)
        y -= bsize * 1.22 * PT
    return {"x": x, "y": ytop - hh, "w": w, "h": hh, "t": ytop, "b": ytop - hh,
            "l": x, "r": x + w, "cx": x + w / 2, "cy": ytop - hh / 2}


def arrow(ax, p, q, label=None, dashed=False, color=INK, lpos=0.5, loff=(0, 2), lsize=5.3, ha="center", va="bottom", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=0.75, color=color,
                                 ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text(p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1], label,
                ha=ha, va=va, fontsize=lsize, color=MUTED)


def elbow(ax, pts, dashed=False, color=INK):
    """Orthogonal connector through the given points, arrow on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.75, ls=(0, (3, 2)) if dashed else "-", solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], dashed=dashed, color=color)


def group(ax, x, y, w, h, label, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc="none", ec=col[1], lw=0.6))
    ax.text(x + 5, y + h - 3.5, label, ha="left", va="top", fontsize=6.4, color=col[1], fontweight="bold")


# ---------------------------------------------------------------- Fig. 1
def fig_pipeline(path):
    fig, ax = canvas(7.16, 3.02)
    TOP = 290
    # 1 Simulator
    gx, gw = 4, 150
    group(ax, gx, 88, gw, TOP - 88 + 8, "① ICU ward simulator (Python)", C_GEN)
    bx, bw = gx + 7, gw - 14
    b1 = box(ax, bx, TOP - 14, bw, "Patient state engine", ["N patients, one tick per second", "AR(1) around baseline, φ = 0.85"], C_GEN)
    b2 = box(ax, bx, b1["b"] - 8, bw, "Deterioration scenarios", ["hypoxia, tachycardia,", "hypotension, sepsis-like"], C_GEN)
    b3 = box(ax, bx, b2["b"] - 8, bw, "Artifact injector", ["1 % missing values, 0.5 % spikes"], C_GEN)
    b4 = box(ax, bx, b3["b"] - 8, bw, "Kafka producer", ["JSON, key = patient_id", "acks = 1, linger 10 ms"], C_GEN)
    for a, b in [(b1, b2), (b2, b3), (b3, b4)]:
        arrow(ax, (a["cx"], a["b"]), (b["cx"], b["t"]))

    # 2 Kafka
    kx, kw = 178, 140
    group(ax, kx, 88, kw, TOP - 88 + 8, "② Apache Kafka 4.3 (KRaft)", C_KAF)
    k1 = box(ax, kx + 7, TOP - 14, kw - 14, "vitals-telemetry", ["6 partitions, 1 h retention", "HR, SpO₂, RR at 1 Hz"], C_KAF)
    k2 = box(ax, kx + 7, k1["b"] - 14, kw - 14, "vitals-bp-events", ["2 partitions", "SBP, DBP, MAP every 1–5 min"], C_KAF, dashed=True)
    k3 = box(ax, kx + 7, k2["b"] - 14, kw - 14, "vitals-alerts", ["2 partitions, 6 h retention"], C_KAF)
    elbow(ax, [(b4["r"], b4["cy"] + 4), (bx + bw + 13, b4["cy"] + 4), (bx + bw + 13, k1["cy"]), (k1["l"], k1["cy"])])
    arrow(ax, (bx + bw + 13, k2["cy"]), (k2["l"], k2["cy"]))
    ax.plot([bx + bw + 13], [k2["cy"]], marker="o", ms=2, color=INK)

    # 3 Spark
    sx, sw = 342, 236
    group(ax, sx, 88, sw, TOP - 88 + 8, "③ Spark Structured Streaming 3.5.3, local[2]", C_SPK)
    cw = (sw - 21) / 2
    s1 = box(ax, sx + 7, TOP - 14, cw, "Kafka source", ["JSON with fixed schema", "≤ 2000 offsets / trigger"], C_SPK)
    s2 = box(ax, sx + 14 + cw, TOP - 14, cw, "Event time", ["watermark of 15 s", "range filter (artifacts)"], C_SPK)
    s3 = box(ax, sx + 7, s1["b"] - 10, cw, "Sliding windows", ["30 s window, 10 s slide", "mean, std, min, max", "closed-form OLS slope"], C_SPK)
    s4 = box(ax, sx + 14 + cw, s1["b"] - 10, cw, "Clinical indices", ["NEWS-style score", "shock index, SpO₂/RR", "BP from fixed defaults"], C_SPK)
    s5 = box(ax, sx + 7, s3["b"] - 10, sw - 14, "Online scoring and rules", ["PipelineModel: Imputer → Assembler → Scaler → LR",
                                                                         "risk tiers LOW / MEDIUM / HIGH",
                                                                         "threshold rules → alert type, severity"], C_ML)
    arrow(ax, (k1["r"], k1["cy"]), (s1["l"], k1["cy"]), "read", loff=(0, 1.5))
    arrow(ax, (k2["r"], k2["cy"]), (s3["l"], k2["cy"]), "not read", dashed=True, color=MUTED, loff=(0, 1.5))
    arrow(ax, (s1["r"], s1["cy"]), (s2["l"], s1["cy"]))
    elbow(ax, [(s2["cx"], s2["b"]), (s2["cx"], s2["b"] - 5), (s3["cx"], s2["b"] - 5), (s3["cx"], s3["t"])])
    arrow(ax, (s3["r"], s3["cy"]), (s4["l"], s4["cy"]))
    elbow(ax, [(s4["cx"], s4["b"]), (s4["cx"], s5["t"])])
    ax.text(sx + sw / 2, 91.5, "three queries, processingTime trigger (5 s default)", ha="center", va="bottom", fontsize=5.3, color=MUTED, style="italic")

    # 4 Sinks
    ox, ow = 602, 110
    group(ax, ox, 88, ow, TOP - 88 + 8, "④ Sinks and UI", C_OUT)
    o1 = box(ax, ox + 7, TOP - 14, ow - 14, "Parquet lake", ["append mode", "partitioned by date"], C_OUT)
    o2 = box(ax, ox + 7, o1["b"] - 10, ow - 14, "Streamlit UI", ["ward grid, drill-down", "polls Parquet (3 s)"], C_OUT)
    o3 = box(ax, ox + 7, o2["b"] - 10, ow - 14, "Console sink", ["update mode (debug)"], C_OUT)
    elbow(ax, [(s5["r"], s5["cy"] + 6), (s5["r"] + 12, s5["cy"] + 6), (s5["r"] + 12, o1["cy"]), (o1["l"], o1["cy"])])
    arrow(ax, (s5["r"], s5["cy"] - 6), (o3["l"], s5["cy"] - 6) if abs(o3["cy"] - (s5["cy"] - 6)) < 12 else (o3["l"], o3["cy"]))
    arrow(ax, (o1["cx"], o1["b"]), (o2["cx"], o2["t"]))
    ya = min(k3["cy"], s5["t"] - 6)
    elbow(ax, [(s5["l"], ya), (k3["r"] + 6, ya), (k3["r"] + 6, k3["cy"]), (k3["r"], k3["cy"])] if abs(ya - k3["cy"]) > 1 else [(s5["l"], ya), (k3["r"], ya)])
    ax.text((s5["l"] + k3["r"]) / 2, ya + 1.5, "alerts", ha="center", va="bottom", fontsize=5.3, color=MUTED)

    # Offline lane
    ly, lh = 5, 68
    group(ax, 4, ly, 708, lh, "Offline: ground truth and model training (ml/train.py, batch PySpark)", C_ML)
    yt = ly + lh - 18
    w5 = 128
    xs = [11, 151 + 26, 151 + 26 + w5 + 22, 151 + 26 + 2 * (w5 + 22), 151 + 26 + 3 * (w5 + 22)]
    l0 = box(ax, xs[0], yt, 140, "Ground-truth log", ["risk label, scenario, phase", "per patient and tick (CSV)"], C_OUT)
    l1 = box(ax, xs[1], yt, w5, "Training table", ["windowed features + label", "(feature lake or fallback)"], C_ML)
    l2 = box(ax, xs[2], yt, w5, "Patient-wise split", ["P0001–P0075 train", "P0076–P0100 test"], C_ML)
    l3 = box(ax, xs[3], yt, w5, "LR and RF", ["inverse-frequency weights", "chosen by PR-AUC"], C_ML)
    l4 = box(ax, xs[4], yt, 712 - 7 - xs[4], "Saved model", ["PipelineModel files,", "loaded at start-up"], C_ML)
    for a, b in [(l0, l1), (l1, l2), (l2, l3), (l3, l4)]:
        arrow(ax, (a["r"], a["cy"]), (b["l"], b["cy"]))
    arrow(ax, (b1["l"] - 3, b1["cy"]), (b1["l"] - 3, l0["t"]), color=MUTED, dashed=True)
    arrow(ax, (l4["cx"], l4["t"]), (l4["cx"], 88 - 1), "model", dashed=True, color=C_ML[1], loff=(3, 0), ha="left", va="center")
    ax.annotate("", xy=(s5["cx"] + 70, s5["b"]), xytext=(l4["cx"], 88 - 1),
                arrowprops=dict(arrowstyle="-|>", color=C_ML[1], lw=0.75, ls=(0, (3, 2)), mutation_scale=6.5, shrinkA=0, shrinkB=0))
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---------------------------------------------------------------- Fig. 2
def fig_streaming(path):
    fig, ax = canvas(3.5, 2.47)
    ax.set_ylim(68, 315)
    ax.text(58, 309, "vitals-telemetry", ha="center", va="top", fontsize=6.6, color=C_KAF[1], fontweight="bold")
    parts = []
    for i in range(6):
        parts.append(box(ax, 8, 296 - i * 23, 100, f"partition {i}", (), C_KAF, h=18, tsize=5.8, bold=False))
    ax.text(58, parts[-1]["b"] - 4, "key hash → per-patient", ha="center", va="top", fontsize=5.3, color=MUTED)
    ax.text(58, parts[-1]["b"] - 12, "ordering preserved", ha="center", va="top", fontsize=5.3, color=MUTED)
    rx, rw = 128, 214
    m1 = box(ax, rx, 304, rw, "Micro-batch planning", ["offset range per trigger (≤ 2000 records)", "offsets logged to WAL before execution"], C_SPK)
    m2 = box(ax, rx, m1["b"] - 9, rw, "Stateful window aggregation", ["groupBy(patient_id, window(30 s, 10 s))",
                                                                   "state store in 8 shuffle partitions",
                                                                   "watermark = max(event_time) − 15 s"], C_SPK)
    m3 = box(ax, rx, m2["b"] - 9, rw, "Stateless enrichment and scoring", ["NEWS, shock index as Catalyst expressions",
                                                                         "PipelineModel.transform() on each window"], C_ML)
    for p in parts:
        arrow(ax, (p["r"], p["cy"]), (rx, m1["cy"]), color=C_KAF[1])
    arrow(ax, (m1["cx"], m1["b"]), (m2["cx"], m2["t"]))
    arrow(ax, (m2["cx"], m2["b"]), (m3["cx"], m3["t"]))
    ax.text(rx + rw / 2, m3["b"] - 3, "a window is emitted once, after the watermark passes its end", ha="center", va="top", fontsize=5.2, color=MUTED, style="italic")
    qs = [("Query A", "console, update"), ("Query B", "Parquet, append"), ("Query C", "Kafka alerts, append")]
    qw = (350 - 16 - 2 * 6) / 3
    yq = m3["b"] - 20
    for i, (qn, s) in enumerate(qs):
        x = 8 + i * (qw + 6)
        b = box(ax, x, yq, qw, qn, [s], C_OUT, tsize=6.2, bsize=5.4)
        arrow(ax, (m3["cx"], m3["b"] - 12), (b["cx"], b["t"]), color=MUTED)
    yb = b["b"] - 5
    for i, t in enumerate(["Each query keeps its own checkpoint, offsets and window state,",
                           "so Kafka is read and the windows are computed three times.",
                           "If a batch runs longer than the trigger T, the next batch starts late."]):
        ax.text(175, yb - i * 8.8, t, ha="center", va="top", fontsize=5.4, color=INK if i == 2 else MUTED)
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---------------------------------------------------------------- Fig. 3
def fig_ml(path):
    fig, ax = canvas(3.5, 3.30)
    ax.text(87, 326, "Offline (batch job)", ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_ML[1])
    ax.text(263, 326, "Online (each micro-batch)", ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_SPK[1])
    ax.plot([175, 175], [4, 316], color="#c3c2b7", lw=0.6, ls=(0, (2, 2)))
    L = [("Windowed feature table", ["18 numeric features + window label"]),
         ("Patient-wise split", ["75 train / 25 test patients"]),
         ("Inverse-frequency weights", [r"$w_c = n\,/\,(2\,n_c)$"]),
         ("Feature pipeline", ["median Imputer, VectorAssembler,", "StandardScaler"]),
         ("Fit LR and RF", ["ROC-AUC, PR-AUC, F1 on test"]),
         ("Persist best model", ["PipelineModel, chosen by PR-AUC"])]
    R = [("Kafka micro-batch", ["telemetry rows, 1 Hz per patient"]),
         ("Window features", ["same 18 columns (Spark SQL)"]),
         ("Model loaded once", ["PipelineModel.load() at start-up"]),
         ("transform()", ["reuses fitted medians and scales"]),
         ("Risk tiers", ["p < 0.30 LOW, p < 0.70 MEDIUM,", "otherwise HIGH"]),
         ("Outputs", ["Parquet lake → dashboard;", "rule alerts → Kafka"])]
    H = max(box_h(["a", "b"]), 30)
    gap = 11
    y = 314
    left, right = [], []
    for i in range(6):
        left.append(box(ax, 8, y, 158, L[i][0], L[i][1], C_ML, h=H))
        right.append(box(ax, 184, y, 158, R[i][0], R[i][1], C_ML if i == 3 else C_SPK, h=H))
        if i:
            arrow(ax, (left[i - 1]["cx"], left[i - 1]["b"]), (left[i]["cx"], left[i]["t"]))
            arrow(ax, (right[i - 1]["cx"], right[i - 1]["b"]), (right[i]["cx"], right[i]["t"]))
        y -= H + gap
    a, b = left[5], right[2]
    elbow(ax, [(a["r"], a["cy"]), (175, a["cy"]), (175, b["cy"]), (b["l"], b["cy"])], dashed=True, color=C_ML[1])
    ax.text(172, (a["cy"] + b["cy"]) / 2, "model files", ha="center", va="center", rotation=90, fontsize=5.0, color=C_ML[1], bbox=dict(fc="white", ec="none", pad=0.6))
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig_pipeline(os.path.join(out, "fig1_system_architecture.png"))
    fig_streaming(os.path.join(out, "fig2_kafka_spark_streaming.png"))
    fig_ml(os.path.join(out, "fig3_ml_workflow.png"))
    print("ok")
