"""Create report-only figures from existing experiment outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


METRICS_A = [
    ("Color rule", 0.694, 0.671, 1.000, 0.803),
    ("PatchCore", 0.754, 0.761, 0.884, 0.818),
    ("PatchCore-slot", 0.790, 0.781, 0.923, 0.846),
    ("DTM", 0.819, 0.778, 0.994, 0.873),
    ("Fusion", 0.819, 0.778, 0.994, 0.873),
    ("Cap-focus", 0.927, 0.920, 0.968, 0.943),
]

METRICS_B = [
    ("Color rule", 0.781, 0.405, 0.667, 0.504),
    ("PatchCore", 0.874, 0.608, 0.689, 0.646),
    ("PatchCore-slot", 0.907, 0.661, 0.911, 0.766),
    ("DTM", 0.844, 0.526, 0.667, 0.588),
    ("Fusion", 0.896, 0.707, 0.644, 0.674),
    ("Cap-focus", 0.914, 0.683, 0.911, 0.781),
]

ROIS = {
    "A": {
        "video": ROOT.parent / "data" / "video_A.mp4",
        "frame": 450,
        "rois": {
            "left": (638, 314, 448, 550),
            "middle": (1116, 259, 442, 619),
            "right": (1568, 276, 352, 559),
        },
    },
    "B": {
        "video": ROOT.parent / "data" / "video_B.mp4",
        "frame": 32410,
        "rois": {
            "left": (1037, 257, 268, 794),
            "middle": (1313, 272, 305, 785),
            "right": (1608, 264, 306, 806),
        },
    },
}


def savefig(name: str) -> Path:
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_roi_overview(video_name: str) -> None:
    info = ROIS[video_name]
    cap = cv2.VideoCapture(str(info["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(info["frame"]))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {info['frame']} from {info['video']}")

    colors = {"left": (70, 220, 255), "middle": (90, 255, 90), "right": (255, 140, 80)}
    scale = 0.72 if video_name == "A" else 0.82
    for slot, (x, y, w, h) in info["rois"].items():
        cx, cy = x + w / 2, y + h / 2
        draw_w, draw_h = w * scale, h * scale
        x = int(cx - draw_w / 2)
        y = int(cy - draw_h / 2)
        w = int(draw_w)
        h = int(draw_h)
        color = colors[slot]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 5)
        cv2.putText(frame, slot, (x, max(35, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

    cv2.putText(frame, f"Video {video_name} fixed ROI layout", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)
    out = FIG_DIR / f"{video_name}_roi_overview.png"
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError(f"cannot encode ROI overview for {video_name}")
    encoded.tofile(out)


def make_sample_distribution() -> None:
    labels = ["A", "B"]
    ok = [93, 224]
    ng = [155, 45]
    skip = [52, 31]
    x = np.arange(len(labels))
    width = 0.22
    plt.figure(figsize=(6.6, 4.2))
    plt.bar(x - width, ok, width, label="OK", color="#4C78A8")
    plt.bar(x, ng, width, label="NG", color="#E45756")
    plt.bar(x + width, skip, width, label="SKIP", color="#72B7B2")
    plt.xticks(x, labels)
    plt.ylabel("labeled samples")
    plt.title("Manual label distribution")
    plt.legend()
    for xs, vals in [(x - width, ok), (x, ng), (x + width, skip)]:
        for xi, v in zip(xs, vals):
            plt.text(xi, v + 3, str(v), ha="center", fontsize=9)
    savefig("sample_distribution.png")


def make_metric_comparison(video_name: str, metrics: list[tuple[str, float, float, float, float]]) -> None:
    names = [m[0] for m in metrics]
    acc = [m[1] for m in metrics]
    recall = [m[3] for m in metrics]
    f1 = [m[4] for m in metrics]
    x = np.arange(len(names))
    width = 0.24
    plt.figure(figsize=(9.2, 4.8))
    plt.bar(x - width, acc, width, label="Accuracy", color="#4C78A8")
    plt.bar(x, recall, width, label="Recall(NG)", color="#F58518")
    plt.bar(x + width, f1, width, label="F1(NG)", color="#54A24B")
    plt.ylim(0.35, 1.05)
    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylabel("score")
    plt.title(f"Video {video_name}: model metric comparison")
    plt.legend(ncol=3, loc="upper left")
    for xi, v in zip(x + width, f1):
        plt.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    savefig(f"{video_name}_metric_comparison.png")


def make_confusion_summary() -> None:
    summaries = []
    for name in ["A", "B"]:
        data = json.loads((ROOT / "outputs" / "scores" / f"{name}_cap_focus_summary.json").read_text(encoding="utf-8"))
        summaries.append((name, data["tp"], data["tn"], data["fp"], data["fn"]))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, (name, tp, tn, fp, fn) in zip(axes, summaries):
        mat = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(mat, cmap="Blues")
        ax.set_title(f"Video {name} cap-focus")
        ax.set_xticks([0, 1], ["Pred OK", "Pred NG"])
        ax.set_yticks([0, 1], ["True OK", "True NG"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13, color="#111")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig("cap_focus_confusion_matrices.png")


def f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def threshold_curve(rows: list[dict[str, str]], feature: str, direction: str) -> tuple[list[float], list[float]]:
    labeled = [r for r in rows if r.get("label", "").upper() in {"OK", "NG"}]
    values = [float(r[feature]) for r in labeled]
    labels = [r["label"].upper() for r in labeled]
    thresholds = np.linspace(min(values), max(values), 80)
    scores: list[float] = []
    for th in thresholds:
        preds = ["NG" if (v < th if direction == "lt" else v >= th) else "OK" for v in values]
        tp = sum(t == "NG" and p == "NG" for t, p in zip(labels, preds))
        fp = sum(t == "OK" and p == "NG" for t, p in zip(labels, preds))
        fn = sum(t == "NG" and p == "OK" for t, p in zip(labels, preds))
        scores.append(f1(tp, fp, fn))
    return list(thresholds), scores


def make_threshold_search_curve() -> None:
    a_rows = read_rows(ROOT / "outputs" / "scores" / "A_cap_focus_predictions.csv")
    b_rows = read_rows(ROOT / "outputs" / "scores" / "B_cap_focus_predictions.csv")
    a_left = [r for r in a_rows if r["slot"] == "middle"]
    b_left = [r for r in b_rows if r["slot"] == "left"]
    ax1_x, ax1_y = threshold_curve(a_left, "focus_edge", "lt")
    ax2_x, ax2_y = threshold_curve(b_left, "focus_s_mean", "ge")

    plt.figure(figsize=(7.6, 4.4))
    plt.plot(ax1_x, ax1_y, label="A middle: focus_edge", color="#4C78A8", linewidth=2)
    plt.plot(ax2_x, ax2_y, label="B left: focus_s_mean", color="#E45756", linewidth=2)
    plt.xlabel("threshold")
    plt.ylabel("F1(NG)")
    plt.title("Threshold search curve (no iterative training loss in PatchCore)")
    plt.grid(alpha=0.25)
    plt.legend()
    savefig("threshold_search_curve.png")


def make_all() -> None:
    make_roi_overview("A")
    make_roi_overview("B")
    make_sample_distribution()
    make_metric_comparison("A", METRICS_A)
    make_metric_comparison("B", METRICS_B)
    make_confusion_summary()
    make_threshold_search_curve()
    print(f"saved figures to {FIG_DIR}")


if __name__ == "__main__":
    make_all()
