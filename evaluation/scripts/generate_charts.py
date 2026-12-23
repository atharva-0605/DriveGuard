"""Generate confusion matrices and CPU performance charts from evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)


def generate_all_charts(metrics: dict[str, object], charts_dir: Path) -> list[str]:
    """Render confusion matrices and performance plots; returns created filenames."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    face = metrics["face_and_liveness"]
    cm_face = face["confusion_matrix"]
    genuine_scores = face.get("genuine_scores", [])
    imposter_scores = face.get("imposter_scores", [])
    threshold = float(face["cosine_threshold"])

    # 1. SFace Confusion Matrix + Cosine Similarity Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    mat = np.array([[cm_face["tp"], cm_face["fn"]], [cm_face["fp"], cm_face["tn"]]], dtype=int)
    ax1.imshow(mat, cmap="Blues", aspect="auto")
    ax1.set_xticks([0, 1], ["Predicted Enrolled", "Predicted Unknown"])
    ax1.set_yticks([0, 1], ["Actual Enrolled\n(n=140)", "Actual Unknown\n(n=200)"])
    ax1.set_title(
        f"SFace Verification Confusion Matrix (Thresh={threshold})\n"
        f"Acc={face['accuracy']*100:.2f}% | Prec={face['precision']*100:.2f}% | "
        f"Rec={face['recall']*100:.2f}% | F1={face['f1_score']*100:.2f}%",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    max_val = max(1, int(mat.max()))
    for r in range(2):
        for c in range(2):
            val = int(mat[r, c])
            txt_color = "#FFFFFF" if val > max_val * 0.5 else "#0F172A"
            label = ["TP", "FN", "FP", "TN"][r * 2 + c]
            ax1.text(
                c,
                r,
                f"{label}\n{val}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=txt_color,
            )

    if genuine_scores and imposter_scores:
        bins = np.linspace(0.05, 1.0, 26)
        ax2.hist(imposter_scores, bins=bins, alpha=0.72, color="#6366F1", label=f"Imposter Max (n={len(imposter_scores)})")
        ax2.hist(genuine_scores, bins=bins, alpha=0.75, color="#2563EB", label=f"Genuine (n={len(genuine_scores)})")
        ax2.axvline(threshold, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Threshold ({threshold})")
        ax2.set_xlabel("Cosine Similarity", fontsize=9.5, color="#334155")
        ax2.set_ylabel("Probe Count", fontsize=9.5, color="#334155")
        ax2.set_title(
            f"AT&T ORL Score Distribution (GAR={face['genuine_acceptance_rate']*100:.1f}%, "
            f"FAR={face['false_acceptance_rate']*100:.1f}%)",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
        _style_axes(ax2)

    plt.tight_layout(pad=1.6)
    p1 = charts_dir / "face_verification_eval.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created.append(p1.name)

    # 2. YOLO11n COCO128 Confusion Matrix & Summary Metrics
    obj = metrics["object_and_activity"]["yolo_coco128"]
    obj_all = metrics["object_and_activity"]["yolo_coco128_all_80_classes"]
    icm = obj["image_level_confusion_matrix"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    mat_obj = np.array([[icm["tp"], icm["fn"]], [icm["fp"], icm["tn"]]], dtype=int)
    ax1.imshow(mat_obj, cmap="Blues", aspect="auto")
    ax1.set_xticks([0, 1], ["Predicted Phone", "Predicted No Phone"])
    ax1.set_yticks([0, 1], ["Phone Scene\n(n=5)", "Non-Phone Scene\n(n=123)"])
    ax1.set_title(
        f"YOLO11n Image-Level Confusion Matrix (COCO128, conf={obj['confidence_threshold']})\n"
        f"Negative-Scene FP Rate = {obj['negative_image_false_positive_rate']*100:.2f}%",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    max_o = max(1, int(mat_obj.max()))
    for r in range(2):
        for c in range(2):
            val = int(mat_obj[r, c])
            txt_color = "#FFFFFF" if val > max_o * 0.5 else "#0F172A"
            label = ["TP", "FN", "FP", "TN"][r * 2 + c]
            ax1.text(
                c,
                r,
                f"{label}\n{val}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=txt_color,
            )

    metric_names = ["Precision", "Recall", "F1-Score", "mAP@50 / AP@50"]
    all_vals = [
        obj_all["precision"] * 100.0,
        obj_all["recall"] * 100.0,
        obj_all["f1_score"] * 100.0,
        obj_all["map_50"] * 100.0,
    ]
    phone_vals = [
        obj["precision"] * 100.0,
        obj["recall"] * 100.0,
        obj["f1_score"] * 100.0,
        obj["ap_50"] * 100.0,
    ]
    x = np.arange(len(metric_names))
    w = 0.35
    b1 = ax2.bar(
        x - w / 2,
        all_vals,
        width=w,
        color="#2563EB",
        label=f"All {obj_all['classes_present_in_gt']} COCO Classes ({obj_all['total_gt_boxes']} GT boxes)",
    )
    b2 = ax2.bar(
        x + w / 2,
        phone_vals,
        width=w,
        color="#94A3B8",
        label=f"Class 67 'cell phone' ({obj['ground_truth_phone_boxes']} GT boxes)",
    )
    ax2.set_xticks(x, metric_names)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Percentage (%)", fontsize=9.5, color="#334155")
    ax2.set_title(
        f"YOLO11n ONNX ({obj.get('input_size', 480)}x{obj.get('input_size', 480)} CPU) on COCO128\nAvg Inference = {obj['avg_inference_ms']} ms",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1E293B",
        )
    _style_axes(ax2)

    plt.tight_layout(pad=1.6)
    p2 = charts_dir / "yolo_detection_eval.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created.append(p2.name)

    # 3. Runtime Performance Breakdown & 60-Second Resource Timeline
    rt = metrics.get("runtime_benchmark_60s")
    if isinstance(rt, dict):
        lat = rt["latencies_ms"]
        series = rt["per_second_series"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)
        fig.patch.set_facecolor("#FFFFFF")

        yolo_sz = int(rt.get("target_rates", {}).get("yolo_input_size", obj.get("input_size", 480)))
        comp_labels = [
            "YuNet\n(AT&T)",
            "SFace\n(AT&T)",
            "MediaPipe\n478-pt",
            "Combined\nPipeline",
            f"YOLO11n\n({yolo_sz}px)",
            "Risk\nFusion",
            "Alert\nEngine",
        ]
        means = [
            float(face["avg_yunet_latency_ms"] or 0.0),
            float(face["avg_sface_latency_ms"] or 0.0),
            float(lat["mediapipe_landmarks"]["mean"] or 0.0),
            float(lat["combined_facial_pipeline"]["mean"] or 0.0),
            float(lat["yolo11n_onnx"]["mean"] or 0.0),
            float(lat["risk_engine"]["mean"] or 0.0),
            float(lat["alert_engine"]["mean"] or 0.0),
        ]
        p95s = [
            float(face.get("p95_yunet_latency_ms") or 0.0),
            float(face.get("p95_sface_latency_ms") or 0.0),
            float(lat["mediapipe_landmarks"]["p95"] or 0.0),
            float(lat["combined_facial_pipeline"]["p95"] or 0.0),
            float(lat["yolo11n_onnx"]["p95"] or 0.0),
            float(lat["risk_engine"]["p95"] or 0.0),
            float(lat["alert_engine"]["p95"] or 0.0),
        ]
        idx = np.arange(len(comp_labels))
        bw = 0.36
        bars_m = ax1.bar(idx - bw / 2, means, width=bw, color="#2563EB", label="Mean Latency (ms)")
        bars_p = ax1.bar(idx + bw / 2, p95s, width=bw, color="#6366F1", label="P95 Latency (ms)")
        ax1.set_xticks(idx, comp_labels, fontsize=8.0)
        ax1.set_ylabel("Latency (ms)", fontsize=9.5, color="#334155")
        ax1.set_title(
            "CPU Component Inference Latency (Intel Core i5-7200U)",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
        for bar in list(bars_m) + list(bars_p):
            h = bar.get_height()
            if h >= 1.0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.8,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#1E293B",
                )
        _style_axes(ax1)

        secs = [s["second"] for s in series]
        cpus = [s["cpu_total_pct"] for s in series]
        rams = [s["ram_rss_mb"] for s in series]
        l1 = ax2.plot(secs, cpus, color="#2563EB", linewidth=1.8, label="Process CPU (%)")
        ax2.set_xlabel("Elapsed Benchmark Time (s)", fontsize=9.5, color="#334155")
        ax2.set_ylabel("CPU Utilization (%)", fontsize=9.5, color="#2563EB")
        ax2.set_ylim(0, max(50.0, max(cpus, default=50.0) * 1.25))
        _style_axes(ax2)

        ax2_r = ax2.twinx()
        l2 = ax2_r.plot(secs, rams, color="#0EA5E9", linewidth=1.8, linestyle="--", label="Working Set RAM (MB)")
        ax2_r.set_ylabel("RAM RSS (MB)", fontsize=9.5, color="#0284C7")
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2_r.spines["right"].set_color("#CBD5E1")
        ax2_r.tick_params(colors="#0284C7", labelsize=9)
        ax2_r.set_ylim(0, max(350.0, max(rams, default=300.0) * 1.25))

        lines = l1 + l2
        labels = [line.get_label() for line in lines]
        ax2.legend(lines, labels, frameon=False, fontsize=8.5, loc="lower right")
        res_u = rt["resource_utilization"]
        ax2.set_title(
            f"60s Sustained CPU Run ({rt['achieved_rates']['avg_combined_hz']} Hz Facial, "
            f"{rt['achieved_rates']['avg_yolo_hz']} Hz YOLO)\n"
            f"Mean CPU={res_u['cpu_total_pct_mean']}% | Peak RAM={res_u['ram_peak_mb']} MB",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )

        plt.tight_layout(pad=1.6)
        p3 = charts_dir / "runtime_performance_60s.png"
        fig.savefig(p3, dpi=160)
        plt.close(fig)
        created.append(p3.name)

    # 4. Phone Detection Improvement Comparison (320px Baseline vs 480px Final)
    dp = metrics.get("object_and_activity", {}).get("driver_phone_benchmark", {})
    if isinstance(dp, dict) and dp.get("available"):
        comp = dp["held_out_eval_comparison"]
        base_m = comp["baseline"]
        fin_m = comp["final"]
        sweep = dp["tuning_split"]["sweep"]
        sweep_at_035 = [r for r in sweep if abs(float(r["confidence_threshold"]) - 0.35) < 1e-6]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=160)
        fig.patch.set_facecolor("#FFFFFF")

        metric_labels = ["Precision", "Recall", "F1-Score", "AP@50", "Neg FPR"]
        base_vals = [
            base_m["precision"] * 100.0,
            base_m["recall"] * 100.0,
            base_m["f1_score"] * 100.0,
            base_m["ap_50"] * 100.0,
            base_m["negative_fpr"] * 100.0,
        ]
        fin_vals = [
            fin_m["precision"] * 100.0,
            fin_m["recall"] * 100.0,
            fin_m["f1_score"] * 100.0,
            fin_m["ap_50"] * 100.0,
            fin_m["negative_fpr"] * 100.0,
        ]
        x = np.arange(len(metric_labels))
        bw = 0.35
        b1 = ax1.bar(
            x - bw / 2,
            base_vals,
            width=bw,
            color="#94A3B8",
            label=f"Baseline ({base_m['input_size']}px, conf={base_m['confidence_threshold']})",
        )
        b2 = ax1.bar(
            x + bw / 2,
            fin_vals,
            width=bw,
            color="#2563EB",
            label=f"Final ({fin_m['input_size']}px, conf={fin_m['confidence_threshold']})",
        )
        ax1.set_xticks(x, metric_labels)
        ax1.set_ylim(0, 115)
        ax1.set_ylabel("Percentage (%)", fontsize=9.5, color="#334155")
        ax1.set_title(
            "Held-Out Real Phone Benchmark (6 Pos / 8 Boxes + 21 Neg)\n"
            f"Recall: {base_m['recall']*100:.1f}% -> {fin_m['recall']*100:.1f}% | "
            f"F1: {base_m['f1_score']*100:.1f}% -> {fin_m['f1_score']*100:.1f}%",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1E293B",
            )
        _style_axes(ax1)

        if sweep_at_035:
            sizes = [f"{int(r['input_size'])}px" for r in sweep_at_035]
            lats = [float(r["avg_inference_ms"]) for r in sweep_at_035]
            f1s = [float(r["f1_score"]) * 100.0 for r in sweep_at_035]
            x2 = np.arange(len(sizes))
            bars_l = ax2.bar(x2 - 0.18, lats, width=0.35, color="#6366F1", label="Avg CPU Latency (ms)")
            ax2.set_xticks(x2, sizes)
            ax2.set_ylabel("CPU Inference Latency (ms)", fontsize=9.5, color="#4F46E5")
            ax2.set_ylim(0, max(180.0, max(lats) * 1.25))
            _style_axes(ax2)

            ax2_r = ax2.twinx()
            l_f1 = ax2_r.plot(x2 + 0.18, f1s, marker="o", linewidth=2.0, color="#2563EB", label="Tuning Split F1 (%)")
            ax2_r.set_ylabel("Tuning Split F1-Score (%)", fontsize=9.5, color="#2563EB")
            ax2_r.set_ylim(0, 110)
            ax2_r.spines["top"].set_visible(False)
            ax2_r.spines["left"].set_visible(False)
            ax2_r.spines["right"].set_color("#CBD5E1")
            ax2_r.tick_params(colors="#2563EB", labelsize=9)

            for bar in bars_l:
                h = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 2.5,
                    f"{h:.1f} ms",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#1E293B",
                )
            lines = [bars_l] + l_f1
            labels = ["Avg CPU Latency (ms)", "Tuning Split F1 (%)"]
            ax2.legend(lines, labels, frameon=False, fontsize=8.3, loc="upper left")
            ax2.set_title(
                "Tuning Resolution Trade-Off (conf=0.35)\n480px Selected: Real-Time CPU Headroom + Zero Tuning FP",
                fontsize=9.8,
                fontweight="bold",
                color="#0F172A",
                pad=10,
            )

        plt.tight_layout(pad=1.6)
        p4 = charts_dir / "phone_improvement_comparison.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        created.append(p4.name)

    return created
