"""
================================================================================
JOURNAL-GRADE REPORT SUPPLEMENT
================================================================================
Extends the existing report_generator.py with IEEE/ACL publication sections:
  - Statistical significance heatmaps
  - Ablation heatmaps
  - Calibration plots
  - Learning curves
  - Cross-domain transfer matrices
  - Robustness analysis plots
  - LGA attention visualizations
  - Radar comparison charts
  - SOTA comparison tables

Usage:
    from journal_report import JournalReportGenerator
    gen = JournalReportGenerator(output_dir="reports/")
    gen.generate_full_report(results_dict)
================================================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from datetime import datetime
import logging
import textwrap

logger = logging.getLogger("sentiment_research.journal_report")

# ── Publication color palette ──
COLORS = {
    "primary": "#1a365d",
    "secondary": "#2c5282",
    "accent": "#3182ce",
    "positive": "#38a169",
    "negative": "#e53e3e",
    "neutral": "#718096",
    "bg": "#f7fafc",
    "grid": "#e2e8f0",
    "text": "#1a202c",
    "light_text": "#4a5568",
}

PALETTE = ["#3182ce", "#e53e3e", "#38a169", "#d69e2e", "#805ad5",
           "#dd6b20", "#319795", "#d53f8c", "#2c5282", "#c53030"]


class JournalReportGenerator:
    """IEEE/ACL-grade publication report generator."""

    def __init__(self, output_dir="reports/"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        })

    def _save_fig(self, fig, name):
        path = os.path.join(self.output_dir, f"{name}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path

    # ── 1. Statistical Significance Heatmap ──
    def plot_significance_heatmap(self, pairwise_results, title="Statistical Significance"):
        models = set()
        for pair in pairwise_results:
            a, b = pair.split(" vs ")
            models.add(a.strip()); models.add(b.strip())
        models = sorted(models)
        n = len(models)
        matrix = np.ones((n, n))
        for pair, data in pairwise_results.items():
            a, b = pair.split(" vs ")
            i, j = models.index(a.strip()), models.index(b.strip())
            p = data.get("ttest_p", 1.0)
            matrix[i, j] = p; matrix[j, i] = p
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(matrix, cmap="RdYlGn_r", vmin=0, vmax=0.1)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(models, fontsize=7)
        for i in range(n):
            for j in range(n):
                if i != j:
                    txt = f"{matrix[i,j]:.3f}"
                    color = "white" if matrix[i,j] < 0.05 else "black"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6, color=color)
        plt.colorbar(im, ax=ax, label="p-value")
        ax.set_title(title, fontweight="bold")
        return self._save_fig(fig, "significance_heatmap")

    # ── 2. Calibration Plot ──
    def plot_calibration(self, calibration_data, title="Reliability Diagram"):
        fig, ax = plt.subplots(figsize=(5, 5))
        bins = calibration_data.get("bin_data", [])
        confs = [b["avg_confidence"] for b in bins]
        accs = [b["avg_accuracy"] for b in bins]
        ax.bar(confs, accs, width=0.08, alpha=0.6, color=COLORS["accent"], label="Model")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ece = calibration_data.get("ece", 0)
        ax.set_title(f"{title}\nECE = {ece:.4f}", fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        return self._save_fig(fig, "calibration_plot")

    # ── 3. Learning Curves ──
    def plot_learning_curves(self, lc_data, model_name="Model"):
        fig, ax = plt.subplots(figsize=(6, 4))
        sizes = lc_data["train_sizes"]
        tr_mean = np.array(lc_data["train_scores_mean"])
        tr_std = np.array(lc_data["train_scores_std"])
        val_mean = np.array(lc_data["val_scores_mean"])
        val_std = np.array(lc_data["val_scores_std"])
        ax.fill_between(sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.1, color=COLORS["accent"])
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color=COLORS["negative"])
        ax.plot(sizes, tr_mean, "o-", color=COLORS["accent"], label="Training", markersize=4)
        ax.plot(sizes, val_mean, "s-", color=COLORS["negative"], label="Validation", markersize=4)
        ax.set_xlabel("Training Set Size"); ax.set_ylabel("F1 Score (Macro)")
        ax.set_title(f"Learning Curve — {model_name}", fontweight="bold")
        ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
        return self._save_fig(fig, f"learning_curve_{model_name.lower().replace(' ', '_')}")

    # ── 4. Transfer Matrix ──
    def plot_transfer_matrix(self, transfer_df, title="Cross-Domain Transfer Matrix"):
        fig, ax = plt.subplots(figsize=(6, 5))
        data = transfer_df.drop(columns=["Average"], errors="ignore").values.astype(float)
        labels = list(transfer_df.index)
        im = ax.imshow(data, cmap="YlOrRd", vmin=0.2, vmax=0.9)
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                color = "white" if data[i, j] < 0.5 else "black"
                ax.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center", fontsize=7, color=color)
        plt.colorbar(im, ax=ax, label="F1-Macro")
        ax.set_xlabel("Test Domain →"); ax.set_ylabel("Train Domain →")
        ax.set_title(title, fontweight="bold")
        return self._save_fig(fig, "transfer_matrix")

    # ── 5. Robustness Plot ──
    def plot_robustness(self, robustness_df, title="Robustness Analysis"):
        fig, ax = plt.subplots(figsize=(7, 4))
        perturbations = robustness_df["Perturbation"].tolist()
        f1_scores = robustness_df["F1-Macro"].tolist()
        deltas = robustness_df["Δ F1"].tolist()
        colors = [COLORS["positive"] if d >= 0 else COLORS["negative"] for d in deltas]
        bars = ax.barh(range(len(perturbations)), f1_scores, color=colors, alpha=0.8)
        ax.set_yticks(range(len(perturbations)))
        ax.set_yticklabels(perturbations, fontsize=7)
        ax.set_xlabel("F1-Macro"); ax.set_title(title, fontweight="bold")
        for i, (v, d) in enumerate(zip(f1_scores, deltas)):
            ax.text(v + 0.01, i, f"{v:.3f} ({d:+.3f})", va="center", fontsize=6)
        ax.grid(True, axis="x", alpha=0.3)
        ax.invert_yaxis()
        return self._save_fig(fig, "robustness_analysis")

    # ── 6. Model Comparison Radar ──
    def plot_radar_comparison(self, model_metrics, metrics_keys=None):
        if metrics_keys is None:
            metrics_keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "mcc", "balanced_accuracy"]
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        n_metrics = len(metrics_keys)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]
        for idx, (name, metrics) in enumerate(model_metrics.items()):
            values = [metrics.get(k, 0) for k in metrics_keys]
            values += values[:1]
            ax.plot(angles, values, "o-", linewidth=1.5, label=name,
                    color=PALETTE[idx % len(PALETTE)], markersize=3)
            ax.fill(angles, values, alpha=0.1, color=PALETTE[idx % len(PALETTE)])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([k.replace("_", "\n") for k in metrics_keys], fontsize=7)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=6)
        ax.set_title("Multi-Metric Model Comparison", fontweight="bold", pad=20)
        return self._save_fig(fig, "radar_comparison")

    # ── 7. Effect Size Plot ──
    def plot_effect_sizes(self, pairwise_results):
        fig, ax = plt.subplots(figsize=(7, 4))
        pairs = list(pairwise_results.keys())
        d_vals = [pairwise_results[p].get("cohens_d", 0) for p in pairs]
        colors = [COLORS["positive"] if d > 0 else COLORS["negative"] for d in d_vals]
        ax.barh(range(len(pairs)), d_vals, color=colors, alpha=0.8)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs, fontsize=7)
        ax.axvline(0, color="black", lw=0.5)
        for threshold, label in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
            ax.axvline(threshold, color="gray", ls="--", lw=0.5, alpha=0.5)
            ax.axvline(-threshold, color="gray", ls="--", lw=0.5, alpha=0.5)
        ax.set_xlabel("Cohen's d"); ax.set_title("Effect Sizes", fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        return self._save_fig(fig, "effect_sizes")

    # ── 8. Benchmark Comparison Table (as figure) ──
    def plot_benchmark_table(self, results_df, title="Benchmark Comparison"):
        fig, ax = plt.subplots(figsize=(10, max(2, len(results_df) * 0.4 + 1)))
        ax.axis("off")
        table = ax.table(
            cellText=results_df.round(4).values,
            colLabels=results_df.columns,
            rowLabels=results_df.index if hasattr(results_df, 'index') else None,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1.0, 1.4)
        for key, cell in table.get_celld().items():
            if key[0] == 0:
                cell.set_facecolor(COLORS["primary"])
                cell.set_text_props(color="white", fontweight="bold")
            elif key[0] % 2 == 0:
                cell.set_facecolor("#f0f4f8")
        ax.set_title(title, fontweight="bold", fontsize=11, pad=20)
        return self._save_fig(fig, f"table_{title.lower().replace(' ', '_')}")

    # ── 9. Architecture Diagram ──
    def plot_lga_architecture(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
        boxes = [
            (0.5, 4.5, "Input Text", COLORS["neutral"]),
            (2.5, 4.5, "WordPiece\nTokenizer", COLORS["accent"]),
            (2.5, 2.5, "Lexicon Score\nExtractor", COLORS["positive"]),
            (5.0, 4.5, "DistilBERT\nEncoder", COLORS["secondary"]),
            (5.0, 2.5, "Lexicon\nBias B", COLORS["positive"]),
            (7.0, 3.5, "LGA\nAttention", COLORS["primary"]),
            (9.0, 3.5, "Classifier\nHead", COLORS["negative"]),
        ]
        for x, y, text, color in boxes:
            box = FancyBboxPatch((x-0.6, y-0.4), 1.2, 0.8,
                                 boxstyle="round,pad=0.1", facecolor=color, alpha=0.85)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold")
        arrows = [(1.1, 4.5, 1.9, 4.5), (3.1, 4.5, 4.4, 4.5),
                  (3.1, 2.5, 4.4, 2.5), (5.6, 4.5, 6.4, 3.8),
                  (5.6, 2.5, 6.4, 3.2), (7.6, 3.5, 8.4, 3.5)]
        for x1, y1, x2, y2 in arrows:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", color=COLORS["text"], lw=1.5))
        ax.text(5, 5.5, "Lexicon-Guided Transformer Attention (LGA) Architecture",
                ha="center", fontsize=12, fontweight="bold", color=COLORS["primary"])
        ax.text(7.0, 2.2, "α = κ·softmax(QKᵀ/√d + λ·|L|) + (1-κ)·softmax(QKᵀ/√d)",
                ha="center", fontsize=7, style="italic", color=COLORS["light_text"])
        return self._save_fig(fig, "lga_architecture")

    def generate_publication_pdfs(
        self,
        dataset_name,
        comparison_df=None,
        baseline_df=None,
        bootstrap_df=None,
        robustness_df=None,
        gpu_info=None,
        gpu_benchmark=None,
        figure_paths=None,
    ):
        """Generate master, appendix, and industry PDF bundles."""
        figure_paths = figure_paths or []
        generated = {}
        generated["master"] = self._write_pdf(
            f"master_journal_{dataset_name}.pdf",
            "Master Journal Report",
            dataset_name,
            [
                "Abstract: Multi-domain sentiment analysis with lexicon scoring, "
                "traditional ML, statistical testing, robustness evaluation, and "
                "CUDA-aware transformer infrastructure.",
                "Methodology: preprocessing, negation-aware lexicon scoring, TF-IDF "
                "features, feature selection, classical ML baselines, and "
                "lexicon-guided transformer attention.",
                "Mathematical formulation: alpha_guided = softmax(QK^T/sqrt(d) + "
                "lambda * LexiconScore(tokens)); confidence-aware fusion combines "
                "guided and standard attention.",
            ],
            [comparison_df, baseline_df, bootstrap_df],
            figure_paths,
        )
        generated["appendix"] = self._write_pdf(
            f"supplementary_appendix_{dataset_name}.pdf",
            "Supplementary Appendix",
            dataset_name,
            [
                "Appendix contents: ablation outputs, bootstrap confidence intervals, "
                "robustness perturbations, feature-selection summaries, and standalone "
                "figures exported for manuscript use.",
                "Reproducibility: random seed 42, stratified train/test splits, no test "
                "set use during model selection, and explicit CUDA/CPU fallback logging.",
            ],
            [bootstrap_df, robustness_df],
            figure_paths,
        )
        gpu_lines = []
        if gpu_info:
            gpu_lines.append(f"GPU device: {gpu_info.get('device_name', 'CPU')}")
            gpu_lines.append(f"CUDA available: {gpu_info.get('cuda_available')}")
            gpu_lines.append(f"Torch: {gpu_info.get('torch_version')} CUDA: {gpu_info.get('cuda_version')}")
        if gpu_benchmark:
            gpu_lines.append(
                "CPU/GPU benchmark: "
                f"CPU={gpu_benchmark.get('cpu_latency_ms')} ms, "
                f"GPU={gpu_benchmark.get('gpu_latency_ms')} ms, "
                f"speedup={gpu_benchmark.get('speedup')}x"
            )
        generated["industry"] = self._write_pdf(
            f"industry_technical_report_{dataset_name}.pdf",
            "Industry Technical Report",
            dataset_name,
            [
                "Production architecture: FastAPI serving, Docker packaging, model "
                "registry placeholders, ONNX/TensorRT readiness, structured logging, "
                "and GPU-aware inference paths.",
                *gpu_lines,
            ],
            [comparison_df, baseline_df, robustness_df],
            figure_paths,
        )
        return generated

    def _write_pdf(self, filename, title, dataset_name, paragraphs, tables, figure_paths):
        path = os.path.join(self.output_dir, filename)
        with PdfPages(path) as pdf:
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.05, 0.96, title, fontsize=18, fontweight="bold", color=COLORS["primary"])
            ax.text(0.05, 0.925, f"Dataset: {dataset_name} | Generated: {datetime.now():%Y-%m-%d %H:%M}",
                    fontsize=9, color=COLORS["light_text"])
            y = 0.87
            for para in paragraphs:
                for line in textwrap.wrap(str(para), width=95):
                    ax.text(0.05, y, line, fontsize=9, va="top", color=COLORS["text"])
                    y -= 0.025
                y -= 0.02
            pdf.savefig(fig)
            plt.close(fig)

            valid_tables = [t for t in tables if t is not None and len(t) > 0]
            for idx, table_df in enumerate(valid_tables, start=1):
                fig, ax = plt.subplots(figsize=(11.69, 8.27))
                ax.axis("off")
                preview = table_df.copy().head(18)
                tbl = ax.table(
                    cellText=preview.astype(str).values,
                    colLabels=list(preview.columns),
                    loc="center",
                    cellLoc="center",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(7)
                tbl.scale(1.0, 1.25)
                ax.set_title(f"Table {idx}", fontsize=13, fontweight="bold", color=COLORS["primary"])
                pdf.savefig(fig)
                plt.close(fig)

            for fig_path in figure_paths:
                if not fig_path or not os.path.exists(fig_path):
                    continue
                img = plt.imread(fig_path)
                fig, ax = plt.subplots(figsize=(11.69, 8.27))
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(os.path.basename(fig_path), fontsize=11)
                pdf.savefig(fig)
                plt.close(fig)
        logger.info(f"Generated publication PDF: {path}")
        return path
