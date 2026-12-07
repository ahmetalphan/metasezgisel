"""Yüksek çözünürlüklü (300 DPI) modern ve kurumsal grafik üretim modülü."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.data_loader import PortfolioData
from src.metrics import AlgorithmEvaluation
from src.optimizers import OptimizationResult

# Kurumsal Koyu Tema Renk Paleti (Sunum ile birebir uyumlu)
BG_FIG = "#0B132B"
BG_AX = "#111C38"
GRID_COLOR = "#233554"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
COLOR_NSGA2 = "#00D4FF"     # Parlak Camgöbeği (Cyan)
COLOR_MOPSO = "#FF9F1C"     # Canlı Kehribar (Amber)
COLOR_MARKOWITZ = "#10B981" # Zümrüt Yeşili (Teorik Referans)
COLOR_ACCENT = "#A78BFA"    # Mor vurgu
COLOR_DANGER = "#FB7185"    # Mercan pembe

SECTOR_PALETTE = [
    "#00D4FF", "#FF9F1C", "#10B981", "#A78BFA", "#FB7185",
    "#38BDF8", "#FBBF24", "#34D399", "#F472B6", "#60A5FA",
    "#C084FC", "#2DD4BF",
]


def _apply_dark_style() -> None:
    """Matplotlib için kurumsal koyu tema ve Türkçe karakter uyumlu yazı tipi ayarları."""
    plt.rcParams.update({
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_AX,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT_PRIMARY,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "legend.facecolor": "#0F1A34",
        "legend.edgecolor": GRID_COLOR,
        "legend.labelcolor": TEXT_PRIMARY,
        "savefig.facecolor": BG_FIG,
        "savefig.edgecolor": BG_FIG,
    })


def plot_pareto_front_comparison(
    data: PortfolioData,
    results: Dict[str, OptimizationResult],
    evaluations: Dict[str, AlgorithmEvaluation],
    analytical_frontier: Optional[Dict[str, np.ndarray]],
    output_path: Path,
) -> Path:
    """1. Grafik: NSGA-II vs. MOPSO Pareto Front (Risk vs. Getiri) karşılaştırması."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(12.5, 7.2), dpi=300)

    # Bireysel BIST 30 hisseleri
    indiv_risks = data.volatilities * 100.0
    indiv_rets = data.expected_returns * 100.0
    ax.scatter(
        indiv_risks,
        indiv_rets,
        s=44,
        color="#64748B",
        alpha=0.72,
        edgecolors="#CBD5E1",
        linewidths=0.6,
        zorder=2,
        label="Bireysel BIST 30 Hisseleri (20 Hisse)",
    )

    # Öne çıkan hisseleri etiketle (çakışmayı azaltacak küçük ofsetlerle)
    notable_offsets = {
        "ASELS": (-4, 8),
        "TUPRS": (6, 5),
        "GARAN": (6, 4),
        "BIMAS": (-36, 6),
        "EKGYO": (-12, 8),
        "THYAO": (-36, -12),
        "SISE": (6, -4),
        "PETKM": (6, -4),
    }
    for ticker, r_pct, v_pct in zip(data.short_tickers, indiv_rets, indiv_risks):
        if ticker in notable_offsets:
            dx, dy = notable_offsets[ticker]
            ax.annotate(
                ticker,
                xy=(v_pct, r_pct),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                color="#CBD5E1",
                fontweight="semibold",
                alpha=0.9,
            )

    # Analitik Markowitz Etkin Sınırı (referans eğri)
    if analytical_frontier is not None and len(analytical_frontier["risks"]) > 0:
        ax.plot(
            analytical_frontier["risks"] * 100.0,
            analytical_frontier["returns"] * 100.0,
            color=COLOR_MARKOWITZ,
            linestyle="--",
            linewidth=2.0,
            alpha=0.85,
            zorder=3,
            label="Teorik Markowitz Etkin Sınırı (SLSQP)",
        )

    # NSGA-II Pareto Front
    res_nsga = results["NSGA-II"]
    ax.plot(
        res_nsga.risks * 100.0,
        res_nsga.returns * 100.0,
        color=COLOR_NSGA2,
        linewidth=1.8,
        alpha=0.55,
        zorder=4,
    )
    ax.scatter(
        res_nsga.risks * 100.0,
        res_nsga.returns * 100.0,
        s=42,
        color=COLOR_NSGA2,
        alpha=0.92,
        edgecolors="#0B132B",
        linewidths=0.6,
        zorder=5,
        label=f"NSGA-II Pareto Front ({len(res_nsga.risks)} çözüm)",
    )

    # MOPSO Pareto Front
    res_mopso = results["MOPSO"]
    ax.plot(
        res_mopso.risks * 100.0,
        res_mopso.returns * 100.0,
        color=COLOR_MOPSO,
        linewidth=1.8,
        alpha=0.55,
        zorder=4,
    )
    ax.scatter(
        res_mopso.risks * 100.0,
        res_mopso.returns * 100.0,
        s=46,
        marker="D",
        color=COLOR_MOPSO,
        alpha=0.92,
        edgecolors="#0B132B",
        linewidths=0.6,
        zorder=6,
        label=f"MOPSO Pareto Front ({len(res_mopso.risks)} çözüm)",
    )

    # Max Sharpe ve Min Varyans vurguları
    ev_nsga = evaluations["NSGA-II"]
    ev_mopso = evaluations["MOPSO"]

    ax.scatter(
        [ev_nsga.max_sharpe.risk * 100.0],
        [ev_nsga.max_sharpe.expected_return * 100.0],
        s=260,
        marker="*",
        color=COLOR_NSGA2,
        edgecolors="#FFFFFF",
        linewidths=1.3,
        zorder=9,
        label=f"NSGA-II Max Sharpe ({ev_nsga.max_sharpe.sharpe_ratio:.3f})",
    )
    ax.scatter(
        [ev_mopso.max_sharpe.risk * 100.0],
        [ev_mopso.max_sharpe.expected_return * 100.0],
        s=220,
        marker="*",
        color=COLOR_MOPSO,
        edgecolors="#FFFFFF",
        linewidths=1.3,
        zorder=10,
        label=f"MOPSO Max Sharpe ({ev_mopso.max_sharpe.sharpe_ratio:.3f})",
    )
    ax.scatter(
        [ev_nsga.min_variance.risk * 100.0],
        [ev_nsga.min_variance.expected_return * 100.0],
        s=115,
        marker="s",
        color=COLOR_MARKOWITZ,
        edgecolors="#FFFFFF",
        linewidths=1.2,
        zorder=9,
        label=f"Min Varyans Portföyü (Risk: %{ev_nsga.min_variance.risk * 100:.2f})",
    )

    # Temiz bilgi kutusu (sağ alt)
    info_text = (
        f"Veri Dönemi: {data.start_date} – {data.end_date} ({data.trading_days} gün)\n"
        f"NSGA-II  |  Max Sharpe: {ev_nsga.max_sharpe.sharpe_ratio:.3f}  |  HV: {ev_nsga.hypervolume:.5f}\n"
        f"MOPSO   |  Max Sharpe: {ev_mopso.max_sharpe.sharpe_ratio:.3f}  |  HV: {ev_mopso.hypervolume:.5f}"
    )
    ax.text(
        0.985,
        0.03,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.2,
        color=TEXT_PRIMARY,
        bbox=dict(
            boxstyle="round,pad=0.55",
            facecolor="#0F1A34",
            edgecolor=GRID_COLOR,
            linewidth=1.1,
            alpha=0.94,
        ),
    )

    # Max Sharpe ve Min Varyans ok işaretli açıklamalar (lejantla çakışmayacak boş alanlarda)
    ms_x = ev_nsga.max_sharpe.risk * 100.0
    ms_y = ev_nsga.max_sharpe.expected_return * 100.0
    ax.annotate(
        f"Max Sharpe Bölgesi\nGetiri: %{ms_y:.1f} | Risk: %{ms_x:.1f}",
        xy=(ms_x, ms_y),
        xytext=(ms_x - 0.8, ms_y - 14.5),
        fontsize=9.0,
        fontweight="bold",
        color="#FFFFFF",
        arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.3, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#1E293B", edgecolor=COLOR_NSGA2, alpha=0.94),
        zorder=11,
    )

    mv_x = ev_nsga.min_variance.risk * 100.0
    mv_y = ev_nsga.min_variance.expected_return * 100.0
    ax.annotate(
        f"Min Varyans\nRisk: %{mv_x:.1f} | Getiri: %{mv_y:.1f}",
        xy=(mv_x, mv_y),
        xytext=(mv_x + 2.6, mv_y - 14.5),
        fontsize=8.8,
        fontweight="bold",
        color="#FFFFFF",
        arrowprops=dict(arrowstyle="->", color=COLOR_MARKOWITZ, lw=1.3, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#1E293B", edgecolor=COLOR_MARKOWITZ, alpha=0.94),
        zorder=11,
    )

    ax.set_ylim(min(indiv_rets.min() - 6.0, -12.0), max(indiv_rets.max() + 7.0, 82.0))

    ax.set_title(
        "BIST 30 Çok Amaçlı Portföy Optimizasyonu: NSGA-II vs. MOPSO Pareto Cepheleri",
        fontsize=14.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Yıllıklandırılmış Portföy Riski / Oynaklık (%)", fontsize=11.5, fontweight="semibold", labelpad=8)
    ax.set_ylabel("Yıllıklandırılmış Beklenen Getiri (%)", fontsize=11.5, fontweight="semibold", labelpad=8)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=1)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_max_sharpe_weights(
    data: PortfolioData,
    evaluations: Dict[str, AlgorithmEvaluation],
    output_path: Path,
) -> Path:
    """2. Grafik: En yüksek Sharpe oranına sahip portföylerin hisse ağırlık dağılımları."""
    _apply_dark_style()
    ev_nsga = evaluations["NSGA-II"].max_sharpe
    ev_mopso = evaluations["MOPSO"].max_sharpe

    short_names = data.short_tickers
    w_nsga = ev_nsga.weights * 100.0
    w_mopso = ev_mopso.weights * 100.0

    # En az bir algoritmada >= %0.5 ağırlığa sahip hisseleri seç ve toplam ağırlığa göre sırala
    active_mask = (w_nsga >= 0.5) | (w_mopso >= 0.5)
    active_idx = np.flatnonzero(active_mask)
    order = active_idx[np.argsort(w_nsga[active_idx] + w_mopso[active_idx])]

    labels = [f"{short_names[i]} ({data.metadata[data.tickers[i]]['sector']})" for i in order]
    vals_nsga = w_nsga[order]
    vals_mopso = w_mopso[order]

    fig = plt.figure(figsize=(13.5, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.22)

    # Panel 1: Yatay karşılaştırmalı çubuk grafik
    ax_bar = fig.add_subplot(gs[0, 0])
    y = np.arange(len(order))
    bar_h = 0.36

    bars1 = ax_bar.barh(y + bar_h / 2, vals_nsga, height=bar_h, color=COLOR_NSGA2, label="NSGA-II", alpha=0.93)
    bars2 = ax_bar.barh(y - bar_h / 2, vals_mopso, height=bar_h, color=COLOR_MOPSO, label="MOPSO", alpha=0.93)

    for b in bars1:
        val = b.get_width()
        if val >= 0.5:
            ax_bar.text(val + 0.6, b.get_y() + b.get_height() / 2, f"%{val:.1f}", va="center", fontsize=8.4, color=COLOR_NSGA2, fontweight="bold")
    for b in bars2:
        val = b.get_width()
        if val >= 0.5:
            ax_bar.text(val + 0.6, b.get_y() + b.get_height() / 2, f"%{val:.1f}", va="center", fontsize=8.4, color=COLOR_MOPSO, fontweight="bold")

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontsize=9.2, color=TEXT_PRIMARY)
    ax_bar.set_xlabel("Portföy Ağırlığı (%)", fontsize=10.5, fontweight="semibold")
    ax_bar.set_title("Hisse Bazlı Ağırlık Karşılaştırması (≥ %0.5)", fontsize=11.5, fontweight="bold", pad=10)
    max_w = max(float(vals_nsga.max()), float(vals_mopso.max())) if len(order) > 0 else 50.0
    ax_bar.set_xlim(0, max_w * 1.24)
    ax_bar.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_bar.grid(True, axis="x")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=9.2)

    # Panel 2 & 3: NSGA-II ve MOPSO Halka (Donut) Grafikleri
    def _draw_donut(ax, weights_pct: np.ndarray, title: str, summary, border_color: str) -> None:
        # %2 altındakileri "Diğer" altında grupla
        major_idx = np.flatnonzero(weights_pct >= 2.0)
        major_idx = major_idx[np.argsort(-weights_pct[major_idx])]
        other_sum = float(weights_pct[weights_pct < 2.0].sum())

        slice_vals = [float(weights_pct[i]) for i in major_idx]
        slice_labels = [short_names[i] for i in major_idx]
        if other_sum >= 0.1:
            slice_vals.append(other_sum)
            slice_labels.append("Diğer")

        colors = [SECTOR_PALETTE[i % len(SECTOR_PALETTE)] for i in range(len(slice_vals))]
        wedges, texts, autotexts = ax.pie(
            slice_vals,
            labels=slice_labels,
            autopct=lambda p: f"%{p:.1f}" if p >= 4.0 else "",
            startangle=155,
            colors=colors,
            pctdistance=0.79,
            labeldistance=1.10,
            wedgeprops=dict(width=0.40, edgecolor=BG_FIG, linewidth=1.8),
            textprops=dict(color=TEXT_PRIMARY, fontsize=8.8),
        )
        for at in autotexts:
            at.set_color("#0B132B")
            at.set_fontweight("bold")
            at.set_fontsize(8.1)

        center_text = (
            f"Sharpe\n{summary.sharpe_ratio:.3f}\n"
            f"Getiri: %{summary.expected_return * 100:.1f}\n"
            f"Risk: %{summary.risk * 100:.1f}"
        )
        ax.text(
            0,
            0,
            center_text,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=border_color, pad=10)

    ax_d1 = fig.add_subplot(gs[0, 1])
    _draw_donut(ax_d1, w_nsga, "NSGA-II Max Sharpe Dağılımı", ev_nsga, COLOR_NSGA2)

    ax_d2 = fig.add_subplot(gs[0, 2])
    _draw_donut(ax_d2, w_mopso, "MOPSO Max Sharpe Dağılımı", ev_mopso, COLOR_MOPSO)

    fig.suptitle(
        "Maksimum Sharpe Oranına Sahip Optimal Portföylerin Hisse Ağırlık Dağılımları",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    fig.subplots_adjust(left=0.15, right=0.97, top=0.87, bottom=0.10, wspace=0.22)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_performance_comparison(
    results: Dict[str, OptimizationResult],
    evaluations: Dict[str, AlgorithmEvaluation],
    benchmark_info: Dict[str, object],
    output_path: Path,
) -> Path:
    """3. Grafik: Çalışma süresi, Hypervolume, yakınsama eğrisi ve özet kıyaslama tablosu."""
    _apply_dark_style()
    ev_nsga = evaluations["NSGA-II"]
    ev_mopso = evaluations["MOPSO"]
    res_nsga = results["NSGA-II"]
    res_mopso = results["MOPSO"]

    fig = plt.figure(figsize=(13.6, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.24)

    # Panel 1 (Sol Üst): Hypervolume Karşılaştırması
    ax_hv = fig.add_subplot(gs[0, 0])
    algos = ["NSGA-II", "MOPSO"]
    hvs = [ev_nsga.hypervolume, ev_mopso.hypervolume]
    bar_colors = [COLOR_NSGA2, COLOR_MOPSO]

    bars = ax_hv.bar(algos, hvs, width=0.46, color=bar_colors, edgecolor="#FFFFFF", linewidth=0.9, alpha=0.92)
    analytical_hv = benchmark_info.get("analytical_hv")
    if analytical_hv is not None:
        ax_hv.axhline(
            float(analytical_hv),
            color=COLOR_MARKOWITZ,
            linestyle="--",
            linewidth=1.8,
            label=f"Teorik Markowitz HV ({float(analytical_hv):.5f})",
        )
        ax_hv.legend(loc="lower right", fontsize=8.8)

    y_top = max(hvs + ([float(analytical_hv)] if analytical_hv else [])) * 1.18
    ax_hv.set_ylim(0, y_top)
    for b, ev in zip(bars, [ev_nsga, ev_mopso]):
        ratio_str = f"\n(Teorik %{ev.hv_ratio_to_analytical * 100:.2f})" if ev.hv_ratio_to_analytical else ""
        ax_hv.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + y_top * 0.02,
            f"{b.get_height():.5f}{ratio_str}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax_hv.set_title("Hypervolume (HV) Performansı (Yüksek Daha İyi)", fontsize=11.5, fontweight="bold", pad=10)
    ax_hv.set_ylabel("Kesin 2B Hypervolume", fontsize=10.2)
    ax_hv.grid(True, axis="y")
    ax_hv.spines["top"].set_visible(False)
    ax_hv.spines["right"].set_visible(False)

    # Panel 2 (Sağ Üst): Çalışma Süresi Karşılaştırması
    ax_rt = fig.add_subplot(gs[0, 1])
    runtimes = [ev_nsga.runtime_sec, ev_mopso.runtime_sec]
    bars_rt = ax_rt.bar(algos, runtimes, width=0.46, color=bar_colors, edgecolor="#FFFFFF", linewidth=0.9, alpha=0.92)
    rt_top = max(runtimes) * 1.28
    ax_rt.set_ylim(0, rt_top)

    faster_ratio = max(runtimes) / max(min(runtimes), 1e-9)
    faster_name = "MOPSO" if ev_mopso.runtime_sec < ev_nsga.runtime_sec else "NSGA-II"

    for b in bars_rt:
        ax_rt.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + rt_top * 0.03,
            f"{b.get_height():.3f} sn",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax_rt.text(
        0.5,
        0.88,
        f"{faster_name}, {faster_ratio:.2f}x daha hızlı",
        transform=ax_rt.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_MARKOWITZ,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0F1A34", edgecolor=COLOR_MARKOWITZ),
    )
    ax_rt.set_title(
        f"Çalışma Süresi (Pop={res_nsga.pop_size}, İterasyon={res_nsga.n_generations})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_rt.set_ylabel("Süre (Saniye)", fontsize=10.2)
    ax_rt.grid(True, axis="y")
    ax_rt.spines["top"].set_visible(False)
    ax_rt.spines["right"].set_visible(False)

    # Panel 3 (Sol Alt): İterasyon Bazlı HV Yakınsama Eğrisi
    ax_conv = fig.add_subplot(gs[1, 0])
    n_hist = min(len(ev_nsga.hv_history), len(ev_mopso.hv_history))
    if n_hist > 0:
        gens = np.linspace(
            res_nsga.n_generations / n_hist,
            res_nsga.n_generations,
            n_hist,
        )
        ax_conv.plot(
            gens,
            ev_nsga.hv_history[:n_hist],
            color=COLOR_NSGA2,
            linewidth=2.3,
            marker="o",
            markersize=4.5,
            label="NSGA-II",
        )
        ax_conv.plot(
            gens,
            ev_mopso.hv_history[:n_hist],
            color=COLOR_MOPSO,
            linewidth=2.3,
            marker="D",
            markersize=4.2,
            label="MOPSO",
        )
        if analytical_hv is not None:
            ax_conv.axhline(
                float(analytical_hv),
                color=COLOR_MARKOWITZ,
                linestyle="--",
                linewidth=1.5,
                label="Teorik Markowitz HV",
            )
    ax_conv.set_title("İterasyon Bazlı Hypervolume Yakınsama Dinamiği", fontsize=11.5, fontweight="bold", pad=10)
    ax_conv.set_xlabel("İterasyon / Nesil", fontsize=10.2)
    ax_conv.set_ylabel("Hypervolume (HV)", fontsize=10.2)
    ax_conv.grid(True)
    ax_conv.spines["top"].set_visible(False)
    ax_conv.spines["right"].set_visible(False)
    ax_conv.legend(loc="lower right", fontsize=8.8)

    # Panel 4 (Sağ Alt): Özet Performans Kıyaslama Tablosu
    ax_tbl = fig.add_subplot(gs[1, 1])
    ax_tbl.axis("off")
    ax_tbl.set_title("Bilimsel Performans Metrikleri Özeti", fontsize=11.5, fontweight="bold", pad=10)

    def _winner(val_n: float, val_m: float, higher_is_better: bool = True) -> str:
        if abs(val_n - val_m) < 1e-6:
            return "Eşit"
        if higher_is_better:
            return "NSGA-II" if val_n > val_m else "MOPSO"
        return "NSGA-II" if val_n < val_m else "MOPSO"

    rows = [
        ["Hypervolume (HV) ↑", f"{ev_nsga.hypervolume:.5f}", f"{ev_mopso.hypervolume:.5f}", _winner(ev_nsga.hypervolume, ev_mopso.hypervolume, True)],
        ["Teorik HV Oranı ↑", f"%{(ev_nsga.hv_ratio_to_analytical or 0)*100:.2f}", f"%{(ev_mopso.hv_ratio_to_analytical or 0)*100:.2f}", _winner(ev_nsga.hv_ratio_to_analytical or 0, ev_mopso.hv_ratio_to_analytical or 0, True)],
        ["IGD (Analitik) ↓", f"{ev_nsga.igd:.5f}" if ev_nsga.igd is not None else "-", f"{ev_mopso.igd:.5f}" if ev_mopso.igd is not None else "-", _winner(ev_nsga.igd or 0, ev_mopso.igd or 0, False)],
        ["Spacing (Dağılım) ↓", f"{ev_nsga.spacing:.5f}", f"{ev_mopso.spacing:.5f}", _winner(ev_nsga.spacing, ev_mopso.spacing, False)],
        ["Pareto Çözüm Sayısı ↑", f"{ev_nsga.n_pareto_solutions}", f"{ev_mopso.n_pareto_solutions}", _winner(ev_nsga.n_pareto_solutions, ev_mopso.n_pareto_solutions, True)],
        ["Max Sharpe Oranı ↑", f"{ev_nsga.max_sharpe.sharpe_ratio:.4f}", f"{ev_mopso.max_sharpe.sharpe_ratio:.4f}", _winner(ev_nsga.max_sharpe.sharpe_ratio, ev_mopso.max_sharpe.sharpe_ratio, True)],
        ["Min Varyans Riski ↓", f"%{ev_nsga.min_variance.risk*100:.2f}", f"%{ev_mopso.min_variance.risk*100:.2f}", _winner(ev_nsga.min_variance.risk, ev_mopso.min_variance.risk, False)],
        ["Çalışma Süresi ↓", f"{ev_nsga.runtime_sec:.3f} sn", f"{ev_mopso.runtime_sec:.3f} sn", _winner(ev_nsga.runtime_sec, ev_mopso.runtime_sec, False)],
    ]

    col_labels = ["Metrik", "NSGA-II", "MOPSO", "Üstün"]
    table = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.38, 0.21, 0.21, 0.20],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    table.scale(1.0, 1.52)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID_COLOR)
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color=TEXT_PRIMARY, fontweight="bold")
        else:
            cell.set_facecolor("#0F1A34" if r % 2 == 1 else "#152342")
            txt = cell.get_text().get_text()
            if c == 0:
                cell.set_text_props(color=TEXT_PRIMARY, ha="left")
            elif c == 3:
                win_color = COLOR_NSGA2 if txt == "NSGA-II" else (COLOR_MOPSO if txt == "MOPSO" else TEXT_MUTED)
                cell.set_text_props(color=win_color, fontweight="bold")
            else:
                cell.set_text_props(color=TEXT_PRIMARY)

    fig.suptitle(
        "NSGA-II ve MOPSO Algoritmalarının Çok Amaçlı Performans ve Hız Karşılaştırması",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.08, hspace=0.36, wspace=0.24)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_bist30_dataset_overview(
    data: PortfolioData,
    output_path: Path,
) -> Path:
    """Ek Grafik: BIST 30 veri seti risk-getiri haritası ve korelasyon matrisi ısı haritası."""
    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Sol panel: Hisse bazlı yıllıklandırılmış getiri bar grafiği
    rets_pct = data.expected_returns * 100.0
    vols_pct = data.volatilities * 100.0
    order = np.argsort(rets_pct)
    short_names = [data.short_tickers[i] for i in order]
    sorted_rets = rets_pct[order]
    bar_colors = [COLOR_MARKOWITZ if r >= 0 else COLOR_DANGER for r in sorted_rets]

    y = np.arange(len(order))
    bars = ax1.barh(y, sorted_rets, color=bar_colors, alpha=0.88, height=0.68)
    ax1.axvline(0, color=TEXT_MUTED, linewidth=1.0)
    for b, idx in zip(bars, order):
        val = b.get_width()
        x_pos = val + 1.2 if val >= 0 else val - 1.2
        ha = "left" if val >= 0 else "right"
        ax1.text(x_pos, b.get_y() + b.get_height() / 2, f"%{val:.1f}", va="center", ha=ha, fontsize=8.0, color=TEXT_PRIMARY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names, fontsize=8.8)
    ax1.set_xlim(min(sorted_rets.min() - 12, -15), sorted_rets.max() + 14)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_xlabel("Yıllıklandırılmış Beklenen Getiri (%)", fontsize=10.2, fontweight="semibold")
    ax1.set_title("20 BIST 30 Hissesi: Yıllık Getiri Sıralaması", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ panel: Korelasyon matrisi ısı haritası
    corr = data.daily_returns.corr().to_numpy()
    im = ax2.imshow(corr, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(np.arange(len(data.short_tickers)))
    ax2.set_yticks(np.arange(len(data.short_tickers)))
    ax2.set_xticklabels(data.short_tickers, rotation=90, fontsize=7.6)
    ax2.set_yticklabels(data.short_tickers, fontsize=7.6)
    ax2.set_title("Günlük Getiri Korelasyon Matrisi (Çeşitlendirme Potansiyeli)", fontsize=11.5, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    cbar.set_label("Korelasyon Katsayısı", color=TEXT_PRIMARY, fontsize=9.2)

    fig.suptitle(
        f"BIST 30 Veri Seti Profili ({data.start_date} – {data.end_date} | {data.trading_days} İşlem Günü)",
        fontsize=14.0,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_charts(
    data: PortfolioData,
    results: Dict[str, OptimizationResult],
    evaluations: Dict[str, AlgorithmEvaluation],
    benchmark_info: Dict[str, object],
    analytical_frontier: Optional[Dict[str, np.ndarray]],
    charts_dir: str | Path = "results/charts",
) -> Dict[str, Path]:
    """Tüm yüksek çözünürlüklü (300 DPI) grafikleri üretir ve dosya yollarını döndürür."""
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "pareto_front": plot_pareto_front_comparison(
            data, results, evaluations, analytical_frontier, out_dir / "01_pareto_front_comparison.png"
        ),
        "max_sharpe_weights": plot_max_sharpe_weights(
            data, evaluations, out_dir / "02_max_sharpe_weights.png"
        ),
        "performance_comparison": plot_performance_comparison(
            results, evaluations, benchmark_info, out_dir / "03_performance_comparison.png"
        ),
        "dataset_overview": plot_bist30_dataset_overview(
            data, out_dir / "04_bist30_dataset_overview.png"
        ),
    }
    return paths
