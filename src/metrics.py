"""Çok amaçlı portföy optimizasyonu değerlendirme metrikleri modülü.

Hesaplanan metrikler:
- Maksimum Sharpe Oranı (Max Sharpe) Portföyü
- Minimum Varyans (Min Variance) Portföyü
- Maksimum Getiri Portföyü
- Kesin 2B Hypervolume (HV) ve Normalize Hypervolume
- Inverted Generational Distance (IGD - Analitik Markowitz sınırına göre)
- Spacing (Schott Dağılım Düzenliliği Metriği)
- İterasyon bazlı Hypervolume yakınsama eğrileri
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.optimizers import OptimizationResult, get_non_dominated_indices


@dataclass
class PortfolioSummary:
    """Belirli bir seçili portföyün (Max Sharpe, Min Varyans vb.) özet bilgileri."""

    label: str
    risk: float               # Yıllıklandırılmış volatilite (std)
    variance: float           # Yıllıklandırılmış varyans
    expected_return: float    # Yıllıklandırılmış beklenen getiri
    sharpe_ratio: float
    weights: np.ndarray
    n_active_assets: int      # Ağırlığı >= %1 olan aktif hisse sayısı


@dataclass
class AlgorithmEvaluation:
    """Bir algoritmanın tüm performans ve portföy metriklerinin paketi."""

    algorithm: str
    runtime_sec: float
    n_pareto_solutions: int
    hypervolume: float
    normalized_hypervolume: float
    hv_ratio_to_analytical: Optional[float]
    igd: Optional[float]
    spacing: float
    max_sharpe: PortfolioSummary
    min_variance: PortfolioSummary
    max_return: PortfolioSummary
    hv_history: List[float]


def compute_sharpe_ratios(
    returns: np.ndarray,
    risks: np.ndarray,
    risk_free_rate: float = 0.0,
) -> np.ndarray:
    """Portföy dizisi için Sharpe oranlarını hesaplar."""
    safe_risks = np.where(risks > 1e-12, risks, np.inf)
    return (returns - risk_free_rate) / safe_risks


def _build_portfolio_summary(
    label: str,
    idx: int,
    result: OptimizationResult,
    risk_free_rate: float,
) -> PortfolioSummary:
    risk = float(result.risks[idx])
    variance = float(result.variances[idx])
    ret = float(result.returns[idx])
    sharpe = float((ret - risk_free_rate) / risk) if risk > 1e-12 else 0.0
    weights = result.weights[idx].copy()
    n_active = int(np.sum(weights >= 0.01))
    return PortfolioSummary(
        label=label,
        risk=risk,
        variance=variance,
        expected_return=ret,
        sharpe_ratio=sharpe,
        weights=weights,
        n_active_assets=n_active,
    )


def compute_reference_point(
    objective_sets: List[np.ndarray],
    margin: float = 0.05,
) -> np.ndarray:
    """Tüm cepheler için ortak (kesin olarak baskılanan) 2B referans noktası belirler.

    Amaç uzayı minimizasyon formundadır: [risk (std), -getiri].
    """
    all_obj = np.vstack([arr for arr in objective_sets if len(arr) > 0])
    min_vals = all_obj.min(axis=0)
    max_vals = all_obj.max(axis=0)
    spans = np.maximum(max_vals - min_vals, 1e-6)
    return max_vals + margin * spans


def compute_hypervolume_2d(objectives: np.ndarray, ref_point: np.ndarray) -> float:
    """2 amaçlı minimizasyon problemleri için kesin (exact) Hypervolume alanını hesaplar.

    Args:
        objectives: Şekil (K, 2), sütunlar [f1=risk, f2=-getiri].
        ref_point: Şekil (2,), referans noktası [r1, r2].

    Returns:
        float: Kesin 2B Hypervolume değeri.
    """
    if len(objectives) == 0:
        return 0.0

    # Yalnızca referans noktasını kesin olarak baskılayan çözümleri al
    valid = np.all(objectives < ref_point, axis=1)
    pts = objectives[valid]
    if len(pts) == 0:
        return 0.0

    nd_idx = get_non_dominated_indices(pts)
    pts = pts[nd_idx]

    # f1'e göre artan sırala (bu durumda f2 kesin azalan olur)
    order = np.argsort(pts[:, 0])
    pts = pts[order]

    hv = 0.0
    for i in range(len(pts)):
        x_next = pts[i + 1, 0] if i + 1 < len(pts) else ref_point[0]
        width = x_next - pts[i, 0]
        height = ref_point[1] - pts[i, 1]
        if width > 0.0 and height > 0.0:
            hv += float(width * height)
    return hv


def compute_igd(
    approx_objectives: np.ndarray,
    reference_objectives: np.ndarray,
    ideal: np.ndarray,
    nadir: np.ndarray,
) -> float:
    """Normalize edilmiş amaç uzayında Inverted Generational Distance (IGD) hesaplar."""
    if len(approx_objectives) == 0 or len(reference_objectives) == 0:
        return float("inf")

    span = np.maximum(nadir - ideal, 1e-12)
    approx_norm = (approx_objectives - ideal) / span
    ref_norm = (reference_objectives - ideal) / span

    # Her referans noktasının en yakın yaklaşım noktasına Öklid uzaklığı
    diff = ref_norm[:, None, :] - approx_norm[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    min_dists = dists.min(axis=1)
    return float(np.mean(min_dists))


def compute_spacing(objectives: np.ndarray) -> float:
    """Schott'un Spacing (S) metriğini hesaplar (düşük değer daha homojen dağılımı gösterir)."""
    n = len(objectives)
    if n < 3:
        return 0.0

    # Normalize ederek ölçek etkisini kaldır
    mins = objectives.min(axis=0)
    maxs = objectives.max(axis=0)
    span = np.maximum(maxs - mins, 1e-12)
    norm_obj = (objectives - mins) / span

    diff = np.abs(norm_obj[:, None, :] - norm_obj[None, :, :]).sum(axis=2)
    np.fill_diagonal(diff, np.inf)
    d_i = diff.min(axis=1)
    d_mean = float(np.mean(d_i))
    return float(np.sqrt(np.mean((d_i - d_mean) ** 2)))


def evaluate_algorithms(
    results: Dict[str, OptimizationResult],
    risk_free_rate: float = 0.0,
    analytical_frontier: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict[str, AlgorithmEvaluation], Dict[str, object]]:
    """Tüm algoritmaları ortak referans noktası ve analitik sınır üzerinden değerlendirir."""
    obj_sets: List[np.ndarray] = []
    for res in results.values():
        obj_sets.append(np.column_stack((res.risks, -res.returns)))

    analytical_obj: Optional[np.ndarray] = None
    if analytical_frontier is not None and len(analytical_frontier["risks"]) > 0:
        analytical_obj = np.column_stack(
            (analytical_frontier["risks"], -analytical_frontier["returns"])
        )
        obj_sets.append(analytical_obj)

    ref_point = compute_reference_point(obj_sets, margin=0.05)
    all_pts = np.vstack(obj_sets)
    ideal_point = all_pts.min(axis=0)
    nadir_point = all_pts.max(axis=0)
    max_box_area = float(np.prod(ref_point - ideal_point))

    analytical_hv = (
        compute_hypervolume_2d(analytical_obj, ref_point)
        if analytical_obj is not None
        else None
    )

    evaluations: Dict[str, AlgorithmEvaluation] = {}
    for name, res in results.items():
        obj = np.column_stack((res.risks, -res.returns))
        sharpes = compute_sharpe_ratios(res.returns, res.risks, risk_free_rate)

        max_sharpe_idx = int(np.argmax(sharpes))
        min_var_idx = int(np.argmin(res.variances))
        max_ret_idx = int(np.argmax(res.returns))

        hv = compute_hypervolume_2d(obj, ref_point)
        norm_hv = hv / max_box_area if max_box_area > 1e-12 else 0.0
        hv_ratio = (hv / analytical_hv) if (analytical_hv and analytical_hv > 1e-12) else None
        igd = (
            compute_igd(obj, analytical_obj, ideal_point, nadir_point)
            if analytical_obj is not None
            else None
        )
        spacing = compute_spacing(obj)
        hv_history = [compute_hypervolume_2d(hist_obj, ref_point) for hist_obj in res.history_objectives]

        evaluations[name] = AlgorithmEvaluation(
            algorithm=name,
            runtime_sec=res.runtime_sec,
            n_pareto_solutions=len(res.risks),
            hypervolume=hv,
            normalized_hypervolume=norm_hv,
            hv_ratio_to_analytical=hv_ratio,
            igd=igd,
            spacing=spacing,
            max_sharpe=_build_portfolio_summary("Max Sharpe", max_sharpe_idx, res, risk_free_rate),
            min_variance=_build_portfolio_summary("Min Varyans", min_var_idx, res, risk_free_rate),
            max_return=_build_portfolio_summary("Max Getiri", max_ret_idx, res, risk_free_rate),
            hv_history=hv_history,
        )

    benchmark_info: Dict[str, object] = {
        "risk_free_rate": risk_free_rate,
        "reference_point_risk": float(ref_point[0]),
        "reference_point_neg_return": float(ref_point[1]),
        "reference_point_return": float(-ref_point[1]),
        "ideal_risk": float(ideal_point[0]),
        "ideal_return": float(-ideal_point[1]),
        "analytical_hv": float(analytical_hv) if analytical_hv is not None else None,
        "analytical_normalized_hv": (
            float(analytical_hv / max_box_area)
            if (analytical_hv is not None and max_box_area > 1e-12)
            else None
        ),
    }

    return evaluations, benchmark_info
