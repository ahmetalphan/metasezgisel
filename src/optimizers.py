"""Çok Amaçlı Finansal Portföy Optimizasyonu için NSGA-II, MOPSO ve Analitik Markowitz modülü.

Amaç Fonksiyonları (Minimizasyon formunda):
    f1(w) = sqrt(w^T * Sigma * w)    (Yıllıklandırılmış Portföy Riski / Oynaklık)
    f2(w) = - (w^T * mu)             (Negatif Yıllıklandırılmış Beklenen Getiri)

Kısıtlar:
    sum(w_i) = 1
    0 <= w_i <= 1  (Açığa satış yok)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class OptimizationResult:
    """Bir çok amaçlı optimizasyon algoritmasının çalıştırma sonuçları."""

    algorithm: str
    weights: np.ndarray            # Pareto Front ağırlıkları, şekil (K, N)
    risks: np.ndarray              # Yıllıklandırılmış volatilite (std), şekil (K,)
    variances: np.ndarray          # Yıllıklandırılmış varyans (std^2), şekil (K,)
    returns: np.ndarray            # Yıllıklandırılmış beklenen getiri, şekil (K,)
    runtime_sec: float             # Çalışma süresi (saniye)
    pop_size: int
    n_generations: int
    n_evaluations: int
    history_objectives: List[np.ndarray] = field(default_factory=list)  # İterasyon bazlı Pareto hedefleri
    params: Dict[str, float | int] = field(default_factory=dict)


def repair_weights(W: np.ndarray) -> np.ndarray:
    """Ağırlık matrisini 0 <= w_i <= 1 ve sum(w_i) = 1 simpleksine projekte eder."""
    W = np.clip(W, 0.0, 1.0)
    if W.ndim == 1:
        total = float(W.sum())
        return W / total if total > 1e-12 else np.full_like(W, 1.0 / len(W))

    row_sums = W.sum(axis=1, keepdims=True)
    zero_mask = (row_sums <= 1e-12).ravel()
    if np.any(zero_mask):
        W[zero_mask] = 1.0 / W.shape[1]
        row_sums = W.sum(axis=1, keepdims=True)
    return W / row_sums


def evaluate_population(
    W: np.ndarray,
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
) -> np.ndarray:
    """Portföy ağırlıkları için amaç değerlerini [risk (std), -getiri] olarak hesaplar."""
    port_returns = W @ expected_returns
    # Varyans: diag(W @ Sigma @ W^T) = sum((W @ Sigma) * W, axis=1)
    port_vars = np.einsum("ij,jk,ik->i", W, cov_matrix, W)
    port_vars = np.maximum(port_vars, 0.0)
    port_risks = np.sqrt(port_vars)
    return np.column_stack((port_risks, -port_returns))


def generate_initial_population(
    pop_size: int,
    n_assets: int,
    seed: int = 42,
) -> np.ndarray:
    """Simpleks uzayını dengeli kapsayan karma Dirichlet + köşe başlangıç popülasyonu üretir."""
    rng = np.random.default_rng(seed)
    n_corners = min(n_assets, max(1, pop_size // 5))
    n_sparse = int((pop_size - n_corners) * 0.45)
    n_uniform = pop_size - n_corners - n_sparse

    blocks = []
    # Tek varlık köşeleri (yüksek getiri / uç noktalar için)
    corner_indices = rng.choice(n_assets, size=n_corners, replace=False) if n_corners <= n_assets else np.arange(n_assets)
    corners = np.zeros((len(corner_indices), n_assets), dtype=np.float64)
    for row, idx in enumerate(corner_indices):
        corners[row, idx] = 1.0
    blocks.append(corners)

    # Seyrek portföyler (Dirichlet alpha=0.25)
    if n_sparse > 0:
        blocks.append(rng.dirichlet(np.full(n_assets, 0.25), size=n_sparse))

    # Dengeli portföyler (Dirichlet alpha=1.0)
    if n_uniform > 0:
        blocks.append(rng.dirichlet(np.ones(n_assets), size=n_uniform))

    X0 = np.vstack(blocks)
    return repair_weights(X0)


def fast_non_dominated_sort(objectives: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Deb et al. (2002) Hızlı Baskılanmayan Sıralama (minimizasyon hedefleri için)."""
    n = objectives.shape[0]
    # dominates[i, j] == True <=> i çözümü j çözümünü baskılar
    le = objectives[:, None, :] <= objectives[None, :, :]
    lt = objectives[:, None, :] < objectives[None, :, :]
    dominates = np.all(le, axis=2) & np.any(lt, axis=2)

    domination_count = dominates.sum(axis=0).astype(np.int64)
    dominated_sets = [np.flatnonzero(dominates[i]) for i in range(n)]

    ranks = np.full(n, -1, dtype=np.int64)
    fronts: List[np.ndarray] = []

    current_front = np.flatnonzero(domination_count == 0)
    rank = 0
    while current_front.size > 0:
        fronts.append(current_front)
        ranks[current_front] = rank
        next_front: List[int] = []
        for p in current_front:
            for q in dominated_sets[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(int(q))
        current_front = np.array(next_front, dtype=np.int64)
        rank += 1

    return fronts, ranks


def get_non_dominated_indices(objectives: np.ndarray) -> np.ndarray:
    """Yalnızca Pareto Front (Rank 0) çözümlerinin indekslerini döndürür."""
    le = objectives[:, None, :] <= objectives[None, :, :]
    lt = objectives[:, None, :] < objectives[None, :, :]
    dominates = np.all(le, axis=2) & np.any(lt, axis=2)
    is_dominated = np.any(dominates, axis=0)
    return np.flatnonzero(~is_dominated)


def crowding_distance(objectives: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Verilen bir Pareto cephesi için normalize edilmiş yığılma mesafesini hesaplar."""
    k = len(front)
    distances = np.zeros(k, dtype=np.float64)
    if k <= 2:
        distances[:] = np.inf
        return distances

    front_obj = objectives[front]
    n_obj = front_obj.shape[1]

    for m in range(n_obj):
        order = np.argsort(front_obj[:, m])
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        obj_min = front_obj[order[0], m]
        obj_max = front_obj[order[-1], m]
        span = obj_max - obj_min
        if span <= 1e-12:
            continue
        diffs = (front_obj[order[2:], m] - front_obj[order[:-2], m]) / span
        distances[order[1:-1]] += diffs

    return distances


def _deduplicate_pareto(
    W: np.ndarray,
    F: np.ndarray,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pareto cephesini riske göre sıralar ve neredeyse özdeş noktaları temizler."""
    nd_idx = get_non_dominated_indices(F)
    W_nd = W[nd_idx]
    F_nd = F[nd_idx]

    order = np.argsort(F_nd[:, 0])
    W_nd = W_nd[order]
    F_nd = F_nd[order]

    keep = [0]
    for i in range(1, len(F_nd)):
        if np.linalg.norm(F_nd[i] - F_nd[keep[-1]]) > tol:
            keep.append(i)
    keep_arr = np.array(keep, dtype=np.int64)
    return W_nd[keep_arr], F_nd[keep_arr]


def _sbx_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    prob_c: float = 0.9,
    eta_c: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (SBX) operatörü [0, 1] sınırları içinde."""
    c1 = parent1.copy()
    c2 = parent2.copy()
    if rng.random() > prob_c:
        return c1, c2

    n = len(parent1)
    mask = (rng.random(n) <= 0.5) & (np.abs(parent1 - parent2) > 1e-12)
    if not np.any(mask):
        return c1, c2

    y1 = np.minimum(parent1[mask], parent2[mask])
    y2 = np.maximum(parent1[mask], parent2[mask])
    u = rng.random(y1.shape[0])

    # Alt sınır (0.0) için beta_q
    beta = 1.0 + (2.0 * y1 / (y2 - y1))
    alpha = 2.0 - beta ** (-(eta_c + 1.0))
    beta_q = np.where(
        u <= 1.0 / alpha,
        (u * alpha) ** (1.0 / (eta_c + 1.0)),
        (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0)),
    )
    child1_vals = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))

    # Üst sınır (1.0) için beta_q
    beta = 1.0 + (2.0 * (1.0 - y2) / (y2 - y1))
    alpha = 2.0 - beta ** (-(eta_c + 1.0))
    beta_q = np.where(
        u <= 1.0 / alpha,
        (u * alpha) ** (1.0 / (eta_c + 1.0)),
        (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0)),
    )
    child2_vals = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))

    child1_vals = np.clip(child1_vals, 0.0, 1.0)
    child2_vals = np.clip(child2_vals, 0.0, 1.0)

    swap = rng.random(y1.shape[0]) < 0.5
    c1[mask] = np.where(swap, child2_vals, child1_vals)
    c2[mask] = np.where(swap, child1_vals, child2_vals)
    return c1, c2


def _polynomial_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
    prob_m: float,
    eta_m: float = 20.0,
) -> np.ndarray:
    """Polinom Mutasyon operatörü [0, 1] aralığında."""
    mutated = individual.copy()
    mask = rng.random(len(mutated)) < prob_m
    if not np.any(mask):
        return mutated

    x = mutated[mask]
    u = rng.random(x.shape[0])
    delta1 = x  # x - 0
    delta2 = 1.0 - x
    mut_pow = 1.0 / (eta_m + 1.0)

    low_mask = u < 0.5
    delta_q = np.empty_like(x)

    if np.any(low_mask):
        xy = 1.0 - delta1[low_mask]
        val = 2.0 * u[low_mask] + (1.0 - 2.0 * u[low_mask]) * (xy ** (eta_m + 1.0))
        delta_q[low_mask] = (val ** mut_pow) - 1.0

    high_mask = ~low_mask
    if np.any(high_mask):
        xy = 1.0 - delta2[high_mask]
        val = 2.0 * (1.0 - u[high_mask]) + 2.0 * (u[high_mask] - 0.5) * (xy ** (eta_m + 1.0))
        delta_q[high_mask] = 1.0 - (val ** mut_pow)

    mutated[mask] = np.clip(x + delta_q, 0.0, 1.0)
    return mutated


def run_nsga2(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    pop_size: int = 120,
    n_generations: int = 200,
    crossover_prob: float = 0.9,
    eta_c: float = 15.0,
    eta_m: float = 20.0,
    seed: int = 42,
    initial_population: Optional[np.ndarray] = None,
    record_every: int = 10,
) -> OptimizationResult:
    """NSGA-II algoritması ile çok amaçlı portföy optimizasyonu yürütür."""
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_assets = len(expected_returns)
    prob_m = 1.0 / n_assets

    pop = (
        repair_weights(initial_population.copy())
        if initial_population is not None
        else generate_initial_population(pop_size, n_assets, seed=seed)
    )
    obj = evaluate_population(pop, expected_returns, cov_matrix)
    n_evals = pop_size

    fronts, ranks = fast_non_dominated_sort(obj)
    crowd = np.zeros(pop_size, dtype=np.float64)
    for front in fronts:
        crowd[front] = crowding_distance(obj, front)

    history_objectives: List[np.ndarray] = []

    for gen in range(n_generations):
        # İkili turnuva seçimi ile eşleşme havuzu oluştur
        offspring = np.empty_like(pop)
        for i in range(0, pop_size, 2):
            parents = []
            for _ in range(2):
                a, b = rng.integers(0, pop_size, size=2)
                if ranks[a] < ranks[b]:
                    winner = a
                elif ranks[b] < ranks[a]:
                    winner = b
                elif crowd[a] > crowd[b]:
                    winner = a
                elif crowd[b] > crowd[a]:
                    winner = b
                else:
                    winner = a if rng.random() < 0.5 else b
                parents.append(pop[winner])

            c1, c2 = _sbx_crossover(parents[0], parents[1], rng, prob_c=crossover_prob, eta_c=eta_c)
            c1 = _polynomial_mutation(c1, rng, prob_m=prob_m, eta_m=eta_m)
            c2 = _polynomial_mutation(c2, rng, prob_m=prob_m, eta_m=eta_m)
            offspring[i] = c1
            if i + 1 < pop_size:
                offspring[i + 1] = c2

        offspring = repair_weights(offspring)
        off_obj = evaluate_population(offspring, expected_returns, cov_matrix)
        n_evals += pop_size

        # Birleştirilmiş popülasyon (R_t = P_t U Q_t) ve elitist çevresel seçim
        combined_pop = np.vstack((pop, offspring))
        combined_obj = np.vstack((obj, off_obj))
        fronts, _ = fast_non_dominated_sort(combined_obj)

        next_indices: List[int] = []
        next_ranks = np.empty(pop_size, dtype=np.int64)
        next_crowd = np.empty(pop_size, dtype=np.float64)

        filled = 0
        for rank_idx, front in enumerate(fronts):
            cd = crowding_distance(combined_obj, front)
            if filled + len(front) <= pop_size:
                next_indices.extend(front.tolist())
                next_ranks[filled : filled + len(front)] = rank_idx
                next_crowd[filled : filled + len(front)] = cd
                filled += len(front)
            else:
                remaining = pop_size - filled
                selected_local = np.argsort(-cd)[:remaining]
                selected = front[selected_local]
                next_indices.extend(selected.tolist())
                next_ranks[filled:pop_size] = rank_idx
                next_crowd[filled:pop_size] = cd[selected_local]
                filled = pop_size
                break

        idx_arr = np.array(next_indices, dtype=np.int64)
        pop = combined_pop[idx_arr]
        obj = combined_obj[idx_arr]
        ranks = next_ranks
        crowd = next_crowd

        if record_every > 0 and ((gen + 1) % record_every == 0 or gen == n_generations - 1):
            _, f_nd = _deduplicate_pareto(pop, obj)
            history_objectives.append(f_nd)

    runtime_sec = time.perf_counter() - start_time
    pareto_w, pareto_f = _deduplicate_pareto(pop, obj)

    return OptimizationResult(
        algorithm="NSGA-II",
        weights=pareto_w,
        risks=pareto_f[:, 0],
        variances=pareto_f[:, 0] ** 2,
        returns=-pareto_f[:, 1],
        runtime_sec=runtime_sec,
        pop_size=pop_size,
        n_generations=n_generations,
        n_evaluations=n_evals,
        history_objectives=history_objectives,
        params={
            "pop_size": pop_size,
            "n_generations": n_generations,
            "crossover_prob": crossover_prob,
            "eta_c": eta_c,
            "eta_m": eta_m,
            "seed": seed,
        },
    )


def _select_leaders_by_crowding(
    archive_obj: np.ndarray,
    n_select: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Harici arşivden yığılma mesafesi ağırlıklı turnuva ile lider seçer (çeşitliliği teşvik eder)."""
    k = len(archive_obj)
    if k == 1:
        return np.zeros(n_select, dtype=np.int64)

    cd = crowding_distance(archive_obj, np.arange(k))
    finite_cd = cd[np.isfinite(cd)]
    max_finite = float(finite_cd.max()) if finite_cd.size > 0 else 1.0
    # Sınır noktaları (inf) için yüksek ama baskın olmayan sonlu ağırlık ata
    cd_clean = np.where(np.isfinite(cd), cd, max_finite * 2.0 + 1e-6)

    # İkili turnuva ile lider seçimi (yüksek yığılma mesafesi kazanır)
    cand_a = rng.integers(0, k, size=n_select)
    cand_b = rng.integers(0, k, size=n_select)
    choose_a = cd_clean[cand_a] >= cd_clean[cand_b]
    return np.where(choose_a, cand_a, cand_b)


def _update_archive(
    archive_w: np.ndarray,
    archive_f: np.ndarray,
    cand_w: np.ndarray,
    cand_f: np.ndarray,
    max_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Harici Pareto arşivini günceller ve max_size aşılırsa yığılma mesafesiyle budar."""
    merged_w = np.vstack((archive_w, cand_w)) if len(archive_w) > 0 else cand_w.copy()
    merged_f = np.vstack((archive_f, cand_f)) if len(archive_f) > 0 else cand_f.copy()

    w_nd, f_nd = _deduplicate_pareto(merged_w, merged_f)
    if len(f_nd) <= max_size:
        return w_nd, f_nd

    # Yığılma mesafesi en yüksek max_size çözümü koru
    cd = crowding_distance(f_nd, np.arange(len(f_nd)))
    keep_idx = np.argsort(-cd)[:max_size]
    keep_idx = keep_idx[np.argsort(f_nd[keep_idx, 0])]
    return w_nd[keep_idx], f_nd[keep_idx]


def run_mopso(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    pop_size: int = 120,
    n_generations: int = 200,
    archive_size: Optional[int] = None,
    w_start: float = 0.72,
    w_end: float = 0.35,
    c1: float = 1.5,
    c2: float = 1.5,
    v_max: float = 0.25,
    mutation_rate: float = 0.15,
    seed: int = 42,
    initial_population: Optional[np.ndarray] = None,
    record_every: int = 10,
) -> OptimizationResult:
    """MOPSO (Multi-Objective Particle Swarm Optimization) ile portföy optimizasyonu yürütür."""
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_assets = len(expected_returns)
    max_archive = archive_size if archive_size is not None else pop_size

    positions = (
        repair_weights(initial_population.copy())
        if initial_population is not None
        else generate_initial_population(pop_size, n_assets, seed=seed)
    )
    velocities = rng.uniform(-0.05, 0.05, size=(pop_size, n_assets))
    objectives = evaluate_population(positions, expected_returns, cov_matrix)
    n_evals = pop_size

    # Kişisel en iyiler (pbest)
    pbest_pos = positions.copy()
    pbest_obj = objectives.copy()

    # Harici Pareto arşivi
    archive_w, archive_f = _update_archive(
        np.empty((0, n_assets)),
        np.empty((0, 2)),
        positions,
        objectives,
        max_size=max_archive,
    )

    history_objectives: List[np.ndarray] = []

    for gen in range(n_generations):
        progress = gen / max(1, n_generations - 1)
        inertia = w_start - (w_start - w_end) * progress

        # Her parçacık için arşivden yığılma mesafesi bazlı lider (gbest) seç
        leader_indices = _select_leaders_by_crowding(archive_f, pop_size, rng)
        gbest_pos = archive_w[leader_indices]

        r1 = rng.random((pop_size, n_assets))
        r2 = rng.random((pop_size, n_assets))

        velocities = (
            inertia * velocities
            + c1 * r1 * (pbest_pos - positions)
            + c2 * r2 * (gbest_pos - positions)
        )
        velocities = np.clip(velocities, -v_max, v_max)
        positions = positions + velocities

        # Sınır yansıtma ve sönümleme
        below = positions < 0.0
        above = positions > 1.0
        velocities[below | above] *= -0.5
        positions = np.clip(positions, 0.0, 1.0)

        # Coello Coello et al. (2004) türbülans/mutasyon operatörü (zamanla azalan)
        pm_t = (1.0 - progress) ** (1.0 / max(mutation_rate, 1e-3))
        if pm_t > 1e-4:
            for i in range(pop_size):
                if rng.random() < pm_t:
                    positions[i] = _polynomial_mutation(
                        positions[i], rng, prob_m=1.0 / n_assets, eta_m=20.0
                    )

        positions = repair_weights(positions)
        objectives = evaluate_population(positions, expected_returns, cov_matrix)
        n_evals += pop_size

        # Kişisel en iyi (pbest) güncelleme (Pareto baskınlığı)
        new_dom_old = np.all(objectives <= pbest_obj, axis=1) & np.any(objectives < pbest_obj, axis=1)
        old_dom_new = np.all(pbest_obj <= objectives, axis=1) & np.any(pbest_obj < objectives, axis=1)
        incomparable = ~(new_dom_old | old_dom_new)
        replace_pbest = new_dom_old | (incomparable & (rng.random(pop_size) < 0.5))

        pbest_pos[replace_pbest] = positions[replace_pbest]
        pbest_obj[replace_pbest] = objectives[replace_pbest]

        # Harici arşivi güncelle
        archive_w, archive_f = _update_archive(
            archive_w, archive_f, positions, objectives, max_size=max_archive
        )

        if record_every > 0 and ((gen + 1) % record_every == 0 or gen == n_generations - 1):
            history_objectives.append(archive_f.copy())

    runtime_sec = time.perf_counter() - start_time

    return OptimizationResult(
        algorithm="MOPSO",
        weights=archive_w,
        risks=archive_f[:, 0],
        variances=archive_f[:, 0] ** 2,
        returns=-archive_f[:, 1],
        runtime_sec=runtime_sec,
        pop_size=pop_size,
        n_generations=n_generations,
        n_evaluations=n_evals,
        history_objectives=history_objectives,
        params={
            "pop_size": pop_size,
            "n_generations": n_generations,
            "archive_size": max_archive,
            "w_start": w_start,
            "w_end": w_end,
            "c1": c1,
            "c2": c2,
            "v_max": v_max,
            "mutation_rate": mutation_rate,
            "seed": seed,
        },
    )


def compute_analytical_frontier(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 60,
) -> Dict[str, np.ndarray]:
    """SLSQP kuadratik optimizasyon ile teorik Markowitz Etkin Sınırını hesaplar (referans kıyaslama)."""
    n_assets = len(expected_returns)
    bounds = [(0.0, 1.0)] * n_assets
    w0 = np.full(n_assets, 1.0 / n_assets)

    # 1. Global Minimum Varyans Portföyü
    res_gmv = minimize(
        lambda w: float(w @ cov_matrix @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w_gmv = repair_weights(res_gmv.x)
    min_ret = float(w_gmv @ expected_returns)
    max_ret = float(np.max(expected_returns))

    target_returns = np.linspace(min_ret, max_ret, n_points)
    frontier_risks = []
    frontier_returns = []
    frontier_weights = []

    prev_w = w_gmv
    for target in target_returns:
        res = minimize(
            lambda w: float(w @ cov_matrix @ w),
            prev_w,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w, t=target: float(w @ expected_returns) - t},
            ],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success:
            w_opt = repair_weights(res.x)
            prev_w = w_opt
            r_opt = float(w_opt @ expected_returns)
            v_opt = max(float(w_opt @ cov_matrix @ w_opt), 0.0)
            frontier_risks.append(np.sqrt(v_opt))
            frontier_returns.append(r_opt)
            frontier_weights.append(w_opt)

    return {
        "risks": np.array(frontier_risks, dtype=np.float64),
        "returns": np.array(frontier_returns, dtype=np.float64),
        "weights": np.array(frontier_weights, dtype=np.float64),
    }
