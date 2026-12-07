"""BIST 30 Çok Amaçlı Finansal Portföy Optimizasyonu - Ana Çalıştırma Betiği.

Bu betik aşağıdaki adımları sırasıyla yürütür:
1. BIST 30 (20 likit hisse, son 3 yıl) verisini yükler/önbellekten okur.
2. Analitik Markowitz Etkin Sınırını (SLSQP referans) hesaplar.
3. NSGA-II ve MOPSO algoritmalarını özdeş popülasyon boyutu, iterasyon sayısı
   ve ortak başlangıç popülasyonu ile çalıştırır.
4. Max Sharpe, Min Varyans, Hypervolume (HV), IGD ve Spacing metriklerini hesaplar.
5. Tüm sonuçları results/ altına JSON/CSV olarak kaydeder ve 300 DPI grafikleri üretir.
6. Profesyonel Türkçe PowerPoint sunumunu oluşturur.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.data_loader import load_bist30_data
from src.metrics import AlgorithmEvaluation, evaluate_algorithms
from src.optimizers import (
    compute_analytical_frontier,
    generate_initial_population,
    run_mopso,
    run_nsga2,
)
from src.visualize import generate_all_charts

DEFAULT_POP_SIZE = 150
DEFAULT_N_GENERATIONS = 250
DEFAULT_SEED = 42
DEFAULT_RISK_FREE_RATE = 0.0


def _portfolio_to_dict(summary, tickers) -> Dict[str, object]:
    weights_map = {
        t.replace(".IS", ""): round(float(w), 6)
        for t, w in zip(tickers, summary.weights)
        if w >= 0.001
    }
    weights_map = dict(sorted(weights_map.items(), key=lambda kv: -kv[1]))
    return {
        "label": summary.label,
        "expected_return": round(summary.expected_return, 6),
        "risk_std": round(summary.risk, 6),
        "variance": round(summary.variance, 6),
        "sharpe_ratio": round(summary.sharpe_ratio, 6),
        "n_active_assets": summary.n_active_assets,
        "weights": weights_map,
    }


def save_results_summary(
    data,
    results,
    evaluations: Dict[str, AlgorithmEvaluation],
    benchmark_info: Dict[str, object],
    chart_paths: Dict[str, Path],
    output_dir: Path,
) -> Path:
    """Tüm deneysel sonuçları JSON ve CSV formatında results/ altına kaydeder."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pareto cephelerini CSV olarak kaydet
    for name, res in results.items():
        slug = name.lower().replace("-", "")
        df = pd.DataFrame(res.weights, columns=data.short_tickers)
        df.insert(0, "expected_return", res.returns)
        df.insert(1, "risk_std", res.risks)
        df.insert(2, "variance", res.variances)
        df.insert(3, "sharpe_ratio", (res.returns - float(benchmark_info["risk_free_rate"])) / np.maximum(res.risks, 1e-12))
        df.to_csv(output_dir / f"pareto_{slug}.csv", index=False)

    # Kıyaslama özet tablosu (CSV)
    comp_rows = []
    for name, ev in evaluations.items():
        comp_rows.append({
            "Algoritma": name,
            "Pareto_Cozum_Sayisi": ev.n_pareto_solutions,
            "Hypervolume": round(ev.hypervolume, 6),
            "Normalize_Hypervolume": round(ev.normalized_hypervolume, 6),
            "Teorik_HV_Orani_Yuzde": round((ev.hv_ratio_to_analytical or 0.0) * 100.0, 2),
            "IGD": round(ev.igd, 6) if ev.igd is not None else None,
            "Spacing": round(ev.spacing, 6),
            "Max_Sharpe": round(ev.max_sharpe.sharpe_ratio, 6),
            "Max_Sharpe_Getiri": round(ev.max_sharpe.expected_return, 6),
            "Max_Sharpe_Risk": round(ev.max_sharpe.risk, 6),
            "Min_Varyans_Risk": round(ev.min_variance.risk, 6),
            "Min_Varyans_Getiri": round(ev.min_variance.expected_return, 6),
            "Calisma_Suresi_sn": round(ev.runtime_sec, 4),
        })
    pd.DataFrame(comp_rows).to_csv(output_dir / "algorithm_comparison.csv", index=False)

    # Kapsamlı JSON özeti (sunum ve dokümantasyon için tek gerçek kaynak)
    payload = {
        "dataset": {
            "n_assets": len(data.tickers),
            "tickers": data.tickers,
            "short_tickers": data.short_tickers,
            "start_date": data.start_date,
            "end_date": data.end_date,
            "trading_days": data.trading_days,
            "metadata": data.metadata,
            "annualized_returns": {
                s: round(float(r), 6) for s, r in zip(data.short_tickers, data.expected_returns)
            },
            "annualized_volatilities": {
                s: round(float(v), 6) for s, v in zip(data.short_tickers, data.volatilities)
            },
        },
        "experiment": {
            "pop_size": results["NSGA-II"].pop_size,
            "n_generations": results["NSGA-II"].n_generations,
            "n_evaluations": results["NSGA-II"].n_evaluations,
            "risk_free_rate": benchmark_info["risk_free_rate"],
            "seed": results["NSGA-II"].params.get("seed", DEFAULT_SEED),
        },
        "benchmark": benchmark_info,
        "algorithms": {},
        "charts": {k: str(v).replace("\\", "/") for k, v in chart_paths.items()},
    }

    for name, ev in evaluations.items():
        res = results[name]
        payload["algorithms"][name] = {
            "params": res.params,
            "runtime_sec": round(ev.runtime_sec, 4),
            "n_pareto_solutions": ev.n_pareto_solutions,
            "hypervolume": round(ev.hypervolume, 6),
            "normalized_hypervolume": round(ev.normalized_hypervolume, 6),
            "hv_ratio_to_analytical": round(ev.hv_ratio_to_analytical, 6) if ev.hv_ratio_to_analytical is not None else None,
            "igd": round(ev.igd, 6) if ev.igd is not None else None,
            "spacing": round(ev.spacing, 6),
            "max_sharpe": _portfolio_to_dict(ev.max_sharpe, data.tickers),
            "min_variance": _portfolio_to_dict(ev.min_variance, data.tickers),
            "max_return": _portfolio_to_dict(ev.max_return, data.tickers),
        }

    summary_path = output_dir / "optimization_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return summary_path


def print_console_report(evaluations: Dict[str, AlgorithmEvaluation], benchmark_info: Dict[str, object]) -> None:
    """Sonuçları okunaklı tablo biçiminde konsola yazdırır."""
    print("\n" + "=" * 78)
    print("BIST 30 ÇOK AMAÇLI PORTFÖY OPTİMİZASYONU — PERFORMANS ÖZETİ")
    print("=" * 78)
    print(f"{'Metrik':<28s} | {'NSGA-II':>20s} | {'MOPSO':>20s}")
    print("-" * 78)
    n, m = evaluations["NSGA-II"], evaluations["MOPSO"]
    print(f"{'Pareto Çözüm Sayısı':<28s} | {n.n_pareto_solutions:>20d} | {m.n_pareto_solutions:>20d}")
    print(f"{'Hypervolume (HV)':<28s} | {n.hypervolume:>20.6f} | {m.hypervolume:>20.6f}")
    print(f"{'Teorik Markowitz HV Oranı':<28s} | {(n.hv_ratio_to_analytical or 0)*100:>19.2f}% | {(m.hv_ratio_to_analytical or 0)*100:>19.2f}%")
    print(f"{'IGD (Analitik Sınıra Göre)':<28s} | {(n.igd or 0):>20.6f} | {(m.igd or 0):>20.6f}")
    print(f"{'Spacing (Dağılım)':<28s} | {n.spacing:>20.6f} | {m.spacing:>20.6f}")
    print(f"{'Max Sharpe Oranı':<28s} | {n.max_sharpe.sharpe_ratio:>20.4f} | {m.max_sharpe.sharpe_ratio:>20.4f}")
    print(f"{'Max Sharpe Getiri (%)':<28s} | {n.max_sharpe.expected_return*100:>19.2f}% | {m.max_sharpe.expected_return*100:>19.2f}%")
    print(f"{'Max Sharpe Risk (%)':<28s} | {n.max_sharpe.risk*100:>19.2f}% | {m.max_sharpe.risk*100:>19.2f}%")
    print(f"{'Min Varyans Risk (%)':<28s} | {n.min_variance.risk*100:>19.2f}% | {m.min_variance.risk*100:>19.2f}%")
    print(f"{'Min Varyans Getiri (%)':<28s} | {n.min_variance.expected_return*100:>19.2f}% | {m.min_variance.expected_return*100:>19.2f}%")
    print(f"{'Çalışma Süresi (sn)':<28s} | {n.runtime_sec:>20.4f} | {m.runtime_sec:>20.4f}")
    print("=" * 78)
    if benchmark_info.get("analytical_hv") is not None:
        print(f"Teorik Markowitz HV Referansı: {float(benchmark_info['analytical_hv']):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BIST 30 Çok Amaçlı Finansal Portföy Optimizasyonu")
    parser.add_argument("--pop-size", type=int, default=DEFAULT_POP_SIZE, help="Popülasyon / sürü boyutu")
    parser.add_argument("--generations", type=int, default=DEFAULT_N_GENERATIONS, help="İterasyon / nesil sayısı")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Rastgele sayı üreteci tohumu")
    parser.add_argument("--rf", type=float, default=DEFAULT_RISK_FREE_RATE, help="Risksiz faiz oranı (ondalık)")
    parser.add_argument("--refresh-data", action="store_true", help="Veriyi yfinance üzerinden yeniden çek")
    parser.add_argument("--skip-presentation", action="store_true", help="PowerPoint sunum üretimini atla")
    args = parser.parse_args()

    results_dir = Path("results")
    charts_dir = results_dir / "charts"

    # 1. Veri setini yükle
    data = load_bist30_data(cache_dir=results_dir, force_refresh=args.refresh_data)

    # 2. Analitik Markowitz Etkin Sınırını hesapla
    print("\n[Referans] Analitik Markowitz Etkin Sınırı (SLSQP) hesaplanıyor...")
    analytical = compute_analytical_frontier(data.expected_returns, data.cov_matrix, n_points=80)

    # 3. Adil kıyaslama için ortak başlangıç popülasyonu üret
    n_assets = len(data.tickers)
    shared_x0 = generate_initial_population(args.pop_size, n_assets, seed=args.seed)

    # 4. NSGA-II çalıştır
    print(f"[Optimizasyon] NSGA-II çalıştırılıyor (pop={args.pop_size}, iter={args.generations})...")
    res_nsga2 = run_nsga2(
        expected_returns=data.expected_returns,
        cov_matrix=data.cov_matrix,
        pop_size=args.pop_size,
        n_generations=args.generations,
        seed=args.seed,
        initial_population=shared_x0,
        record_every=10,
    )
    print(f"  -> NSGA-II tamamlandı: {res_nsga2.runtime_sec:.3f} sn | {len(res_nsga2.risks)} Pareto çözümü")

    # 5. MOPSO çalıştır
    print(f"[Optimizasyon] MOPSO çalıştırılıyor (pop={args.pop_size}, iter={args.generations})...")
    res_mopso = run_mopso(
        expected_returns=data.expected_returns,
        cov_matrix=data.cov_matrix,
        pop_size=args.pop_size,
        n_generations=args.generations,
        seed=args.seed,
        initial_population=shared_x0,
        record_every=10,
    )
    print(f"  -> MOPSO tamamlandı: {res_mopso.runtime_sec:.3f} sn | {len(res_mopso.risks)} Pareto çözümü")

    results = {"NSGA-II": res_nsga2, "MOPSO": res_mopso}

    # 6. Metrikleri hesapla
    evaluations, benchmark_info = evaluate_algorithms(
        results=results,
        risk_free_rate=args.rf,
        analytical_frontier=analytical,
    )
    print_console_report(evaluations, benchmark_info)

    # 7. Grafikleri üret (300 DPI)
    print("\n[Görselleştirme] 300 DPI grafikler oluşturuluyor...")
    chart_paths = generate_all_charts(
        data=data,
        results=results,
        evaluations=evaluations,
        benchmark_info=benchmark_info,
        analytical_frontier=analytical,
        charts_dir=charts_dir,
    )
    for key, path in chart_paths.items():
        print(f"  -> Kaydedildi: {path}")

    # 8. Özet sonuçları kaydet
    summary_path = save_results_summary(
        data=data,
        results=results,
        evaluations=evaluations,
        benchmark_info=benchmark_info,
        chart_paths=chart_paths,
        output_dir=results_dir,
    )
    print(f"\n[Kayıt] Deneysel özet kaydedildi: {summary_path}")

    # 9. PowerPoint sunumunu oluştur
    if not args.skip_presentation:
        try:
            from src.create_presentation import create_presentation

            pptx_path = create_presentation(summary_path=summary_path)
            print(f"[Sunum] Türkçe kurumsal sunum oluşturuldu: {pptx_path}")
        except ImportError:
            print("[Bilgi] src/create_presentation.py henüz bulunmadığı için sunum adımı atlandı.")


if __name__ == "__main__":
    main()
