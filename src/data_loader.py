"""BIST 30 hisse senedi verilerini çeken, temizleyen ve önbelleğe alan modül."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252

BIST30_TICKERS: List[str] = [
    "THYAO.IS",
    "TUPRS.IS",
    "GARAN.IS",
    "AKBNK.IS",
    "YKBNK.IS",
    "ISCTR.IS",
    "BIMAS.IS",
    "MGROS.IS",
    "KCHOL.IS",
    "SAHOL.IS",
    "SISE.IS",
    "EREGL.IS",
    "ASELS.IS",
    "TCELL.IS",
    "TTKOM.IS",
    "FROTO.IS",
    "TOASO.IS",
    "PGSUS.IS",
    "PETKM.IS",
    "EKGYO.IS",
]

STOCK_METADATA: Dict[str, Dict[str, str]] = {
    "THYAO.IS": {"name": "Türk Hava Yolları", "sector": "Ulaştırma"},
    "TUPRS.IS": {"name": "Tüpraş", "sector": "Enerji"},
    "GARAN.IS": {"name": "Garanti BBVA", "sector": "Bankacılık"},
    "AKBNK.IS": {"name": "Akbank", "sector": "Bankacılık"},
    "YKBNK.IS": {"name": "Yapı Kredi", "sector": "Bankacılık"},
    "ISCTR.IS": {"name": "İş Bankası (C)", "sector": "Bankacılık"},
    "BIMAS.IS": {"name": "BİM Mağazalar", "sector": "Perakende"},
    "MGROS.IS": {"name": "Migros", "sector": "Perakende"},
    "KCHOL.IS": {"name": "Koç Holding", "sector": "Holding"},
    "SAHOL.IS": {"name": "Sabancı Holding", "sector": "Holding"},
    "SISE.IS": {"name": "Şişecam", "sector": "Sanayi"},
    "EREGL.IS": {"name": "Erdemir", "sector": "Metal/Çelik"},
    "ASELS.IS": {"name": "Aselsan", "sector": "Savunma"},
    "TCELL.IS": {"name": "Turkcell", "sector": "Telekom"},
    "TTKOM.IS": {"name": "Türk Telekom", "sector": "Telekom"},
    "FROTO.IS": {"name": "Ford Otosan", "sector": "Otomotiv"},
    "TOASO.IS": {"name": "Tofaş Oto", "sector": "Otomotiv"},
    "PGSUS.IS": {"name": "Pegasus", "sector": "Ulaştırma"},
    "PETKM.IS": {"name": "Petkim", "sector": "Petrokimya"},
    "EKGYO.IS": {"name": "Emlak Konut GYO", "sector": "GYO"},
}


@dataclass
class PortfolioData:
    """Portföy optimizasyonu için temizlenmiş veri ve istatistik paketi."""

    tickers: List[str]
    prices: pd.DataFrame
    daily_returns: pd.DataFrame
    expected_returns: np.ndarray  # Yıllıklandırılmış beklenen getiri vektörü (N,)
    cov_matrix: np.ndarray        # Yıllıklandırılmış kovaryans matrisi (N, N)
    volatilities: np.ndarray      # Yıllıklandırılmış bireysel oynaklıklar (N,)
    start_date: str
    end_date: str
    trading_days: int
    metadata: Dict[str, Dict[str, str]]

    @property
    def short_tickers(self) -> List[str]:
        """'.IS' uzantısı temizlenmiş kısa hisse kodları."""
        return [t.replace(".IS", "") for t in self.tickers]


def _extract_close_prices(raw_df: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """yfinance çıktısından kapanış fiyatlarını güvenli şekilde çıkarır."""
    if raw_df.empty:
        raise ValueError("yfinance boş veri döndürdü. Ağ bağlantısını veya sembolleri kontrol edin.")

    if isinstance(raw_df.columns, pd.MultiIndex):
        if "Close" in raw_df.columns.get_level_values(0):
            prices = raw_df["Close"].copy()
        elif "Adj Close" in raw_df.columns.get_level_values(0):
            prices = raw_df["Adj Close"].copy()
        else:
            prices = raw_df.xs(raw_df.columns.get_level_values(0)[0], axis=1, level=0).copy()
    else:
        if "Close" in raw_df.columns:
            prices = raw_df[["Close"]].copy()
            prices.columns = tickers[:1]
        else:
            prices = raw_df.copy()

    # Sadece istenen sıradaki mevcut sembolleri tut
    available = [t for t in tickers if t in prices.columns]
    prices = prices[available]
    return prices


def _clean_prices(prices: pd.DataFrame, max_missing_ratio: float = 0.10) -> pd.DataFrame:
    """Eksik verileri temizler ve aykırı boşlukları doldurur."""
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]

    # Çok fazla eksik verisi olan hisseleri çıkar
    missing_ratios = prices.isna().mean()
    valid_cols = missing_ratios[missing_ratios <= max_missing_ratio].index.tolist()
    dropped = [c for c in prices.columns if c not in valid_cols]
    if dropped:
        print(f"[Uyarı] Eksik veri oranı yüksek hisseler çıkarıldı: {dropped}")

    cleaned = prices[valid_cols].copy()
    cleaned = cleaned.ffill().bfill().dropna(how="any")

    # Pozitif olmayan hatalı fiyat kayıtlarını temizle
    cleaned = cleaned[(cleaned > 0).all(axis=1)]
    if len(cleaned) < 252:
        raise ValueError(f"Yeterli işlem günü yok: yalnızca {len(cleaned)} gün bulundu.")
    return cleaned


def load_bist30_data(
    tickers: Optional[List[str]] = None,
    period: str = "3y",
    cache_dir: str | Path = "results",
    force_refresh: bool = False,
) -> PortfolioData:
    """BIST 30 hisselerinin son 3 yıllık kapanış fiyatlarını yükler ve önbelleğe alır.

    Args:
        tickers: Çekilecek hisse sembolleri (varsayılan: 20 likit BIST 30 hissesi).
        period: yfinance dönem parametresi (varsayılan: '3y').
        cache_dir: Önbellek dosyalarının kaydedileceği klasör (varsayılan: 'results').
        force_refresh: True ise önbellek yerine veriyi internetten yeniden çeker.

    Returns:
        PortfolioData: Fiyatlar, günlük getiriler, yıllıklandırılmış beklenen getiri ve kovaryans.
    """
    selected_tickers = list(tickers) if tickers is not None else list(BIST30_TICKERS)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    prices_file = cache_path / "bist30_prices.csv"
    cov_file = cache_path / "bist30_cov_matrix.csv"
    stats_file = cache_path / "bist30_stats.json"

    if prices_file.exists() and not force_refresh:
        print(f"[Veri] Önbellekten yükleniyor: {prices_file}")
        prices = pd.read_csv(prices_file, index_col=0, parse_dates=True)
        prices = _clean_prices(prices)
    else:
        print(f"[Veri] yfinance üzerinden {len(selected_tickers)} BIST 30 hissesi indiriliyor (period={period})...")
        raw = yf.download(
            tickers=selected_tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        prices = _extract_close_prices(raw, selected_tickers)
        prices = _clean_prices(prices)
        prices.to_csv(prices_file)
        print(f"[Veri] Fiyat verisi önbelleğe kaydedildi: {prices_file}")

    daily_returns = prices.pct_change().dropna(how="any")
    expected_returns = (daily_returns.mean() * TRADING_DAYS_PER_YEAR).to_numpy(dtype=np.float64)
    cov_df = daily_returns.cov() * TRADING_DAYS_PER_YEAR
    cov_matrix = cov_df.to_numpy(dtype=np.float64)
    # Sayısal kararlılık için kovaryans matrisini tam simetrik yap
    cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)
    volatilities = np.sqrt(np.diag(cov_matrix))

    active_tickers = list(prices.columns)
    start_date = prices.index.min().strftime("%Y-%m-%d")
    end_date = prices.index.max().strftime("%Y-%m-%d")
    trading_days = len(daily_returns)

    # Kovaryans ve özet istatistikleri önbelleğe kaydet
    cov_df.to_csv(cov_file)
    summary_payload = {
        "tickers": active_tickers,
        "start_date": start_date,
        "end_date": end_date,
        "trading_days": trading_days,
        "trading_days_per_year": TRADING_DAYS_PER_YEAR,
        "annualized_returns": {
            t: round(float(r), 6) for t, r in zip(active_tickers, expected_returns)
        },
        "annualized_volatilities": {
            t: round(float(v), 6) for t, v in zip(active_tickers, volatilities)
        },
    }
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    meta = {
        t: STOCK_METADATA.get(t, {"name": t.replace(".IS", ""), "sector": "Diğer"})
        for t in active_tickers
    }

    print(
        f"[Veri] {len(active_tickers)} hisse | {start_date} -> {end_date} "
        f"({trading_days} işlem günü) başarıyla hazırlandı."
    )
    return PortfolioData(
        tickers=active_tickers,
        prices=prices,
        daily_returns=daily_returns,
        expected_returns=expected_returns,
        cov_matrix=cov_matrix,
        volatilities=volatilities,
        start_date=start_date,
        end_date=end_date,
        trading_days=trading_days,
        metadata=meta,
    )


if __name__ == "__main__":
    data = load_bist30_data(force_refresh=True)
    print("\nYıllıklandırılmış Beklenen Getiri ve Risk (Oynaklık):")
    for t, r, v in zip(data.short_tickers, data.expected_returns, data.volatilities):
        print(f"  {t:<6s} | Getiri: {r * 100:6.2f}% | Oynaklık: {v * 100:6.2f}%")
