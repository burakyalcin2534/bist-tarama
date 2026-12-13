import warnings
from itertools import combinations
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

warnings.filterwarnings("ignore")

# ==============================================================================
# PROFESYONEL 17:40 OVERNIGHT + BACKTEST KONFİGÜRASYONU
# ==============================================================================
CONFIG = {
    "LOOKBACK_DAYS": "1y",                # Geçmiş veri penceresi (252 işlem günü)
    "MIN_TRADING_DAYS": 180,              # Yeni halka arzları eleme eşiği
    "MIN_DAILY_TURNOVER_TL": 30_000_000,  # Minimum günlük hacim (30 Milyon TL)
    "SAME_SECTOR_ONLY": True,             # Sadece aynı sektör içi eşleştirme
    "MIN_CORRELATION": 0.78,              # Yüksek korelasyon şartı
    "MAX_P_VALUE": 0.05,                  # Engle-Granger eşbütünleşme p-değeri
    "ZSCORE_WINDOW": 20,                  # 20 günlük hareketli Z-Skoru
    "ZSCORE_THRESHOLD": 1.8,              # Makas açılma eşiği (|Z| >= 1.8)
    "MIN_HALF_LIFE": 1.0,                 # Minimum yarı ömür (gün)
    "MAX_HALF_LIFE": 15.0,                # Hızlı kapanan makaslar (max 15 gün)

    # 17:40 MİKRO YAPI & RİSK FİLTRELERİ
    "MIN_DAILY_CHANGE_PCT": -7.5,         # Düşen bıçak hisseleri ele
    "MAX_DAILY_CHANGE_PCT": 8.0,          # Tavana yapışmış hisseleri ele
    "MIN_CLV_SCORE": 0.25,                # Kapanış gücü (0=gün içi dip, 1=gün içi tepe)
    "MIN_RVOL": 0.65,                     # 10 günlük ortalama hacme göre minimum RVOL

    # BACKTEST PARAMETRELERİ
    "ROLLING_BETA_WINDOW": 60,            # Sızıntısız hareketli beta penceresi (gün)
    "COMMISSION_ROUNDTRIP_PCT": 0.20,     # Alım+Satım toplam komisyon + kayma (%)
    "EXPORT_CSV": True
}

# TradingView İngilizce Sektör -> Türkçe Karşılıkları
SECTOR_TR_MAP = {
    "Finance": "Finans & GYO",
    "Consumer Non-Durables": "Gıda & Tüketim",
    "Consumer Durables": "Dayanıklı Tüketim",
    "Consumer Services": "Tüketici Hizmetleri",
    "Producer Manufacturing": "Sanayi & İmalat",
    "Process Industries": "Kimya & Hammadde",
    "Non-Energy Minerals": "Madencilik & Çimento",
    "Energy Minerals": "Enerji & Petrol",
    "Utilities": "Elektrik & Altyapı",
    "Electronic Technology": "Elektronik & Savunma",
    "Technology Services": "Yazılım & Teknoloji",
    "Transportation": "Ulaştırma & Lojistik",
    "Retail Trade": "Perakende Ticaret",
    "Distribution Services": "Toptan Dağıtım",
    "Commercial Services": "Ticari Hizmetler",
    "Industrial Services": "Endüstriyel Hizmet",
    "Health Technology": "Sağlık Teknolojisi",
    "Health Services": "Sağlık Hizmetleri",
    "Communications": "İletişim & Telekom",
    "Miscellaneous": "Holding & Diğer"
}


def tr_sector(sec_name: str) -> str:
    return SECTOR_TR_MAP.get(sec_name, sec_name)


def print_pretty_table(df: pd.DataFrame, title: str):
    """Tabloyu başlığıyla birlikte çerçeveli ve okunaklı şekilde yazdırır."""
    width = 135
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)
    if HAS_TABULATE:
        print(tabulate(
            df,
            headers="keys",
            tablefmt="fancy_grid",
            showindex=False,
            stralign="center",
            numalign="center"
        ))
    else:
        print(df.to_string(index=False))


def print_trader_summary(top_picks: pd.DataFrame):
    """Her hisse için insan dilinde, anlaşılır Türkçe trader yorumu üretir."""
    width = 135
    print("\n" + "═" * width)
    print("  OTOMATİK TRADER ÖZETİ VE HİSSE BAZLI DEĞERLENDİRME")
    print("═" * width)

    for _, row in top_picks.head(12).iterrows():
        hisse = row["Hisse"]
        islem = int(row["Gecmis_Islem"])
        win = row["Acilis_Basari"]
        ort_acilis = row["Ort_Acilis"]
        ort_zirve = row["Ort_Zirve"]
        kf = row["Ort_KF"]
        clv = int(row["Kapanış Gücü"])
        teyit = int(row["Teyit"])

        # Kapanış gücü yorumu
        if clv >= 70:
            clv_yorum = f"Kapanış gücü (%{clv}) ile güçlü alıcılı kapanmış."
        elif clv >= 45:
            clv_yorum = f"Kapanış gücü (%{clv}) ile gün içi dengeli bölgede kapanmış."
        else:
            clv_yorum = f"Kapanış gücü (%{clv}) ile gün içi dibe yakın/zayıf kapanmış."

        # Çoklu teyit notu
        teyit_notu = f" ({teyit} farklı sektör eşlikçisinden çoklu teyitli)" if teyit >= 2 else ""

        # Geçmiş performans & Kâr Faktörü yorumu
        if islem == 0:
            metin = (
                f"• {hisse}{teyit_notu}: Geçmiş 1 yılda bu eşiklerle test edilecek yeterli sinyal oluşmamış. "
                f"{clv_yorum}"
            )
        else:
            if kf >= 1.30:
                kf_notu = " (1.30 üzeri olduğu için geçmişte istatistiksel olarak güçlü kâr üretmiş)."
            elif kf >= 1.00:
                kf_notu = " (1.00 civarında olduğu için geçmişte başabaş/hafif pozitif kalmış)."
            else:
                kf_notu = " (1'in altında olduğu için geçmişte açılışta zarar yazma eğiliminde olmuş)."

            metin = (
                f"• {hisse}{teyit_notu}: {islem} geçmiş işlemde ertesi gün açılışta %{win:.1f} başarı "
                f"(ort. %{ort_acilis:+.2f}), gün içi en yüksek seviyede ortalama %{ort_zirve:+.2f} tepki "
                f"ve {kf:.2f} Kâr Faktörü üretmiş{kf_notu} {clv_yorum}"
            )

        print(metin)
    print("═" * width)


# ==============================================================================
# 1. ADIM: 17:40 ANLIK BIST VERİLERİNİ ÇEKME (REQUESTS İLE)
# ==============================================================================
def get_live_bist_snapshot(min_turnover: float) -> pd.DataFrame:
    print(f"[1/5] {datetime.now().strftime('%H:%M')} BIST Tüm anlık piyasa verileri çekiliyor...")
    url = "https://scanner.tradingview.com/turkey/scan"
    columns = [
        "name",                     # 0
        "sector",                   # 1
        "close",                    # 2
        "open",                     # 3
        "high",                     # 4
        "low",                      # 5
        "change",                   # 6
        "Value.Traded",             # 7
        "relative_volume_10d_calc", # 8
        "RSI"                       # 9
    ]
    payload = {
        "filter": [
            {"left": "type", "operation": "equal", "right": "stock"},
            {"left": "Value.Traded", "operation": "egreater", "right": min_turnover}
        ],
        "options": {"lang": "en"},
        "markets": ["turkey"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "columns": columns,
        "sort": {"sortBy": "Value.Traded", "sortOrder": "desc"},
        "range": [0, 1000]
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=20)
        resp.raise_for_status()
        data = resp.json().get("data", [])

        rows = []
        for item in data:
            d = item.get("d", [])
            if len(d) >= 10 and d[0] and d[1] and d[2] is not None:
                high_p = d[4] if d[4] is not None else d[2]
                low_p = d[5] if d[5] is not None else d[2]
                clv = (d[2] - low_p) / (high_p - low_p) if high_p > low_p else 0.5

                rows.append({
                    "name": str(d[0]),
                    "yf_ticker": f"{d[0]}.IS",
                    "sector": tr_sector(str(d[1])),
                    "live_close": float(d[2]),
                    "live_open": float(d[3]) if d[3] else float(d[2]),
                    "live_high": float(high_p),
                    "live_low": float(low_p),
                    "change_pct": round(float(d[6]), 2) if d[6] is not None else 0.0,
                    "turnover_m": round(float(d[7]) / 1_000_000, 1) if d[7] else 0.0,
                    "rvol": round(float(d[8]), 2) if d[8] is not None else 1.0,
                    "rsi": round(float(d[9]), 1) if d[9] is not None else 50.0,
                    "clv": round(clv, 2)
                })

        df = pd.DataFrame(rows)
        if df.empty:
            raise ValueError("Canlı veri boş döndü.")
        print(f"      -> {len(df)} likit hissenin 17:40 canlı verisi alındı.")
        return df
    except Exception as e:
        raise RuntimeError(f"Canlı veri çekme hatası: {e}")


# ==============================================================================
# 2. ADIM: TARİHSEL OHLC VERİSİ + 17:40 CANLI FİYAT ENJEKSİYONU
# ==============================================================================
def download_and_inject_live(universe: pd.DataFrame, period: str, min_days: int):
    tickers = universe["yf_ticker"].tolist()
    print(f"[2/5] {len(tickers)} hisse için tarihsel OHLC verisi indiriliyor...")

    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True
    )

    if isinstance(raw.columns, pd.MultiIndex):
        opens = raw["Open"].copy()
        highs = raw["High"].copy()
        lows = raw["Low"].copy()
        closes = raw["Close"].copy()
    else:
        opens = raw[["Open"]].copy()
        highs = raw[["High"]].copy()
        lows = raw[["Low"]].copy()
        closes = raw[["Close"]].copy()
        opens.columns = highs.columns = lows.columns = closes.columns = tickers

    valid_cols = closes.columns[closes.notna().sum() >= min_days]
    closes = closes[valid_cols].ffill().dropna()
    opens = opens[valid_cols].ffill().loc[closes.index]
    highs = highs[valid_cols].ffill().loc[closes.index]
    lows = lows[valid_cols].ffill().loc[closes.index]

    hist_ohlc = {
        "open": opens.copy(),
        "high": highs.copy(),
        "low": lows.copy(),
        "close": closes.copy()
    }

    today_ts = pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
    live_map = dict(zip(universe["yf_ticker"], universe["live_close"]))

    if closes.index[-1].normalize() == today_ts:
        for col in closes.columns:
            if col in live_map:
                closes.iloc[-1, closes.columns.get_loc(col)] = live_map[col]
    else:
        new_row = {col: live_map.get(col, closes[col].iloc[-1]) for col in closes.columns}
        closes.loc[today_ts] = new_row

    atr_pct_map = {}
    for col in closes.columns:
        try:
            c = hist_ohlc["close"][col].iloc[-15:]
            h = hist_ohlc["high"][col].iloc[-15:]
            l = hist_ohlc["low"][col].iloc[-15:]
            tr = pd.concat([
                (h - l),
                (h - c.shift(1)).abs(),
                (l - c.shift(1)).abs()
            ], axis=1).max(axis=1)
            atr_pct_map[col] = round((tr.mean() / c.iloc[-1]) * 100, 2)
        except Exception:
            atr_pct_map[col] = 3.0

    print(f"      -> {closes.shape[1]} hisse canlı 17:40 verisiyle senkronize edildi.")
    return closes, hist_ohlc, atr_pct_map


# ==============================================================================
# 3. ADIM: İSTATİSTİKSEL ARBİTRAJ + SIZINTISIZ BACKTEST MOTORU
# ==============================================================================
def calculate_half_life(spread: pd.Series) -> float:
    spread_lag = spread.shift(1).dropna()
    spread_ret = spread.diff().dropna()
    spread_lag = spread_lag.loc[spread_ret.index]

    X = sm.add_constant(spread_lag)
    lam = sm.OLS(spread_ret, X).fit().params.iloc[1]
    if lam >= 0:
        return np.inf
    return -np.log(2) / lam


def analyze_pair(s1: pd.Series, s2: pd.Series, z_window: int):
    log_s1, log_s2 = np.log(s1), np.log(s2)

    corr = log_s1.corr(log_s2)
    if corr < CONFIG["MIN_CORRELATION"]:
        return None

    _, p_value, _ = coint(log_s1, log_s2)
    if p_value > CONFIG["MAX_P_VALUE"]:
        return None

    beta = sm.OLS(log_s1, sm.add_constant(log_s2)).fit().params.iloc[1]
    if beta <= 0:
        return None

    spread = log_s1 - beta * log_s2
    half_life = calculate_half_life(spread)
    if not (CONFIG["MIN_HALF_LIFE"] <= half_life <= CONFIG["MAX_HALF_LIFE"]):
        return None

    rolling_mean = spread.rolling(window=z_window).mean()
    rolling_std = spread.rolling(window=z_window).std()
    current_z = ((spread - rolling_mean) / rolling_std).iloc[-1]

    if np.isnan(current_z) or abs(current_z) < CONFIG["ZSCORE_THRESHOLD"]:
        return None

    return {
        "corr": round(corr, 3),
        "p_value": round(p_value, 4),
        "beta": round(beta, 3),
        "half_life": round(half_life, 1),
        "z_score": round(current_z, 2)
    }


def run_pair_backtest(t1: str, t2: str, hist_ohlc: dict) -> dict:
    c1, c2 = hist_ohlc["close"][t1], hist_ohlc["close"][t2]
    o1, o2 = hist_ohlc["open"][t1], hist_ohlc["open"][t2]
    h1, h2 = hist_ohlc["high"][t1], hist_ohlc["high"][t2]
    l1, l2 = hist_ohlc["low"][t1], hist_ohlc["low"][t2]

    log_c1, log_c2 = np.log(c1), np.log(c2)

    b_win = CONFIG["ROLLING_BETA_WINDOW"]
    rolling_beta = log_c1.rolling(b_win).cov(log_c2) / log_c2.rolling(b_win).var()
    spread = log_c1 - rolling_beta * log_c2

    z_win = CONFIG["ZSCORE_WINDOW"]
    z_series = (spread - spread.rolling(z_win).mean()) / spread.rolling(z_win).std()

    clv1 = (c1 - l1) / (h1 - l1).replace(0, np.nan)
    clv2 = (c2 - l2) / (h2 - l2).replace(0, np.nan)
    chg1 = c1.pct_change() * 100
    chg2 = c2.pct_change() * 100

    comm = CONFIG["COMMISSION_ROUNDTRIP_PCT"]
    next_open_1 = (o1.shift(-1) / c1 - 1) * 100 - comm
    next_high_1 = (h1.shift(-1) / c1 - 1) * 100 - comm
    next_close_1 = (c1.shift(-1) / c1 - 1) * 100 - comm

    next_open_2 = (o2.shift(-1) / c2 - 1) * 100 - comm
    next_high_2 = (h2.shift(-1) / c2 - 1) * 100 - comm
    next_close_2 = (c2.shift(-1) / c2 - 1) * 100 - comm

    thresh = CONFIG["ZSCORE_THRESHOLD"]
    min_chg, max_chg = CONFIG["MIN_DAILY_CHANGE_PCT"], CONFIG["MAX_DAILY_CHANGE_PCT"]
    min_clv = CONFIG["MIN_CLV_SCORE"]

    sig1 = (
        (z_series <= -thresh) &
        (chg1 >= min_chg) & (chg1 <= max_chg) &
        (clv1 >= min_clv)
    ).iloc[:-1]

    sig2 = (
        (z_series >= thresh) &
        (chg2 >= min_chg) & (chg2 <= max_chg) &
        (clv2 >= min_clv)
    ).iloc[:-1]

    open_rets = pd.concat([next_open_1.iloc[:-1][sig1], next_open_2.iloc[:-1][sig2]]).dropna()
    high_rets = pd.concat([next_high_1.iloc[:-1][sig1], next_high_2.iloc[:-1][sig2]]).dropna()
    close_rets = pd.concat([next_close_1.iloc[:-1][sig1], next_close_2.iloc[:-1][sig2]]).dropna()

    n_trades = len(open_rets)
    if n_trades == 0:
        return {
            "bt_trades": 0,
            "bt_open_win": 0.0,
            "bt_avg_open": 0.0,
            "bt_avg_high": 0.0,
            "bt_close_win": 0.0,
            "bt_pf": 0.0
        }

    open_win_rate = (open_rets > 0).mean() * 100
    close_win_rate = (close_rets > 0).mean() * 100
    gross_profit = open_rets[open_rets > 0].sum()
    gross_loss = abs(open_rets[open_rets < 0].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else (9.99 if gross_profit > 0 else 0.0)

    return {
        "bt_trades": int(n_trades),
        "bt_open_win": round(open_win_rate, 1),
        "bt_avg_open": round(open_rets.mean(), 2),
        "bt_avg_high": round(high_rets.mean(), 2),
        "bt_close_win": round(close_win_rate, 1),
        "bt_pf": round(min(pf, 9.99), 2)
    }


def compute_overnight_score(z_abs: float, p_val: float, half_life: float,
                            clv: float, rvol: float, intraday_div: float) -> float:
    s_z = min(z_abs / 3.5, 1.0) * 30
    s_hl = max(0, (1.0 - half_life / CONFIG["MAX_HALF_LIFE"])) * 20
    s_clv = clv * 20
    s_div = min(max(intraday_div, 0) / 5.0, 1.0) * 15
    s_stat = ((1.0 - p_val / 0.05) * 10) + (min(rvol / 1.5, 1.0) * 5)
    return round(s_z + s_hl + s_clv + s_div + s_stat, 1)


# ==============================================================================
# 4. ADIM: ANA 17:40 TARAMA + BACKTEST MOTORU + OTOMATİK TRADER YORUMU
# ==============================================================================
def run_1740_scanner_with_backtest():
    universe = get_live_bist_snapshot(CONFIG["MIN_DAILY_TURNOVER_TL"])
    prices, hist_ohlc, atr_map = download_and_inject_live(
        universe, CONFIG["LOOKBACK_DAYS"], CONFIG["MIN_TRADING_DAYS"]
    )

    universe = universe[universe["yf_ticker"].isin(prices.columns)].copy()
    meta = universe.set_index("yf_ticker").to_dict(orient="index")

    pairs_to_test = []
    if CONFIG["SAME_SECTOR_ONLY"]:
        for sector, group in universe.groupby("sector"):
            sec_tickers = group["yf_ticker"].tolist()
            if len(sec_tickers) >= 2:
                for t1, t2 in combinations(sec_tickers, 2):
                    pairs_to_test.append((t1, t2, sector))
    else:
        for t1, t2 in combinations(universe["yf_ticker"].tolist(), 2):
            pairs_to_test.append((t1, t2, f"{meta[t1]['sector']} / {meta[t2]['sector']}"))

    print(f"[3/5] {len(pairs_to_test)} hisse çifti canlı 17:40 makasına göre test ediliyor...")

    signals = []
    for t1, t2, sector in pairs_to_test:
        res = analyze_pair(prices[t1], prices[t2], CONFIG["ZSCORE_WINDOW"])
        if res is None:
            continue

        z = res["z_score"]
        long_t, short_t = (t1, t2) if z < 0 else (t2, t1)
        m_long, m_short = meta[long_t], meta[short_t]

        # 17:40 MİKRO YAPI FİLTRELERİ
        if not (CONFIG["MIN_DAILY_CHANGE_PCT"] <= m_long["change_pct"] <= CONFIG["MAX_DAILY_CHANGE_PCT"]):
            continue
        if m_long["clv"] < CONFIG["MIN_CLV_SCORE"]:
            continue
        if m_long["rvol"] < CONFIG["MIN_RVOL"]:
            continue

        bt = run_pair_backtest(t1, t2, hist_ohlc)

        intraday_div = round(m_short["change_pct"] - m_long["change_pct"], 2)
        o_score = compute_overnight_score(
            abs(z), res["p_value"], res["half_life"],
            m_long["clv"], m_long["rvol"], intraday_div
        )

        entry_p = m_long["live_close"]
        atr_pct = atr_map.get(long_t, 3.0)
        stop_p = round(entry_p * (1 - (atr_pct * 0.85) / 100), 2)
        target_p = round(entry_p * (1 + (atr_pct * 1.25) / 100), 2)

        signals.append({
            "Hisse": m_long["name"],
            "Pahalı Eşlikçi": m_short["name"],
            "Sektör": sector,
            "17:40 Fiyat": entry_p,
            "Günlük %": m_long["change_pct"],
            "Kapanış Gücü": int(round(m_long["clv"] * 100)),
            "Göreceli Hacim": m_long["rvol"],
            "Makas (Z)": abs(z),
            "Kapanma (Gün)": res["half_life"],
            "Hedef Fiyat": target_p,
            "Zarar Kes": stop_p,
            "Genel Puan": o_score,
            "Geçmiş İşlem": bt["bt_trades"],
            "Açılış Başarı %": bt["bt_open_win"],
            "Ort. Açılış %": bt["bt_avg_open"],
            "Ort. Zirve %": bt["bt_avg_high"],
            "Kâr Faktörü": bt["bt_pf"]
        })

    print(f"[4/5] Aktif fırsatlar ve geçmiş backtest metrikleri hesaplandı ({len(signals)} sinyal).")

    if not signals:
        print("\nMevcut sıkı 17:40 kriterleriyle aktif sinyal bulunamadı.")
        print("İpucu: ZSCORE_THRESHOLD=1.5 veya MIN_CLV_SCORE=0.15 yaparak tekrar deneyebilirsiniz.")
        return

    df_sig = pd.DataFrame(signals).sort_values(
        by=["Açılış Başarı %", "Genel Puan"], ascending=[False, False]
    )

    # --------------------------------------------------------------------------
    # TABLO 1: 17:40 ÖNCELİKLİ AL ADAYLARI (ÖZET)
    # --------------------------------------------------------------------------
    top_picks = (
        df_sig.groupby(["Hisse", "Sektör", "17:40 Fiyat", "Günlük %", "Kapanış Gücü", "Hedef Fiyat", "Zarar Kes"])
        .agg(
            Teyit=("Pahalı Eşlikçi", "count"),
            Makas_Z=("Makas (Z)", "mean"),
            Genel_Puan=("Genel Puan", "max"),
            Gecmis_Islem=("Geçmiş İşlem", "sum"),
            Acilis_Basari=("Açılış Başarı %", "mean"),
            Ort_Acilis=("Ort. Açılış %", "mean"),
            Ort_Zirve=("Ort. Zirve %", "mean"),
            Ort_KF=("Kâr Faktörü", "mean"),
            Eslikciler=("Pahalı Eşlikçi", lambda x: ", ".join(x.head(2)))
        )
        .reset_index()
        .sort_values(by=["Teyit", "Acilis_Basari", "Genel_Puan"], ascending=[False, False, False])
    )

    t1_display = pd.DataFrame({
        "Hisse": top_picks["Hisse"],
        "Sektör": top_picks["Sektör"],
        "17:40 Fiyat": top_picks["17:40 Fiyat"].map(lambda x: f"{x:.2f} ₺"),
        "Günlük %": top_picks["Günlük %"].map(lambda x: f"%{x:+.2f}"),
        "Kapanış Gücü": top_picks["Kapanış Gücü"].map(lambda x: f"%{x}"),
        "Hedef": top_picks["Hedef Fiyat"].map(lambda x: f"{x:.2f} ₺"),
        "Zarar Kes": top_picks["Zarar Kes"].map(lambda x: f"{x:.2f} ₺"),
        "Teyit": top_picks["Teyit"],
        "Makas (Z)": top_picks["Makas_Z"].round(2),
        "Puan": top_picks["Genel_Puan"].round(1),
        "Test Sayısı": top_picks["Gecmis_Islem"],
        "Açılış Başarı": top_picks["Acilis_Basari"].map(lambda x: f"%{x:.1f}"),
        "Ort. Açılış": top_picks["Ort_Acilis"].map(lambda x: f"%{x:+.2f}"),
        "Ort. Zirve": top_picks["Ort_Zirve"].map(lambda x: f"%{x:+.2f}"),
        "Kâr Faktörü": top_picks["Ort_KF"].round(2),
        "Eşlikçiler": top_picks["Eslikciler"]
    })

    print_pretty_table(
        t1_display.head(12),
        f"17:40 ÖNCELİKLİ AL ADAYLARI VE GEÇMİŞ BAŞARI ÖZETİ ({datetime.now().strftime('%d.%m.%Y %H:%M')})"
    )

    # OTOMATİK TRADER ÖZETİ (İNSAN DİLİNDE AÇIKLAMA)
    print_trader_summary(top_picks)

    # --------------------------------------------------------------------------
    # TABLO 2: DETAYLI EŞLİ İŞLEM VE BACKTEST RAPORU
    # --------------------------------------------------------------------------
    t2_src = df_sig.head(15)
    t2_display = pd.DataFrame({
        "AL Adayı": t2_src["Hisse"],
        "Pahalı Eşlikçi": t2_src["Pahalı Eşlikçi"],
        "Sektör": t2_src["Sektör"],
        "Makas (Z)": t2_src["Makas (Z)"],
        "Kapanma Hızı": t2_src["Kapanma (Gün)"].map(lambda x: f"{x:.1f} gün"),
        "Genel Puan": t2_src["Genel Puan"],
        "Geçmiş İşlem": t2_src["Geçmiş İşlem"],
        "Açılış Başarı": t2_src["Açılış Başarı %"].map(lambda x: f"%{x:.1f}"),
        "Ort. Açılış": t2_src["Ort. Açılış %"].map(lambda x: f"%{x:+.2f}"),
        "Ort. Zirve": t2_src["Ort. Zirve %"].map(lambda x: f"%{x:+.2f}"),
        "Kâr Faktörü": t2_src["Kâr Faktörü"]
    })

    print_pretty_table(
        t2_display,
        "DETAYLI EŞLİ İŞLEM (PAIRS) VE GEÇMİŞ TEST RAPORU (KOMİSYON DÜŞÜLMÜŞ)"
    )

    # --------------------------------------------------------------------------
    # TABLO 3: SEKTÖR BAZLI GEÇMİŞ BAŞARI KARNESİ
    # --------------------------------------------------------------------------
    sector_bt = (
        df_sig[df_sig["Geçmiş İşlem"] > 0]
        .groupby("Sektör")
        .agg(
            Aktif_Cift=("Hisse", "count"),
            Toplam_Islem=("Geçmiş İşlem", "sum"),
            Ort_Acilis_Basari=("Açılış Başarı %", "mean"),
            Ort_Acilis_Getiri=("Ort. Açılış %", "mean"),
            Ort_Zirve_Getiri=("Ort. Zirve %", "mean"),
            Ort_KF=("Kâr Faktörü", "mean")
        )
        .reset_index()
        .sort_values(by="Ort_Acilis_Basari", ascending=False)
    )

    if not sector_bt.empty:
        t3_display = pd.DataFrame({
            "Sektör": sector_bt["Sektör"],
            "Aktif Çift": sector_bt["Aktif_Cift"],
            "Toplam Geçmiş İşlem": sector_bt["Toplam_Islem"],
            "Ort. Açılış Başarısı": sector_bt["Ort_Acilis_Basari"].map(lambda x: f"%{x:.1f}"),
            "Ort. Açılış Getirisi": sector_bt["Ort_Acilis_Getiri"].map(lambda x: f"%{x:+.2f}"),
            "Ort. Gün İçi Zirve": sector_bt["Ort_Zirve_Getiri"].map(lambda x: f"%{x:+.2f}"),
            "Ort. Kâr Faktörü": sector_bt["Ort_KF"].round(2)
        })
        print_pretty_table(t3_display, "[5/5] SEKTÖR BAZLI GEÇMİŞ BAŞARI KARNESİ")

    if CONFIG["EXPORT_CSV"]:
        fname = f"bist_1740_backtest_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        df_sig.to_csv(fname, index=False, encoding="utf-8-sig")
        print(f"\nDetaylı tarama ve backtest sonuçları '{fname}' dosyasına kaydedildi.")


if __name__ == "__main__":
    run_1740_scanner_with_backtest()
