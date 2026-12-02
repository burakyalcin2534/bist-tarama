"""
╔══════════════════════════════════════════════════════════════════════════════════════╗
║   BIST OVERNIGHT TARAMA SİSTEMİ v7.3 — HEDGE FUND GRADE + REALISM PATCH           ║
║   Strateji: Kapanış öncesi al → Ertesi gün açılışta sat (Overnight Gap Trading)   ║
╠══════════════════════════════════════════════════════════════════════════════════════╣
║  ✅ [v4]  Overnight Gap | CloseStrength | CandlePattern | AI Ensemble (5 model)   ║
║  ✅ [v5]  Wyckoff | VSA | Harmonik → 15dk/1sa/4sa MTF Analiz                      ║
║  ✅ [v6]  SMC | ManipFilter | BacktestValidator | Microstructure | Kelly+VaR       ║
║                                                                                     ║
║  🆕 [v7]  Elliott Wave Engine — Dalga konumu (W3=max puan, W5=düşük puan)         ║
║  🆕 [v7]  Market Profile (TPO) — POC, VAH, VAL, Naked POC mıknatısları           ║
║  🆕 [v7]  Multi-Divergence Engine — RSI/MACD/OBV/CMF/CCI çoklu diverjans         ║
║  🆕 [v7]  Fibonacci Confluence Engine — Çakışan fib seviyeleri = güçlü bölge     ║
║  🆕 [v7]  Statistical Edge Engine — Z-skor, setup percentile rankı, edge kalitesi ║
║  🆕 [v7]  Intermarket Engine — USD/TRY etkisi, sektör rotasyonu, küresel uyum    ║
║  🆕 [v7]  ★ Regime-Adaptive Master Decision Engine ★                              ║
║            └─ 14 modülün rejime göre dinamik ağırlıkla birleşimi                  ║
║            └─ Çelişen sinyaller otomatik ceza (conflict penalty)                   ║
║            └─ Conviction Level: A+/A/B/C/D harfli puan + güven aralığı           ║
║                                                                                     ║
║  🆕 [v7.3] REALISM PATCH — başarı oranını artıran gerçekçilik düzeltmeleri:      ║
║            └─ İşlem maliyeti modellemesi: tüm backtest/EV/hedefler NET hesaplanır ║
║            └─ Kapanış öncesi tamamlanmamış bar: hacim günsonuna projeksiyonlanır ║
║            └─ AI: gürültülü Monte Carlo → purged walk-forward dürüst doğrulama    ║
║               (daha hızlı + model kanıtı olmayan hissede skoru nötre kırpılır)    ║
║            └─ A+/A conviction artık SOMUT KANIT ister: pozitif Net EV +          ║
║               AI olasılığı + maliyet-sonrası backtest başarı oranı                 ║
║            └─ Yeni hard filtreler: min. TL işlem hacmi, bugün gap-up yapmış      ║
║               hisse elemesi, aşırı yükselmiş (tavan yakını) hisse elemesi         ║
║            └─ VaR tuple-bug düzeltmesi + negatif EV otomatik veto                 ║
╚══════════════════════════════════════════════════════════════════════════════════════╝

v7.5 SNIPER (bu sürümde eklenen tek katman — tarama/modül/AI/GUI mantığı DEĞİŞMEDİ):
  Hedef: "Kapanışa yakın 1-2 hisse al → ertesi AÇILIŞTA ≥ %1 kârla sat".
  • SniperGate: her adayın "açılış ≥ %1" olasılığını KENDİ geçmişinden (bugünkü kurulumun
    yaşandığı günlerden) ölçer; Wilson alt sınırı ile şansa güvenmez.
  • Sert kapılar: piyasa güvenliği, veto yok, Net EV, conviction, yeterli örnek, kayıp-gap riski.
  • Kanıt yoksa "BUGÜN İŞLEM YOK" der — hata payını düşüren en güçlü karar budur.
  • Sniper günlüğü (tarama_raporlari/sniper_gunluk.csv): her seçimin ertesi açılış sonucunu
    otomatik ölçer → sistemin GERÇEK isabet oranı (karne) her taramada ekrana basılır.

v7.6 TIMESFM (bu sürümde eklenen tek katman — tarama/modül/AI/Sniper/Aşama-2/GUI mantığı DEĞİŞMEDİ):
  • Aşama 3: tarama sonunda ekrana çıkan TÜM hisselere (Sniper TAM ONAY / KOŞULLU / RED fark etmez)
    Google TimesFM ile geçmiş fiyattan yükseliş tahmini yapılır ve ayrı bir tablo basılır.
  • Sniper kararını DEĞİŞTİRMEZ; yalnızca "Sniper Uyumu" sütunuyla yan yana gösterir.
  • Kurulum otomatik: git+https://github.com/google-research/timesfm.git (+ torch).

KULLANIM : Bu dosyayı çalıştırın — masaüstü uygulaması penceresi açılır.
           '🚀 TARAMAYI BAŞLAT' butonuna basın: sistem ÖNCE gerekli python
           paketlerini kurar/doğrular, SONRA taramayı başlatır.
           Rapor otomatik olarak 'tarama_raporlari/' klasörüne kaydedilir.
CLI MODU : python bu_dosya.py --cli   (pencere olmadan, konsoldan)
SAAT     : BIST kapanış = 18:00 → İdeal çalışma = 17:40-17:50
PORTFÖY  : Uygulamadaki 'Portföy (TL)' kutusuna kendi sermayenizi girin.
"""

# =============================================================================
# 0. SİSTEM AYARLARI & UYARI FİLTRELERİ (PYTHON 3.13 / COLAB UYUMLU)
# =============================================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, subprocess, warnings, importlib
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=UserWarning)

def _pip_install_smart(pkg):
    """Python 3.13 PEP-668 ve bağımlılık çakışmalarını aşan akıllı pip kurucu."""
    cmds = [
        [sys.executable, "-m", "pip", "install", "-U", pkg, "-q"],
        [sys.executable, "-m", "pip", "install", "-U", pkg, "--break-system-packages", "-q"],
        [sys.executable, "-m", "pip", "install", pkg, "--no-deps", "-q"],
        [sys.executable, "-m", "pip", "install", pkg, "--no-deps", "--break-system-packages", "-q"],
    ]
    for cmd in cmds:
        try:
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            continue
    return False

# Pandas import edilmeden önce bottleneck sürüm uyarısını önlemek için kontrol
try:
    import bottleneck as _bn
    if tuple(int(x) for x in _bn.__version__.split(".")[:2]) < (1, 5):
        _pip_install_smart("bottleneck>=1.5.0")
except Exception:
    pass

import json, time, traceback, datetime, threading
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from joblib import Parallel, delayed, cpu_count

_PRINT_LOCK = threading.Lock()

# =============================================================================
# 1. PAKET YÖNETİMİ & DAHİLİ FALLBACK MOTORLARI (PYTHON 3.13 TAM UYUMLU)
# =============================================================================
REQUIRED_PACKAGES = [
    ("bottleneck>=1.5.0",                           "bottleneck",           False),
    ("requests",                                    "requests",             True),
    ("tradingview-screener",                        "tradingview_screener", False),
    ("scikit-learn",                                "sklearn",              True),
    ("tabulate",                                    "tabulate",             True),
    ("joblib",                                      "joblib",               True),
    ("xgboost",                                     "xgboost",              False),
    ("lightgbm",                                    "lightgbm",             True),
    ("yfinance",                                    "yfinance",             True),
    ("openpyxl",                                    "openpyxl",             False),
    ("websocket-client",                            "websocket",            False),
    ("git+https://github.com/rongardF/tvdatafeed",  "tvDatafeed",           False),
]

def _check_mod(mod_name):
    try:
        importlib.import_module(mod_name)
        return True
    except Exception:
        return False

def install_packages(log_fn=print):
    log_fn(">>> Gerekli paketler kontrol ediliyor / yükleniyor...")
    for pkg, mod_name, is_strict in REQUIRED_PACKAGES:
        if _check_mod(mod_name):
            continue
        log_fn(f">>> kuruluyor: {pkg}")
        ok = _pip_install_smart(pkg)
        importlib.invalidate_caches()
        if not ok and not _check_mod(mod_name):
            if is_strict:
                log_fn(f">>> UYARI: {pkg} kurulamadı, tekrar deneniyor...")
            else:
                log_fn(f">>> BİLGİ: {pkg} harici paketi atlandı → dahili yerleşik motor aktif.")
    importlib.invalidate_caches()

# Eksik temel paket varsa yükle
if not (_check_mod("tradingview_screener") and _check_mod("tabulate") and _check_mod("yfinance")):
    install_packages()

# ── 1A. PANDAS_TA PYTHON 3.13 SAF PANDAS/NUMPY FALLBACK MOTORU ──────────────
class _PurePandasTA:
    """
    Python 3.12 / 3.13 ortamlarında pandas_ta (numba kısıtı nedeniyle) kurulamadığında
    devreye giren ve sistemdeki tüm indikatörleri birebir aynı matematikle hesaplayan motor.
    """
    @staticmethod
    def rsi(close, length=14):
        c = pd.Series(close, dtype=float)
        delta = c.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-12)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def macd(close, fast=12, slow=26, signal=9):
        c = pd.Series(close, dtype=float)
        ema_fast = c.ewm(span=fast, adjust=False).mean()
        ema_slow = c.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        sig_line = macd_line.ewm(span=signal, adjust=False).mean()
        hist = macd_line - sig_line
        return pd.DataFrame({
            f"MACD_{fast}_{slow}_{signal}": macd_line,
            f"MACDh_{fast}_{slow}_{signal}": hist,
            f"MACDs_{fast}_{slow}_{signal}": sig_line,
        }, index=c.index)

    @staticmethod
    def true_range(high, low, close):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        prev_c = c.shift(1)
        return pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    @classmethod
    def atr(cls, high, low, close, length=14):
        tr = cls.true_range(high, low, close)
        return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    @staticmethod
    def mfi(high, low, close, volume, length=14):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        v = pd.Series(volume, dtype=float)
        tp = (h + l + c) / 3.0
        rmf = tp * v
        diff = tp.diff()
        pos_mf = pd.Series(np.where(diff > 0, rmf, 0.0), index=c.index).rolling(length).sum()
        neg_mf = pd.Series(np.where(diff < 0, rmf, 0.0), index=c.index).rolling(length).sum()
        mfr = pos_mf / (neg_mf + 1e-12)
        return 100.0 - (100.0 / (1.0 + mfr))

    @classmethod
    def supertrend(cls, high, low, close, length=10, multiplier=3.0):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        atr_val = cls.atr(h, l, c, length)
        hl2 = (h + l) / 2.0
        upperband = (hl2 + multiplier * atr_val).values.copy()
        lowerband = (hl2 - multiplier * atr_val).values.copy()
        c_vals = c.values
        n = len(c_vals)
        direction = np.ones(n, dtype=int)
        st = np.zeros(n, dtype=float)
        for i in range(1, n):
            if np.isnan(upperband[i]) or np.isnan(lowerband[i]):
                direction[i] = 1
                continue
            if not np.isnan(lowerband[i - 1]) and lowerband[i] < lowerband[i - 1] and c_vals[i - 1] > lowerband[i - 1]:
                lowerband[i] = lowerband[i - 1]
            if not np.isnan(upperband[i - 1]) and upperband[i] > upperband[i - 1] and c_vals[i - 1] < upperband[i - 1]:
                upperband[i] = upperband[i - 1]
            if direction[i - 1] == -1 and c_vals[i] > upperband[i - 1]:
                direction[i] = 1
            elif direction[i - 1] == 1 and c_vals[i] < lowerband[i - 1]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]
            st[i] = lowerband[i] if direction[i] == 1 else upperband[i]
        return pd.DataFrame({
            f"SUPERT_{length}_{multiplier}": st,
            f"SUPERTd_{length}_{multiplier}": direction,
        }, index=c.index)

    @staticmethod
    def roc(close, length=10):
        c = pd.Series(close, dtype=float)
        return c.pct_change(length) * 100.0

    @staticmethod
    def bbands(close, length=20, std=2.0):
        c = pd.Series(close, dtype=float)
        mid = c.rolling(length).mean()
        sd = c.rolling(length).std(ddof=0)
        upper = mid + std * sd
        lower = mid - std * sd
        return pd.DataFrame({
            f"BBU_{length}_{std}": upper,
            f"BBM_{length}_{std}": mid,
            f"BBL_{length}_{std}": lower,
        }, index=c.index)

    @classmethod
    def adx(cls, high, low, close, length=14):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        up = h.diff()
        dn = -l.diff()
        plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
        minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
        tr = cls.true_range(h, l, c)
        atr_s = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
        plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / (atr_s + 1e-12))
        minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / (atr_s + 1e-12))
        dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12))
        adx_v = dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
        return pd.DataFrame({
            f"ADX_{length}": adx_v,
            f"DMP_{length}": plus_di,
            f"DMN_{length}": minus_di,
        }, index=c.index)

    @staticmethod
    def cci(high, low, close, length=20):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        tp = (h + l + c) / 3.0
        sma = tp.rolling(length).mean()
        mad = tp.rolling(length).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        return (tp - sma) / (0.015 * mad + 1e-12)

    @staticmethod
    def obv(close, volume):
        c = pd.Series(close, dtype=float)
        v = pd.Series(volume, dtype=float)
        sign = np.sign(c.diff()).fillna(0.0)
        return (sign * v).cumsum()

    @staticmethod
    def stoch(high, low, close, k=14, d=3, smooth_k=3):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        ll = l.rolling(k).min()
        hh = h.rolling(k).max()
        fast_k = 100.0 * (c - ll) / (hh - ll + 1e-12)
        stoch_k = fast_k.rolling(smooth_k).mean()
        stoch_d = stoch_k.rolling(d).mean()
        return pd.DataFrame({
            f"STOCHk_{k}_{d}_{smooth_k}": stoch_k,
            f"STOCHd_{k}_{d}_{smooth_k}": stoch_d,
        }, index=c.index)

    @classmethod
    def stochrsi(cls, close, length=14, rsi_length=14, k=3, d=3):
        r = cls.rsi(close, length=rsi_length)
        ll = r.rolling(length).min()
        hh = r.rolling(length).max()
        srsi = 100.0 * (r - ll) / (hh - ll + 1e-12)
        stoch_k = srsi.rolling(k).mean()
        stoch_d = stoch_k.rolling(d).mean()
        return pd.DataFrame({
            f"STOCHRSIk_{length}_{rsi_length}_{k}_{d}": stoch_k,
            f"STOCHRSId_{length}_{rsi_length}_{k}_{d}": stoch_d,
        }, index=r.index)

    @staticmethod
    def mom(close, length=10):
        c = pd.Series(close, dtype=float)
        return c.diff(length)

    @staticmethod
    def cmf(high, low, close, volume, length=20):
        h = pd.Series(high, dtype=float)
        l = pd.Series(low, dtype=float)
        c = pd.Series(close, dtype=float)
        v = pd.Series(volume, dtype=float)
        mfm = ((c - l) - (h - c)) / (h - l + 1e-12)
        mfv = mfm * v
        return mfv.rolling(length).sum() / (v.rolling(length).sum() + 1e-12)

try:
    import pandas_ta as ta
except Exception:
    ta = _PurePandasTA()

# ── 1B. TRADINGVIEW_SCREENER DAHİLİ REST API MOTORU (FALLBACK) ───────────────
try:
    from tradingview_screener import Query, Column
except Exception:
    import requests as _requests

    class Column:
        def __init__(self, name):
            self.name = str(name)

        def _val(self, other):
            return other.name if isinstance(other, Column) else other

        def __gt__(self, other):
            return {"left": self.name, "operation": "greater", "right": self._val(other)}

        def __ge__(self, other):
            return {"left": self.name, "operation": "egreater", "right": self._val(other)}

        def __lt__(self, other):
            return {"left": self.name, "operation": "less", "right": self._val(other)}

        def __le__(self, other):
            return {"left": self.name, "operation": "eless", "right": self._val(other)}

        def __eq__(self, other):
            return {"left": self.name, "operation": "equal", "right": self._val(other)}

        def between(self, a, b):
            return {"left": self.name, "operation": "in_range", "right": [self._val(a), self._val(b)]}

        def crosses_above(self, other):
            return {"left": self.name, "operation": "crosses_above", "right": self._val(other)}

        def crosses_below(self, other):
            return {"left": self.name, "operation": "crosses_below", "right": self._val(other)}

    class Query:
        def __init__(self):
            self._markets = ["turkey"]
            self._cols = ["name", "close", "volume", "change"]
            self._filters = []

        def set_markets(self, *markets):
            self._markets = list(markets)
            return self

        def select(self, *cols):
            self._cols = list(cols)
            return self

        def where(self, *filters):
            self._filters = [f for f in filters if isinstance(f, dict)]
            return self

        def get_scanner_data(self):
            market = self._markets[0] if self._markets else "turkey"
            url = f"https://scanner.tradingview.com/{market}/scan"
            payload = {
                "filter": self._filters,
                "options": {"lang": "en"},
                "markets": [market],
                "symbols": {"query": {"types": []}, "tickers": []},
                "columns": self._cols,
                "sort": {"sortBy": "volume", "sortOrder": "desc"},
                "range": [0, 600],
            }
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Content-Type": "application/json",
            }
            r = _requests.post(url, json=payload, headers=headers, timeout=20)
            r.raise_for_status()
            js = r.json()
            total_count = js.get("totalCount", 0)
            rows = []
            for item in js.get("data", []):
                row_dict = {"ticker": item.get("s", "")}
                d_vals = item.get("d", [])
                for c_name, val in zip(self._cols, d_vals):
                    row_dict[c_name] = val
                rows.append(row_dict)
            return total_count, pd.DataFrame(rows)

# ── 1C. TVDATAFEED FALLBACK (YFINANCE KESİNTİSİZ KÖPRÜSÜ) ────────────────────
try:
    from tvDatafeed import TvDatafeed, Interval
except Exception:
    import yfinance as _yf_bridge

    class Interval:
        in_15_minute = "15m"
        in_1_hour    = "1h"
        in_4_hour    = "4h"
        in_daily     = "1d"

    class TvDatafeed:
        def __init__(self, *args, **kwargs):
            pass

        def get_hist(self, symbol, exchange='BIST', interval=Interval.in_daily, n_bars=300):
            sym_clean = str(symbol).strip().upper().replace(".IS", "")
            ticker = "XU100.IS" if sym_clean == "XU100" else f"{sym_clean}.IS"
            if interval == Interval.in_15_minute:
                period, yf_int = "59d", "15m"
            elif interval in (Interval.in_1_hour, Interval.in_4_hour):
                period, yf_int = "720d", "1h"
            else:
                period, yf_int = "5y", "1d"
            df = _yf_bridge.Ticker(ticker).history(period=period, interval=yf_int)
            if (df is None or df.empty) and sym_clean == "XU100":
                df = _yf_bridge.Ticker("^XU100").history(period=period, interval=yf_int)
            if df is None or df.empty:
                return None
            df = df.copy()
            df.columns = [str(c).lower() for c in df.columns]
            if interval == Interval.in_4_hour:
                df = df.resample("4h").agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }).dropna()
            keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
            return df[keep].tail(n_bars)

from tabulate import tabulate
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               VotingClassifier, ExtraTreesClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
try:
    import xgboost as xgb
    import lightgbm as lgb
    HAS_ADVANCED_ML = True
except Exception:
    HAS_ADVANCED_ML = False

# =============================================================================
# 2. GLOBAL KONFİGÜRASYON
# =============================================================================
CFG = {
    # API
    "MAX_WORKERS_SCAN": 8,
    "SCAN_TIMEOUT": 30,
    "API_RETRY": 3,
    "API_RETRY_DELAY": 2,
    "API_SLEEP": 0.6,

    # Seçim eşikleri — sadece gerçekten gerekli hard filterlar
    "MIN_SCAN_SCORE": 2,
    "MIN_MATH_SIGNALS": 1,
    "MIN_RISK_REWARD": 1.2,
    "TOP_N_BULL": 20,
    "TOP_N_BEAR": 15,
    "MONTE_CARLO_SIMS": 20,   # (v7.3: AI artık bunu kullanmıyor — purged walk-forward ile değiştirildi)

    # Teknik
    "HIST_BARS": 700,
    "ATR_STOP_MULT": 1.5,
    "ATR_TARGET_MULT": 3.0,

    # Overnight spesifik (v4.0)
    "CLOSE_STRENGTH_IDEAL": 0.50,
    "GOOD_OVERNIGHT_WIN_RATE": 0.52,
    "GOOD_OVERNIGHT_GAP_MEAN": 0.0,
    "MAX_DAILY_CHANGE_PCT": 8.9,
    "MIN_AI_OVERNIGHT_PROB": 0.45,

    # Piyasa rejimi
    "BIST100_SYMBOL": "XU100",
    "REGIME_SMA": 50,

    # ── v6.0 YENİ: PORTFÖY & RİSK PARAMETRELERİ ─────────────────────────────
    "PORTFOLIO_SIZE"        : 100_000,   # Toplam sermaye (TL) — kendi değerinizi girin
    "MAX_POSITION_PCT"      : 0.15,      # Tek pozisyon max %15 sermaye
    "MAX_PORTFOLIO_HEAT"    : 0.06,      # Toplam açık risk max %6 sermaye
    "KELLY_FRACTION"        : 0.25,      # Fractional Kelly (muhafazakâr: 1/4 Kelly)
    "MAX_OVERNIGHT_VAR_PCT" : 3.0,       # Overnight VaR > %3 → HARD FILTER (pozisyon çok riskli)
    "MIN_BACKTEST_WIN_RATE" : 0.45,      # Bu hisse için geçmiş win rate < %45 → uyarı
    "MIN_LIQUIDITY_SCORE"   : 0.40,      # Likidite skoru < 0.4 → uyarı (spread riski)
    "MANIP_HARD_FILTER"     : True,      # Pump&dump tespitinde hard filter uygula
    "TP1_ATR_MULT"          : 1.0,       # TP1 = giriş + 1.0 × ATR
    "TP2_ATR_MULT"          : 2.0,       # TP2 = giriş + 2.0 × ATR
    "TP3_ATR_MULT"          : 3.5,       # TP3 = giriş + 3.5 × ATR
    "CHANDELIER_PERIOD"     : 14,        # Chandelier Exit periyodu
    "CHANDELIER_MULT"       : 2.2,       # Chandelier Exit ATR çarpanı
    "BACKTEST_LOOKBACK"     : 60,        # Backtest için geçmişe bakış (gün)

    # ── v7.3 REALISM PATCH: GERÇEKÇİLİK & BAŞARI ORANI PARAMETRELERİ ──────────
    "TX_COST_ROUNDTRIP_PCT" : 0.25,      # Gidiş-dönüş maliyet (%): komisyon+slippage+açılış farkı
    "PRE_CLOSE_MODE"        : True,       # Kapanış öncesi tamamlanmamış bar düzeltmesi
    "BIST_OPEN_MIN"        : 580,        # Seans açılışı 09:40 (dakika)
    "BIST_CLOSE_MIN"       : 1080,       # Seans kapanışı 18:00 (dakika)
    "MIN_AVG_TRADED_TL"    : 5_000_000,  # 20 günlük ort. TL hacim altı → HARD ELEME (çıkış riski)
    "MAX_TODAY_GAP_PCT"    : 4.0,        # Bugün +%4 üzeri açılış yapmışsa → ertesi gap-down riski, eleme
    "MAX_CHANGE_BUY"       : 6.5,        # Gün içi +%6.5 üstü → aşırı uzanmış, ertesi geri dönüş riski
    "MIN_CHANGE_BUY"       : -1.0,       # Gün içi belirgin düşüş → overnight momentum arama (eleme)
    "MIN_WEIGHTED_SCAN_SCORE": 3,        # Aday için min ağırlıklı tarama skoru
    "MIN_NET_EV_PCT"       : 0.05,       # A/A+ için minimum NET beklenen getiri (%)
    "AI_MIN_PROB_FOR_A"    : 0.55,       # A/A+ için minimum AI gap-up olasılığı
    "BT_MIN_NET_WR_FOR_A"  : 0.50,       # A/A+ için minimum maliyet-sonrası backtest win rate

    # ── v7.5 SNIPER: "AÇILIŞTA ≥ %1" HEDEFİ İÇİN SON KARAR KATMANI ─────────────
    "SNIPER_ENABLED"        : True,       # False → sistem v7.4 gibi davranır
    "SNIPER_MODE"           : "STRICT",   # NORMAL (daha çok aday) | STRICT (varsayılan) | ULTRA (en az hata, çoğu gün işlem yok)
    "SNIPER_TARGET_GAP_PCT" : 1.0,        # Hedef: ertesi AÇILIŞ >= kapanış × (1 + %1). Maliyet sonrası net %1 için 1.25 girin
    "SNIPER_LOSS_GAP_PCT"   : -1.0,       # Açılış bu değer veya altındaysa "kayıp gap" sayılır
    "SNIPER_MAX_PICKS"      : 2,          # Günlük final listesinde en çok kaç hisse
    "SNIPER_MAX_SOFT_FAILS" : 2,          # KOŞULLU seviye için izin verilen yumuşak kapı ret sayısı
    "SNIPER_STAGE2_MIN"     : 52.0,       # Aşama-2 saatlik model teyit eşiği (%)
    "SNIPER_ENTRY_SLIP_PCT" : 0.3,        # Alışta ödenebilecek en yüksek fiyat = Fiyat × (1+%0.3) (kovalama koruması)
    "SNIPER_MKT_MAX_DROP"   : -1.2,       # BIST100 bugün bundan fazla düştüyse → bugün işlem yok
    "SNIPER_MKT_MAX_5D_DROP": -4.0,       # BIST100 5 günde bundan fazla düştüyse → bugün işlem yok
    "SNIPER_SETUP_MAX_CHG"  : 5.0,        # Kurulum: gün içi değişim üst sınırı (%)
    "SNIPER_MAX_RET3"       : 12.0,       # 3 günlük yükseliş üst sınırı (%) — parabolik hisseleri ele
    "SNIPER_MAX_RSI"        : 78.0,       # RSI üst sınırı
    "SNIPER_FRIDAY_ONLY_FULL": True,      # Cuma: yalnızca TAM ONAY (hafta sonu gap riski)
    "SNIPER_LOOKBACK_BARS"  : 500,        # Kanıt için bakılacak maks. geçmiş gün
    "SNIPER_MIN_PRICE"      : 2.0,        # Bu fiyatın altı elenir: BIST tick=0.01₺ → 2₺ altında 1 tick ≥ %0.5, %1 hedefi anlamsızlaşır
}

# Tarama ağırlıkları (v3.0'dan korundu, üst katmanlarda overnight filtresi eklendi)
SCAN_WEIGHTS = {
    "Tarama_7": 3, "Tarama_38": 3, "Tarama_39": 3,
    "Tarama_49": 3, "Tarama_4": 3,
    "Tarama_5": 2, "Tarama_3": 2, "Tarama_25": 2,
    "Tarama_40": 2, "Tarama_37": 2,
}

# =============================================================================
# 3. RENKLİ ÇIKTI
# =============================================================================
class C:
    BOLD    = '\033[1m'
    GREEN   = '\033[92m'
    YELLOW  = '\033[93m'
    RED     = '\033[91m'
    CYAN    = '\033[96m'
    BLUE    = '\033[94m'
    MAGENTA = '\033[95m'
    RESET   = '\033[0m'
    DIM     = '\033[2m'
    ORANGE  = '\033[38;5;208m'

def cprint(msg, color=C.RESET, bold=False):
    prefix = C.BOLD if bold else ""
    with _PRINT_LOCK:
        print(f"{prefix}{color}{msg}{C.RESET}")

def banner(title, color=C.CYAN):
    w = 95
    cprint("═"*w, color, bold=True)
    cprint(f"  {title}", color, bold=True)
    cprint("═"*w, color, bold=True)

# =============================================================================
# 4. GÜVENLİ API SARICI
# =============================================================================
def safe_api_call(func, *args, retries=3, delay=2, **kwargs):
    last_exc = None
    for attempt in range(retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if attempt < retries - 1:
                time.sleep(delay * (2 ** attempt))
    return None

# =============================================================================
# 4b. v7.3 GERÇEKÇİLİK YARDIMCILARI — Kapanış Öncesi Tamamlanmamış Bar Düzeltmesi
# =============================================================================
def is_pre_close_now():
    """Kapanış (18:00) öncesinde miyiz?"""
    try:
        now = datetime.datetime.now()
        mins = now.hour * 60 + now.minute
        return CFG["BIST_OPEN_MIN"] <= mins < CFG["BIST_CLOSE_MIN"]
    except Exception:
        return False

def elapsed_session_fraction():
    """Günün ne kadarı geçti (0-1). Hacim projeksiyonu için."""
    try:
        now = datetime.datetime.now()
        mins = max(0, now.hour * 60 + now.minute - CFG["BIST_OPEN_MIN"])
        total = CFG["BIST_CLOSE_MIN"] - CFG["BIST_OPEN_MIN"]
        return min(1.0, mins / max(1, total))
    except Exception:
        return 1.0

def prepare_realtime_df(df):
    """
    v7.3 KRİTİK GERÇEKÇİLİK DÜZELTMESİ:
    Kod 17:40-17:50'de çalışıyor ama son günlük bar HENÜZ TAMAMLANMAMIŞ.
    Modeller tam barlarla eğitildiği için kısmi bar sistematik hata üretir:
    özellikle hacim bazlı sinyaller (VolSpike, KurumsalHacim, Birikim) günün
    ilk yarısında hiç, sonlarda ise her zaman tetiklenir.

    Çözüm: Kısmi barın hacmini günsonuna doğrusal projeksiyonla tamamlarız.
    Fiyat (close/OHLC) 17:40 itibarıyla nihai kapanışa çok yakındır;
    asıl çarpıtan hacimdir. Projeksiyon 2x ile sınırlanır (seans sonu
    hacim patlamalarında aşırı tahmini önlemek için).

    Döndürür: (df, kismi_bar_mi)
    """
    try:
        if not CFG.get("PRE_CLOSE_MODE", True):
            return df, False
        if not is_pre_close_now():
            return df, False
        frac = elapsed_session_fraction()
        if frac <= 0.5:
            return df, True   # Günün ilk yarısı: projeksiyon güvenilmez, sadece işaretle
        df = df.copy()
        proj = df['volume'].iloc[-1] / frac
        capped = min(proj, df['volume'].iloc[-1] * 2.0)
        df.iloc[-1, df.columns.get_loc('volume')] = capped
        return df, True
    except Exception:
        return df, False

# =============================================================================
# 5. 50 GÜNLÜK TARAMA FONKSİYONLARI (v3.0'dan aynen korundu)
# =============================================================================
def Tarama_1():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI').between(50,65), Column('Perf.W').between(0,15),
                   Column('close') > Column('open'), Column('close').crosses_above('SMA20'),
                   Column('relative_volume_10d_calc')>1.0).get_scanner_data())[1]

def Tarama_2():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI').between(50,65), Column('Perf.W').between(0,15),
                   Column('ADX').between(30,60), Column('Stoch.RSI.K')<20.0,
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D')),
                   Column('relative_volume_10d_calc')>1.0).get_scanner_data())[1]

def Tarama_3():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI')>50, Column('Perf.1M')>20, Column('Mom')>1.0,
                   Column('SMA5')<Column('close'), Column('SMA20')<Column('close'),
                   Column('SMA200')<Column('close'), Column('relative_volume_10d_calc')>1.5,
                   Column('market_cap_basic')>2E9).get_scanner_data())[1]

def Tarama_4():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI')>55, Column('EMA5')<Column('close'),
                   Column('EMA20')<Column('EMA5'), Column('EMA50')<Column('EMA20'),
                   Column('VWAP')<Column('close'), Column('CCI20')>100,
                   Column('relative_volume_10d_calc')>1.3,
                   Column('Ichimoku.CLine')<Column('Ichimoku.BLine')).get_scanner_data())[1]

def Tarama_5():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('volume')>10E6, Column('average_volume_10d_calc')>10E6,
                   Column('relative_volume_10d_calc')>1.7, Column('BB.upper')<Column('close'),
                   Column('P.SAR')<Column('close'), Column('Stoch.RSI.K')>Column('Stoch.RSI.D'),
                   Column('MACD.macd')>Column('MACD.signal')).get_scanner_data())[1]

def Tarama_6():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('volume')>5E6, Column('Perf.W')<0,
                   Column('EMA5').crosses_above(Column('SMA5')),
                   Column('HullMA9')<Column('close'),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D'))).get_scanner_data())[1]

def Tarama_7():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Mom').between(1,4), Column('P.SAR')<Column('close'),
                   Column('MACD.macd')>Column('MACD.signal'),
                   Column('Stoch.RSI.K')>Column('Stoch.RSI.D'),
                   Column('Ichimoku.BLine')<Column('close'),
                   Column('Ichimoku.CLine')>Column('Ichimoku.BLine'),
                   Column('Ichimoku.Lead1')>Column('Ichimoku.Lead2'),
                   Column('relative_volume_10d_calc')>1.5).get_scanner_data())[1]

def Tarama_8():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('W.R').between(-100,-70), Column('Perf.W').between(3,15),
                   Column('relative_volume_10d_calc')>1.5).get_scanner_data())[1]

def Tarama_9():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('volume')>1E6, Column('close')>Column('open'),
                   Column('ChaikinMoneyFlow').between(-0.2,0.3),
                   Column('HullMA9')<Column('close'),
                   Column('relative_volume_10d_calc')>1.5, Column('Perf.W')<15,
                   Column('RSI').between(45,60), Column('RSI7')<70,
                   Column('Stoch.RSI.K')>=Column('Stoch.RSI.D'),
                   Column('Ichimoku.CLine')<Column('close')).get_scanner_data())[1]

def Tarama_10():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('volume')>5E6, Column('close')>Column('open'),
                   Column('HullMA9')<Column('close'), Column('relative_volume_10d_calc')>1.3,
                   Column('RSI').between(40,65), Column('RSI7').between(40,65),
                   Column('SMA5')>Column('SMA100'),
                   Column('Stoch.RSI.K')>=Column('Stoch.RSI.D')).get_scanner_data())[1]

def Tarama_11():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('relative_volume_10d_calc')>1.3,
                   Column('Ichimoku.CLine').crosses_above(Column('Ichimoku.BLine'))).get_scanner_data())[1]

def Tarama_12():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI').between(30,40), Column('change')>0,
                   Column('MACD.macd').crosses_above(Column('MACD.signal')),
                   Column('MACD.signal')<0).get_scanner_data())[1]

def Tarama_13():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('close').crosses_above('EMA20'),
                   Column('ADX').between(30,40)).get_scanner_data())[1]

def Tarama_14():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('close')>Column('open'),
                   Column('close').crosses_above('SMA20'),
                   Column('RSI').between(50,55)).get_scanner_data())[1]

def Tarama_15():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('relative_volume_10d_calc')>1.3,
                   Column('close').crosses_above('Ichimoku.CLine'),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D'))).get_scanner_data())[1]

def Tarama_16():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15,
                   Column('EMA5').crosses_above('EMA50')).get_scanner_data())[1]

def Tarama_17():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('relative_volume_10d_calc')>1.3, Column('Perf.W')<15,
                   Column('MACD.macd')<0,
                   Column('MACD.macd').crosses_above(Column('MACD.signal'))).get_scanner_data())[1]

def Tarama_18():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('open')<Column('EMA200'),
                   Column('close').crosses_above(Column('EMA200'))).get_scanner_data())[1]

def Tarama_19():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<20, Column('close').crosses_above(Column('SMA200')),
                   Column('VWAP')<Column('close'),
                   Column('VWMA')<Column('close')).get_scanner_data())[1]

def Tarama_20():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('close').crosses_above(Column('SMA50')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D')),
                   Column('Stoch.RSI.D')<20).get_scanner_data())[1]

def Tarama_21():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('close').crosses_above(Column('BB.lower')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D')),
                   Column('Stoch.RSI.D')<20).get_scanner_data())[1]

def Tarama_22():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('P.SAR')<Column('close'),
                   Column('EMA10').crosses_above(Column('EMA20'))).get_scanner_data())[1]

def Tarama_23():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('close')>Column('BB.lower'), Column('low')<=Column('BB.lower'),
                   Column('Stoch.RSI.K')>=Column('Stoch.RSI.D')).get_scanner_data())[1]

def Tarama_24():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('ADX+DI').crosses_above(Column('ADX-DI')),
                   Column('relative_volume_10d_calc')>1.3,
                   Column('MACD.macd')<Column('MACD.signal'),
                   Column('ChaikinMoneyFlow')<0,
                   Column('Stoch.RSI.K')>Column('Stoch.RSI.D')).get_scanner_data())[1]

def Tarama_25():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('relative_volume_10d_calc')>1.5,
                   Column('EMA5')<Column('close'), Column('EMA20')<Column('EMA5'),
                   Column('EMA50')<Column('EMA20'), Column('MACD.macd')>Column('MACD.signal'),
                   Column('P.SAR').crosses_below(Column('close')),
                   Column('CCI20')>=90.0).get_scanner_data())[1]

def Tarama_26():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('RSI').between(30,55),
                   Column('MACD.macd').crosses_above(Column('MACD.signal')),
                   Column('MACD.signal')<0.0).get_scanner_data())[1]

def Tarama_27():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15, Column('ATR')<0.2,
                   Column('MACD.macd').crosses_above(Column('MACD.signal'))).get_scanner_data())[1]

def Tarama_28():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('close').crosses_above(Column('SMA50')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D')),
                   Column('Stoch.RSI.D')<40.0).get_scanner_data())[1]

def Tarama_29():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('HullMA9').crosses_above(Column('SMA20')),
                   Column('Stoch.RSI.K')>Column('Stoch.RSI.D'),
                   Column('Stoch.RSI.D')<50.0).get_scanner_data())[1]

def Tarama_30():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('close')>Column('open'), Column('RSI').between(45,60),
                   Column('RSI7')<70, Column('ChaikinMoneyFlow').between(-0.2,0.3),
                   Column('HullMA9')<Column('close'), Column('Stoch.RSI.K')>=Column('Stoch.RSI.D'),
                   Column('Ichimoku.CLine').crosses_below(Column('close'))).get_scanner_data())[1]

def Tarama_31():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('close')>=Column('SMA5'), Column('SMA10')>Column('SMA20'),
                   Column('MACD.macd').crosses_above(Column('MACD.signal'))).get_scanner_data())[1]

def Tarama_32():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('close')>Column('EMA5'), Column('close')>Column('EMA10'),
                   Column('close')>Column('EMA20'), Column('close')>Column('EMA50'),
                   Column('close')>Column('EMA100'), Column('close')>Column('EMA200'),
                   Column('market_cap_basic')<1E7).get_scanner_data())[1]

def Tarama_33():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('MACD.macd').crosses_above(Column('MACD.signal')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D'))).get_scanner_data())[1]

def Tarama_34():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('volume')>5E6, Column('close')>Column('open'),
                   Column('RSI').between(40,65), Column('RSI7').between(40,65),
                   Column('SMA5')>Column('SMA100'), Column('HullMA9')>Column('low'),
                   Column('Stoch.RSI.K')>Column('Stoch.RSI.D')).get_scanner_data())[1]

def Tarama_35():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('close').crosses_above('HullMA9'), Column('ATR').between(0,10),
                   Column('SMA20').crosses_below('close')).get_scanner_data())[1]

def Tarama_36():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI').between(50,65), Column('Perf.W')<50,
                   Column('ADX')>20, Column('CCI20').crosses_above(-100),
                   Column('relative_volume_10d_calc')>1.0).get_scanner_data())[1]

def Tarama_37():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI')>55.0, Column('EMA5')<Column('close'),
                   Column('EMA20')<Column('SMA5'), Column('EMA50')<Column('SMA20'),
                   Column('CCI20').crosses_above(100),
                   Column('Value.Traded')>1E7).get_scanner_data())[1]

def Tarama_38():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI')>55.0, Column('ATR')>1.0, Column('ADX')>=19.0,
                   Column('Mom')>=0.0, Column('EMA5')<Column('close'),
                   Column('EMA10')<Column('close'), Column('EMA20')<Column('close'),
                   Column('EMA50')<Column('close'), Column('EMA100')<Column('close'),
                   Column('EMA200')<Column('close'), Column('Stoch.K')>=50.0,
                   Column('MoneyFlow')>=40.0, Column('ChaikinMoneyFlow')>=-0.7,
                   Column('Ichimoku.BLine').crosses_below(Column('close'))).get_scanner_data())[1]

def Tarama_39():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI5')>Column('RSI9'), Column('HullMA9')<Column('close'),
                   Column('MoneyFlow')>=50.0, Column('EMA5').crosses_above(Column('SMA10')),
                   Column('MACD.macd')>Column('MACD.signal'),
                   Column('Ichimoku.CLine')<Column('close'),
                   Column('Ichimoku.BLine|1W')<Column('close'),
                   Column('relative_volume_10d_calc')>1.0).get_scanner_data())[1]

def Tarama_40():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('RSI')>55, Column('CCI20').crosses_above(100),
                   Column('EMA5')<Column('close'), Column('EMA20')<Column('EMA5'),
                   Column('EMA50')<Column('EMA20'), Column('VWAP')<Column('close'),
                   Column('Perf.W').between(0,15), Column('relative_volume_10d_calc|1W')>1.0,
                   Column('Ichimoku.CLine')<Column('close')).get_scanner_data())[1]

def Tarama_41():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10, Column('change')<9.5,
                   Column('close').crosses_above(Column('EMA20')),
                   Column('EMA20')>=Column('EMA50'),
                   Column('relative_volume_10d_calc|1W')>1.7).get_scanner_data())[1]

def Tarama_42():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10, Column('change')<9.5, Column('ADX')>20,
                   Column('CCI20').crosses_above(100),
                   Column('relative_volume_10d_calc')>1.5).get_scanner_data())[1]

def Tarama_43():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10, Column('change')<9.5,
                   Column('RSI7').crosses_above(Column('RSI')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D')),
                   Column('relative_volume_10d_calc')>1.5).get_scanner_data())[1]

def Tarama_44():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10.0, Column('change')<9.5,
                   Column('relative_volume_10d_calc')>1.3,
                   Column('MACD.macd').crosses_above(Column('MACD.signal')),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D'))).get_scanner_data())[1]

def Tarama_45():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10.0, Column('change')<9.5,
                   Column('relative_volume_10d_calc')>1.5,
                   Column('MACD.macd').crosses_above(0),
                   Column('MACD.macd')>Column('MACD.signal')).get_scanner_data())[1]

def Tarama_46():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10.0, Column('change')<9.5,
                   Column('relative_volume_10d_calc')>1.0, Column('P.SAR')<Column('close'),
                   Column('EMA10').crosses_above(Column('EMA20'))).get_scanner_data())[1]

def Tarama_47():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W').between(0,10), Column('change').between(0,5),
                   Column('relative_volume_10d_calc')>1.0,
                   Column('W.R').between(-100,-50)).get_scanner_data())[1]

def Tarama_48():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10, Column('change')<9.5,
                   Column('relative_volume_10d_calc')>1.0,
                   Column('EMA5')<Column('close'), Column('EMA20')<Column('EMA5'),
                   Column('MACD.macd')>Column('MACD.signal'),
                   Column('P.SAR').crosses_below(Column('close')),
                   Column('CCI20')>=90).get_scanner_data())[1]

def Tarama_49():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<10.0, Column('relative_volume_10d_calc')>1.3,
                   Column('ADX')>20, Column('ADX+DI')>Column('ADX-DI'),
                   Column('Aroon.Up')>99, Column('Aroon.Up')>Column('Aroon.Down'),
                   Column('HullMA9')<Column('close'),
                   Column('Ichimoku.BLine')<Column('Ichimoku.CLine')).get_scanner_data())[1]

def Tarama_50():
    return (Query().set_markets('turkey').select('name','change','close','volume','Perf.W')
            .where(Column('Perf.W')<15.0, Column('relative_volume_10d_calc')>1.0,
                   Column('ADX').between(20,60), Column('RSI').between(50,65),
                   Column('Stoch.RSI.K').crosses_above(Column('Stoch.RSI.D'))).get_scanner_data())[1]

ALL_TARAMALAR = {f"Tarama_{i}": eval(f"Tarama_{i}") for i in range(1, 51)}

# =============================================================================
# 6. PARALEL TARAMA MOTORU
# =============================================================================
def run_single_scan(name, func):
    try:
        result = safe_api_call(func)
        if result is not None and not result.empty:
            result = result.copy()
            result['Kaynak'] = name
            result['Agirlik'] = SCAN_WEIGHTS.get(name, 1)
            return name, result
    except: pass
    return name, None

def run_all_scans_parallel():
    banner("ADIM 1: 50 TARAMA PARALel ÇALIŞTIRILIYOR", C.CYAN)
    results, errors, completed = [], [], 0
    total = len(ALL_TARAMALAR)
    with ThreadPoolExecutor(max_workers=CFG["MAX_WORKERS_SCAN"]) as executor:
        futures = {executor.submit(run_single_scan, n, f): n for n, f in ALL_TARAMALAR.items()}
        for future in as_completed(futures):
            name = futures[future]
            completed += 1
            try:
                scan_name, df = future.result(timeout=CFG["SCAN_TIMEOUT"])
                if df is not None:
                    results.append(df)
                    cprint(f"  ✅ [{completed:2d}/{total}] {scan_name} → {len(df)} hisse", C.GREEN)
                else:
                    errors.append(name)
                    cprint(f"  ⬜ [{completed:2d}/{total}] {name} → Sonuç yok", C.DIM)
            except Exception:
                errors.append(name)
                cprint(f"  ❌ [{completed:2d}/{total}] {name} → Hata", C.RED)
    active = total - len(errors)
    cprint(f"\n  📊 Aktif Tarama: {active}/{total} | Hata: {len(errors)}", C.YELLOW, bold=True)
    return results

# =============================================================================
# 7. PİYASA REJİMİ TESPİTİ
# =============================================================================
class MarketRegimeDetector:
    def __init__(self, tv):
        self.tv = tv
        self.regime = "BULL"

    def detect(self):
        banner("ADIM 2: PİYASA REJİMİ ANALİZİ", C.MAGENTA)
        try:
            df = safe_api_call(self.tv.get_hist, symbol=CFG["BIST100_SYMBOL"],
                               exchange='BIST', interval=Interval.in_daily, n_bars=300)
            if df is None or len(df) < 100:
                cprint("  ⚠️  BIST100 verisi alınamadı. Boğa varsayıldı.", C.YELLOW)
                return "BULL"
            close = df['close']
            sma50 = close.rolling(50).mean()
            sma200 = close.rolling(200).mean()
            rsi = ta.rsi(close, 14)
            macd_df = ta.macd(close)
            macd = macd_df.iloc[:, 0] if macd_df is not None else pd.Series([0]*len(close))
            score = 0
            reasons = []
            if close.iloc[-1] > sma50.iloc[-1]:  score += 1; reasons.append("Fiyat>SMA50")
            if close.iloc[-1] > sma200.iloc[-1]: score += 1; reasons.append("Fiyat>SMA200")
            if sma50.iloc[-1] > sma200.iloc[-1]: score += 1; reasons.append("Altın Kesişim")
            if rsi.iloc[-1] > 50:                score += 1; reasons.append(f"RSI={rsi.iloc[-1]:.1f}")
            if macd.iloc[-1] > 0:                score += 1; reasons.append("MACD>0")
            perf_4w = (close.iloc[-1] - close.iloc[-20]) / close.iloc[-20] * 100
            self.regime = "BULL" if score >= 3 else "BEAR"
            top_n = CFG["TOP_N_BULL"] if self.regime == "BULL" else CFG["TOP_N_BEAR"]
            label = "🐂 BOĞA" if self.regime == "BULL" else "🐻 AYI"
            cprint(f"  BIST100: {close.iloc[-1]:.0f} | Skor: {score}/5 | 4H: {perf_4w:+.1f}%", C.CYAN)
            cprint(f"  Koşullar: {' | '.join(reasons)}", C.DIM)
            cprint(f"  Rejim: {label} → Top {top_n} hisse analiz edilecek", C.YELLOW, bold=True)
            return self.regime
        except Exception as e:
            cprint(f"  ⚠️  Hata: {e}. Boğa varsayıldı.", C.YELLOW)
            return "BULL"

# =============================================================================
# 8. YENİ v4.0: GECE BOŞLUK (OVERNIGHT EDGE) MOTORU
# =============================================================================
class OvernightEdgeEngine:
    """
    Her hissenin tarihsel gecelik boşluk (overnight gap) davranışını analiz eder.
    Overnight Gap = (Açılış[t] - Kapanış[t-1]) / Kapanış[t-1] * 100
    """

    @staticmethod
    def calculate_overnight_stats(df, lookback=120):
        """
        Son N günlük overnight gap istatistiklerini hesaplar.
        Döndürür: {win_rate, mean_gap, std_gap, max_gap, min_gap, consistency}
        """
        try:
            if len(df) < 30:
                return None

            df = df.copy()
            # Overnight gap hesapla
            df['overnight_gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1) * 100
            gaps = df['overnight_gap'].dropna().tail(lookback)

            if len(gaps) < 20:
                return None

            # v7.3: Kazanç artık İŞLEM MALİYETİ ÜSTÜ gap sayılır (tek yön maliyeti).
            # "Gap +%0.05 oldu ama komisyon+slippage %0.125" → gerçek hayatta kayıptır.
            cost_one_way = CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25) / 2.0
            win_threshold = max(0.1, cost_one_way)
            positive_gaps = (gaps > win_threshold).sum()
            win_rate = positive_gaps / len(gaps)

            pos_gaps  = gaps[gaps > 0]
            neg_gaps  = gaps[gaps < 0]
            pos_mean  = float(pos_gaps.mean()) if len(pos_gaps) > 0 else 0.0
            neg_mean  = float(neg_gaps.mean()) if len(neg_gaps) > 0 else 0.0

            mean_gap = gaps.mean()
            std_gap = gaps.std()
            max_gap = gaps.max()
            min_gap = gaps.min()

            # Tutarlılık skoru: ortalamanın std'ye oranı (Sharpe benzeri)
            consistency = mean_gap / (std_gap + 0.001)

            # Son 20 günlük trend (giderek artan gap'lar?)
            recent_gaps = gaps.tail(20)
            gap_trend = np.polyfit(range(len(recent_gaps)), recent_gaps, 1)[0]

            return {
                'win_rate': win_rate,
                'mean_gap': mean_gap,
                'std_gap': std_gap,
                'max_gap': max_gap,
                'min_gap': min_gap,
                'consistency': consistency,
                'gap_trend': gap_trend,
                'sample_n': len(gaps),
                'pos_mean': pos_mean,       # v7.3: pozitif gap ortalaması
                'neg_mean': neg_mean,      # v7.3: negatif gap ortalaması
            }
        except:
            return None

    @staticmethod
    def get_net_ev(stats):
        """
        v7.3: NET BEKLENEN GETİRİ (Expected Value) — bu sistemin en kritik
        gerçekçilik metriği. Bir overnight işlemin gerçekçi beklenen getirisi:
            EV = WR × ortPozitifGap + (1−WR) × ortNegatifGap − maliyet
        EV < 0 olan hisse, ne kadar güzel teknik görünürse görünsün,
        uzun vadede para kaybettirir. A/A+ adaylık için pozitif EV şarttır.
        """
        if stats is None:
            return 0.0
        try:
            cost = CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25)
            wr = stats['win_rate']
            ev = (wr * stats.get('pos_mean', 0.0)
                  + (1 - wr) * stats.get('neg_mean', 0.0)
                  - cost)
            return round(float(ev), 3)
        except Exception:
            return 0.0

    @staticmethod
    def get_overnight_score(stats):
        """0-10 arası overnight kalite skoru hesaplar."""
        if stats is None:
            return 5.0  # Nötr

        score = 0.0

        # Win rate katkısı (0-4 puan)
        wr = stats['win_rate']
        if wr >= 0.65:   score += 4.0
        elif wr >= 0.60: score += 3.0
        elif wr >= 0.55: score += 2.0
        elif wr >= 0.52: score += 1.0
        else:            score -= 1.0   # Ceza

        # Ortalama gap katkısı (0-3 puan)
        mg = stats['mean_gap']
        if mg >= 0.5:    score += 3.0
        elif mg >= 0.3:  score += 2.0
        elif mg >= 0.1:  score += 1.0
        elif mg < -0.3:  score -= 2.0   # Ciddi ceza

        # Tutarlılık (0-2 puan)
        if stats['consistency'] > 0.3:  score += 2.0
        elif stats['consistency'] > 0.1: score += 1.0

        # Gap trendi (0-1 puan)
        if stats['gap_trend'] > 0:  score += 1.0

        return max(0.0, min(10.0, score))

# =============================================================================
# 9. YENİ v4.0: KAPANIŞ GÜCÜ MODÜLÜ
# =============================================================================
class CloseStrengthAnalyzer:
    """
    Kapanış anının gücünü ölçer. Güçlü kapanış → ertesi sabah gap-up olasılığı artar.
    """

    @staticmethod
    def get_close_strength(df):
        """
        Kapanışın günlük high-low aralığındaki pozisyonu.
        0.0 = günün dibinde kapandı (ayıcıl)
        1.0 = günün tepesinde kapandı (boğacıl)
        """
        try:
            last = df.iloc[-1]
            day_range = last['high'] - last['low']
            if day_range < 0.001:
                return 0.5
            strength = (last['close'] - last['low']) / day_range
            return float(strength)
        except:
            return 0.5

    @staticmethod
    def get_candle_body_ratio(df):
        """Mum gövdesi / toplam aralık oranı. Yüksekse kararlı hareket."""
        try:
            last = df.iloc[-1]
            body = abs(last['close'] - last['open'])
            total_range = last['high'] - last['low']
            if total_range < 0.001:
                return 0.5
            return float(body / total_range)
        except:
            return 0.5

    @staticmethod
    def get_last_n_bars_close_strength(df, n=5):
        """Son N günlük kapanış gücü ortalaması. Trend teyidi."""
        try:
            strengths = []
            for i in range(-n, 0):
                bar = df.iloc[i]
                day_range = bar['high'] - bar['low']
                if day_range > 0.001:
                    s = (bar['close'] - bar['low']) / day_range
                    strengths.append(s)
            return float(np.mean(strengths)) if strengths else 0.5
        except:
            return 0.5

# =============================================================================
# 10. YENİ v4.0: MUM FORMASYON MOTORU
# =============================================================================
class CandlePatternEngine:
    """
    Overnight gap-up ile en yüksek korelasyona sahip 8 mum formasyonu.
    Tüm formasyonlar son günlük kapanışa göre hesaplanır.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def bullish_engulfing(df):
        """Yutan mum: önceki kırmızı mumu tamamen yutan yeşil mum."""
        try:
            p, c = df.iloc[-2], df.iloc[-1]
            return (p['close'] < p['open'] and          # Önceki kırmızı
                    c['close'] > c['open'] and          # Bugün yeşil
                    c['open'] <= p['close'] and         # Bugün daha aşağı açıldı
                    c['close'] >= p['open'])             # Bugün daha yukarı kapandı
        except: return False

    @staticmethod
    def hammer(df):
        """Çekiç: uzun alt gölge, küçük gövde, kısa üst gölge. Dipten dönüş."""
        try:
            c = df.iloc[-1]
            body = abs(c['close'] - c['open'])
            lower_shadow = min(c['close'], c['open']) - c['low']
            upper_shadow = c['high'] - max(c['close'], c['open'])
            total_range = c['high'] - c['low']
            if total_range < 0.001: return False
            return (lower_shadow >= 2 * body and
                    upper_shadow <= 0.1 * total_range and
                    c['close'] > c['open'])
        except: return False

    @staticmethod
    def bullish_pinbar(df):
        """Pinbar: çok uzun alt gölge, küçük gövde. Alıcı baskısı."""
        try:
            c = df.iloc[-1]
            total_range = c['high'] - c['low']
            if total_range < 0.001: return False
            body = abs(c['close'] - c['open'])
            lower_shadow = min(c['close'], c['open']) - c['low']
            return (lower_shadow > 0.6 * total_range and
                    body < 0.3 * total_range)
        except: return False

    @staticmethod
    def morning_star(df):
        """Sabah Yıldızı: 3 mumlu dönüş formasyonu (kırmızı → doji → yeşil)."""
        try:
            a, b, c = df.iloc[-3], df.iloc[-2], df.iloc[-1]
            body_a = abs(a['close'] - a['open'])
            body_b = abs(b['close'] - b['open'])
            body_c = abs(c['close'] - c['open'])
            return (a['close'] < a['open'] and          # İlk kırmızı
                    body_b < body_a * 0.3 and           # Orta küçük doji
                    c['close'] > c['open'] and          # Son yeşil
                    c['close'] > (a['open'] + a['close']) / 2)  # Önceki mumlara dönüş
        except: return False

    @staticmethod
    def bullish_marubozu(df):
        """Marubozu: gölgesiz veya çok küçük gölgeli güçlü yeşil mum."""
        try:
            c = df.iloc[-1]
            total_range = c['high'] - c['low']
            if total_range < 0.001: return False
            body = c['close'] - c['open']
            upper_shadow = c['high'] - c['close']
            lower_shadow = c['open'] - c['low']
            return (body > 0 and
                    body / total_range > 0.85 and
                    upper_shadow < 0.05 * total_range and
                    lower_shadow < 0.05 * total_range)
        except: return False

    @staticmethod
    def three_white_soldiers(df):
        """3 Beyaz Asker: art arda 3 güçlü yeşil mum. En güçlü yükseliş sinyali."""
        try:
            candles = [df.iloc[-3], df.iloc[-2], df.iloc[-1]]
            for c in candles:
                if c['close'] <= c['open']:
                    return False
            # Her mum bir öncekinin kapanışının üstünde açılmalı
            if df.iloc[-2]['open'] < df.iloc[-3]['close'] * 0.995:
                return False
            if df.iloc[-1]['open'] < df.iloc[-2]['close'] * 0.995:
                return False
            # Her mum küçük üst gölgeli olmalı
            for c in candles:
                body = c['close'] - c['open']
                upper_shadow = c['high'] - c['close']
                if upper_shadow > body * 0.3:
                    return False
            return True
        except: return False

    @staticmethod
    def bullish_harami(df):
        """Harami: önceki büyük kırmızı mum içinde küçük yeşil mum."""
        try:
            p, c = df.iloc[-2], df.iloc[-1]
            return (p['close'] < p['open'] and          # Önceki kırmızı
                    c['close'] > c['open'] and          # Bugün yeşil
                    c['open'] > p['close'] and          # Bugün daha yüksek açıldı
                    c['close'] < p['open'])             # Bugün önceki mum içinde kapandı
        except: return False

    @staticmethod
    def dragonfly_doji(df):
        """Yusufçuk Doji: tepede çok küçük gövde, uzun alt gölge."""
        try:
            c = df.iloc[-1]
            body = abs(c['close'] - c['open'])
            total_range = c['high'] - c['low']
            if total_range < 0.001: return False
            lower_shadow = min(c['close'], c['open']) - c['low']
            upper_shadow = c['high'] - max(c['close'], c['open'])
            return (body < 0.05 * total_range and
                    lower_shadow > 0.6 * total_range and
                    upper_shadow < 0.1 * total_range)
        except: return False

    PATTERNS = {
        'BullishEngulfing': (bullish_engulfing.__func__, 3),
        'ThreeWhiteSoldiers': (three_white_soldiers.__func__, 3),
        'MorningStar': (morning_star.__func__, 3),
        'BullishMarubozu': (bullish_marubozu.__func__, 2),
        'Hammer': (hammer.__func__, 2),
        'BullishPinbar': (bullish_pinbar.__func__, 2),
        'BullishHarami': (bullish_harami.__func__, 1),
        'DragonflyDoji': (dragonfly_doji.__func__, 1),
    }

    @classmethod
    def run_all(cls, df):
        """Tüm mum formasyonlarını kontrol eder. Aktif formasyonları ve skoru döndürür."""
        try:
            df = cls._prep(df)
            if len(df) < 5:
                return [], 0

            active = []
            total_score = 0
            for name, (func, weight) in cls.PATTERNS.items():
                try:
                    if func(df):
                        active.append(name)
                        total_score += weight
                except:
                    pass
            return active, total_score
        except:
            return [], 0

# =============================================================================
# 11. GELİŞTİRİLMİŞ MATEMATİK MOTORU (v3.0'dan + iyileştirmeler)
# =============================================================================
class EliteMathEngine:
    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        rename = {}
        for c in df.columns:
            if 'close' in c and c != 'close': rename[c] = 'close'
            elif 'high' in c and c != 'high': rename[c] = 'high'
            elif 'low' in c and c != 'low': rename[c] = 'low'
            elif 'open' in c and c != 'open': rename[c] = 'open'
            elif 'vol' in c and c != 'volume': rename[c] = 'volume'
        df = df.rename(columns=rename)
        if 'volume' not in df.columns: df['volume'] = 0
        return df

    @staticmethod
    def check_volume_spike(df):
        try:
            v = df['volume']; v_ma = v.rolling(20).mean()
            return (v.iloc[-1] > v_ma.iloc[-1] * 2) and (df['close'].iloc[-1] > df['close'].iloc[-2])
        except: return False

    @staticmethod
    def check_breakout(df):
        try:
            high_20 = df['high'].rolling(20).max().shift(1)
            return df['close'].iloc[-1] > high_20.iloc[-1]
        except: return False

    @staticmethod
    def check_nqqe(df):
        try:
            rsi = ta.rsi(df['close'], 14)
            nqqe_fast = rsi.ewm(span=5).mean()
            return (nqqe_fast.iloc[-2] <= 50) and (nqqe_fast.iloc[-1] > 50)
        except: return False

    @staticmethod
    def check_wavetrend(df):
        try:
            ap = (df['high'] + df['low'] + df['close']) / 3
            esa = ap.ewm(span=13, adjust=False).mean()
            d = (ap - esa).abs().ewm(span=13, adjust=False).mean()
            ci = (ap - esa) / (0.015 * d)
            wt1 = ci.ewm(span=21, adjust=False).mean()
            wt2 = wt1.rolling(4).mean()
            return (wt1.iloc[-2] < wt2.iloc[-2]) and (wt1.iloc[-1] > wt2.iloc[-1])
        except: return False

    @staticmethod
    def check_alphatrend(df):
        try:
            mult = 1.0; length = 14
            mfi = ta.mfi(df['high'], df['low'], df['close'], df['volume'], length=length)
            atr = ta.atr(df['high'], df['low'], df['close'], length=length)
            upT = df['low'] - atr * mult; downT = df['high'] + atr * mult
            limit = min(100, len(df))
            cs = df['close'].values[-limit:]; ms = mfi.values[-limit:]
            us = upT.values[-limit:]; ds = downT.values[-limit:]
            at = np.zeros(limit); at[0] = cs[0]
            for i in range(1, limit):
                at[i] = max(us[i], at[i-1]) if ms[i] >= 50 else min(ds[i], at[i-1])
            return (cs[-2] < at[-2]) and (cs[-1] > at[-1])
        except: return False

    @staticmethod
    def check_banker_dip(df):
        try:
            length = 20
            ll = df['low'].rolling(length).min(); hh = df['high'].rolling(length).max()
            fund = (df['close'] - ll) / (hh - ll) * 100
            return (fund.iloc[-2] < 20) and (fund.iloc[-1] > 20)
        except: return False

    @staticmethod
    def check_tillson_t3(df):
        try:
            a = 0.7; length = 14; c = df['close']
            def gd(src, l, a):
                ema = src.ewm(span=l, adjust=False).mean()
                return ema * (1 + a) - ema.ewm(span=l, adjust=False).mean() * a
            t3 = gd(gd(gd(c, length, a), length, a), length, a)
            return (c.iloc[-2] < t3.iloc[-2]) and (c.iloc[-1] > t3.iloc[-1])
        except: return False

    @staticmethod
    def check_squeeze(df):
        try:
            basis = df['close'].rolling(20).mean(); dev = df['close'].rolling(20).std()
            upperBB = basis + 2.0*dev; lowerBB = basis - 2.0*dev
            atr = ta.true_range(df['high'], df['low'], df['close']).rolling(20).mean()
            upperKC = basis + 1.5*atr; lowerKC = basis - 1.5*atr
            sqz = (lowerBB > lowerKC) & (upperBB < upperKC)
            return bool(sqz.iloc[-2]) and not bool(sqz.iloc[-1])
        except: return False

    @staticmethod
    def check_supertrend(df):
        try:
            st = ta.supertrend(df['high'], df['low'], df['close'], length=10, multiplier=3)
            dr = st[st.columns[1]]
            return (dr.iloc[-2] == -1) and (dr.iloc[-1] == 1)
        except: return False

    @staticmethod
    def check_institutional_volume(df):
        try:
            v = df['volume']; v_ma = v.rolling(20).mean()
            last3_vol = v.iloc[-3:].mean()
            price_up = df['close'].iloc[-1] > df['close'].iloc[-4]
            return (last3_vol > v_ma.iloc[-1] * 3) and price_up
        except: return False

    @staticmethod
    def check_weekly_ema_align(df):
        try:
            weekly_ema20 = df['close'].ewm(span=100, adjust=False).mean()
            weekly_ema50 = df['close'].ewm(span=250, adjust=False).mean()
            return (df['close'].iloc[-1] > weekly_ema20.iloc[-1] > weekly_ema50.iloc[-1])
        except: return False

    @staticmethod
    def check_momentum_acceleration(df):
        try:
            roc = ta.roc(df['close'], 10)
            roc_diff = roc.diff()
            return (roc_diff.iloc[-2] < 0) and (roc_diff.iloc[-1] > 0) and (roc.iloc[-1] > 0)
        except: return False

    # ── YENİ SİNYAL 13 (v4.0): Hacim Birikim Örüntüsü ───────────────────────
    @staticmethod
    def check_accumulation_pattern(df):
        """
        Son 3 günde: hacim artarken fiyat da artıyor = kurumsal birikim.
        Gece boşluğuna yol açan en önemli kurumsal sinyal.
        """
        try:
            closes = df['close'].iloc[-4:].values
            vols = df['volume'].iloc[-4:].values
            # Son 3 günde her günde fiyat artışı + hacim artışı
            price_up = all(closes[i] > closes[i-1] for i in range(1, 4))
            vol_up = all(vols[i] > vols[i-1] for i in range(1, 4))
            return price_up and vol_up
        except: return False

    # ── YENİ SİNYAL 14 (v4.0): Düşük Volatilite Sıkışması ───────────────────
    @staticmethod
    def check_volatility_contraction(df):
        """
        BB genişliği daralıyorken fiyat yükselişte → patlama öncesi birikim.
        """
        try:
            bb = ta.bbands(df['close'], 20, 2)
            bb_width = (bb.iloc[:,0] - bb.iloc[:,2]) / (df["close"] + 1e-9)
            # Son 5 günde BB daralıyor mu?
            width_5 = bb_width.dropna().tail(5)
            slope = np.polyfit(range(len(width_5)), width_5.values, 1)[0] if len(width_5) >= 3 else 0
            width_contracting = slope < 0
            # Fiyat SMA20 üstünde mi?
            sma20 = df['close'].rolling(20).mean()
            above_sma = df['close'].iloc[-1] > sma20.iloc[-1]
            return width_contracting and above_sma
        except: return False

    SIGNAL_NAMES = [
        "VolSpike", "Breakout", "NQQE", "WaveTrend", "AlphaTrend",
        "BankerDip", "TillsonT3", "Squeeze", "SuperTrend",
        "KurumsalHacim", "HaftalıkEMA", "MomIvme",
        "Birikim", "VolContraction"  # Yeni v4.0
    ]

    SIGNAL_WEIGHTS = {
        "SuperTrend": 2, "AlphaTrend": 2, "WaveTrend": 2,
        "Squeeze": 2, "KurumsalHacim": 2, "HaftalıkEMA": 2,
        "Birikim": 3,        # v4.0: Overnight için çok önemli
        "VolContraction": 2, # v4.0: Patlama öncesi
        "Breakout": 1, "VolSpike": 1, "NQQE": 1,
        "BankerDip": 1, "TillsonT3": 1, "MomIvme": 1
    }

    @classmethod
    def run_all(cls, df):
        if df is None or len(df) < 60:
            return 0, 0, [], "Veri Yetersiz"
        df = cls._prep(df)
        checks = [
            cls.check_volume_spike, cls.check_breakout, cls.check_nqqe,
            cls.check_wavetrend, cls.check_alphatrend, cls.check_banker_dip,
            cls.check_tillson_t3, cls.check_squeeze, cls.check_supertrend,
            cls.check_institutional_volume, cls.check_weekly_ema_align,
            cls.check_momentum_acceleration,
            cls.check_accumulation_pattern, cls.check_volatility_contraction
        ]
        active_sigs = []
        weighted_score = 0
        for check, name in zip(checks, cls.SIGNAL_NAMES):
            if check(df):
                active_sigs.append(name)
                weighted_score += cls.SIGNAL_WEIGHTS.get(name, 1)
        sma200 = df['close'].rolling(200).mean().iloc[-1]
        trend = "Yükseliş 📈" if df['close'].iloc[-1] > sma200 else "Düşüş 📉"
        return len(active_sigs), weighted_score, active_sigs, trend

# =============================================================================
# 12. TEKNİK HESAPLAMALAR
# =============================================================================
class TechnicalCalculator:
    @staticmethod
    def get_support_resistance(df, n=20):
        try:
            h = df['high'].iloc[-n:]; l = df['low'].iloc[-n:]; c = df['close'].iloc[-n:]
            pp = (h + l + c) / 3
            r1 = 2 * pp - l; s1 = 2 * pp - h
            return round(float(s1.mean()), 2), round(float(r1.mean()), 2)
        except: return None, None

    @staticmethod
    def get_stop_and_target(df, close_price):
        try:
            atr = ta.atr(df['high'], df['low'], df['close'], 14)
            atr_val = float(atr.iloc[-1])
            stop = round(close_price - CFG["ATR_STOP_MULT"] * atr_val, 2)
            target = round(close_price + CFG["ATR_TARGET_MULT"] * atr_val, 2)
            risk = close_price - stop
            reward = target - close_price
            rr = round(reward / risk, 2) if risk > 0 else 0
            return stop, target, rr
        except: return None, None, 0

    @staticmethod
    def get_relative_strength(stock_df, bist_df):
        try:
            stock_ret = (stock_df['close'].iloc[-1] / stock_df['close'].iloc[-20] - 1) * 100
            bist_ret  = (bist_df['close'].iloc[-1] / bist_df['close'].iloc[-20] - 1) * 100
            return round(stock_ret - bist_ret, 2)
        except: return 0.0

    @staticmethod
    def get_volume_profile_strength(df):
        try:
            avg_vol = df['volume'].rolling(20).mean().iloc[-1]
            recent_vol = df['volume'].iloc[-5:].mean()
            return round(recent_vol / avg_vol, 2) if avg_vol > 0 else 1.0
        except: return 1.0

# =============================================================================
# 13. OVERNIGHT-SPESİFİK AI MOTORU (v4.0 Ana Yenilik)
# =============================================================================
class OvernightAIEngine:
    """
    v3.0'dan kritik fark: TARGET artık next_open > today_close
    Bu model özellikle gece boşluk tahminleri için eğitilmiştir.
    """

    FEATURES = [
        # Momentum
        'RSI', 'MACD', 'MACD_Signal', 'ROC', 'Momentum',
        # Volatilite
        'ATR_Pct', 'BB_Width', 'H_L_Pct',
        # Trend
        'SMA_Diff', 'EMA_Diff_5_20', 'EMA_Diff_20_50', 'ADX',
        # Hacim
        'Vol_Rel', 'OBV_Rel', 'Vol_Trend',
        # Osilatörler
        'CCI', 'Stoch_K', 'Stoch_RSI',
        # OVERNIGHT SPESİFİK (v4.0 yeni)
        'Close_Strength',      # Kapanış günlük aralıkta nerede?
        'Body_Ratio',          # Mum gövde/aralık oranı
        'Prev_Overnight_Gap',  # Bir önceki gün overnight gap değeri
        'Gap_MA5',             # Son 5 günlük ortalama overnight gap
        'Vol_Last_vs_Avg',     # Son günün hacmi ortalamaya göre
    ]

    def __init__(self):
        self.scaler = RobustScaler()
        self._build_ensemble()

    def _build_ensemble(self):
        rf  = RandomForestClassifier(n_estimators=200, max_depth=7, min_samples_leaf=3,
                                      n_jobs=1, random_state=42)
        gb  = GradientBoostingClassifier(n_estimators=150, learning_rate=0.03,
                                          max_depth=4, min_samples_leaf=3, random_state=42)
        et  = ExtraTreesClassifier(n_estimators=150, n_jobs=1, random_state=42)
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500,
                            learning_rate_init=0.001, random_state=42)
        estimators = [('rf', rf), ('gb', gb), ('et', et), ('nn', mlp)]

        if HAS_ADVANCED_ML:
            xgb_m = xgb.XGBClassifier(
                n_estimators=200, learning_rate=0.03, max_depth=5, min_child_weight=3,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                eval_metric='logloss', random_state=42, verbosity=0
            )
            lgb_m = lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.03, max_depth=5, min_child_samples=5,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=42, verbose=-1
            )
            estimators += [('xgb', xgb_m), ('lgb', lgb_m)]

        self.model = VotingClassifier(estimators=estimators, voting='soft', n_jobs=1)

    def _extract_features(self, df):
        """
        v4.0 kritik fark: Overnight-spesifik özellikler eklendi.
        """
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        for col in ['close', 'high', 'low', 'open', 'volume']:
            if col not in df.columns: df[col] = 0

        try:
            # Standart teknik göstergeler
            df['RSI']          = ta.rsi(df['close'], 14)
            macd_df            = ta.macd(df['close'])
            df['MACD']         = macd_df.iloc[:, 0]
            df['MACD_Signal']  = macd_df.iloc[:, 2]
            atr                = ta.atr(df['high'], df['low'], df['close'], 14)
            df['ATR_Pct']      = atr / (df['close'] + 1e-9)  # ATR % olarak
            sma20              = df['close'].rolling(20).mean()
            df['SMA_Diff']     = (df['close'] - sma20) / (df['close'] + 1e-9)
            vol_ma             = df['volume'].rolling(20).mean()
            df['Vol_Rel']      = df['volume'] / (vol_ma + 1)
            df['ROC']          = ta.roc(df['close'], 10)
            df['H_L_Pct']      = (df['high'] - df['low']) / (df['close'] + 1e-9)
            adx_df             = ta.adx(df['high'], df['low'], df['close'], 14)
            df['ADX']          = adx_df.iloc[:, 0] if adx_df is not None else 0
            df['CCI']          = ta.cci(df['high'], df['low'], df['close'], 20)
            bb                 = ta.bbands(df['close'], 20, 2)
            df['BB_Width']     = (bb.iloc[:,0] - bb.iloc[:,2]) / (df['close'] + 1e-9)
            obv                = ta.obv(df['close'], df['volume'])
            df['OBV_Rel']      = obv / (obv.rolling(20).mean() + 1)
            stoch_df           = ta.stoch(df['high'], df['low'], df['close'])
            df['Stoch_K']      = stoch_df.iloc[:, 0] if stoch_df is not None else 50
            stoch_rsi          = ta.stochrsi(df['close'])
            df['Stoch_RSI']    = stoch_rsi.iloc[:, 0] if stoch_rsi is not None else 50
            df['Momentum']     = ta.mom(df['close'], 10)
            ema5               = df['close'].ewm(span=5).mean()
            ema20              = df['close'].ewm(span=20).mean()
            ema50              = df['close'].ewm(span=50).mean()
            df['EMA_Diff_5_20']  = (ema5 - ema20) / (df['close'] + 1e-9)
            df['EMA_Diff_20_50'] = (ema20 - ema50) / (df['close'] + 1e-9)
            df['Vol_Trend']    = vol_ma.pct_change(5)

            # ── OVERNIGHT SPESİFİK ÖZELLİKLER (v4.0) ──────────────────────────
            # 1. Kapanış gücü: Kapanış günlük high-low aralığında nerede? (0=dip, 1=tepe)
            day_range = df['high'] - df['low']
            df['Close_Strength'] = (df['close'] - df['low']) / (day_range + 1e-9)

            # 2. Mum gövde oranı: Büyük gövde = kararlı hareket
            body = (df['close'] - df['open']).abs()
            df['Body_Ratio'] = body / (day_range + 1e-9)

            # 3. Önceki overnight gap değeri (t-1 günün overnight gap'i)
            df['overnight_gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1) * 100
            df['Prev_Overnight_Gap'] = df['overnight_gap'].shift(1)

            # 4. Son 5 günlük ortalama overnight gap (kalıcı momentum?)
            df['Gap_MA5'] = df['overnight_gap'].rolling(5).mean().shift(1)

            # 5. Son günün hacmi 20 günlük ortalamaya kıyasla
            df['Vol_Last_vs_Avg'] = df['volume'] / (vol_ma + 1)
            # ────────────────────────────────────────────────────────────────────

            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.dropna(inplace=True)
            return df

        except Exception as e:
            return None

    def _make_overnight_target(self, df):
        """
        v4.0 KRITIK FİX: Target = ertesi gün açılış > bugünkü kapanış mı?
        Bu tam olarak overnight alım-satım stratejisinin hedefini modelliyor.
        v7.3 REALISM FİX: Hedef artık İŞLEM MALİYETİ sonrası kâr.
        Gap, tek yön maliyetini (komisyon+slippage ~%0.125) aşmıyorsa gerçek
        hayatta para kazandırmaz → hedef 0. Model "görünüşte kazanma" değil
        "NET kazandıran" günleri öğrenir.
        """
        next_open = df['open'].shift(-1)
        cost_mult = 1 + CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25) / 200.0  # tek yön ~%0.125
        target = (next_open > df['close'] * cost_mult).astype(int)  # maliyet üstü gap-up
        return target

    def _fit_predict_once(self, X_scaled, y, last_scaled):
        """v7.3: Tek deterministik ensemble fit + tahmin (gürültü yok)."""
        try:
            self.model.fit(X_scaled, y)
            return float(self.model.predict_proba(last_scaled)[0][1])
        except Exception:
            return 0.5

    def _purged_walk_forward(self, X_scaled, y):
        """
        v7.3 DÜRÜST DOĞRULAMA: Purged walk-forward (zaman sıralı, embargo'lu).
        Modelin BU hissedeki gerçek out-of-sample isabetini ölçer.
        1 bar embargo: hedef 1 gün ileriye baktığı için train/test sınırına
        bilgi sızıntısı olmasın.
        Döndürür: (oos_accuracy, oos_prob_std, n_test)
        """
        try:
            n = len(y)
            n_folds = min(4, max(2, n // 100))
            block = max(25, (n - 80) // (n_folds + 1))
            start = n - n_folds * block
            hits, probs = [], []
            if start < 80:
                return 0.5, 0.15, 0
            for f in range(n_folds):
                tr_end = start + f * block
                te_start = tr_end + 1   # 1 bar embargo (label leakage koruması)
                te_end = min(te_start + block, n)
                if tr_end < 60 or te_end - te_start < 10:
                    continue
                X_tr, y_tr = X_scaled[:tr_end], y[:tr_end]
                X_te, y_te = X_scaled[te_start:te_end], y[te_start:te_end]
                try:
                    self.model.fit(X_tr, y_tr)
                    p_te = self.model.predict_proba(X_te)[:, 1]
                    probs.extend(p_te.tolist())
                    hits.extend(((p_te > 0.5).astype(int) == y_te).tolist())
                except Exception:
                    continue
            if len(hits) < 20:
                return 0.5, 0.15, len(hits)
            oos_acc = float(np.mean(hits))
            oos_std = float(np.std(probs)) if len(probs) >= 10 else 0.15
            return oos_acc, oos_std, len(hits)
        except Exception:
            return 0.5, 0.15, 0

    def predict(self, df, simulations=None):
        if df is None or len(df) < 120:
            return 0.5, "Yetersiz Veri", 0.0, {}

        df_feat = self._extract_features(df)
        if df_feat is None or len(df_feat) < 50:
            return 0.5, "Feature Hatası", 0.0, {}

        try:
            df_feat['Target'] = self._make_overnight_target(df_feat)
            df_feat.dropna(inplace=True)

            # Son satır tahmin için — öncekiler eğitim için
            available_features = [f for f in self.FEATURES if f in df_feat.columns]
            X = df_feat[available_features].iloc[:-2].values
            y = df_feat['Target'].iloc[:-2].values

            if len(y) < 40 or y.sum() < 10 or (len(y) - y.sum()) < 10:
                return 0.5, "Yetersiz Örnek", 0.0, {}

            X_scaled = self.scaler.fit_transform(X)
            last_row = self.scaler.transform(df_feat[available_features].iloc[[-1]].values)

            # ── v7.3: PURGED WALK-FORWARD — modelin dürüst isabeti ─────────────
            # (Eski 20 simülasyonlu gürültülü Monte Carlo kaldırıldı: hem 5-10x
            #  yavaştı hem de rastgele gürültü ekleyerek kalibrasyonu bozuyordu.
            #  Belirsizlik artık dürüst OOS istatistiğinden gelir.)
            oos_acc, oos_std, oos_n = self._purged_walk_forward(X_scaled, y)

            # ── v7.3: FINAL MODEL — tüm veriyle tek deterministik fit ──────────
            avg = self._fit_predict_once(X_scaled, y, last_row)

            # Genelme kabiliyetine göre şrinksaj (shrinkage):
            # Model bu hissede OOS'ta yazı-turadan iyi değilse tahmine güvenilmez →
            # olasılık 0.5'e çekilir. "Yüksek AI skoru ama gerçekte tutmuyor"
            # durumunu kökten engeller.
            edge = oos_acc - 0.5
            shrink = max(0.0, min(1.0, edge * 4.0))   # isabet %62.5+ → tam güven
            avg_shrunk = 0.5 + (avg - 0.5) * shrink

            std = max(oos_std, 0.02)

            # Overnight için daha muhafazakâr karar eşikleri
            score = avg_shrunk - std * 0.5

            # Belirsizlik filtresi: yüksek std = güvenilmez sinyal
            uncertainty_penalty = std > 0.15

            if score > 0.75 and not uncertainty_penalty:
                decision = "🌙💎 GECE AL (GÜÇLÜ)"
            elif score > 0.65 and not uncertainty_penalty:
                decision = "🌙🟢 GECE AL"
            elif score > 0.58:
                decision = "🌙🟡 NÖTR/İZLE"
            elif score < 0.40:
                decision = "🌙🔴 GECE ALMA"
            else:
                decision = "🌙⬜ İZLE"

            stats = {
                "avg": round(float(avg), 4),
                "avg_shrunk": round(float(avg_shrunk), 4),
                "oos_acc": round(float(oos_acc), 4),   # v7.3: dürüst OOS isabet
                "oos_n": oos_n,                        # v7.3: OOS test örnek sayısı
                "std": round(float(std), 4),
                "p10": round(float(max(0.0, avg_shrunk - 1.28 * std)), 4),
                "p90": round(float(min(1.0, avg_shrunk + 1.28 * std)), 4),
                "score": round(float(max(0.0, min(1.0, score))), 4),
                "total_sims": 1,
            }
            return stats["score"], decision, stats["std"], stats

        except Exception as e:
            return 0.5, "Hata", 0.0, {}

# =============================================================================
# 14. SONUÇ TOPLAMA
# =============================================================================
def aggregate_results(scan_results, regime):
    if not scan_results:
        return pd.DataFrame()
    combined = pd.concat(scan_results, ignore_index=True)
    if 'ticker' in combined.columns:
        combined['symbol'] = combined['ticker'].apply(
            lambda x: x.split(':')[1] if ':' in str(x) else x)
    elif 'name' in combined.columns:
        combined['symbol'] = combined['name']
    else:
        return pd.DataFrame()

    def agg_func(group):
        kaynaklar = list(group['Kaynak'].unique())
        return pd.Series({
            'close': group['close'].iloc[-1],
            'change': group['change'].iloc[-1] if 'change' in group.columns else 0,
            'Kaynaklar': kaynaklar,
            'Tarama_Sayisi': len(kaynaklar),
            'Agirlikli_Skor': sum(SCAN_WEIGHTS.get(k, 1) for k in kaynaklar),
        })

    grouped = combined.groupby('symbol').apply(agg_func).reset_index()
    grouped = grouped[grouped['Tarama_Sayisi'] >= CFG["MIN_SCAN_SCORE"]]

    # BIST günlük limit filtresi (v4.0): %8.5 üstü değişim = limit riskine yakın
    if 'change' in grouped.columns:
        pre_filter = len(grouped)
        grouped = grouped[grouped['change'].abs() <= CFG["MAX_DAILY_CHANGE_PCT"]]
        filtered = pre_filter - len(grouped)
        if filtered > 0:
            cprint(f"  ⚡ BIST Limit Filtresi: {filtered} hisse elendi (>{CFG['MAX_DAILY_CHANGE_PCT']}% değişim)", C.YELLOW)

    # ── v7.3 GERÇEKÇİLİK ELEĞİ (aday havuzu) ──────────────────────────────────
    # Neden? Overnight gap stratejisi MOMENTUM DEVAMI satar. Fakat:
    #   1) Gün içinde +%6.5 üstü yükselen hisse ertesi sabah kâr satışına
    #      (mean-reversion gap-down) çok maruz kalır.
    #   2) Gün içinde belirgin düşen hisse overnight momentum aramaz.
    #   3) Ağırlıklı tarama skoru MIN_WEIGHTED_SCAN_SCORE altındaysa aday
    #      zayıf demektir — analysis aşaması pahalı, yukarıda ele.
    # NOT: 50 tarama fonksiyonunun HİÇBİRİ değiştirilmedi; bu sadece
    # aday havuzuna eklenen config-driven bir eleğe (istediğiniz CFG'den kapatabilirsiniz).
    pre_egg = len(grouped)
    if 'change' in grouped.columns:
        grouped = grouped[(grouped['change'] <= CFG.get("MAX_CHANGE_BUY", 6.5)) &
                          (grouped['change'] >= CFG.get("MIN_CHANGE_BUY", -1.0))]
    if 'Agirlikli_Skor' in grouped.columns:
        grouped = grouped[grouped['Agirlikli_Skor'] >= CFG.get("MIN_WEIGHTED_SCAN_SCORE", 3)]
    elenen = pre_egg - len(grouped)
    if elenen > 0:
        cprint(f"  ⚖️  v7.3 Gerçekçilik Eleği: {elenen} aday elendi (aşırı uzanmış / zayıf gün / zayıf skor)", C.YELLOW)

    grouped = grouped.sort_values(by=['Agirlikli_Skor', 'Tarama_Sayisi'], ascending=False).reset_index(drop=True)
    top_n = CFG["TOP_N_BULL"] if regime == "BULL" else CFG["TOP_N_BEAR"]
    return grouped.head(top_n)

# =============================================================================
# 14b. KISA VADELİ ÇOK ZAMAN DİLİMLİ ANALİZ MOTORLARİ (v5.0 YENİ)
#      Wyckoff Metodu | Hacim Dağılım Analizi (VSA) | Harmonik Formasyonlar
#      Çalışma periyotları: 15 dakika | 1 saat | 4 saat
# =============================================================================

class WyckoffAnalyzer:
    """
    Wyckoff Metodu ile fiyat döngüsü analizi.
    Birikim (Accumulation) fazlarındaki kritik noktaları tespit eder:
    Spring, Sign of Strength (SOS), Last Point of Support (LPS).
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def detect_trading_range(df, lookback=50):
        """Wyckoff Trading Range: dar bant içinde konsolidasyon tespiti."""
        try:
            recent = df.tail(lookback)
            high = recent['high'].max()
            low  = recent['low'].min()
            tr_pct = (high - low) / (low + 1e-9) * 100
            # Bant genişliği < %15 → konsolidasyon sayılır
            return tr_pct < 15.0, high, low, tr_pct
        except:
            return False, 0, 0, 0

    @staticmethod
    def detect_spring(df):
        """
        Spring (Yay): Destek altına kısa dalış + hızlı toparlanma.
        Wyckoff'un en güçlü dip/al sinyali.
        Yüksek hacimle desteklenirse 'Test of Spring' teyidi de sayılır.
        """
        try:
            in_range, high, low, _ = WyckoffAnalyzer.detect_trading_range(df, 50)
            if not in_range:
                return False, 0.0
            recent = df.tail(12)
            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            spring_idx = None
            for i in range(len(recent) - 3):
                bar = recent.iloc[i]
                next_bar = recent.iloc[i + 1]
                # Destek biraz altına indi (maks %1.5 sapma)
                if bar['low'] < low * 0.985 and next_bar['close'] > low:
                    spring_idx = i
                    break
            if spring_idx is None:
                return False, 0.0
            spring_vol = recent.iloc[spring_idx]['volume']
            vol_ratio  = spring_vol / (vol_mean + 1e-9)
            strength   = min(1.0, vol_ratio / 2.0)
            return True, round(strength, 2)
        except:
            return False, 0.0

    @staticmethod
    def detect_sos(df):
        """
        Sign of Strength (SOS): Direnç üzerine kapanış + yüksek hacim.
        Kurumsal oyuncuların fiyatı yukarı taşıdığının kanıtı.
        """
        try:
            in_range, high, low, _ = WyckoffAnalyzer.detect_trading_range(df, 60)
            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            last     = df.iloc[-1]
            if in_range:
                breakout     = last['close'] > high * 0.992
                vol_confirm  = last['volume'] > vol_mean * 1.4
                return (breakout and vol_confirm), round(last['close'] / (high + 1e-9), 3)
            else:
                # TR yoksa: son 3 bar güçlü yükseliş + hacim
                last3       = df.tail(3)
                price_gain  = (last3['close'].iloc[-1] - last3['close'].iloc[0]) / (last3['close'].iloc[0] + 1e-9)
                vol_spike   = last['volume'] > vol_mean * 1.5
                return (price_gain > 0.015 and vol_spike), round(price_gain, 3)
        except:
            return False, 0.0

    @staticmethod
    def detect_lps(df):
        """
        Last Point of Support (LPS): SOS sonrası destek testinde hacim düşer.
        Kurumsal birikimin tamamlandığını gösterir → son al fırsatı.
        """
        try:
            recent  = df.tail(20)
            overall_up = recent['close'].iloc[-1] > recent['close'].iloc[0]
            if not overall_up:
                return False, 0.0
            pullback    = df.tail(5)
            vol_mean    = df['volume'].rolling(20).mean().iloc[-1]
            low_vol     = pullback['volume'].mean() < vol_mean * 0.82
            price_floor = recent['low'].min()
            support_ok  = pullback['low'].min() > price_floor * 1.003
            ratio       = round(pullback['volume'].mean() / (vol_mean + 1e-9), 2)
            return (low_vol and support_ok), ratio
        except:
            return False, 0.0

    @classmethod
    def analyze(cls, df):
        """
        Wyckoff analizi. 0-10 puan + sinyal listesi döner.
        Spring=3p, SOS=3p, LPS=2p, Trading Range=2p (bonus)
        """
        try:
            df = cls._prep(df)
            if len(df) < 30:
                return 0, []
            signals, score = [], 0
            spring_found, spring_str = cls.detect_spring(df)
            sos_found,    sos_str    = cls.detect_sos(df)
            lps_found,    lps_str    = cls.detect_lps(df)
            in_range, *_             = cls.detect_trading_range(df, 40)
            if spring_found:
                signals.append(f"Spring({spring_str:.0%})")
                score += 3
            if sos_found:
                signals.append("SOS")
                score += 3
            if lps_found:
                signals.append("LPS")
                score += 2
            if in_range and not spring_found:
                signals.append("TR-Birikim")
                score += 1
            return min(10, score), signals
        except:
            return 0, []


# ─────────────────────────────────────────────────────────────────────────────

class VSAAnalyzer:
    """
    Hacim Dağılım Analizi (Volume Spread Analysis).
    Profesyonel paranın hamlelerini bar spread + hacim ilişkisiyle tespit eder.
    Temel mantık: Yüksek hacim + geniş spread + güçlü kapanış = kurumsal alım.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def detect_demand_bar(df):
        """
        Demand Bar (Talep Barı): Geniş spread + yüksek hacim + yukarı kapanış.
        En güçlü kısa vadeli yükseliş sinyali.
        """
        try:
            c        = df.iloc[-1]
            vol_ma   = df['volume'].rolling(20).mean().iloc[-1]
            spread   = c['high'] - c['low']
            avg_sp   = (df['high'] - df['low']).rolling(20).mean().iloc[-1]
            return (spread > avg_sp * 1.10 and
                    c['volume'] > vol_ma * 1.3 and
                    c['close'] > c['open'] and
                    (c['close'] - c['low']) / (spread + 1e-9) > 0.65)
        except:
            return False

    @staticmethod
    def detect_no_supply(df):
        """
        No Supply (Arz Yok): Dar spread + düşük hacim + yukarı kapanış.
        Satış baskısı bitti demek → yükseliş için zemin.
        """
        try:
            c      = df.iloc[-1]
            vol_ma = df['volume'].rolling(20).mean().iloc[-1]
            spread = c['high'] - c['low']
            avg_sp = (df['high'] - df['low']).rolling(20).mean().iloc[-1]
            return (spread < avg_sp * 0.72 and
                    c['volume'] < vol_ma * 0.72 and
                    (c['close'] - c['low']) / (spread + 1e-9) > 0.55)
        except:
            return False

    @staticmethod
    def detect_stopping_volume(df):
        """
        Stopping Volume (Durdurma Hacmi): Düşüş barında devasa hacim + yukarı kapanış.
        Büyük para düşüşü durduruyor → kısa vadeli dip.
        """
        try:
            c      = df.iloc[-1]
            vol_ma = df['volume'].rolling(20).mean().iloc[-1]
            spread = c['high'] - c['low']
            avg_sp = (df['high'] - df['low']).rolling(20).mean().iloc[-1]
            return (spread > avg_sp * 1.15 and
                    c['volume'] > vol_ma * 1.6 and
                    (c['close'] - c['low']) / (spread + 1e-9) > 0.50)
        except:
            return False

    @staticmethod
    def detect_effort_vs_result(df):
        """
        Effort vs Result: Yüksek hacim ama küçük fiyat hareketi.
        Emek → sonuç uyumsuzluğu = yaklaşan trend dönüşü.
        """
        try:
            c      = df.iloc[-1]
            p      = df.iloc[-2]
            vol_ma = df['volume'].rolling(20).mean().iloc[-1]
            move   = abs(c['close'] - p['close'])
            avg_mv = df['close'].diff().abs().rolling(20).mean().iloc[-1]
            return (c['volume'] > vol_ma * 1.8 and move < avg_mv * 0.50)
        except:
            return False

    @staticmethod
    def detect_pseudo_upthrust(df):
        """
        Pseudo-Upthrust sonrası toparlanma: Direnç üstüne spike + geri kapanış.
        Ardından güçlü bar gelirse = spring benzeri kısa vadeli al sinyali.
        """
        try:
            if len(df) < 4:
                return False
            prev_high = df['high'].iloc[-4:-1].max()
            bar_before = df.iloc[-2]
            last       = df.iloc[-1]
            # -2. bar: direnç üstüne çıktı ama zayıf kapandı
            false_break = (bar_before['high'] > prev_high and
                           bar_before['close'] < prev_high)
            # Son bar güçlü toparlanma
            recovery    = (last['close'] > last['open'] and
                           last['close'] > bar_before['close'])
            return false_break and recovery
        except:
            return False

    @classmethod
    def analyze(cls, df):
        """
        VSA analizi. 0-10 puan + aktif sinyal listesi döner.
        DemandBar=3p, NoSupply=3p, StoppingVol=2p, PseudoUT=2p, EffortResult=1p
        """
        try:
            df = cls._prep(df)
            if len(df) < 25:
                return 0, []
            signals, score = [], 0
            if cls.detect_demand_bar(df):
                signals.append("TalepBari")
                score += 3
            if cls.detect_no_supply(df):
                signals.append("ArzYok")
                score += 3
            if cls.detect_stopping_volume(df):
                signals.append("DurdurmaHacmi")
                score += 2
            if cls.detect_pseudo_upthrust(df):
                signals.append("YalancıKirilis")
                score += 2
            if cls.detect_effort_vs_result(df):
                signals.append("EfortSonuc")
                score += 1
            return min(10, score), signals
        except:
            return 0, []


# ─────────────────────────────────────────────────────────────────────────────

class HarmonicAnalyzer:
    """
    Harmonik Formasyon Analizi (Harmonic Trading).
    Fibonacci oranlarına dayalı XABCD formasyonlarını tespit eder:
    Gartley, Bat, Butterfly, Crab, Cypher — bullish versiyonlar.
    """

    FIB_TOL = 0.09   # Fibonacci tolerans ±%9

    # Formasyon kuralları: (min_oran, max_oran)
    PATTERNS = {
        'Gartley':   {'AB_XA': (0.560, 0.680), 'BC_AB': (0.382, 0.886),
                      'CD_BC': (1.130, 1.618), 'XD_XA': (0.720, 0.850)},
        'Bat':       {'AB_XA': (0.330, 0.550), 'BC_AB': (0.382, 0.886),
                      'CD_BC': (1.618, 2.618), 'XD_XA': (0.820, 0.950)},
        'Butterfly': {'AB_XA': (0.700, 0.870), 'BC_AB': (0.382, 0.886),
                      'CD_BC': (1.618, 2.240), 'XD_XA': (1.170, 1.720)},
        'Crab':      {'AB_XA': (0.330, 0.680), 'BC_AB': (0.382, 0.886),
                      'CD_BC': (2.240, 3.618), 'XD_XA': (1.520, 1.720)},
        'Cypher':    {'AB_XA': (0.320, 0.680), 'BC_AB': (1.050, 1.490),
                      'CD_BC': (0.550, 0.840), 'XD_XA': (0.720, 0.840)},
    }

    @staticmethod
    def _find_pivots(df, n=4):
        """Yerel tepe ve dip noktalarını tespit eder."""
        try:
            prices = df['close'].values
            highs, lows = [], []
            for i in range(n, len(prices) - n):
                win = prices[i - n: i + n + 1]
                if prices[i] == max(win):
                    highs.append((i, float(prices[i])))
                if prices[i] == min(win):
                    lows.append((i, float(prices[i])))
            return highs, lows
        except:
            return [], []

    @classmethod
    def _check_xabcd(cls, X, A, B, C, D, pat):
        """XABCD fiyat noktalarının harmonik kurallara uygunluğunu kontrol eder."""
        try:
            rules = cls.PATTERNS[pat]
            tol   = cls.FIB_TOL
            XA    = abs(A - X)
            if XA < 1e-9:
                return False
            AB_XA = abs(B - A) / XA
            BC_AB = abs(C - B) / (abs(B - A) + 1e-9)
            CD_BC = abs(D - C) / (abs(C - B) + 1e-9)
            XD_XA = abs(D - X) / XA
            return (
                (rules['AB_XA'][0] - tol) <= AB_XA <= (rules['AB_XA'][1] + tol) and
                (rules['BC_AB'][0] - tol) <= BC_AB <= (rules['BC_AB'][1] + tol) and
                (rules['CD_BC'][0] - tol) <= CD_BC <= (rules['CD_BC'][1] + tol) and
                (rules['XD_XA'][0] - tol) <= XD_XA <= (rules['XD_XA'][1] + tol)
            )
        except:
            return False

    @classmethod
    def find_bullish_harmonics(cls, df, pivot_n=4):
        """
        Bullish harmonik formasyonları arar.
        D noktası son 6 bar içindeyse 'tamamlanmış' sayılır.
        """
        try:
            if len(df) < 35:
                return []
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            prices          = df2['close'].values
            highs, lows     = cls._find_pivots(df2, pivot_n)
            # Alternatif high-low noktalarından XABCD oluştur (bullish: başlangıç dip)
            all_pivots = sorted(highs[-5:] + lows[-5:], key=lambda x: x[0])
            if len(all_pivots) < 5:
                return []
            found = []
            for i in range(len(all_pivots) - 4):
                pts  = all_pivots[i: i + 5]
                idxs = [p[0] for p in pts]
                vals = [p[1] for p in pts]
                X, A, B, C, D = vals
                # Bullish: X dip, A tepe, B dip, C tepe, D dip
                is_bullish = (X < A and B < A and C > B and D < C)
                if not is_bullish:
                    continue
                # D noktası son barlarda mı?
                if idxs[4] < len(prices) - 8:
                    continue
                for pat_name in cls.PATTERNS:
                    if cls._check_xabcd(X, A, B, C, D, pat_name):
                        found.append(pat_name)
            return list(set(found))
        except:
            return []

    @classmethod
    def analyze(cls, df):
        """
        Harmonik analiz. 0-10 puan + formasyon isim listesi döner.
        Her formasyon = 4 puan (maks 10).
        """
        try:
            patterns = cls.find_bullish_harmonics(df)
            score    = min(10, len(patterns) * 4)
            return score, patterns
        except:
            return 0, []


# ─────────────────────────────────────────────────────────────────────────────

class MultiTimeframeSTAnalyzer:
    """
    Kısa Vadeli Çok Zaman Dilimli Analiz Motoru (v5.0).
    15dk | 1 saat | 4 saat periyotlarında:
        • Wyckoff Metodu
        • Hacim Dağılım Analizi (VSA)
        • Harmonik Formasyonlar
    çalıştırır ve ağırlıklı bileşik skor üretir.
    """

    TIMEFRAMES = {
        '15dk': Interval.in_15_minute,
        '1sa':  Interval.in_1_hour,
        '4sa':  Interval.in_4_hour,
    }
    BARS = {
        '15dk': 200,
        '1sa':  200,
        '4sa':  150,
    }
    # Kısa vadeli işlem için 15dk ve 1sa daha ağırlıklı
    TF_WEIGHTS = {
        '15dk': 0.45,
        '1sa':  0.35,
        '4sa':  0.20,
    }

    @classmethod
    def analyze_symbol(cls, sym, tv):
        """
        Bir hisse için 3 zaman diliminde tam analiz.
        API çağrısı başına 0.3s bekleme ile rate-limit koruması içerir.
        """
        results = {}
        for tf_name, interval in cls.TIMEFRAMES.items():
            try:
                time.sleep(0.3)
                df = safe_api_call(
                    tv.get_hist,
                    symbol=sym, exchange='BIST',
                    interval=interval,
                    n_bars=cls.BARS[tf_name]
                )
                if df is None or len(df) < 30:
                    results[tf_name] = {
                        'wyckoff': (0, []), 'vsa': (0, []), 'harmonic': (0, [])}
                    continue
                df.columns = [str(c).lower() for c in df.columns]
                w_score,  w_sigs  = WyckoffAnalyzer.analyze(df)
                v_score,  v_sigs  = VSAAnalyzer.analyze(df)
                h_score,  h_pats  = HarmonicAnalyzer.analyze(df)
                results[tf_name] = {
                    'wyckoff':  (w_score, w_sigs),
                    'vsa':      (v_score, v_sigs),
                    'harmonic': (h_score, h_pats),
                }
            except Exception:
                results[tf_name] = {
                    'wyckoff': (0, []), 'vsa': (0, []), 'harmonic': (0, [])}
        return cls._aggregate(results)

    @classmethod
    def _aggregate(cls, results):
        """
        Tüm zaman dilimi sonuçlarını ağırlıklı ortalama ile birleştirir.
        Nihai skor 0-100 arasındadır.
        """
        total_score   = 0.0
        all_wyckoff   = []
        all_vsa       = []
        all_harmonic  = []
        tf_summary    = []

        for tf_name, weight in cls.TF_WEIGHTS.items():
            if tf_name not in results:
                continue
            w_score, w_sigs = results[tf_name]['wyckoff']
            v_score, v_sigs = results[tf_name]['vsa']
            h_score, h_pats = results[tf_name]['harmonic']

            # 3 motorun ortalaması (0-10) → ağırlıklı 0-100'e ölçekle
            tf_avg    = (w_score + v_score + h_score) / 3.0
            tf_pts    = tf_avg * 10.0 * weight          # maks = 10*weight
            total_score += tf_pts

            all_wyckoff  += [f"{tf_name}:{s}" for s in w_sigs]
            all_vsa      += [f"{tf_name}:{s}" for s in v_sigs]
            all_harmonic += [f"{tf_name}:{p}" for p in h_pats]

            if w_sigs or v_sigs or h_pats:
                sig_str = ",".join(w_sigs + v_sigs + h_pats)
                tf_summary.append(f"[{tf_name}]{sig_str}")

        total_score = round(min(100.0, total_score), 1)

        # Kısa vadeli işlem kararı
        if total_score >= 65:
            decision = "🚀 GÜÇLÜ KISA VADE AL"
        elif total_score >= 45:
            decision = "📈 POZİTİF KISA VADE"
        elif total_score >= 25:
            decision = "🔍 GELİŞİYOR/İZLE"
        else:
            decision = "⚪ ZAYIF KISA VADE"

        return {
            'mtf_score':     total_score,
            'mtf_decision':  decision,
            'wyckoff_sigs':  all_wyckoff[:4],
            'vsa_sigs':      all_vsa[:4],
            'harmonic_pats': all_harmonic[:3],
            'tf_summary':    " | ".join(tf_summary) if tf_summary else "-",
        }


# =============================================================================
# 14c. SMART MONEY CONCEPTS ENGINE (v6.0 YENİ)
#      Break of Structure | Change of Character | Order Block
#      Fair Value Gap | Liquidity Sweep — Kurumsal Para Takibi
# =============================================================================

class SMCEngine:
    """
    Smart Money Concepts — büyük oyuncuların fiyat üzerindeki izlerini tespit eder.
    Metodoloji: ICT (Inner Circle Trader) + Modern SMC yaklaşımı.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def detect_bos(df):
        """
        Break of Structure (BOS): Son yapı tepesinin kırılması.
        Yükseliş trendinin teyididir — kurumlar pozisyon açıyor.
        """
        try:
            highs = df['high'].values
            closes = df['close'].values
            # Son 20 bar içindeki en yüksek tepe
            lookback = min(20, len(df) - 3)
            prev_high = highs[-lookback-1:-2].max()
            # Son bar bu tepeyi kırdı mı?
            bos = closes[-1] > prev_high
            strength = (closes[-1] - prev_high) / (prev_high + 1e-9) * 100
            return bos, round(strength, 2)
        except:
            return False, 0.0

    @staticmethod
    def detect_choch(df):
        """
        Change of Character (CHoCH): Düşüş yapısında ilk yükseliş kırılması.
        Trend dönüşünün en erken sinyali — düşüşten yükselişe geçiş.
        """
        try:
            closes = df['close'].values
            lows   = df['low'].values
            # Son 5 bar negatif trend mi?
            recent_trend = closes[-5] > closes[-2]  # Genel düşüş
            # Son bar güçlü yükseliş gösteriyor mu?
            last_bar_strong = (closes[-1] > closes[-2] and
                               (closes[-1] - lows[-1]) / (closes[-1] + 1e-9) > 0.01)
            # Son barın hacmi ortalamanın üstünde mi?
            vol_ok = df['volume'].iloc[-1] > df['volume'].rolling(10).mean().iloc[-1] * 1.1
            return (recent_trend and last_bar_strong and vol_ok)
        except:
            return False

    @staticmethod
    def detect_order_block(df, lookback=30):
        """
        Bullish Order Block: Büyük kurumsal alım yapılan son kırmızı mum bölgesi.
        Fiyatın bu bölgeye döndüğünde alım yapılması beklenir.
        """
        try:
            result = []
            for i in range(-lookback, -2):
                bar = df.iloc[i]
                next_bar = df.iloc[i + 1]
                # Kırmızı mum + ardından güçlü yükseliş = order block
                is_red = bar['close'] < bar['open']
                strong_up = (next_bar['close'] > next_bar['open'] and
                             next_bar['close'] > bar['high'])
                if is_red and strong_up:
                    result.append({
                        'low': bar['low'],
                        'high': bar['high'],
                        'mid': (bar['low'] + bar['high']) / 2
                    })
            if not result:
                return False, None
            # En güncel order block
            ob = result[-1]
            current = df.iloc[-1]['close']
            # Fiyat order block bölgesinde mi? (içinde veya hemen üstünde)
            in_zone = ob['low'] * 0.99 <= current <= ob['high'] * 1.02
            return in_zone, ob
        except:
            return False, None

    @staticmethod
    def detect_fair_value_gap(df):
        """
        Fair Value Gap (FVG): Üç bar arasında kapanmamış fiyat boşluğu.
        Kurumsal işlemler bu boşluğu doldurmaya çalışır.
        Bullish FVG: bar[i].high < bar[i+2].low
        """
        try:
            fvgs = []
            for i in range(-15, -2):
                bar1 = df.iloc[i]
                bar3 = df.iloc[i + 2]
                # Bullish FVG: alt bar tepesi < üst bar dibi
                if bar1['high'] < bar3['low']:
                    gap_size = (bar3['low'] - bar1['high']) / (bar1['high'] + 1e-9) * 100
                    fvgs.append({'top': bar3['low'], 'bottom': bar1['high'],
                                 'size_pct': gap_size})
            if not fvgs:
                return False, []
            current = df.iloc[-1]['close']
            # Aktif (henüz doldurulmamış) FVG'ler
            active = [f for f in fvgs if f['bottom'] <= current <= f['top'] * 1.01]
            return len(active) > 0, active
        except:
            return False, []

    @staticmethod
    def detect_liquidity_sweep(df):
        """
        Liquidity Sweep: Önemli destek/direnç altına kısa dalış → hızlı toparlanma.
        Kurumlar stop emirlerini tetikleyerek ucuza alım yapıyor demektir.
        Bu sinyal sonrası yükseliş olasılığı çok yüksektir.
        """
        try:
            lows = df['low'].values
            closes = df['close'].values
            highs = df['high'].values
            # Son 30 günlük önemli dip
            key_low = lows[-31:-3].min()
            # Son 3 bar içinde bu dibin altına indi ama toparlandı mı?
            for i in [-3, -2, -1]:
                if lows[i] < key_low * 0.995 and closes[i] > key_low:
                    # Toparlanma gücü
                    recovery = (closes[i] - lows[i]) / (highs[i] - lows[i] + 1e-9)
                    return True, round(recovery, 2)
            return False, 0.0
        except:
            return False, 0.0

    @classmethod
    def analyze(cls, df):
        """
        SMC tam analizi. 0-10 puan + sinyal listesi.
        BOS=3p, CHoCH=2p, OrderBlock=2p, FVG=2p, LiqSweep=3p
        """
        try:
            df = cls._prep(df)
            if len(df) < 35:
                return 0, []
            signals, score = [], 0

            bos_found, bos_str = cls.detect_bos(df)
            choch_found        = cls.detect_choch(df)
            ob_found, ob_data  = cls.detect_order_block(df)
            fvg_found, fvgs    = cls.detect_fair_value_gap(df)
            liq_found, liq_str = cls.detect_liquidity_sweep(df)

            if bos_found:
                signals.append(f"BOS+{bos_str:.1f}%")
                score += 3
            if choch_found:
                signals.append("CHoCH")
                score += 2
            if ob_found:
                signals.append("OrderBlock")
                score += 2
            if fvg_found:
                signals.append(f"FVG({len(fvgs)})")
                score += 2
            if liq_found:
                signals.append(f"LiqSweep({liq_str:.0%})")
                score += 3

            return min(10, score), signals
        except:
            return 0, []


# =============================================================================
# 14d. MANİPÜLASYON DEDEKTÖRÜ (v6.0 YENİ) — HARD FILTER
#      Pump & Dump | Stop Hunt Tuzağı | İnce Float Manipülasyonu
#      Bu modülden geçemeyen hisseler analizden tamamen çıkarılır.
# =============================================================================

class ManipulationDetector:
    """
    Zararın en büyük kaynağı: manipüle edilmiş hisselere girmek.
    Bu modül bunu tespit eder ve hard filter olarak çalışır.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def detect_pump_and_dump(df):
        """
        Pump & Dump tespiti:
        - Son 5 günde olağandışı fiyat artışı (>%25) + yüksek hacim
        - Ardından hacim düşüşü (büyük oyuncu çıkıyor)
        Risk: Bu düzende overnight al = zirvede kalmak demektir.
        """
        try:
            close_5ago = df['close'].iloc[-6]
            close_now  = df['close'].iloc[-1]
            gain_5d    = (close_now - close_5ago) / (close_5ago + 1e-9) * 100
            vol_mean   = df['volume'].rolling(20).mean().iloc[-1]
            vol_peak   = df['volume'].iloc[-5:-1].max()
            vol_now    = df['volume'].iloc[-1]
            # 5 günde %25+ artış + geçmişte hacim patlaması + şimdi hacim düşüyor
            if gain_5d > 25 and vol_peak > vol_mean * 3 and vol_now < vol_mean * 1.2:
                return True, f"PD:{gain_5d:.0f}%"
            return False, ""
        except:
            return False, ""

    @staticmethod
    def detect_stop_hunt_trap(df):
        """
        Stop Hunt Tuzağı (Bear Trap):
        - Önemli desteğin altına sapma + gün içinde toparlanamama
        - Bu, kurumların perakende yatırımcının stoplarını tetiklediği tuzaktır.
        Fark: Liquidity Sweep'ten farklı olarak burada toparlanma yok.
        """
        try:
            recent = df.tail(5)
            lows_before = df['low'].iloc[-20:-5]
            key_support  = lows_before.min()
            # Son 5 bardan herhangi biri desteğin altına sapıp düşük kapandı mı?
            for _, bar in recent.iterrows():
                if bar['low'] < key_support * 0.99:
                    close_ratio = (bar['close'] - bar['low']) / (bar['high'] - bar['low'] + 1e-9)
                    if close_ratio < 0.35:  # Dipten toparlanamadı = tuzak
                        return True, "StopHunt"
            return False, ""
        except:
            return False, ""

    @staticmethod
    def detect_abnormal_spread(df):
        """
        Anormal spread tespiti: Güvenilmez fiyat oluşumu.
        High-Low aralığının son 20 güne göre 4x+ büyük olması = manipülatif bar.
        """
        try:
            spreads = (df['high'] - df['low'])
            avg_spread = spreads.rolling(20).mean().iloc[-1]
            last_spread = spreads.iloc[-1]
            ratio = last_spread / (avg_spread + 1e-9)
            return ratio > 4.0, round(ratio, 1)
        except:
            return False, 0.0

    @staticmethod
    def detect_low_liquidity(df):
        """
        Düşük likidite tespiti: İnce float, yüksek spread riski.
        Günlük işlem hacmi çok düşükse overnight pozisyonu kapatmak zorlaşır.
        """
        try:
            avg_vol   = df['volume'].rolling(20).mean().iloc[-1]
            avg_price = df['close'].rolling(20).mean().iloc[-1]
            daily_tl  = avg_vol * avg_price   # Günlük ortalama TL hacmi
            # 1 milyon TL altı hacim = likidite riski
            score = min(1.0, daily_tl / 5_000_000)
            return daily_tl < 1_000_000, round(score, 2)
        except:
            return False, 1.0

    @classmethod
    def check(cls, df):
        """
        Tüm manipülasyon kontrollerini çalıştırır.
        Döndürür: (is_manipulated: bool, reason: str, liquidity_score: float)
        """
        try:
            df = cls._prep(df)
            reasons = []
            is_manip = False

            pump, pump_lbl   = cls.detect_pump_and_dump(df)
            hunt, hunt_lbl   = cls.detect_stop_hunt_trap(df)
            spread, sp_ratio = cls.detect_abnormal_spread(df)
            low_liq, liq_sc  = cls.detect_low_liquidity(df)

            if pump:
                is_manip = True
                reasons.append(pump_lbl)
            if hunt:
                is_manip = True
                reasons.append(hunt_lbl)
            if spread:
                reasons.append(f"AbnSpread({sp_ratio:.1f}x)")
                # Spread tek başına hard filter değil, ama pump veya hunt ile birleşirse olur
                if pump or hunt:
                    is_manip = True

            reason_str = ",".join(reasons) if reasons else "Temiz"
            return is_manip, reason_str, liq_sc
        except:
            return False, "Kontrol Hatası", 1.0


# =============================================================================
# 14e. BACKTEST VALIDATOR (v6.0 YENİ)
#      Son 60 günde bu hissenin benzer sinyal setuplarındaki gerçek başarı oranı
# =============================================================================

class BacktestValidator:
    """
    Gerçek geçmiş performans ölçer — genel istatistik değil, bu hisseye özel.
    Prensip: Geçmişte aynı koşullar altında ne kadar başarılıydı?
    """

    @staticmethod
    def _get_overnight_signal_days(df, lookback=90):
        """
        Geçmişte 'overnight al' sinyali veren günleri tespit eder.
        Basitleştirilmiş sinyal: RSI 50-70 + kapanış gücü > 0.5 + hacim spike
        """
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            rsi     = ta.rsi(df2['close'], 14)
            vol_ma  = df2['volume'].rolling(20).mean()
            day_rng = df2['high'] - df2['low']
            cs      = (df2['close'] - df2['low']) / (day_rng + 1e-9)

            signal_days = []
            data = df2.tail(lookback + 5)
            for i in range(10, len(data) - 2):
                rsi_ok  = 50 <= rsi.iloc[-(lookback+5)+i] <= 72
                cs_ok   = cs.iloc[-(lookback+5)+i] >= 0.50
                vol_ok  = data['volume'].iloc[i] > vol_ma.iloc[-(lookback+5)+i] * 1.2
                if rsi_ok and cs_ok and vol_ok:
                    signal_days.append(i)
            return signal_days, data
        except:
            return [], df.tail(lookback)

    @classmethod
    def validate(cls, df, lookback=None):
        """
        Son N günde overnight sinyali verilen günlerin ertesi açılışta sonuçlarını ölçer.
        Döndürür: {win_rate, avg_return, max_drawdown, sharpe_proxy, sample_n}
        """
        if lookback is None:
            lookback = CFG["BACKTEST_LOOKBACK"]
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            signal_days, data = cls._get_overnight_signal_days(df2, lookback)

            if len(signal_days) < 5:
                return {
                    'win_rate': 0.50, 'avg_return': 0.0,
                    'max_loss': 0.0,  'sharpe_proxy': 0.0,
                    'sample_n': 0,    'avg_win': 0.0, 'avg_loss': 0.0,
                    'label': "Yetersiz Örnek"
                }

            returns = []
            for idx in signal_days:
                if idx + 1 >= len(data):
                    continue
                entry_close = data['close'].iloc[idx]
                next_open   = data['open'].iloc[idx + 1]
                ret = (next_open - entry_close) / (entry_close + 1e-9) * 100
                returns.append(ret)

            if not returns:
                return {'win_rate': 0.50, 'avg_return': 0.0,
                        'max_loss': 0.0, 'sharpe_proxy': 0.0,
                        'sample_n': 0, 'avg_win': 0.0, 'avg_loss': 0.0,
                        'label': "Hesap Hatası"}

            returns     = np.array(returns)
            # ── v7.3 REALISM: Kazanç artık İŞLEM MALİYETİ SONRASI ölçülür ──────
            # Giriş kapanışta + çıkış ertesi açılışta = gidiş-dönüş maliyeti var.
            cost = CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25)
            net_returns = returns - cost
            win_rate    = float((net_returns > 0.0).sum() / len(net_returns))
            avg_return  = float(net_returns.mean())
            max_loss    = float(net_returns.min())
            std_ret     = float(net_returns.std()) if len(net_returns) > 1 else 1.0
            sharpe      = avg_return / (std_ret + 1e-9)
            n           = len(net_returns)

            # v7.3: Kelly için ayrı ayrı ortalama kazanç / kayıp büyüklükleri
            wins  = net_returns[net_returns > 0]
            losses = net_returns[net_returns <= 0]
            avg_win  = float(wins.mean()) if len(wins) > 0 else 0.0
            avg_loss = float(losses.mean()) if len(losses) > 0 else -0.5

            # Puan etiketi (maliyet sonrası gerçek başarı)
            if win_rate >= 0.60 and avg_return >= 0.15:
                label = "🏆 ÇOK İYİ GEÇMİŞ (net)"
            elif win_rate >= 0.52 and avg_return >= 0.05:
                label = "✅ İYİ GEÇMİŞ (net)"
            elif win_rate >= 0.45:
                label = "⚖️ ORTA GEÇMİŞ (net)"
            else:
                label = "⚠️ ZAYIF GEÇMİŞ (net)"

            return {
                'win_rate':    round(win_rate, 3),
                'avg_return':  round(avg_return, 3),
                'max_loss':    round(max_loss, 3),
                'sharpe_proxy': round(sharpe, 3),
                'sample_n':    n,
                'avg_win':     round(avg_win, 3),    # v7.3: Kelly için
                'avg_loss':    round(avg_loss, 3),   # v7.3: Kelly için
                'label':       label,
            }
        except:
            return {'win_rate': 0.50, 'avg_return': 0.0,
                    'max_loss': 0.0, 'sharpe_proxy': 0.0,
                    'sample_n': 0, 'avg_win': 0.0, 'avg_loss': 0.0, 'label': "Hata"}


# =============================================================================
# 14f. MARKET MICROSTRUCTURE ANALYZER (v6.0 YENİ)
#      VWAP Sapması | Alım/Satım Baskısı | Fiyat Verimliliği
#      "Piyasanın iç yapısını" anlamak = kurumsalı takip etmek
# =============================================================================

class MicrostructureAnalyzer:
    """
    Piyasa mikroyapı analizi: fiyat oluşumunun kalitesini ölçer.
    Yüksek kaliteli fiyat oluşumu = sürdürülebilir hareket demektir.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def get_vwap_deviation(df, period=20):
        """
        VWAP'tan sapma analizi.
        Fiyat VWAP'ın çok üstündeyse → aşırı alınmış, overnight riski artar.
        Fiyat VWAP'a yakınsa veya hafif üstündeyse → ideal giriş.
        """
        try:
            typical  = (df['high'] + df['low'] + df['close']) / 3
            vwap_vol = (typical * df['volume']).rolling(period).sum()
            vol_sum  = df['volume'].rolling(period).sum()
            vwap     = vwap_vol / (vol_sum + 1e-9)
            dev_pct  = (df['close'].iloc[-1] - vwap.iloc[-1]) / (vwap.iloc[-1] + 1e-9) * 100
            # Değerlendirme
            if -1.0 <= dev_pct <= 2.5:
                label = "İdeal(VWAP yakın)"
            elif dev_pct > 5.0:
                label = "⚠️ Aşırı Uzak(risk)"
            elif dev_pct < -3.0:
                label = "VWAP altı"
            else:
                label = "VWAP üstü"
            return round(dev_pct, 2), label
        except:
            return 0.0, "Hesaplanamadı"

    @staticmethod
    def get_buying_pressure(df, period=14):
        """
        Alım Baskısı Oranı: Yükseliş günlerindeki toplam hacim / tüm hacim.
        >0.6 → alıcılar kontrolde; <0.4 → satıcılar baskın.
        """
        try:
            recent = df.tail(period)
            up_days   = recent[recent['close'] >= recent['open']]
            total_vol = recent['volume'].sum()
            up_vol    = up_days['volume'].sum()
            ratio     = float(up_vol / (total_vol + 1e-9))
            return round(ratio, 3)
        except:
            return 0.5

    @staticmethod
    def get_price_efficiency(df, period=10):
        """
        Fiyat Verimliliği (Price Efficiency Ratio):
        Net fiyat değişimi / toplam yol uzunluğu.
        1.0 → tamamen verimli (tek yönlü), 0.0 → kaotik (gürültü).
        0.5+ = iyi trend varlığı.
        """
        try:
            prices   = df['close'].values[-period-1:]
            net_move = abs(prices[-1] - prices[0])
            total_path = sum(abs(prices[i] - prices[i-1]) for i in range(1, len(prices)))
            ratio = net_move / (total_path + 1e-9)
            return round(ratio, 3)
        except:
            return 0.5

    @staticmethod
    def get_volume_delta_proxy(df, period=5):
        """
        Hacim Delta Proxy (gerçek tick verisi olmadan):
        Kapanış günlük aralığın üst yarısındaysa → alım hacmi,
        Alt yarısındaysa → satım hacmi olarak tahmin edilir.
        Delta > 0 → net alıcı baskısı.
        """
        try:
            recent = df.tail(period)
            buy_vol = 0.0
            sell_vol = 0.0
            for _, bar in recent.iterrows():
                rng = bar['high'] - bar['low']
                if rng < 1e-9:
                    continue
                buy_frac  = (bar['close'] - bar['low']) / rng
                sell_frac = 1 - buy_frac
                buy_vol  += bar['volume'] * buy_frac
                sell_vol += bar['volume'] * sell_frac
            total = buy_vol + sell_vol
            delta = (buy_vol - sell_vol) / (total + 1e-9)
            return round(delta, 3)  # +1=tam alım, -1=tam satım
        except:
            return 0.0

    @classmethod
    def analyze(cls, df):
        """
        Mikroyapı tam analizi. 0-10 puan + özet sözlük.
        """
        try:
            df = cls._prep(df)
            if len(df) < 25:
                return 0, {}

            vwap_dev, vwap_label = cls.get_vwap_deviation(df)
            buy_pressure         = cls.get_buying_pressure(df)
            price_eff            = cls.get_price_efficiency(df)
            vol_delta            = cls.get_volume_delta_proxy(df)

            score = 0
            # VWAP puanı (0-3)
            if -1.0 <= vwap_dev <= 2.5:  score += 3
            elif vwap_dev <= 4.0:         score += 1
            else:                         score -= 1  # Çok uzak = risk
            # Alım baskısı (0-3)
            if buy_pressure >= 0.65:      score += 3
            elif buy_pressure >= 0.55:    score += 2
            elif buy_pressure >= 0.45:    score += 1
            # Fiyat verimliliği (0-2)
            if price_eff >= 0.55:         score += 2
            elif price_eff >= 0.40:       score += 1
            # Hacim delta (0-2)
            if vol_delta >= 0.25:         score += 2
            elif vol_delta >= 0.10:       score += 1

            score = max(0, min(10, score))

            return score, {
                'vwap_dev': vwap_dev,
                'vwap_label': vwap_label,
                'buy_pressure': buy_pressure,
                'price_eff': price_eff,
                'vol_delta': vol_delta,
            }
        except:
            return 0, {}


# =============================================================================
# 14g. KELLY KRİTERİ + VAR ENGINE (v6.0 YENİ)
#      Optimal Pozisyon Büyüklüğü | Overnight Value at Risk
#      "Ne kadar almalıyım?" sorusunun matematiksel cevabı
# =============================================================================

class KellyVaREngine:
    """
    Profesyonel pozisyon yönetimi:
    1. Kelly Criterion → teorik optimal pozisyon büyüklüğü
    2. Fractional Kelly → muhafazakâr uygulama (Kelly/4)
    3. Overnight VaR → gece tutmanın maksimum beklenen kaybı
    4. Portföy ısısı → toplam risk maruziyeti kontrolü
    """

    @staticmethod
    def kelly_criterion(win_rate, avg_win_pct, avg_loss_pct):
        """
        Kelly Formula: f* = (bp - q) / b
        b = kazanma/kaybetme oranı, p = kazanma oranı, q = kaybetme oranı
        """
        try:
            if avg_loss_pct == 0 or avg_win_pct == 0:
                return 0.0
            b = abs(avg_win_pct / avg_loss_pct)
            p = win_rate
            q = 1 - win_rate
            kelly_f = (b * p - q) / b
            # Fractional Kelly (güvenlik marjı)
            frac_kelly = max(0.0, kelly_f * CFG["KELLY_FRACTION"])
            return round(min(frac_kelly, CFG["MAX_POSITION_PCT"]), 4)
        except:
            return 0.02  # Varsayılan: %2

    @staticmethod
    def calculate_overnight_var(df, confidence=0.95, lookback=120):
        """
        Historical VaR: Son N günde overnight gap dağılımından %95 güven aralığı.
        Örnek: VaR = %2.3 → en kötü %5 senaryoda %2.3 kayıp bekleniyor.
        """
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            overnight_gaps = (df2['open'] - df2['close'].shift(1)) / df2['close'].shift(1) * 100
            gaps = overnight_gaps.dropna().tail(lookback)
            if len(gaps) < 20:
                return 3.0, 5.0  # v7.3 FIX: eskiden skalar döndürüyordu → unpack hatası → tüm hisseler yanlış veto ediliyordu
            # Negatif VaR (kayıp tarafı)
            var = float(np.percentile(gaps, (1 - confidence) * 100))
            cvar = float(gaps[gaps <= var].mean())  # Conditional VaR (Expected Shortfall)
            return round(abs(var), 2), round(abs(cvar), 2)
        except:
            return 3.0, 5.0  # v7.3 FIX: her durumda tuple dönmeli

    @staticmethod
    def calculate_position_size(portfolio_size, kelly_pct, close_price,
                                 var_pct, atr_stop_dist):
        """
        Final pozisyon büyüklüğü = min(Kelly, VaR bazlı limit, ATR bazlı limit)
        En muhafazakâr olan seçilir → zarar minimize edilir.
        """
        try:
            # Kelly bazlı
            kelly_tl    = portfolio_size * kelly_pct

            # VaR bazlı: max kayıp = portföyün %MAX_PORTFOLIO_HEAT'i
            max_loss_tl = portfolio_size * CFG["MAX_PORTFOLIO_HEAT"]
            if var_pct > 0:
                var_based_tl = max_loss_tl / (var_pct / 100)
            else:
                var_based_tl = kelly_tl

            # ATR bazlı: stop_dist = ATR * çarpan
            if atr_stop_dist and atr_stop_dist > 0:
                atr_based_tl = max_loss_tl / (atr_stop_dist / close_price)
            else:
                atr_based_tl = kelly_tl

            # En güvenli olanı seç
            final_tl  = min(kelly_tl, var_based_tl, atr_based_tl,
                            portfolio_size * CFG["MAX_POSITION_PCT"])
            final_tl  = max(final_tl, 0)
            lot_count = int(final_tl / (close_price + 1e-9))
            pct_of_pf = round(final_tl / (portfolio_size + 1e-9) * 100, 1)

            return {
                'tl':       round(final_tl, 0),
                'lot':      lot_count,
                'pct':      pct_of_pf,
            }
        except:
            return {'tl': 0, 'lot': 0, 'pct': 0}

    @classmethod
    def analyze(cls, df, close_price, bt_result, stop_price):
        """
        Kelly + VaR tam analizi.
        """
        try:
            win_rate   = bt_result.get('win_rate', 0.50)
            avg_ret    = bt_result.get('avg_return', 0.0)
            # v7.3: Kelly artık gerçek ortalama kazanç/kayıp büyüklüklerini kullanır
            # (eskiden avg_return tek günlük ortalamaydı → Kelly yanlış büyüklükteydi)
            avg_win    = bt_result.get('avg_win') or max(avg_ret, 0.1)
            avg_loss   = abs(bt_result.get('avg_loss') or max(abs(bt_result.get('max_loss', -2.0)), 0.5))

            kelly_pct  = cls.kelly_criterion(win_rate, avg_win, avg_loss)
            var95, cvar = cls.calculate_overnight_var(df)

            atr_stop_dist = abs(close_price - stop_price) if stop_price and stop_price > 0 else None

            pos = cls.calculate_position_size(
                CFG["PORTFOLIO_SIZE"], kelly_pct, close_price, var95, atr_stop_dist
            )

            return {
                'kelly_pct':   round(kelly_pct * 100, 1),
                'var95':       var95,
                'cvar':        cvar,
                'pos_tl':      pos['tl'],
                'pos_lot':     pos['lot'],
                'pos_pct':     pos['pct'],
                'var_alarm':   var95 > CFG["MAX_OVERNIGHT_VAR_PCT"],
            }
        except:
            return {
                'kelly_pct': 0, 'var95': 99, 'cvar': 99,
                'pos_tl': 0, 'pos_lot': 0, 'pos_pct': 0,
                'var_alarm': True,
            }


# =============================================================================
# 14h. DİNAMİK EXIT ENGINE (v6.0 YENİ)
#      TP1/TP2/TP3 Kademeleme | Chandelier Trailing Stop
#      Zaman Bazlı Çıkış | Açılış Boşluğu Çıkış Planı
# =============================================================================

class DynamicExitEngine:
    """
    Profesyonel çıkış stratejisi: giriş kadar önemlidir.
    Kâr kilitlemek için kademeli çıkış + dinamik trailing stop.
    """

    @staticmethod
    def calculate_take_profits(entry_price, atr_value):
        """
        3 kademeli kâr hedefi (ATR bazlı).
        TP1: erken kâr kilitleme (lot'un %40'ı)
        TP2: ana hedef (lot'un %40'ı)
        TP3: uzun koşu (lot'un %20'si)
        """
        try:
            tp1 = round(entry_price + CFG["TP1_ATR_MULT"] * atr_value, 2)
            tp2 = round(entry_price + CFG["TP2_ATR_MULT"] * atr_value, 2)
            tp3 = round(entry_price + CFG["TP3_ATR_MULT"] * atr_value, 2)
            return tp1, tp2, tp3
        except:
            return None, None, None

    @staticmethod
    def chandelier_exit(df):
        """
        Chandelier Exit: En yüksek kapanıştan ATR × çarpan kadar aşağısı.
        Trend dönerken geç kalmadan çıkış sağlar.
        Overnight için: açılıştan sonra trailing stop olarak kullanılır.
        """
        try:
            period = CFG["CHANDELIER_PERIOD"]
            mult   = CFG["CHANDELIER_MULT"]
            atr    = ta.atr(df['high'], df['low'], df['close'], period)
            highest_close = df['close'].rolling(period).max()
            chandelier_stop = highest_close - mult * atr
            return round(float(chandelier_stop.iloc[-1]), 2)
        except:
            return None

    @staticmethod
    def overnight_exit_plan(entry_price, tp1, tp2, stop, atr_value):
        """
        Overnight işlem için detaylı çıkış planı oluşturur.
        Sabah açılışta ne yapılacağını adım adım açıklar.
        """
        try:
            gap_up_strong   = round(entry_price * 1.015, 2)   # %1.5+ boşluklu açılış
            gap_up_moderate = round(entry_price * 1.005, 2)   # %0.5-1.5 boşluklu
            gap_flat        = round(entry_price * 0.998, 2)   # Düz veya hafif negatif
            plan = {
                'güçlü_gap_up':    f"≥{gap_up_strong:.2f} → TP1'de %40 sat, geri kalan için TP2 bekle",
                'orta_gap_up':     f"{gap_up_moderate:.2f}-{gap_up_strong:.2f} → Bekle, trail stop koy",
                'düz_açılış':      f"<{gap_up_moderate:.2f} → Piyasa açılışından 5dk bekle, trende göre karar",
                'negatif_açılış':  f"<{gap_flat:.2f} → Anında kapat, daha fazla kayba izin verme",
            }
            return plan
        except:
            return {}

    @classmethod
    def analyze(cls, df, entry_price, stop_price):
        """
        Tam exit analizi: TP'ler, Chandelier stop, açılış planı.
        """
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            atr = float(ta.atr(df2['high'], df2['low'], df2['close'], 14).iloc[-1])

            tp1, tp2, tp3   = cls.calculate_take_profits(entry_price, atr)
            chandelier      = cls.chandelier_exit(df2)
            exit_plan       = cls.overnight_exit_plan(entry_price, tp1, tp2, stop_price, atr)

            # Efektif stop: Chandelier vs ATR stop → daha yukarıda olan (daha az kayıp)
            if chandelier and stop_price:
                eff_stop = max(chandelier, stop_price)
            else:
                eff_stop = stop_price or chandelier

            return {
                'tp1':          tp1,
                'tp2':          tp2,
                'tp3':          tp3,
                'chandelier':   chandelier,
                'eff_stop':     eff_stop,
                'atr':          round(atr, 2),
                'exit_plan':    exit_plan,
            }
        except:
            return {
                'tp1': None, 'tp2': None, 'tp3': None,
                'chandelier': None, 'eff_stop': stop_price,
                'atr': 0, 'exit_plan': {},
            }



# =============================================================================
# 14i. ELLIOTT WAVE ENGINE (v7.0 YENİ)
#      Dalga konumu tespiti: 3. dalga = maksimum güç, 5. dalga = dikkat
#      Düzeltici dalga başlangıcı = kaçın
# =============================================================================

class ElliottWaveEngine:
    """
    Elliott Wave Teorisi — fiyat hareketlerinin dalga yapısı.
    Overnight için kritik: W3 en güçlü al sinyali, W5 tükenme yakın,
    ABC düzeltme başındaysa overnight riski çok yüksek.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def _find_swing_points(df, window=5):
        """Swing high ve swing low noktalarını tespit eder."""
        closes = df['close'].values
        highs  = df['high'].values
        lows   = df['low'].values
        swings = []
        for i in range(window, len(closes) - window):
            local_high = all(highs[i] >= highs[i-j] and highs[i] >= highs[i+j]
                             for j in range(1, window+1))
            local_low  = all(lows[i]  <= lows[i-j]  and lows[i]  <= lows[i+j]
                             for j in range(1, window+1))
            if local_high:
                swings.append(('H', i, highs[i]))
            elif local_low:
                swings.append(('L', i, lows[i]))
        return swings

    @classmethod
    def _measure_waves(cls, swings):
        """Birbirini takip eden swing noktalarından dalga boylarını ölçer."""
        waves = []
        for i in range(1, len(swings)):
            typ, idx, price = swings[i]
            prev_price = swings[i-1][2]
            wave_pct   = (price - prev_price) / (abs(prev_price) + 1e-9) * 100
            waves.append({'type': typ, 'idx': idx, 'price': price, 'pct': wave_pct})
        return waves

    @classmethod
    def detect_wave_position(cls, df):
        """
        Mevcut fiyatın dalga konumunu tahmin eder.
        Döndürür: (wave_label, score, description)
        """
        try:
            df = cls._prep(df)
            if len(df) < 50:
                return 'Unknown', 5, 'Yetersiz veri'

            swings = cls._find_swing_points(df, window=4)
            if len(swings) < 6:
                return 'Unknown', 5, 'Swing noktası yetersiz'

            waves = cls._measure_waves(swings[-8:])
            if not waves:
                return 'Unknown', 5, 'Dalga ölçülemedi'

            # Son 5 dalganın yönleri ve büyüklükleri
            recent = waves[-5:] if len(waves) >= 5 else waves
            dirs   = [1 if w['pct'] > 0 else -1 for w in recent]
            mags   = [abs(w['pct']) for w in recent]

            # İmpulse dalga tespiti: 3 yukarı 2 aşağı dönüşümlü (bull impulse)
            if len(dirs) >= 5:
                is_impulse = (dirs[-5] > 0 and dirs[-4] < 0 and
                              dirs[-3] > 0 and dirs[-2] < 0 and dirs[-1] > 0)
                # W3 > W1 kontrolü (Elliott kuralı)
                w1_mag = mags[-5] if len(mags) >= 5 else 0
                w3_mag = mags[-3] if len(mags) >= 3 else 0
                w5_mag = mags[-1] if len(mags) >= 1 else 0

                if is_impulse and w3_mag > w1_mag:
                    # Son yukarı dalganın büyüklüğüne göre W3 mi W5 mi?
                    if w5_mag < w3_mag * 0.85 and dirs[-1] > 0:
                        return 'W5_Tired', 4, 'W5 (tükenme olabilir — dikkat)'
                    elif dirs[-1] > 0 and w3_mag == max(mags):
                        return 'W3_Strong', 10, 'W3 çekirdeğinde — en güçlü giriş!'

            # ABC düzeltici dalgası tespiti
            if len(dirs) >= 3:
                is_abc = (dirs[-3] < 0 and dirs[-2] > 0 and dirs[-1] < 0)
                if is_abc:
                    return 'ABC_Correction', 2, 'ABC düzeltme içinde — kaçın'

                # Potansiyel W3 başlangıcı: W1 bitti, W2 düzeltme bitti
                potential_w3 = (dirs[-3] > 0 and dirs[-2] < 0 and dirs[-1] > 0
                                and mags[-2] < mags[-3] * 0.65)
                if potential_w3:
                    return 'W3_Start', 9, 'Potansiyel W3 başlangıcı — çok iyi giriş'

            # Genel yükseliş trendi
            up_count = sum(1 for d in dirs if d > 0)
            if up_count >= 3:
                return 'Bullish_Impulse', 7, 'Genel yükseliş dalgası'

            return 'Neutral', 5, 'Belirsiz dalga yapısı'
        except:
            return 'Unknown', 5, 'Hesaplama hatası'

    @classmethod
    def analyze(cls, df):
        """
        Elliott Wave analizi.
        0-10 puan + etiket. W3=10, W3_Start=9, Bullish=7, Unknown=5, W5=4, ABC=2
        """
        try:
            label, score, desc = cls.detect_wave_position(df)
            return score, label, desc
        except:
            return 5, 'Unknown', 'Hata'


# =============================================================================
# 14j. MARKET PROFILE (TPO) ENGINE (v7.0 YENİ)
#      Point of Control | Value Area High/Low | Naked POC Mıknatısları
#      "Piyasanın en fazla zaman harcadığı fiyat = gerçek değer"
# =============================================================================

class MarketProfileEngine:
    """
    Market Profile (Time-Price Opportunity):
    Belirli bir fiyat seviyesinde ne kadar zaman (bar sayısı) geçirildi?
    POC = en fazla zaman geçirilen fiyat → en güçlü destek/direnç.
    Naked POC = daha önce hiç test edilmemiş POC → güçlü mıknatıs.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def build_profile(df, lookback=30, bins=40):
        """
        Son N bar için fiyat dağılımı (histogram) oluşturur.
        Hacimle ağırlıklandırılmış versiyon (VWAP-profile yaklaşımı).
        """
        try:
            recent = df.tail(lookback)
            prices = []
            for _, bar in recent.iterrows():
                # Her bar için high-low arasını bin'e böl, hacimle ağırlıklandır
                step = (bar['high'] - bar['low']) / max(bins // lookback, 1)
                if step < 1e-9:
                    prices.append((bar['close'], bar['volume']))
                    continue
                p = bar['low']
                while p <= bar['high']:
                    prices.append((round(p, 2), bar['volume'] / max(bins // lookback, 1)))
                    p += step

            if not prices:
                return None, None, None, None

            price_arr = np.array([p[0] for p in prices])
            vol_arr   = np.array([p[1] for p in prices])

            # Histogram
            min_p, max_p = price_arr.min(), price_arr.max()
            if min_p == max_p:
                return min_p, min_p, min_p, min_p

            bin_edges  = np.linspace(min_p, max_p, bins + 1)
            bin_vols   = np.zeros(bins)
            for i in range(len(price_arr)):
                idx = min(int((price_arr[i] - min_p) / (max_p - min_p + 1e-9) * bins), bins - 1)
                bin_vols[idx] += vol_arr[i]

            poc_idx    = int(np.argmax(bin_vols))
            poc_price  = (bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2

            # Value Area: POC'un etrafında %70 hacim (%70 kural)
            total_vol  = bin_vols.sum()
            target_vol = total_vol * 0.70
            cumvol     = 0
            va_low_idx = poc_idx
            va_high_idx= poc_idx
            while cumvol < target_vol:
                cumvol += bin_vols[va_low_idx]
                if cumvol >= target_vol:
                    break
                expand_low  = (va_low_idx - 1) >= 0
                expand_high = (va_high_idx + 1) < bins
                if expand_low and expand_high:
                    if bin_vols[va_low_idx - 1] >= bin_vols[va_high_idx + 1]:
                        va_low_idx  -= 1
                        cumvol += bin_vols[va_low_idx]
                    else:
                        va_high_idx += 1
                        cumvol += bin_vols[va_high_idx]
                elif expand_low:
                    va_low_idx -= 1
                    cumvol += bin_vols[va_low_idx]
                elif expand_high:
                    va_high_idx += 1
                    cumvol += bin_vols[va_high_idx]
                else:
                    break

            vah = (bin_edges[va_high_idx] + bin_edges[min(va_high_idx + 1, bins)]) / 2
            val = (bin_edges[va_low_idx]  + bin_edges[va_low_idx + 1]) / 2

            return round(poc_price, 2), round(vah, 2), round(val, 2), round(min_p, 2)
        except:
            return None, None, None, None

    @classmethod
    def analyze(cls, df, lookback=30):
        """
        Market Profile analizi.
        0-10 puan: Fiyat POC üstündeyse + VAL'ın üstündeyse + VAH yakınındaysa puan.
        """
        try:
            df = cls._prep(df)
            if len(df) < lookback + 5:
                return 0, {}

            poc, vah, val, day_low = cls.build_profile(df, lookback)
            if poc is None:
                return 0, {}

            current = df['close'].iloc[-1]
            score   = 0
            signals = []

            # POC'un üstündeyse güçlü (değer bölgesinde kabul görüyor)
            if current > poc:
                score += 4
                signals.append(f"POC_üstü({poc:.2f})")

            # VAL'ın üstündeyse (value area içinde)
            if current >= val:
                score += 2
                signals.append("VA_içi")

            # VAH kırılmaya çok yakınsa potansiyel breakout
            if 0.995 * vah <= current <= 1.03 * vah:
                score += 2
                signals.append(f"VAH_yakın({vah:.2f})")

            # POC'a çok yakınsa (±%0.5) → destek/direnç testi
            poc_dist_pct = abs(current - poc) / (poc + 1e-9) * 100
            if poc_dist_pct <= 0.5:
                score += 2
                signals.append(f"POC_testi")

            score = min(10, score)
            return score, {
                'poc': poc, 'vah': vah, 'val': val,
                'current': current,
                'vs_poc': round((current - poc) / (poc + 1e-9) * 100, 2),
                'signals': signals
            }
        except:
            return 0, {}


# =============================================================================
# 14k. MULTI-INDICATOR DIVERGENCE ENGINE (v7.0 YENİ)
#      RSI | MACD | OBV | CMF | CCI çoklu diverjans
#      Kaç gösterge aynı anda diverjans veriyorsa o kadar güvenilir
# =============================================================================

class DivergenceEngine:
    """
    Diverjans: Fiyat yeni dip yaparken indikatör yapmıyorsa → bullish divergence.
    Çok sayıda göstergede aynı anda oluşuyorsa → çok güvenilir dip sinyali.
    Bu sinyal overnight için özellikle güçlüdür.
    """

    @staticmethod
    def _prep(df):
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df

    @staticmethod
    def _bullish_div(price_series, indicator_series, lookback=20):
        """
        Son lookback bar içinde: fiyat daha düşük dip ama indikatör daha yüksek dip.
        Bu klasik bullish hidden divergence.
        """
        try:
            p = price_series.values[-lookback:]
            i = indicator_series.values[-lookback:]
            if len(p) < 10 or len(i) < 10:
                return False

            # Son dip vs önceki dip karşılaştırması
            recent_p_min_idx = np.argmin(p[-10:]) + len(p) - 10
            prev_p_min_idx   = np.argmin(p[:-10])

            if p[recent_p_min_idx] < p[prev_p_min_idx]:  # Fiyat daha düşük dip
                # İndikatör daha yüksek dip mi?
                if i[recent_p_min_idx] > i[prev_p_min_idx] * 0.98:
                    return True
            return False
        except:
            return False

    @classmethod
    def analyze(cls, df):
        """
        5 indikatörde diverjans taraması.
        Her diverjans = 2 puan, max 10.
        """
        try:
            df = cls._prep(df)
            if len(df) < 35:
                return 0, []

            signals = []
            score   = 0

            # RSI diverjansı
            rsi = ta.rsi(df['close'], 14)
            if rsi is not None and not rsi.isna().all():
                if cls._bullish_div(df['close'], rsi):
                    signals.append('RSI_Div')
                    score += 2

            # MACD diverjansı
            macd_df = ta.macd(df['close'])
            if macd_df is not None and len(macd_df.columns) > 0:
                macd_line = macd_df.iloc[:, 0]
                if cls._bullish_div(df['close'], macd_line):
                    signals.append('MACD_Div')
                    score += 2

            # OBV diverjansı
            obv = ta.obv(df['close'], df['volume'])
            if obv is not None and not obv.isna().all():
                if cls._bullish_div(df['close'], obv):
                    signals.append('OBV_Div')
                    score += 2

            # CMF (Chaikin Money Flow) diverjansı
            cmf = ta.cmf(df['high'], df['low'], df['close'], df['volume'], length=20)
            if cmf is not None and not cmf.isna().all():
                if cls._bullish_div(df['close'], cmf):
                    signals.append('CMF_Div')
                    score += 2

            # CCI diverjansı
            cci = ta.cci(df['high'], df['low'], df['close'], length=20)
            if cci is not None and not cci.isna().all():
                if cls._bullish_div(df['close'], cci):
                    signals.append('CCI_Div')
                    score += 2

            return min(10, score), signals
        except:
            return 0, []


# =============================================================================
# 14l. FİBONACCİ CONFLUENCE ENGINE (v7.0 YENİ)
#      Çakışan Fibonacci seviyeleri = çok güçlü destek/direniş bölgesi
#      Fiyatın bu bölgede olması = ideal giriş noktası
# =============================================================================

class FibonacciEngine:
    """
    Fibonacci seviyeleri tek başına zayıf ama birden fazlası çakışıyorsa güçlü.
    Hem Retracement hem Extension seviyeleri hesaplanır.
    """

    FIB_RETR  = [0.236, 0.382, 0.500, 0.618, 0.786]
    FIB_EXT   = [1.000, 1.272, 1.414, 1.618, 2.000, 2.618]
    TOLERANCE = 0.008  # ±%0.8 tolerans

    @staticmethod
    def _find_major_swing(df, lookback=60):
        """Son lookback bar içindeki ana tepe ve dip noktasını bulur."""
        try:
            recent    = df.tail(lookback)
            swing_high_idx = recent['high'].idxmax()
            swing_low_idx  = recent['low'].idxmin()
            swing_high     = float(recent['high'].max())
            swing_low      = float(recent['low'].min())
            # Trend yönü: dip önce mi tepe önce mi?
            high_pos = recent.index.get_loc(swing_high_idx) if swing_high_idx in recent.index else 0
            low_pos  = recent.index.get_loc(swing_low_idx)  if swing_low_idx  in recent.index else 0
            bullish_swing = low_pos < high_pos  # Dip önce → yükseliş dalgası
            return swing_high, swing_low, bullish_swing
        except:
            return None, None, True

    @classmethod
    def get_fib_levels(cls, df, lookback=60):
        """Hem retracement hem extension seviyelerini hesaplar."""
        try:
            swing_high, swing_low, bullish = cls._find_major_swing(df, lookback)
            if swing_high is None:
                return [], []
            rng = swing_high - swing_low
            if rng < 1e-9:
                return [], []

            retr_levels = []
            ext_levels  = []

            if bullish:
                # Yükseliş dalgasından düzeltme seviyeleri
                for r in cls.FIB_RETR:
                    retr_levels.append(round(swing_high - r * rng, 2))
                for e in cls.FIB_EXT:
                    ext_levels.append(round(swing_low + e * rng, 2))
            else:
                for r in cls.FIB_RETR:
                    retr_levels.append(round(swing_low + r * rng, 2))
                for e in cls.FIB_EXT:
                    ext_levels.append(round(swing_high - e * rng, 2))

            return retr_levels, ext_levels
        except:
            return [], []

    @classmethod
    def analyze(cls, df):
        """
        Fiyatın kaç Fibonacci seviyesiyle çakıştığını ölçer.
        Her çakışma = 2 puan (çakışma = confluence), max 10.
        """
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            current = float(df2['close'].iloc[-1])

            retr, ext = cls.get_fib_levels(df2, lookback=60)
            all_levels = retr + ext

            confluence_count = 0
            hit_levels = []
            for lvl in all_levels:
                if lvl > 0 and abs(current - lvl) / lvl <= cls.TOLERANCE:
                    confluence_count += 1
                    hit_levels.append(f"{lvl:.2f}")

            score = min(10, confluence_count * 2)
            return score, hit_levels, retr[:3] if retr else [], ext[:3] if ext else []
        except:
            return 0, [], [], []


# =============================================================================
# 14m. STATISTICAL EDGE ENGINE (v7.0 YENİ)
#      Z-Skor | Percentile Rank | Setup Kalite Skoru
#      "Bu setup tarihsel olarak ne kadar nadir ve ne kadar karlı?"
# =============================================================================

class StatisticalEdgeEngine:
    """
    İstatistiksel üstünlük ölçümü:
    - Z-skor: Mevcut setup ne kadar standart sapmadan uzak?
    - Percentile rank: Bu günkü skor, geçmiş günlerin yüzde kaçını geçiyor?
    - Edge kalitesi: Geçmişte bu skorda işlem girince ortalama kazanç ne?
    """

    @staticmethod
    def _compute_daily_score(row_close, row_vol, row_vol_ma, row_rsi, row_cs):
        """Tek bir günlük basit skor (backtesting için)."""
        score = 0
        try:
            if row_close > 0 and row_vol_ma > 0:
                if row_vol / row_vol_ma > 1.3: score += 2
            if row_rsi is not None and 50 <= row_rsi <= 70: score += 2
            if row_cs >= 0.60: score += 3
            elif row_cs >= 0.40: score += 1
        except:
            pass
        return score

    @classmethod
    def analyze(cls, df, current_score_raw):
        """
        Son 200 günlük geçmişte günlük basit skorları hesaplar,
        mevcut skoru bu dağılıma göre z-skor ve percentile ile konumlandırır.
        """
        try:
            df2 = df.copy()
            df2.columns = [str(c).lower() for c in df2.columns]
            if len(df2) < 60:
                return 5, 50.0, 0.0, 'Yetersiz veri'

            # 200 günlük skor dağılımı
            lookback_df = df2.tail(200)
            vol_ma = lookback_df['volume'].rolling(20).mean()
            rsi    = ta.rsi(lookback_df['close'], 14)
            day_rng = lookback_df['high'] - lookback_df['low']
            cs     = (lookback_df['close'] - lookback_df['low']) / (day_rng + 1e-9)

            hist_scores = []
            for i in range(20, len(lookback_df)):
                s = cls._compute_daily_score(
                    lookback_df['close'].iloc[i],
                    lookback_df['volume'].iloc[i],
                    vol_ma.iloc[i] if not pd.isna(vol_ma.iloc[i]) else 1,
                    float(rsi.iloc[i]) if not pd.isna(rsi.iloc[i]) else 50,
                    float(cs.iloc[i])  if not pd.isna(cs.iloc[i])  else 0.5
                )
                hist_scores.append(s)

            if not hist_scores:
                return 5, 50.0, 0.0, 'Hesap hatası'

            scores_arr  = np.array(hist_scores, dtype=float)
            mean_s      = scores_arr.mean()
            std_s       = scores_arr.std() + 1e-9
            z_score     = (current_score_raw - mean_s) / std_s
            percentile  = float((scores_arr < current_score_raw).mean() * 100)

            # Geçmişte bu skor aralığında işlem girince ortalama getiri
            # (sabitleştirilmiş hesap: o günün overnight gap'i)
            score_mask  = (scores_arr >= current_score_raw - 1)
            edge_idxs   = np.where(score_mask)[0]
            returns     = []
            for idx in edge_idxs:
                actual_idx = idx + 20  # offset
                if actual_idx + 1 < len(lookback_df):
                    ret = ((lookback_df['open'].iloc[actual_idx+1] -
                            lookback_df['close'].iloc[actual_idx]) /
                           (lookback_df['close'].iloc[actual_idx] + 1e-9) * 100)
                    returns.append(ret)

            edge_ret = float(np.mean(returns)) if returns else 0.0

            # Final skor (0-10)
            z_bounded = max(-2.5, min(2.5, z_score))
            final_score = round(5 + z_bounded * 2, 1)
            final_score = max(0, min(10, final_score))

            if percentile >= 85 and edge_ret > 0:
                label = f"A+ (P{percentile:.0f} Z{z_score:+.1f})"
            elif percentile >= 70:
                label = f"A  (P{percentile:.0f} Z{z_score:+.1f})"
            elif percentile >= 50:
                label = f"B  (P{percentile:.0f} Z{z_score:+.1f})"
            else:
                label = f"C  (P{percentile:.0f} Z{z_score:+.1f})"

            return final_score, round(percentile, 1), round(edge_ret, 3), label
        except:
            return 5, 50.0, 0.0, 'Hata'


# =============================================================================
# 14n. INTERMARKET CORRELATION ENGINE (v7.0 YENİ)
#      USD/TRY Etkisi | Sektör Rotasyonu | Küresel Momentum Uyumu
#      "Makro akıntıya karşı kürek çekme"
# =============================================================================

class IntermarketEngine:
    """
    Intermarket analizi: bir hissenin makro çevreyle uyumunu ölçer.
    USD/TRY yükselirken dolar borçlu şirket = ters rüzgar.
    BIST100 güçlüyken hisse zayıfsa = sektörel sorun.
    """

    @staticmethod
    def analyze_vs_bist(stock_df, bist_df, periods=(5, 20)):
        """
        Hissenin BIST100'e karşı kısa vadeli göreli güçünü ölçer.
        Hem 5 günlük hem 20 günlük RS hesaplanır.
        """
        try:
            result = {}
            for p in periods:
                if len(stock_df) < p + 1 or bist_df is None or len(bist_df) < p + 1:
                    result[f'rs_{p}d'] = 0.0
                    continue
                stock_ret = (stock_df['close'].iloc[-1] / stock_df['close'].iloc[-p] - 1) * 100
                bist_ret  = (bist_df['close'].iloc[-1]  / bist_df['close'].iloc[-p]  - 1) * 100
                result[f'rs_{p}d'] = round(stock_ret - bist_ret, 2)
            return result
        except:
            return {'rs_5d': 0.0, 'rs_20d': 0.0}

    @staticmethod
    def get_bist_momentum_quality(bist_df, periods=(3, 10, 20)):
        """
        BIST100'ün momentum kalitesini ölçer.
        3 farklı periyotta BIST yükseliyor ve genişliyor mu?
        """
        try:
            if bist_df is None or len(bist_df) < 25:
                return 5.0, 'Veri yok'

            closes = bist_df['close']
            scores = []
            for p in periods:
                ret = (closes.iloc[-1] / closes.iloc[-p] - 1) * 100
                scores.append(1 if ret > 0 else -1)

            # BIST momentumu: tüm periyotlarda pozitif mi?
            bist_momentum = sum(scores)
            if bist_momentum == 3:
                return 8.0, 'BIST güçlü tüm periyotlarda'
            elif bist_momentum == 2:
                return 6.5, 'BIST genel pozitif'
            elif bist_momentum == 1:
                return 5.0, 'BIST karışık'
            elif bist_momentum == 0:
                return 4.0, 'BIST nötr'
            else:
                return 2.5, 'BIST zayıf — ters rüzgar'
        except:
            return 5.0, 'Hesap hatası'

    @classmethod
    def analyze(cls, stock_df, bist_df):
        """
        Tam intermarket analizi.
        0-10 puan: RS gücü + BIST momentum uyumu.
        """
        try:
            stock_df2 = stock_df.copy()
            stock_df2.columns = [str(c).lower() for c in stock_df2.columns]

            rs = cls.analyze_vs_bist(stock_df2, bist_df)
            bist_mom, bist_label = cls.get_bist_momentum_quality(bist_df)

            score = 0
            signals = []

            # 5 günlük RS skoru
            if rs.get('rs_5d', 0) > 2:
                score += 3; signals.append(f"RS5d:+{rs['rs_5d']:.1f}%")
            elif rs.get('rs_5d', 0) > 0:
                score += 1; signals.append(f"RS5d:+{rs['rs_5d']:.1f}%")
            elif rs.get('rs_5d', 0) < -3:
                score -= 2; signals.append(f"RS5d:{rs['rs_5d']:.1f}%")

            # 20 günlük RS skoru
            if rs.get('rs_20d', 0) > 3:
                score += 3; signals.append(f"RS20d:+{rs['rs_20d']:.1f}%")
            elif rs.get('rs_20d', 0) > 0:
                score += 1

            # BIST momentum uyumu
            bist_norm = (bist_mom - 2.5) / 5.5  # 0-1 normalize
            score += round(bist_norm * 4)
            signals.append(bist_label)

            score = max(0, min(10, score))
            return score, {
                'rs_5d':   rs.get('rs_5d', 0),
                'rs_20d':  rs.get('rs_20d', 0),
                'bist_mom': bist_mom,
                'signals': signals
            }
        except:
            return 5, {}


# =============================================================================
# 14o. ★ REGIME-ADAPTIVE MASTER DECISION ENGINE ★ (v7.0 ANA YENİLİK)
#
#  Tüm modüllerin sonuçlarını alır, piyasa rejimine göre ağırlıkları
#  dinamik olarak ayarlar, çelişen sinyallere ceza uygular ve
#  A+/A/B/C/D conviction skoru üretir.
#
#  BOĞA REJİMİ  : Momentum ve trend modülleri ağırlık kazanır
#  AYI REJİMİ   : Risk ve korunma modülleri ağırlık kazanır
#  SIDEWAYS     : Destek/direnç ve mean-reversion modülleri öne çıkar
# =============================================================================

class MasterDecisionEngine:
    """
    14 modülün çıktısını entegre eden üst düzey karar makinesi.

    Çalışma mantığı:
    1. Her modül 0-10 arası normalize skor üretir
    2. Rejime göre ağırlıklar seçilir (3 farklı ağırlık seti)
    3. Ağırlıklı ortalama alınır → base_score
    4. Conflict penalty uygulanır (çelişen sinyaller skoru düşürür)
    5. Hard veto kontrolü (v7.3: veto → final skor en fazla B+ seviyesi)
    6. Conviction Level hesaplanır: A+ / A / B / C / D
       v7.3: A+/A yalnızca somut kanıtla verilir (pozitif Net EV + AI + net backtest)
    7. Güven aralığı (confidence band) üretilir
    """

    # ── REJİM AĞIRLIKLARI ────────────────────────────────────────────────────
    # (modül_adı: ağırlık) — toplamları normalize edilir
    WEIGHTS = {
        'BULL': {
            'overnight_gap':    0.12,   # Tarihsel gap kalitesi
            'close_strength':   0.08,   # Kapanış gücü
            'candle':           0.06,   # Mum formasyonları
            'ai_ensemble':      0.10,   # AI tahmin (XGB/LGB/RF/GBM/MLP)
            'math_signals':     0.07,   # Elite Math sinyalleri
            'mtf_wyckoff_vsa':  0.10,   # MTF Wyckoff+VSA+Harmonik
            'smc':              0.08,   # Smart Money Concepts
            'backtest':         0.07,   # Hisseye özel backtest
            'microstructure':   0.05,   # Piyasa mikroyapısı
            'elliott_wave':     0.07,   # Elliott Dalga konumu
            'market_profile':   0.05,   # Market Profile/TPO
            'divergence':       0.05,   # Çoklu diverjans
            'fibonacci':        0.04,   # Fibonacci confluence
            'statistical_edge': 0.04,   # İstatistiksel üstünlük
            'intermarket':      0.02,   # Intermarket uyumu
        },
        'BEAR': {
            'overnight_gap':    0.10,
            'close_strength':   0.10,
            'candle':           0.07,
            'ai_ensemble':      0.12,
            'math_signals':     0.05,
            'mtf_wyckoff_vsa':  0.08,
            'smc':              0.09,
            'backtest':         0.10,
            'microstructure':   0.07,
            'elliott_wave':     0.05,
            'market_profile':   0.06,
            'divergence':       0.06,
            'fibonacci':        0.03,
            'statistical_edge': 0.02,
            'intermarket':      0.00,
        },
        'SIDEWAYS': {
            'overnight_gap':    0.09,
            'close_strength':   0.07,
            'candle':           0.07,
            'ai_ensemble':      0.09,
            'math_signals':     0.05,
            'mtf_wyckoff_vsa':  0.08,
            'smc':              0.07,
            'backtest':         0.08,
            'microstructure':   0.08,
            'elliott_wave':     0.04,
            'market_profile':   0.10,
            'divergence':       0.08,
            'fibonacci':        0.07,
            'statistical_edge': 0.03,
            'intermarket':      0.00,
        },
    }

    # Conviction seviyeleri (0-100 normalized score)
    CONVICTION_LEVELS = [
        (68, 'A+', '🔥 ULTRA GÜÇLÜ — Tüm sistemler onaylıyor',   C.GREEN  if True else ''),
        (55, 'A',  '💎 GÜÇLÜ CONVICTION — Overnight al',         C.GREEN  if True else ''),
        (43, 'B+', '🟢 POZİTİF — İyi setup, girilebilir',         C.CYAN   if True else ''),
        (32, 'B',  '🟡 ORTA — Seçici ol, skor yeterli değil',     C.YELLOW if True else ''),
        (22, 'C',  '🟠 ZAYIF — Riskli, geç',                      C.YELLOW if True else ''),
        (0,  'D',  '🔴 ÇOK ZAYIF — Kesinlikle girme',             C.RED    if True else ''),
    ]

    @classmethod
    def _detect_regime(cls, bist_df):
        """BIST100 verisiyle rejimi tespit eder: BULL/BEAR/SIDEWAYS."""
        try:
            if bist_df is None or len(bist_df) < 55:
                return 'BULL'
            closes  = bist_df['close']
            sma20   = closes.rolling(20).mean().iloc[-1]
            sma50   = closes.rolling(50).mean().iloc[-1]
            current = closes.iloc[-1]
            # Sideways: fiyat SMA20 ve SMA50 arasında sıkışık
            if abs(current - sma20) / (sma20 + 1e-9) < 0.015 and abs(sma20 - sma50) / (sma50 + 1e-9) < 0.02:
                return 'SIDEWAYS'
            if current > sma20 > sma50:
                return 'BULL'
            if current < sma20 < sma50:
                return 'BEAR'
            return 'BULL'
        except:
            return 'BULL'

    @classmethod
    def _conflict_penalty(cls, scores_dict):
        """
        Modüller arası çelişkiyi ölçer.
        Güçlü sinyaller varlığında bazı modüller çok düşük skordaysa ceza uygular.
        Örnek: AI %80 diyor ama backtest %20 → çelişki → ceza.
        """
        penalty = 0.0
        try:
            key_pairs = [
                ('ai_ensemble', 'backtest'),
                ('mtf_wyckoff_vsa', 'smc'),
                ('close_strength', 'divergence'),
                ('market_profile', 'fibonacci'),
            ]
            for k1, k2 in key_pairs:
                s1 = scores_dict.get(k1, 5)
                s2 = scores_dict.get(k2, 5)
                diff = abs(s1 - s2)
                # 5+ puan farkı = hafif çelişki, 8+ = ciddi çelişki
                if diff >= 8:
                    penalty += 5.0
                elif diff >= 6:
                    penalty += 2.5
                elif diff >= 5:
                    penalty += 1.0
        except:
            pass
        return min(penalty, 20.0)  # Maks 20 puan ceza

    @classmethod
    def _hard_veto_check(cls, scores_dict, var_alarm, is_abc_wave,
                         net_ev=None):
        """
        Hard veto koşulları: Bu koşullar varsa final skor B+ üstüne çıkamaz.
        v7.3: Negatif NET beklenen getiri (EV) = matematiksel olarak para
        kaybettiren setup → otomatik veto. Bu tek başına başarı oranını en
        çok artıran güvenlik katıdır.
        """
        vetoes = []
        if var_alarm:
            vetoes.append('VaR-Alarm')
        if is_abc_wave:
            vetoes.append('Elliott-ABC')
        if scores_dict.get('backtest', 5) < 1.5:
            vetoes.append('BacktestFail')
        if scores_dict.get('ai_ensemble', 5) < 1.5:
            vetoes.append('AIFail')
        if net_ev is not None and net_ev < 0:
            vetoes.append('NegatifEV')
        return vetoes

    @classmethod
    def compute(cls, scores_dict, regime, bist_df=None,
                var_alarm=False, is_abc_wave=False,
                net_ev=None, ai_prob=None, bt_net_wr=None):
        """
        Ana hesaplama metodu.

        scores_dict: {modül_adı: 0-10 skor} sözlüğü
        regime: 'BULL' | 'BEAR' | 'SIDEWAYS'
        v7.3 yeni parametreler (kanıt-kilidi için):
          net_ev    : hissenin NET beklenen overnight getirisi (maliyet sonrası)
          ai_prob   : AI gap-up olasılığı (0-1)
          bt_net_wr : maliyet-sonrası backtest win rate (0-1)
        Döndürür: {final_score, conviction, label, breakdown, penalty, vetoes}
        """
        try:
            # Rejim ağırlıklarını al
            if bist_df is not None:
                regime = cls._detect_regime(bist_df)
            weights = cls.WEIGHTS.get(regime, cls.WEIGHTS['BULL'])

            # Ağırlıklı skor hesabı
            total_w = 0.0
            base_score = 0.0
            breakdown  = {}
            for mod, w in weights.items():
                raw = scores_dict.get(mod, 5.0)
                # 0-10 → 0-100 normalize
                norm = max(0.0, min(10.0, float(raw))) * 10.0
                base_score += norm * w
                total_w    += w
                breakdown[mod] = round(norm, 1)

            if total_w > 0:
                base_score /= total_w  # Normalize (0-100)

            # Conflict penalty
            penalty = cls._conflict_penalty(scores_dict)
            penalized_score = max(0.0, base_score - penalty)

            # Hard veto (v7.3: negatif EV de veto listesinde)
            vetoes = cls._hard_veto_check(scores_dict, var_alarm, is_abc_wave,
                                          net_ev=net_ev)
            if vetoes:
                final_score = min(penalized_score, 52.0)   # v7.3: veto → en fazla B+ (55'te A çıkabiliyordu, kapatıldı)
            else:
                final_score = penalized_score

            final_score = round(max(0.0, min(100.0, final_score)), 1)

            # Conviction level
            conviction_grade = 'D'
            conviction_label = '🔴 ÇOK ZAYIF — Kesinlikle girme'
            conviction_color = C.RED if True else ''
            for threshold, grade, label, color in cls.CONVICTION_LEVELS:
                if final_score >= threshold:
                    conviction_grade = grade
                    conviction_label = label
                    conviction_color = color
                    break

            # ── v7.3 KANIT-KİLİTLİ CONVICTION (evidence gating) ────────────────
            # Modül skorları "güzel görünmeye" eğilimlidir: nötr dolgu skorlar
            # (eksik modüller=5.0) bile toplamı şişirir. A+/A, sistemdeki en
            # pahalı kanaat seviyeleri olduğu için artık SOMUT KANIT ister:
            #   1) NET beklenen getiri (EV) pozitif ve eşik üstü
            #   2) AI gap-up olasılığı eşik üstü
            #   3) Maliyet-sonrası backtest win rate eşik üstü
            #   4) Hiçbir hard veto yok
            # Bu kilitsiz A/A+ öneriler = "skoru yüksek ama gerçekte tutmayan"
            # işlemler = kullanıcının başarı oranı düşüklüğünün ana nedeni.
            if conviction_grade in ('A+', 'A'):
                ev_ok = (net_ev   is None) or (net_ev   >= CFG.get("MIN_NET_EV_PCT", 0.05))
                ai_ok = (ai_prob  is None) or (ai_prob  >= CFG.get("AI_MIN_PROB_FOR_A", 0.55))
                bt_ok = (bt_net_wr is None) or (bt_net_wr >= CFG.get("BT_MIN_NET_WR_FOR_A", 0.50))
                if not (ev_ok and ai_ok and bt_ok and not vetoes):
                    conviction_grade = 'B+'
                    conviction_label = '🟢 POZİTİF — Kanıt eksik (EV/AI/BT), A→B+ düşürüldü'
                    conviction_color = C.CYAN

            # Güven aralığı (simple bootstrap proxy)
            score_values = list(scores_dict.values())
            score_std    = float(np.std(score_values)) if score_values else 0
            conf_band    = round(score_std * 3.5, 1)  # ~2-sigma proxy

            return {
                'final_score':      final_score,
                'conviction_grade': conviction_grade,
                'conviction_label': conviction_label,
                'conviction_color': conviction_color,
                'regime_used':      regime,
                'base_score':       round(base_score, 1),
                'penalty':          round(penalty, 1),
                'conf_band':        conf_band,
                'vetoes':           vetoes,
                'breakdown':        breakdown,
            }
        except Exception as e:
            return {
                'final_score': 30.0, 'conviction_grade': 'D',
                'conviction_label': '🔴 Hesap Hatası',
                'conviction_color': '', 'regime_used': regime,
                'base_score': 30.0, 'penalty': 0.0,
                'conf_band': 0.0, 'vetoes': ['HesapHatası'],
                'breakdown': {},
            }


# =============================================================================
# 14z. v7.5 SNIPER KAPISI — "Yarın AÇILIŞTA ≥ %1" hedefi için son karar katmanı
#
#  NEDEN GEREKLİ?
#  Mevcut 15 modülün ve AI'nın hedefi "ertesi açılış > kapanış + maliyet"
#  (≈ +%0.125). Yani sistem "az da olsa yukarı açılır mı?" sorusuna cevap
#  veriyor. Senin hedefin ise "açılışta EN AZ %1 kâr". Bu iki olay çok farklı
#  olasılıklara sahip: BIST'te açılışın +%0.1'in üstünde olması ~%50-55,
#  +%1'in üstünde olması ise tipik hissede ~%20-30'dur.
#  SniperGate, her aday için TAM OLARAK bu olayın olasılığını, hissenin kendi
#  geçmişinde "bugünküyle aynı kurulum" yaşanan günlerden ölçer ve ancak
#  çok sıkı kanıt varsa 1-2 hisse önerir. Kanıt yoksa "BUGÜN İŞLEM YOK" der.
#
#  HİÇBİR TARAMA / MODÜL / AI FONKSİYONU DEĞİŞTİRİLMEDİ — bu katman onların
#  çıktısını okuyup yalnızca ek filtre uygular.
# =============================================================================
import math as _math_sn
import re as _re_sn

SNIPER_PRESETS = {
    # p_lb: Gap1 Wilson alt sınır | p_hat: Gap1 nokta | mean/med: koşullu ort./medyan açılış | p_loss: açılış≤-%1 olasılığı
    # tail: en kötü %10 ort. | ai/oos: AI olasılık/OOS isabet | cs: kapanış gücü | min_n: min örnek | conv: min conviction
    # ev: min koşullu net EV | vr: kurulumda min hacim oranı | min_chg: kurulumda min gün değişimi
    # orig: True → orijinal modül vetoları ve (tüm geçmişe bakan) NetEV SERT kapıdır; False → yumuşak kapıya döner
    "NORMAL": dict(p_lb=0.18, p_hat=0.26, mean=0.25, med=-0.15, p_loss=0.25, tail=-4.5, ai=0.48, oos=0.48, cs=0.50, min_n=18, conv=28.0, ev=0.00, vr=0.7, min_chg=-0.5, orig=False),
    "STRICT": dict(p_lb=0.25, p_hat=0.35, mean=0.50, med= 0.00, p_loss=0.18, tail=-3.5, ai=0.55, oos=0.52, cs=0.60, min_n=25, conv=45.0, ev=0.05, vr=1.0, min_chg=0.0, orig=True),
    "ULTRA":  dict(p_lb=0.33, p_hat=0.43, mean=0.80, med= 0.20, p_loss=0.12, tail=-2.5, ai=0.60, oos=0.55, cs=0.70, min_n=30, conv=52.0, ev=0.15, vr=1.0, min_chg=0.0, orig=True),
}

class SniperGate:
    """Açılışta ≥ %hedef olasılığını hissenin KENDİ geçmişinden ölçen son kapı."""

    @staticmethod
    def thr():
        mode = str(CFG.get("SNIPER_MODE", "STRICT")).upper()
        return SNIPER_PRESETS.get(mode, SNIPER_PRESETS["STRICT"])

    @staticmethod
    def wilson_lb(k, n, z=1.28):
        """Wilson alt güven sınırı (~%90 tek taraflı). Küçük örnekte şansa güvenmeyi engeller."""
        if n <= 0:
            return 0.0
        p = k / n
        denom = 1.0 + z * z / n
        centre = p + z * z / (2.0 * n)
        adj = z * _math_sn.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
        return max(0.0, (centre - adj) / denom)

    # ── PİYASA GÜVENLİK FİLTRESİ ────────────────────────────────────────────
    @staticmethod
    def market_state(bist_df):
        """Endeks çöküyorsa hiçbir hisse güvenli değildir (gece boyunca sistematik gap-down riski)."""
        try:
            if bist_df is None or len(bist_df) < 25:
                return {"ok": True, "msg": "BIST100 verisi yok — piyasa filtresi uygulanamadı",
                        "chg": None, "r5": None, "known": False}
            c = bist_df["close"].astype(float)
            chg = float((c.iloc[-1] / c.iloc[-2] - 1) * 100)
            r5 = float((c.iloc[-1] / c.iloc[-6] - 1) * 100)
            sma20 = float(c.rolling(20).mean().iloc[-1])
            below = float((c.iloc[-1] / sma20 - 1) * 100)
            reasons = []
            if chg <= float(CFG.get("SNIPER_MKT_MAX_DROP", -1.2)):
                reasons.append(f"BIST100 bugün {chg:+.2f}%")
            if r5 <= float(CFG.get("SNIPER_MKT_MAX_5D_DROP", -4.0)):
                reasons.append(f"BIST100 5 günde {r5:+.1f}%")
            if below <= -3.0:
                reasons.append(f"BIST100 SMA20'nin %{abs(below):.1f} altında")
            ok = len(reasons) == 0
            return {"ok": ok, "msg": "Piyasa uygun" if ok else " | ".join(reasons),
                    "chg": chg, "r5": r5, "known": True}
        except Exception:
            return {"ok": True, "msg": "Piyasa filtresi hesaplanamadı", "chg": None, "r5": None, "known": False}

    # ── HİSSEYE ÖZEL "AÇILIŞTA ≥ %HEDEF" KANITI ─────────────────────────────
    @staticmethod
    def active_mode():
        m = str(CFG.get("SNIPER_MODE", "STRICT")).upper()
        return m if m in SNIPER_PRESETS else "STRICT"

    @classmethod
    def compute_edge(cls, df, mode=None):
        """
        Bugünkü kurulumun (güçlü kapanış + SMA20 üstü + pozitif ama aşırı olmayan
        gün + ortalama üstü hacim) geçmişte yaşandığı günleri bulur ve ertesi
        AÇILIŞIN kapanışa göre ne yaptığını ölçer.
        Bugünün kendisi örnekten hariçtir (sonucu henüz yok) → sızıntı yok.
        """
        T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
        LG = float(CFG.get("SNIPER_LOSS_GAP_PCT", -1.0))
        th = SNIPER_PRESETS.get(mode or cls.active_mode(), SNIPER_PRESETS["STRICT"])
        out = {"ok": False, "n": 0}
        try:
            d = df[["open", "high", "low", "close", "volume"]].astype(float)
            d = d.replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < 150:
                return out
            o, h, l, c, v = d["open"], d["high"], d["low"], d["close"], d["volume"]
            rng = h - l
            cs = ((c - l) / rng.where(rng > 0)).fillna(0.5)        # tavan/taban kilidi = nötr
            chg = c.pct_change() * 100
            sma20 = c.rolling(20).mean()
            vma20 = v.rolling(20).mean().shift(1)
            vratio = v / vma20.replace(0, np.nan)
            nxt = (o.shift(-1) / c - 1) * 100                        # ertesi AÇILIŞ getirisi (%)

            setup = ((cs >= th["cs"]) & (c > sma20) & (chg >= th["min_chg"]) &
                     (chg <= float(CFG.get("SNIPER_SETUP_MAX_CHG", 5.0))) & (vratio >= th["vr"]))

            n_bars = int(CFG.get("SNIPER_LOOKBACK_BARS", 500))
            pos = np.arange(len(d))
            known = nxt.notna().values & (pos >= len(d) - n_bars)    # sonucu bilinen günler
            hist = setup.values & known
            g = nxt.values[hist]
            g_all = nxt.values[known]

            n = int(len(g))
            k = int((g >= T).sum()) if n else 0
            p = (k / n) if n else 0.0
            lb = cls.wilson_lb(k, n)
            mean_g = float(np.mean(g)) if n else 0.0
            med_g = float(np.median(g)) if n else 0.0
            p_loss = float((g <= LG).mean()) if n else 1.0
            tail = float(np.sort(g)[:max(1, int(round(n * 0.10)))].mean()) if n else -99.0

            rec_mask = hist & (pos >= len(d) - 120)
            g_rec = nxt.values[rec_mask]
            n_rec = int(len(g_rec))
            p_rec = float((g_rec >= T).mean()) if n_rec else None

            p_all = float((g_all >= T).mean()) if len(g_all) else 0.0

            try:
                rsi_now = float(ta.rsi(c, 14).iloc[-1])
            except Exception:
                rsi_now = 50.0
            ret3 = float((c.iloc[-1] / c.iloc[-4] - 1) * 100) if len(c) > 4 else 0.0

            out.update({
                "ok": True, "n": n, "k": k, "p": float(p), "lb": float(lb),
                "mean": mean_g, "med": med_g, "p_loss": p_loss, "tail": tail,
                "n_rec": n_rec, "p_rec": p_rec, "p_all": p_all, "n_all": int(len(g_all)),
                "setup_today": bool(setup.iloc[-1]),
                "above_sma": bool(c.iloc[-1] > sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else True,
                "cs_today": float(cs.iloc[-1]), "chg_today": float(chg.iloc[-1]),
                "ret3": ret3, "rsi": rsi_now,
                "vratio_today": float(vratio.iloc[-1]) if pd.notna(vratio.iloc[-1]) else 0.0,
            })
            return out
        except Exception:
            return out

    # ── KAPI DEĞERLENDİRMESİ ────────────────────────────────────────────────
    @classmethod
    def evaluate(cls, rec, mode=None):
        mode = mode or cls.active_mode()
        th = SNIPER_PRESETS.get(mode, SNIPER_PRESETS["STRICT"])
        T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
        cost = float(CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25))
        # Her modun KURULUM tanımı farklı olduğundan istatistik de moda özeldir (tarama sonrası mod değişse bile tutarlı kalır)
        e = (rec.get("_sn_edges") or {}).get(mode) or rec.get("_sn_edge") or {}
        mkt = rec.get("_sn_mkt") or {"ok": True, "msg": "-", "chg": None}
        hard, soft = [], []          # (kod, mesaj)

        # ---- SERT KAPILAR ----
        if not mkt.get("ok", True):
            hard.append(("PIYASA", f"Piyasa riski: {mkt.get('msg')}"))

        px = float(rec.get("Fiyat", 0) or 0)
        min_px = float(CFG.get("SNIPER_MIN_PRICE", 2.0))
        if 0 < px < min_px:
            hard.append(("FIYAT", f"Fiyat {px:.2f}₺ < {min_px:.2f}₺: 1 tick (0.01₺) = %{0.01/px*100:.1f}, %{T:g} hedefi tick gürültüsü"))

        vetoes = list(rec.get("_sn_vetoes") or [])
        if vetoes:
            if th["orig"]:
                hard.append(("VETO", "Veto: " + ",".join(vetoes)))
            else:
                # NORMAL: yalnızca gerçek gece riski sert; diğer modül vetoları tek bir yumuşak ret
                crit = [v for v in vetoes if v in ("VaR-Alarm", "HesapHatası")]
                rest = [v for v in vetoes if v not in crit]
                if crit:
                    hard.append(("VETO", "Kritik veto: " + ",".join(crit)))
                if rest:
                    soft.append(("VETO", "Modül vetosu: " + ",".join(rest)))

        net_ev = float(rec.get("_net_ev", 0.0) or 0.0)
        if th["orig"] and net_ev < th["ev"]:
            hard.append(("NETEV", f"NetEV {net_ev:+.2f}% < {th['ev']:+.2f}%"))

        conv = float(rec.get("_conviction_score", rec.get("Conviction_Skor", 0.0)) or 0.0)
        if conv < th["conv"]:
            hard.append(("CONV", f"Conviction {conv:.0f} < {th['conv']:.0f}"))

        n = int(e.get("n", 0)) if e.get("ok") else 0
        if not e.get("ok") or n < th["min_n"]:
            hard.append(("ORNEK", f"Yetersiz geçmiş örnek (n={n} < {th['min_n']})"))
        else:
            if not e.get("setup_today", False):
                parts = []
                if e.get("cs_today", 1.0) < th["cs"]:
                    parts.append(f"kapanış gücü {e.get('cs_today',0):.2f}<{th['cs']:.2f}")
                if not e.get("above_sma", True):
                    parts.append("fiyat SMA20 altında")
                if e.get("chg_today", 0.0) < th["min_chg"]:
                    parts.append(f"gün {e.get('chg_today',0):+.1f}%<{th['min_chg']:+.1f}%")
                if e.get("chg_today", 0.0) > float(CFG.get("SNIPER_SETUP_MAX_CHG", 5.0)):
                    parts.append(f"gün {e.get('chg_today',0):+.1f}% çok yüksek")
                if e.get("vratio_today", 1.0) < th["vr"]:
                    parts.append(f"hacim {e.get('vratio_today',0):.2f}x<{th['vr']:.1f}x")
                hard.append(("SETUP", "Bugün kurulum yok: " + (", ".join(parts) if parts else "koşullar sağlanmıyor")))
            if e.get("lb", 0.0) < th["p_lb"]:
                hard.append(("GAP1_LB", f"P(açılış≥%{T:g}) güvenli alt sınır %{e.get('lb',0)*100:.0f} < %{th['p_lb']*100:.0f}"))
            if e.get("p_loss", 1.0) > th["p_loss"]:
                hard.append(("PLOSS", f"Kayıp-gap olasılığı %{e.get('p_loss',1)*100:.0f} > %{th['p_loss']*100:.0f}"))
            # Koşullu net beklenen getiri (bugünkü kurulumun geçmişi) — tüm geçmişe bakan NetEV'in yerine
            if e.get("mean", 0.0) - cost < th["ev"] - 1e-9:
                hard.append(("CONDEV", f"Koşullu net EV {e.get('mean',0)-cost:+.2f}% < {th['ev']:+.2f}%"))

        # ---- YUMUŞAK KAPILAR ----
        if e.get("ok") and n >= th["min_n"]:
            if e.get("p", 0.0) < th["p_hat"]:
                soft.append(("GAP1_P", f"P(açılış≥%{T:g}) %{e.get('p',0)*100:.0f} < %{th['p_hat']*100:.0f}"))
            if e.get("mean", 0.0) < th["mean"]:
                soft.append(("MEAN", f"Ort. açılış gap'i {e.get('mean',0):+.2f}% < {th['mean']:+.2f}%"))
            if e.get("med", 0.0) < th["med"]:
                soft.append(("MED", f"Medyan açılış gap'i {e.get('med',0):+.2f}% < {th['med']:+.2f}%"))
            if e.get("tail", -99.0) < th["tail"]:
                soft.append(("TAIL", f"Kuyruk riski (en kötü %10) {e.get('tail',0):+.1f}% < {th['tail']:+.1f}%"))
            pr = e.get("p_rec")
            if pr is not None and e.get("n_rec", 0) >= 6 and pr < 0.6 * th["p_hat"]:
                soft.append(("RECENT", f"Son 120 günde isabet düşmüş (%{pr*100:.0f})"))
            if e.get("cs_today", 0.0) < th["cs"]:
                soft.append(("CS", f"Kapanış gücü {e.get('cs_today',0):.2f} < {th['cs']:.2f}"))
            over = []
            if e.get("ret3", 0.0) > float(CFG.get("SNIPER_MAX_RET3", 12.0)):
                over.append(f"3g +%{e.get('ret3',0):.1f}")
            if e.get("rsi", 50.0) > float(CFG.get("SNIPER_MAX_RSI", 78.0)):
                over.append(f"RSI {e.get('rsi',0):.0f}")
            if over:
                soft.append(("OVEREXT", "Aşırı uzamış: " + ", ".join(over)))
            mchg = mkt.get("chg")
            if mchg is not None and e.get("chg_today", 0.0) < mchg:
                soft.append(("RS", "Bugün BIST100'den zayıf"))

        ai = float(rec.get("_sn_ai", 0.5) or 0.5)
        oos = float(rec.get("_sn_ai_oos", 0.5) or 0.5)
        if ai < th["ai"]:
            soft.append(("AI", f"AI olasılığı %{ai*100:.0f} < %{th['ai']*100:.0f}"))
        if oos < th["oos"]:
            soft.append(("OOS", f"AI OOS isabeti %{oos*100:.0f} < %{th['oos']*100:.0f}"))
        if int(rec.get("_sn_bt_n", 0) or 0) >= 5 and float(rec.get("_sn_bt_wr", 0.5) or 0.5) < 0.50:
            soft.append(("BT", f"Net backtest WR %{float(rec.get('_sn_bt_wr',0))*100:.0f} < %50"))

        # ---- SEVİYE ----
        max_soft = int(CFG.get("SNIPER_MAX_SOFT_FAILS", 2))
        if hard:
            tier = "RED"
        elif not soft:
            tier = "TAM_ONAY"
        elif len(soft) <= max_soft:
            tier = "KOSULLU"
        else:
            tier = "RED"
            soft.insert(0, ("COK_ZAYIF", f"{len(soft)} yumuşak kapı kaldı (izin: {max_soft})"))

        lb = float(e.get("lb", 0.0)) if e.get("ok") else 0.0
        mg = max(0.0, float(e.get("mean", 0.0))) if e.get("ok") else 0.0
        pl = float(e.get("p_loss", 1.0)) if e.get("ok") else 1.0
        score = 100.0 * (0.35 * min(1.0, lb / 0.50)
                         + 0.20 * min(1.0, mg / 1.50)
                         + 0.15 * min(1.0, max(0.0, (ai - 0.40) / 0.40))
                         + 0.15 * min(1.0, conv / 80.0)
                         + 0.15 * (1.0 - min(1.0, pl / 0.30)))
        label = {"TAM_ONAY": "🎯 TAM ONAY", "KOSULLU": "🟡 KOŞULLU", "RED": "⛔ RED"}[tier]
        return {"tier": tier, "label": label, "score": round(score, 1),
                "hard": [m for _, m in hard], "soft": [m for _, m in soft],
                "notes": [m for _, m in hard] + [m for _, m in soft],
                "codes": [c for c, _ in hard] + [c for c, _ in soft]}


def sniper_annotate(final_data):
    """Her kayda Sniper alanlarını ekler (idempotent). Mevcut alanları DEĞİŞTİRMEZ."""
    if not CFG.get("SNIPER_ENABLED", True) or not final_data:
        return final_data
    T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
    for r in final_data:
        try:
            mode = SniperGate.active_mode()
            res = SniperGate.evaluate(r, mode)
            if r.get("_sn_edges") and r["_sn_edges"].get(mode):
                r["_sn_edge"] = r["_sn_edges"][mode]
            e = r.get("_sn_edge") or {}
            short = {"TAM_ONAY": "TAM", "KOSULLU": "KOŞULLU", "RED": "RED"}
            r["Sniper_Modlar"] = " | ".join(
                f"{m[:3]}={short[SniperGate.evaluate(r, m)['tier']]}" for m in ("NORMAL", "STRICT", "ULTRA"))
            r["_sn_tier"] = res["tier"]
            r["_sn_score"] = res["score"]
            r["_sn_notes"] = res["notes"]
            r["_sn_codes"] = res["codes"]
            r["Sniper"] = res["label"]
            r["Sniper_Skor"] = res["score"]
            if e.get("ok"):
                r["Gap1_P"] = f"%{e['p']*100:.0f} (alt %{e['lb']*100:.0f}, n={e['n']})"
                r["Gap1_OrtGap"] = f"{e['mean']:+.2f}% / med {e['med']:+.2f}%"
            else:
                r["Gap1_P"] = "veri yok"
                r["Gap1_OrtGap"] = "-"
            r["Sniper_Not"] = "; ".join(res["notes"][:3]) if res["notes"] else "Tüm kapılar geçti"
        except Exception as ex:
            r["_sn_tier"] = "RED"
            r["_sn_score"] = 0.0
            r["_sn_notes"] = [f"Sniper hatası: {ex}"]
            r["Sniper"] = "⛔ RED"
            r["Sniper_Skor"] = 0.0
            r["Sniper_Modlar"] = "-"
            r["Gap1_P"] = "-"
            r["Gap1_OrtGap"] = "-"
            r["Sniper_Not"] = f"Sniper hatası: {ex}"
    return final_data


def _sn_num(txt, default=0):
    try:
        s = _re_sn.sub(r"[^\d]", "", str(txt))
        return int(s) if s else default
    except Exception:
        return default


def sniper_select(records, stage2=None, today=None):
    """
    Final seçim. records: sniper_annotate edilmiş Aşama-1 kayıtları.
    stage2: run_stage2 çıktısı (opsiyonel) — saatlik LightGBM teyidi.
    Döndürür: {picks, none, reason, near_miss, market_ok, market_msg, mode, target}
    """
    T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
    max_picks = int(CFG.get("SNIPER_MAX_PICKS", 2))
    sel = {"picks": [], "none": True, "reason": "", "near_miss": None,
           "market_ok": True, "market_msg": "-", "mode": str(CFG.get("SNIPER_MODE", "STRICT")).upper(),
           "target": T, "friday": False}
    if not records:
        sel["reason"] = ("Sniper'a hiç aday ulaşmadı: Aşama-1 filtreleri (50 tarama kesişimi, günlük değişim -1..+6.5, "
                         "≥5M₺ hacim, min. matematik sinyal, R/R, manipülasyon) tüm adayları eledi")
        sel["n_records"] = 0
        return sel

    sniper_annotate(records)
    mk = (records[0].get("_sn_mkt") or {})
    sel["market_ok"] = bool(mk.get("ok", True))
    sel["market_msg"] = str(mk.get("msg", "-"))

    s2 = {}
    for x in (stage2 or []):
        try:
            s2[str(x.get("Hisse"))] = float(x.get("Gap-Up Olasılığı (%)"))
        except Exception:
            pass
    s2_min = float(CFG.get("SNIPER_STAGE2_MIN", 52.0))

    d = today or datetime.date.today()
    is_friday = (d.weekday() == 4)
    sel["friday"] = is_friday

    cands = []
    for r in records:
        tier = r.get("_sn_tier", "RED")
        if tier not in ("TAM_ONAY", "KOSULLU"):
            continue
        note = []
        sym = str(r.get("Hisse"))
        if sym in s2 and s2[sym] < s2_min:
            if tier == "TAM_ONAY":
                tier = "KOSULLU"
                note.append(f"Aşama-2 saatlik model %{s2[sym]:.0f} < %{s2_min:.0f} → TAM ONAY düşürüldü")
            else:
                continue
        if is_friday and tier == "KOSULLU" and CFG.get("SNIPER_FRIDAY_ONLY_FULL", True):
            continue
        cands.append((0 if tier == "TAM_ONAY" else 1, -float(r.get("_sn_score", 0)), r, tier, note, s2.get(sym)))

    cands.sort(key=lambda x: (x[0], x[1]))
    chosen = cands[:max_picks]
    # İki hisse AYNI piyasa riskine bağlıdır → toplam pozisyon tek hissenin Kelly/VaR tutarını aşmaz:
    # 1 hisse: %100 | 2 hisse: %60 / %40. KOŞULLU seviye ayrıca yarıya iner.
    w_by_n = {1: [1.0], 2: [0.6, 0.4], 3: [0.5, 0.3, 0.2]}
    weights = w_by_n.get(len(chosen), [1.0 / max(1, len(chosen))] * len(chosen))
    for (_, _, r, tier, note, s2p), w in zip(chosen, weights):
        e = r.get("_sn_edge") or {}
        price = float(r.get("Fiyat", 0) or 0)
        scale = w * (1.0 if tier == "TAM_ONAY" else 0.5)
        pos_tl = _sn_num(r.get("Pozisyon_TL", 0)) * scale
        lot = int(float(r.get("Pozisyon_Lot", 0) or 0) * scale)
        sel["picks"].append({
            "hisse": r.get("Hisse"), "tier": tier, "fiyat": price,
            "entry_max": round(price * (1 + float(CFG.get("SNIPER_ENTRY_SLIP_PCT", 0.3)) / 100.0), 2),
            "target_px": round(price * (1 + T / 100.0), 2),
            "p": float(e.get("p", 0)), "lb": float(e.get("lb", 0)), "n": int(e.get("n", 0)),
            "mean": float(e.get("mean", 0)), "med": float(e.get("med", 0)),
            "p_loss": float(e.get("p_loss", 0)), "tail": float(e.get("tail", 0)),
            "ai": float(r.get("_sn_ai", 0.5)), "oos": float(r.get("_sn_ai_oos", 0.5)),
            "s2": s2p, "conv": float(r.get("_conviction_score", 0)), "grade": r.get("Conviction_Grade"),
            "stop": r.get("Stop_Loss"), "pos_tl": pos_tl, "lot": lot,
            "modlar": r.get("Sniper_Modlar", ""),
            "score": float(r.get("_sn_score", 0)), "soft": list(r.get("_sn_notes", [])) if tier == "KOSULLU" else [],
            "note": note,
        })

    if sel["picks"]:
        sel["none"] = False
        return sel

    # ── İŞLEM YOK ──
    if not sel["market_ok"]:
        sel["reason"] = f"Piyasa güvenlik filtresi devrede ({sel['market_msg']})"
    elif is_friday and any(r.get("_sn_tier") == "KOSULLU" for r in records):
        sel["reason"] = "Cuma: hafta sonu riski nedeniyle yalnızca TAM ONAY kabul edilir; TAM ONAY yok"
    else:
        sel["reason"] = "Hiçbir aday açılışta ≥%{:g} için yeterli istatistiksel kanıt sunmadı".format(T)
    diag = {}
    for r in records:
        for cde in set(r.get("_sn_codes", [])):
            diag[cde] = diag.get(cde, 0) + 1
    sel["diag"] = diag
    sel["n_records"] = len(records)
    best = sorted(records, key=lambda r: -float(r.get("_sn_score", 0)))
    if best:
        b = best[0]
        sel["near_miss"] = {"hisse": b.get("Hisse"), "score": float(b.get("_sn_score", 0)),
                            "notes": list(b.get("_sn_notes", []))[:5], "gap1": b.get("Gap1_P", "-")}
    return sel


def print_sniper_final(sel, stage2_used=False):
    w = 105
    T = sel.get("target", 1.0)
    cprint("\n" + "█" * w, C.GREEN, bold=True)
    cprint(f"🎯 SNIPER FİNAL KARARI — Yarın AÇILIŞTA ≥ %{T:g} hedefi | Mod: {sel.get('mode')} | "
           f"Aşama-2 teyidi: {'VAR' if stage2_used else 'YOK'}", C.GREEN, bold=True)
    cprint("█" * w, C.GREEN, bold=True)
    cprint(f"  Piyasa: {'✅ ' if sel.get('market_ok') else '⛔ '}{sel.get('market_msg')}",
           C.CYAN if sel.get("market_ok") else C.RED)
    _th = SNIPER_PRESETS.get(str(sel.get("mode")).upper(), {})
    if _th:
        cprint(f"  Aktif eşikler [{sel.get('mode')}]: P-alt≥%{_th['p_lb']*100:.0f} | P≥%{_th['p_hat']*100:.0f} | ort.gap≥{_th['mean']:+.2f}% | "
               f"kayıp-gap≤%{_th['p_loss']*100:.0f} | conviction≥{_th['conv']:.0f} | hacim≥{_th['vr']:.1f}x | "
               f"orijinal vetolar: {'SERT' if _th['orig'] else 'yumuşak'}", C.DIM)

    if sel.get("picks"):
        for i, p in enumerate(sel["picks"], 1):
            col = C.GREEN if p["tier"] == "TAM_ONAY" else C.YELLOW
            tag = "🎯 TAM ONAY" if p["tier"] == "TAM_ONAY" else "🟡 KOŞULLU (YARIM POZİSYON)"
            cprint(f"\n  {'🥇' if i == 1 else '🥈'} {p['hisse']}  —  {tag}  | Conviction {p['grade']} ({p['conv']:.0f}) | Sniper skor {p['score']:.0f}", col, bold=True)
            cprint(f"     Alış (kapanışa yakın): {p['fiyat']:.2f} ₺   |  EN FAZLA ödenecek limit: {p['entry_max']:.2f} ₺ (kovalama!)", col)
            cprint(f"     Hedef (açılışta sat) : {p['target_px']:.2f} ₺ (+%{T:g})   |  Stop referansı: {p['stop']}", col)
            cprint(f"     Geçmiş kanıt         : P(açılış≥%{T:g}) = %{p['p']*100:.0f} (güvenli alt sınır %{p['lb']*100:.0f}, n={p['n']}) | "
                   f"ort. gap {p['mean']:+.2f}% | medyan {p['med']:+.2f}%", col)
            cprint(f"     Aşağı yön riski      : açılış ≤ %-1 olasılığı %{p['p_loss']*100:.0f} | en kötü %10 ortalaması {p['tail']:+.1f}%", col)
            cprint(f"     AI                   : olasılık %{p['ai']*100:.0f} (OOS isabet %{p['oos']*100:.0f})"
                   + (f" | Aşama-2 saatlik: %{p['s2']:.0f}" if p.get('s2') is not None else ""), col)
            if p.get("modlar"):
                cprint(f"     Mod sonuçları        : {p['modlar']}  ← bu hisse hangi modda geçiyor", col)
            cprint(f"     Önerilen pozisyon    : {p['pos_tl']:,.0f} ₺ ≈ {p['lot']} lot".replace(",", "."), col)
            for nline in p.get("note", []):
                cprint(f"     ⚠️ {nline}", C.YELLOW)
            if p["tier"] == "KOSULLU" and p.get("soft"):
                cprint(f"     ⚠️ Zayıf kalan kapılar: " + "; ".join(p["soft"][:3]), C.YELLOW)
        if len(sel["picks"]) > 1:
            cprint("\n  ℹ️  İki pozisyon AYNI piyasa riskine bağlıdır (korelasyon): önerilen tutarlar zaten "
                   "%60/%40 bölünmüştür; toplam, tek hissenin Kelly/VaR tutarını aşmaz.", C.DIM)
        cprint("\n  📋 SABAH PLANI (açılış seansı 09:40-10:00):", C.CYAN, bold=True)
        cprint(f"     ✅ Açılış fiyatı ≥ Hedef → AÇILIŞTA SAT. Plan tamamlandı, bekleme/açgözlülük yok.", C.GREEN)
        cprint(f"     ⚠️ Açılış hedefin altında → bu gün için istatistik tutmadı. Disiplinli plan: ilk 15 dk içinde "
               f"toparlanma yoksa çık, Stop referansını aşma. 'Bekleyip bakarım' sistemin ölçmediği bir bahistir.", C.YELLOW)
        cprint(f"     🔴 Açılış ≤ %-1 → zararı büyütme, açılışta kapat.", C.RED)
    else:
        cprint(f"\n  ⛔ BUGÜN İŞLEM YOK — {sel.get('reason')}", C.RED, bold=True)
        cprint("     (Hata payını en çok düşüren karar budur: kanıt yokken pozisyon açmamak.)", C.DIM)
        diag = sel.get("diag") or {}
        if diag:
            names = {"FIYAT": "Fiyat çok düşük (tick)", "PIYASA": "Piyasa riski", "VETO": "Modül vetosu", "NETEV": "Net EV", "CONV": "Conviction düşük",
                     "ORNEK": "Yetersiz örnek", "SETUP": "Bugün kurulum yok", "GAP1_LB": "Gap≥hedef kanıtı zayıf",
                     "PLOSS": "Kayıp-gap riski", "CONDEV": "Koşullu EV<0", "GAP1_P": "Gap≥hedef oranı düşük",
                     "MEAN": "Ort. gap düşük", "MED": "Medyan gap düşük", "TAIL": "Kuyruk riski", "RECENT": "Son dönem zayıf",
                     "CS": "Kapanış gücü", "OVEREXT": "Aşırı uzamış", "RS": "BIST100'den zayıf", "AI": "AI olasılığı",
                     "OOS": "AI OOS isabeti", "BT": "Backtest WR", "COK_ZAYIF": "Çok sayıda yumuşak ret"}
            cprint(f"\n  🔎 TEŞHİS — Sniper'a ulaşan {sel.get('n_records', 0)} adayda kapı bazında eleme sayısı:", C.CYAN, bold=True)
            for cde, cnt in sorted(diag.items(), key=lambda x: -x[1]):
                cprint(f"     {names.get(cde, cde):28s}: {cnt} aday", C.DIM)
            cprint("     (En üstteki kapılar sonucu belirleyen darboğazdır.)", C.DIM)
        nm = sel.get("near_miss")
        if nm:
            cprint(f"\n  En yakın aday: {nm['hisse']} (Sniper skor {nm['score']:.0f}) | Gap1: {nm['gap1']}", C.YELLOW)
            for ln in nm["notes"]:
                cprint(f"     ✗ {ln}", C.DIM)
    cprint("\n  ⚠️  Bu çıktı yatırım tavsiyesi değildir; geçmiş istatistik geleceği garanti etmez. "
           "Hiçbir sistem %100 isabet veremez.", C.DIM)
    cprint("█" * w + "\n", C.GREEN, bold=True)


# ── SNIPER GÜNLÜĞÜ: gerçek isabet oranını ÖLÇEN geri besleme döngüsü ─────────
SNIPER_JOURNAL_COLS = ["Tarih", "Hisse", "Seviye", "Alis_Fiyat", "Hedef_Pct", "P_hat", "P_alt",
                       "Conviction", "Sonuc_Tarihi", "Acilis", "Gap_Pct", "Hedef_Tuttu", "Durum"]

def _sniper_journal_path():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base_dir = os.getcwd()
    klasor = os.path.join(base_dir, "tarama_raporlari")
    os.makedirs(klasor, exist_ok=True)
    return os.path.join(klasor, "sniper_gunluk.csv")

def _sniper_read_journal():
    path = _sniper_journal_path()
    if os.path.exists(path):
        try:
            # Tüm sütunlar METİN okunur: boş hücreler float'a dönüşüp sonuç yazımını bozmasın.
            jr = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
            for c in SNIPER_JOURNAL_COLS:
                if c not in jr.columns:
                    jr[c] = ""
            return jr[SNIPER_JOURNAL_COLS]
        except Exception:
            pass
    return pd.DataFrame(columns=SNIPER_JOURNAL_COLS)

def sniper_journal_append(sel):
    """Günün seçimlerini günlüğe yazar (aynı gün + aynı hisse tekrar yazılmaz)."""
    try:
        if not sel or not sel.get("picks"):
            return
        jr = _sniper_read_journal()
        today = datetime.date.today().isoformat()
        rows = []
        for p in sel["picks"]:
            if ((jr["Tarih"] == today) & (jr["Hisse"] == p["hisse"])).any():
                continue
            rows.append({"Tarih": today, "Hisse": str(p["hisse"]), "Seviye": p["tier"], "Alis_Fiyat": str(p["fiyat"]),
                         "Hedef_Pct": str(sel.get("target", 1.0)), "P_hat": str(round(p["p"], 3)), "P_alt": str(round(p["lb"], 3)),
                         "Conviction": str(p["conv"]), "Sonuc_Tarihi": "", "Acilis": "", "Gap_Pct": "",
                         "Hedef_Tuttu": "", "Durum": "BEKLIYOR"})
        if rows:
            jr = pd.concat([jr, pd.DataFrame(rows)], ignore_index=True)
            jr.to_csv(_sniper_journal_path(), index=False, encoding="utf-8-sig")
            print(f"  📒 Sniper günlüğüne {len(rows)} kayıt eklendi → {_sniper_journal_path()}")
    except Exception as e:
        print(f"  ⚠️ Sniper günlüğü yazılamadı: {e}")

def sniper_journal_update():
    """Bekleyen kayıtların ertesi gün AÇILIŞ sonucunu Yahoo'dan doldurur."""
    try:
        jr = _sniper_read_journal()
        if jr.empty:
            return
        pend = jr[jr["Durum"] == "BEKLIYOR"]
        if pend.empty:
            return
        now = datetime.datetime.now()
        changed = 0
        errs = 0
        for idx, row in pend.iterrows():
            try:
                pick_day = datetime.date.fromisoformat(str(row["Tarih"])[:10])
                if pick_day >= now.date():
                    continue
                hist = yf.Ticker(f"{row['Hisse']}.IS").history(period="1mo", interval="1d")
                if hist is None or hist.empty:
                    continue
                hist = hist.copy()
                hist["_d"] = [x.date() for x in hist.index]
                nxt = hist[hist["_d"] > pick_day]
                if nxt.empty:
                    continue
                nd = nxt.iloc[0]
                if nd["_d"] == now.date() and (now.hour * 60 + now.minute) < 600:
                    continue   # açılış seansı henüz bitmedi
                entry = float(row["Alis_Fiyat"])
                op = float(nd["Open"])
                gap = (op / entry - 1) * 100
                jr.loc[idx, "Sonuc_Tarihi"] = str(nd["_d"])
                jr.loc[idx, "Acilis"] = str(round(op, 2))
                jr.loc[idx, "Gap_Pct"] = str(round(gap, 2))
                jr.loc[idx, "Hedef_Tuttu"] = "EVET" if gap >= float(row["Hedef_Pct"]) else "HAYIR"
                jr.loc[idx, "Durum"] = "TAMAM"
                changed += 1
            except Exception:
                errs += 1
                continue
        if changed:
            jr.to_csv(_sniper_journal_path(), index=False, encoding="utf-8-sig")
            print(f"  📒 Sniper günlüğü: {changed} işlemin ertesi gün açılış sonucu işlendi.")
        if errs:
            print(f"  ⚠️ Sniper günlüğü: {errs} bekleyen kayıt için Yahoo verisi alınamadı (sonra tekrar denenecek).")
    except Exception as e:
        print(f"  ⚠️ Sniper günlüğü güncellenemedi: {e}")

def sniper_journal_summary():
    """Gerçekleşen sonuçlardan KARNE — sistemin gerçek hata payı."""
    try:
        jr = _sniper_read_journal()
        done = jr[jr["Durum"] == "TAMAM"].copy()
        if done.empty:
            print("  📒 Sniper karnesi: henüz sonuçlanmış işlem yok (ilk sonuçlar seçimden sonraki gün oluşur).")
            return
        done["Gap_Pct"] = pd.to_numeric(done["Gap_Pct"], errors="coerce")
        n = len(done)
        hit = int((done["Hedef_Tuttu"] == "EVET").sum())
        pos = int((done["Gap_Pct"] > 0).sum())
        cost = float(CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25))
        net = float(done["Gap_Pct"].mean()) - cost
        cprint(f"  📒 SNIPER KARNESİ: {n} işlem | Hedef tuttu: {hit}/{n} (%{hit/n*100:.0f}) | "
               f"Pozitif açılış: {pos}/{n} | Ort. gap {done['Gap_Pct'].mean():+.2f}% | "
               f"Maliyet sonrası ort. {net:+.2f}%", C.CYAN, bold=True)
        last = done.tail(10)
        if len(last) >= 10 and (last["Hedef_Tuttu"] == "EVET").sum() <= 2:
            cprint("  🚨 UYARI: Son 10 işlemde hedef ≤2 kez tuttu — piyasa rejimi değişmiş olabilir. "
                   "SNIPER_MODE'u ULTRA'ya alın veya işlemi durdurun.", C.RED, bold=True)
    except Exception as e:
        print(f"  ⚠️ Karne hesaplanamadı: {e}")



def _print_sniper_preview(df):
    """Aşama-1 raporuna eklenen: her adayın Sniper kapılarından neden geçtiği/kaldığı."""
    try:
        if not CFG.get("SNIPER_ENABLED", True) or "Sniper" not in df.columns:
            return
        T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
        cprint(f"\n━━━ 🎯 TABLO 5: SNIPER ÖN ELEME — açılışta ≥ %{T:g} kanıtı (mod: {str(CFG.get('SNIPER_MODE','STRICT')).upper()}) ━━━",
               C.GREEN, bold=True)
        cols = [c for c in ["Hisse", "Conviction_Grade", "Sniper", "Sniper_Modlar", "Sniper_Skor", "Gap1_P", "Sniper_Not"] if c in df.columns]
        d2 = df.sort_values("_sn_score", ascending=False)[cols].head(12)
        print(tabulate(d2, headers="keys", tablefmt="psql", showindex=False))
    except Exception:
        pass

# =============================================================================
# 15. KAPSAMLI HİSSE ANALİZİ (v4.0 Overnight odaklı)
# =============================================================================
def analyze_stock_overnight(row, tv, ai_engine, bist_df):
    """
    v7.0 — Regime-Adaptive Master Decision Engine entegre edildi.
    14 modül → dinamik ağırlıklı bileşik conviction skoru.
    """
    sym = row['symbol']
    close_price = row['close']

    try:
        time.sleep(CFG["API_SLEEP"])
        df = safe_api_call(
            tv.get_hist, symbol=sym, exchange='BIST',
            interval=Interval.in_daily, n_bars=CFG["HIST_BARS"]
        )
        if df is None or len(df) < 60:
            return None

        df.columns = [str(c).lower() for c in df.columns]

        # ── v7.3 GERÇEKÇİLİK: KAPANIŞ ÖNCESİ TAMAMLANMAMIŞ BAR DÜZELTMESİ ────
        # Kod 17:40-17:50'de çalışıyor; son günlük bar henüz tamamlanmadı.
        # Hacim, günsonuna projeksiyonlanır → hacim sinyalleri gerçekçi olur.
        df, partial_bar = prepare_realtime_df(df)

        # ── HARD FILTER: MANİPÜLASYON ────────────────────────────────────────
        is_manip, manip_reason, liq_score = ManipulationDetector.check(df)
        if is_manip and CFG["MANIP_HARD_FILTER"]:
            return None

        # ── v7.3 HARD FILTER: DÜŞÜK TL İŞLEM HACMİ ──────────────────────────
        # Sabah açılışta pozisyonu kapatamayacağın hisse = backtest ne derse desin
        # gerçekçi değil. 20 günlük ortalama TL hacim eşiği altı → eleme.
        try:
            avg_traded_tl = float((df['close'].tail(20) * df['volume'].tail(20)).mean())
        except Exception:
            avg_traded_tl = 0.0
        if avg_traded_tl < CFG.get("MIN_AVG_TRADED_TL", 5_000_000):
            return None

        # ── v7.3 HARD FILTER: BUGÜN ZATEN GAP-UP AÇILMIŞ MI? ────────────────
        # Bugün +%4 üstü açılan hisse ertesi sabah kâr satışı (gap-down) riski
        # taşır: iki gün üst üste pozitif gap istatistiksel olarak nadirdir.
        try:
            today_gap = (df['open'].iloc[-1] - df['close'].iloc[-2]) / (df['close'].iloc[-2] + 1e-9) * 100
        except Exception:
            today_gap = 0.0
        if today_gap > CFG.get("MAX_TODAY_GAP_PCT", 4.0):
            return None

        # ── TEMEL TEKNİK HESAPLAMALAR ─────────────────────────────────────────
        sig_count, sig_weighted, active_sigs, trend = EliteMathEngine.run_all(df)
        if sig_count < CFG["MIN_MATH_SIGNALS"]:
            return None

        support, resistance = TechnicalCalculator.get_support_resistance(df)
        stop, target, rr    = TechnicalCalculator.get_stop_and_target(df, close_price)
        rs_score_val        = TechnicalCalculator.get_relative_strength(df, bist_df) if bist_df is not None else 0
        vol_profile         = TechnicalCalculator.get_volume_profile_strength(df)

        if rr is not None and rr > 0 and rr < 0.8:
            return None

        # ═══════════════════════════════════════════════════════════════════════
        # MODÜL PUANLARI — her modül 0-10 normalize skor üretir
        # ═══════════════════════════════════════════════════════════════════════
        module_scores = {}

        # ── M1: Overnight Gap İstatistikleri ─────────────────────────────────
        overnight_stats      = OvernightEdgeEngine.calculate_overnight_stats(df)
        overnight_hist_score = OvernightEdgeEngine.get_overnight_score(overnight_stats)
        module_scores['overnight_gap'] = overnight_hist_score  # 0-10
        net_ev = OvernightEdgeEngine.get_net_ev(overnight_stats)  # v7.3: NET beklenen getiri (%)

        # ── M2: Kapanış Gücü ─────────────────────────────────────────────────
        close_strength = CloseStrengthAnalyzer.get_close_strength(df)
        body_ratio     = CloseStrengthAnalyzer.get_candle_body_ratio(df)
        multi_cs       = CloseStrengthAnalyzer.get_last_n_bars_close_strength(df, n=5)
        cs_raw = close_strength * 7 + (2 if multi_cs >= 0.65 else 0) + (1 if body_ratio > 0.6 else 0)
        module_scores['close_strength'] = min(10, cs_raw)

        # ── M3: Mum Formasyonları ─────────────────────────────────────────────
        candle_patterns, candle_score = CandlePatternEngine.run_all(df)
        module_scores['candle'] = min(10, candle_score * 2.5)

        # ── M4: AI Ensemble ───────────────────────────────────────────────────
        t0 = time.time()
        ai_prob, ai_dec, ai_unc, ai_stats = ai_engine.predict(df)
        ai_time      = time.time() - t0
        ai_score_val = ai_stats.get('score', 0.5)
        ai_mod = max(0, min(10, (ai_score_val - 0.20) / 0.80 * 10))
        # v7.3: Model bu hissede walk-forward OOS'ta yazı-turayı geçemiyorsa
        # AI skoru nötre (5.0) kırpılır — kanıtlanmamış üstünlük ödüllendirilmez.
        if ai_stats.get('oos_acc', 0.5) < 0.50:
            ai_mod = min(ai_mod, 5.0)
        module_scores['ai_ensemble'] = ai_mod

        # ── M5: Elite Math Sinyalleri ─────────────────────────────────────────
        module_scores['math_signals'] = min(10, sig_weighted * 1.0)

        # ── M6: MTF Wyckoff + VSA + Harmonik ─────────────────────────────────
        mtf_result = MultiTimeframeSTAnalyzer.analyze_symbol(sym, tv)
        _mtf_raw = mtf_result['mtf_score'] / 10.0
        module_scores['mtf_wyckoff_vsa'] = _mtf_raw if _mtf_raw > 0.5 else 5.0  # Veri yoksa nötr

        # ── M7: Smart Money Concepts ──────────────────────────────────────────
        smc_score, smc_sigs = SMCEngine.analyze(df)
        module_scores['smc'] = smc_score

        # ── M8: Backtest Validator ────────────────────────────────────────────
        bt_result  = BacktestValidator.validate(df)
        bt_win     = bt_result['win_rate']
        bt_ret     = bt_result['avg_return']
        if bt_result.get('sample_n', 0) < 5:
            # v7.3: Yeterli geçmiş sinyal yoksa SAHTE ceza değil NÖTR skor.
            # (Eskiden 0.5 win_rate ile 3.5 puan veriliyordu → hisseler
            #  kanıtsızca cezalanıyordu ve sıralama çarpıyordu.)
            module_scores['backtest'] = 5.0
        else:
            bt_raw     = bt_win * 7 + (bt_ret > 0.3) * 2 + (bt_ret > 0) * 1
            module_scores['backtest'] = max(0, min(10, bt_raw))

        # ── M9: Market Microstructure ─────────────────────────────────────────
        ms_score, ms_data = MicrostructureAnalyzer.analyze(df)
        module_scores['microstructure'] = ms_score

        # ── M10: Elliott Wave ─────────────────────────────────────────────────
        ew_score, ew_label, ew_desc = ElliottWaveEngine.analyze(df)
        module_scores['elliott_wave'] = ew_score
        is_abc_wave = (ew_label == 'ABC_Correction')

        # ── M11: Market Profile (TPO) ─────────────────────────────────────────
        mp_score, mp_data = MarketProfileEngine.analyze(df)
        module_scores['market_profile'] = max(3.0, mp_score)  # Veri yoksa nötr

        # ── M12: Multi-Divergence ─────────────────────────────────────────────
        div_score, div_sigs = DivergenceEngine.analyze(df)
        module_scores['divergence'] = max(3.0, div_score)  # Diverjans yok = nötr, bearish değil

        # ── M13: Fibonacci Confluence ─────────────────────────────────────────
        fib_score, fib_hits, fib_retr, fib_ext = FibonacciEngine.analyze(df)
        module_scores['fibonacci'] = max(3.0, fib_score)  # Çakışma yok = nötr, bearish değil

        # ── M14: Statistical Edge ─────────────────────────────────────────────
        # Ham skor proxy: overnight_gap + close_strength + math ortalaması
        raw_proxy = (overnight_hist_score + module_scores['close_strength'] +
                     module_scores['math_signals']) / 3
        stat_score, percentile, edge_ret, stat_label = StatisticalEdgeEngine.analyze(df, raw_proxy)
        module_scores['statistical_edge'] = stat_score

        # ── M15: Intermarket ─────────────────────────────────────────────────
        im_score, im_data = IntermarketEngine.analyze(df, bist_df)
        module_scores['intermarket'] = im_score

        # ── KELLY + VAR ───────────────────────────────────────────────────────
        kv_result  = KellyVaREngine.analyze(df, close_price, bt_result, stop)
        var_alarm  = kv_result['var_alarm']

        # ═══════════════════════════════════════════════════════════════════════
        # ★ MASTER DECISION ENGINE — TÜM MODÜLLER BİRLEŞİYOR ★
        # ═══════════════════════════════════════════════════════════════════════
        regime_str = 'BULL' if row.get('regime', 'BULL') == 'BULL' else 'BEAR'
        master     = MasterDecisionEngine.compute(
            scores_dict  = module_scores,
            regime       = regime_str,
            bist_df      = bist_df,
            var_alarm    = var_alarm,
            is_abc_wave  = is_abc_wave,
            net_ev       = net_ev,        # v7.3: NET beklenen getiri kanıtı
            ai_prob      = ai_stats.get('avg_shrunk', ai_prob),  # v7.3: AI olasılık kanıtı (şrinksaj sonrası, çifte ceza yok)
            bt_net_wr    = bt_win,         # v7.3: maliyet-sonrası backtest kanıtı
        )

        final_score      = master['final_score']
        conviction_grade = master['conviction_grade']
        conviction_label = master['conviction_label']

        # ── DİNAMİK EXIT ─────────────────────────────────────────────────────
        exit_result = DynamicExitEngine.analyze(df, close_price, stop)

        # ── YARDIMCI STRİNGLER ───────────────────────────────────────────────
        wr_str   = f"{overnight_stats['win_rate']*100:.0f}%" if overnight_stats else "?"
        mg_str   = f"{overnight_stats['mean_gap']:+.2f}%"   if overnight_stats else "?"
        warn     = " ⚠️ZayıfKap" if close_strength < 0.35 else ""
        liq_warn = " ⚠️DüşükLik" if liq_score < CFG["MIN_LIQUIDITY_SCORE"] else ""
        veri_notu = "⚠️KapanışÖncesi" if partial_bar else "✓TamBar"   # v7.3

        # Veto varsa karara yansıt
        veto_str = ",".join(master['vetoes']) if master['vetoes'] else "✅Yok"

        # ── v7.5 SNIPER: açılışta ≥%hedef kanıtı (mevcut hiçbir hesabı değiştirmez) ──
        sn_edges = ({m: SniperGate.compute_edge(df, m) for m in SNIPER_PRESETS}
                    if CFG.get("SNIPER_ENABLED", True) else {})
        sn_edge  = sn_edges.get(SniperGate.active_mode(), {})
        sn_mkt  = SniperGate.market_state(bist_df)

        return {
            # ── KIMLIK ──────────────────────────────────────────────────────
            "Hisse"             : sym,
            "Fiyat"             : round(close_price, 2),

            # ── ★ ANA SKOR: MASTER DECISION ★ ───────────────────────────────
            "Conviction_Grade"  : conviction_grade,
            "Conviction_Skor"   : final_score,
            "Conviction_Label"  : conviction_label,
            "Regime"            : master['regime_used'],
            "Conflict_Ceza"     : f"-{master['penalty']:.1f}",
            "Veto"              : veto_str,
            "Guven_Araligi"     : f"±{master['conf_band']:.1f}",

            # ── MODÜL SKORLARI ────────────────────────────────────────────────
            "M_OvernightGap"    : f"{module_scores['overnight_gap']:.1f}",
            "M_KapanisGucu"     : f"{module_scores['close_strength']:.1f}",
            "M_Mum"             : f"{module_scores['candle']:.1f}",
            "M_AI"              : f"{module_scores['ai_ensemble']:.1f}",
            "M_Math"            : f"{module_scores['math_signals']:.1f}",
            "M_MTF"             : f"{module_scores['mtf_wyckoff_vsa']:.1f}",
            "M_SMC"             : f"{module_scores['smc']:.1f}",
            "M_Backtest"        : f"{module_scores['backtest']:.1f}",
            "M_Mikro"           : f"{module_scores['microstructure']:.1f}",
            "M_Elliott"         : f"{ew_score:.1f}({ew_label})",
            "M_Profile"         : f"{module_scores['market_profile']:.1f}",
            "M_Diverjans"       : f"{div_score:.1f}",
            "M_Fibonacci"       : f"{fib_score:.1f}",
            "M_StatEdge"        : f"{stat_score:.1f}",
            "M_Intermarket"     : f"{im_score:.1f}",

            # ── TEKNİK SEVİYELER ─────────────────────────────────────────────
            "Stop_Loss"         : stop if stop else "-",
            "TP1"               : exit_result['tp1'] if exit_result['tp1'] else "-",
            "TP2"               : exit_result['tp2'] if exit_result['tp2'] else "-",
            "TP3"               : exit_result['tp3'] if exit_result['tp3'] else "-",
            "Chandelier_Stop"   : exit_result['chandelier'] if exit_result['chandelier'] else "-",
            "R/R"               : f"1:{rr:.1f}" if rr else "-",
            "ATR"               : exit_result['atr'],
            "Trend"             : trend,

            # ── OVERNIGHT SPESİFİK ────────────────────────────────────────────
            "Kapaniş_Gucu"      : f"{close_strength:.0%}{warn}",
            "Gap_WinRate"       : wr_str,
            "Ort_Gap"           : mg_str,
            "Net_EV"            : f"{net_ev:+.2f}%",          # v7.3: maliyet sonrası beklenen getiri
            "AI_OOS_Isabet"     : f"{ai_stats.get('oos_acc', 0.5)*100:.0f}%",  # v7.3: modelin dürüst isabeti
            "Veri_Notu"         : veri_notu,                  # v7.3: kısmi bar uyarısı
            "Mum_Formasyon"     : ",".join(candle_patterns) if candle_patterns else "-",

            # ── AI & SİNYALLER ────────────────────────────────────────────────
            "AI_Guven"          : f"{int(ai_prob*100)}%",
            "AI_Risk(Std)"      : f"{ai_unc:.2f}",
            "Aktif_Sinyal"      : ",".join(active_sigs[:3]) if active_sigs else "-",
            "SMC_Sinyal"        : ",".join(smc_sigs) if smc_sigs else "-",
            "Diverjans"         : ",".join(div_sigs) if div_sigs else "-",
            "Fib_Seviye"        : ",".join(fib_hits[:2]) if fib_hits else "-",

            # ── BACKTEST ──────────────────────────────────────────────────────
            "BT_WinRate"        : f"{bt_win:.0%}",
            "BT_AvgRet"         : f"{bt_ret:+.2f}%",
            "BT_Etiket"         : bt_result['label'],
            "Stat_Edge"         : stat_label,
            "Percentile"        : f"P{percentile:.0f}",

            # ── MİKROYAPI & INTERMARKET ───────────────────────────────────────
            "VWAP_Durum"        : ms_data.get('vwap_label', '-'),
            "Alim_Basinci"      : f"{ms_data.get('buy_pressure', 0):.0%}",
            "RS_BIST5d"         : f"{im_data.get('rs_5d', 0):+.1f}%",
            "RS_BIST20d"        : f"{im_data.get('rs_20d', 0):+.1f}%",

            # ── KELLY + VAR ───────────────────────────────────────────────────
            "Kelly_Pct"         : f"%{kv_result['kelly_pct']:.1f}",
            "Gece_VaR"          : f"%{kv_result['var95']:.1f}",
            "Pozisyon_TL"       : f"{kv_result['pos_tl']:,.0f}₺",
            "Pozisyon_Lot"      : kv_result['pos_lot'],

            # ── MARKET PROFİL ─────────────────────────────────────────────────
            "POC"               : mp_data.get('poc', '-'),
            "VAH"               : mp_data.get('vah', '-'),
            "VAL"               : mp_data.get('val', '-'),

            # ── MANİPÜLASYON ──────────────────────────────────────────────────
            "Manipulasyon"      : manip_reason + liq_warn,

            # ── GİZLİ (sıralama için) ─────────────────────────────────────────
            "_conviction_score" : final_score,
            "_net_ev"           : net_ev,           # v7.3: ikincil sıralama anahtarı
            "_ai_score"         : ai_score_val,
            "_ai_time"          : ai_time,

            # ── v7.5 SNIPER (ek, gizli alanlar) ──────────────────────────────
            "_sn_edge"          : sn_edge,
            "_sn_edges"         : sn_edges,
            "_sn_mkt"           : sn_mkt,
            "_sn_ai"            : float(ai_stats.get('avg_shrunk', 0.5)),
            "_sn_ai_oos"        : float(ai_stats.get('oos_acc', 0.5)),
            "_sn_bt_wr"         : float(bt_win),
            "_sn_bt_n"          : int(bt_result.get('sample_n', 0)),
            "_sn_vetoes"        : list(master['vetoes']),
        }

    except Exception as e:
        return None

# =============================================================================
# 16. RAPOR YAZICI (v6.0 — Tam Profesyonel Görünüm)
# =============================================================================
def print_final_report(final_data, regime, total_time):
    if not final_data:
        cprint("\n❌ Rapor için yeterli veri bulunamadı.", C.RED, bold=True)
        return

    sniper_annotate(final_data)   # v7.5: Sniper kapı sonuçlarını ekle (mevcut alanlara dokunmaz)
    df = pd.DataFrame(final_data)
    # v7: conviction_score'a göre sırala
    # v7.3: eşit skorda NET EV (maliyet sonrası beklenen getiri) tie-break
    if '_conviction_score' in df.columns:
        if '_net_ev' in df.columns:
            df = df.sort_values(['_conviction_score', '_net_ev'], ascending=False).reset_index(drop=True)
        else:
            df = df.sort_values('_conviction_score', ascending=False).reset_index(drop=True)

    # ── TABLO 1: CONVICTION SKORLARI ─────────────────────────────────────────
    conv_cols = [
        "Hisse", "Fiyat", "Conviction_Grade", "Conviction_Skor", "Sniper", "Gap1_P",
        "Net_EV", "Regime", "Conflict_Ceza", "Veto", "Guven_Araligi",
        "Stop_Loss", "TP1", "TP2", "TP3", "Chandelier_Stop", "R/R",
    ]

    # ── TABLO 2: MODÜL SKORLARI (Master Decision breakdown) ───────────────────
    mod_cols = [
        "Hisse",
        "M_OvernightGap", "M_KapanisGucu", "M_Mum", "M_AI", "M_Math",
        "M_MTF", "M_SMC", "M_Backtest", "M_Mikro",
        "M_Elliott", "M_Profile", "M_Diverjans", "M_Fibonacci",
        "M_StatEdge", "M_Intermarket",
    ]

    # ── TABLO 3: İSTİHBARAT PANELİ ───────────────────────────────────────────
    intel_cols = [
        "Hisse", "Gap_WinRate", "Kapaniş_Gucu", "Mum_Formasyon",
        "SMC_Sinyal", "Diverjans", "Fib_Seviye",
        "VWAP_Durum", "Alim_Basinci", "RS_BIST5d", "RS_BIST20d",
        "BT_WinRate", "BT_AvgRet", "Stat_Edge", "Percentile",
    ]

    # ── TABLO 4: RİSK & POZİSYON ─────────────────────────────────────────────
    risk_cols = [
        "Hisse", "Fiyat", "ATR", "Gece_VaR", "Kelly_Pct",
        "Pozisyon_TL", "Pozisyon_Lot", "POC", "VAH", "VAL", "Manipulasyon",
    ]

    banner("🌙 FİNAL RAPOR — BIST OVERNIGHT TARAMA v7.3 REALISM (Hedge Fund Grade)", C.GREEN)

    now          = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    regime_label = "🐂 BOĞA" if regime == "BULL" else "🐻 AYI"
    portfolio_k  = CFG["PORTFOLIO_SIZE"] // 1000
    a_plus_count = len(df[df.get('Conviction_Grade', pd.Series(dtype=str)) == 'A+']) if 'Conviction_Grade' in df.columns else 0
    a_count      = len(df[df.get('Conviction_Grade', pd.Series(dtype=str)) == 'A'])  if 'Conviction_Grade' in df.columns else 0

    cprint(f"  📅 {now} | Rejim: {regime_label} | Süre: {total_time:.0f}sn | "
           f"{len(df)} Hisse | Portföy: {portfolio_k}K TL | "
           f"A+ Adaylar: {a_plus_count} | A Adaylar: {a_count}\n", C.YELLOW)

    # ── TABLO 1 ───────────────────────────────────────────────────────────────
    cprint("━━━ 🏆 TABLO 1: MASTER CONVICTION SKORLARI + EXIT SEVİYELERİ ━━━",
           C.GREEN, bold=True)
    avail1 = [c for c in conv_cols if c in df.columns]
    print(tabulate(df[avail1], headers='keys', tablefmt='psql',
                   showindex=True, floatfmt='.1f'))

    # ── TABLO 2 ───────────────────────────────────────────────────────────────
    cprint("\n━━━ 🔬 TABLO 2: 15 MODÜL SKOR DETAYI (Master Decision Breakdown) ━━━",
           C.CYAN, bold=True)
    avail2 = [c for c in mod_cols if c in df.columns]
    print(tabulate(df[avail2], headers='keys', tablefmt='psql',
                   showindex=True))

    # ── TABLO 3 ───────────────────────────────────────────────────────────────
    cprint("\n━━━ 🏦 TABLO 3: İSTİHBARAT PANELİ (SMC+Diverjans+Fib+Edge) ━━━",
           C.MAGENTA, bold=True)
    avail3 = [c for c in intel_cols if c in df.columns]
    print(tabulate(df[avail3], headers='keys', tablefmt='psql',
                   showindex=True))

    # ── TABLO 4 ───────────────────────────────────────────────────────────────
    cprint("\n━━━ 🛡️ TABLO 4: RİSK & POZİSYON YÖNETİMİ (Kelly+VaR+Profile) ━━━",
           C.RED, bold=True)
    avail4 = [c for c in risk_cols if c in df.columns]
    print(tabulate(df[avail4], headers='keys', tablefmt='psql',
                   showindex=True, floatfmt='.2f'))

    # ── CONVICTION LİSTESİ ────────────────────────────────────────────────────
    # v7.3: A+/A listesi artık pozitif NET EV şartı da ister. B+'lar gösterilir
    # ama "kanıt tamamlanmadı" etiketiyle.
    if 'Conviction_Grade' in df.columns:
        top_candidates = df[df['Conviction_Grade'].isin(['A+', 'A', 'B+'])].copy()
        # A/A+ için NET EV > 0 kilidi (aşağıda satır satır işaretlenir)
    else:
        top_candidates = df.head(5)

    cprint("\n" + "═"*105, C.GREEN)
    cprint("🏆 v7.3 OVERNIGHT ALİM LİSTESİ — Conviction A+/A Hisseler (kanıt-kilitli):", C.YELLOW, bold=True)
    cprint("   Kural: A+/A + Veto YOK + VaR <%3 + NET EV pozitif = girilebilir\n", C.DIM)

    if len(top_candidates) > 0:
        for rank, (_, r) in enumerate(top_candidates.head(6).iterrows(), 1):
            grade     = str(r.get('Conviction_Grade', '-'))
            score_val = r.get('Conviction_Skor', 0)
            veto      = str(r.get('Veto', '?'))
            var_str   = str(r.get('Gece_VaR', '?'))
            ev_str    = str(r.get('Net_EV', '-'))
            tp1_str   = str(r.get('TP1', '-'))
            stop_str  = str(r.get('Stop_Loss', '-'))

            # v7.3: NET EV negatifse A/A+ bile olsa kesin girme işareti
            ev_flag = ""
            try:
                if float(ev_str.replace('%', '')) < 0:
                    ev_flag = " 🔴EV<0!"
            except Exception:
                pass

            # Renk: A+=yeşil, A=cyan, B+=sarı
            if grade == 'A+':   color = C.GREEN
            elif grade == 'A':  color = C.CYAN
            else:               color = C.YELLOW

            icon = '🥇' if rank==1 else '🥈' if rank==2 else '🥉' if rank==3 else f'{rank}.'
            cprint(
                f"  {icon} [{grade}] {r['Hisse']:8s} | "
                f"Skor:{score_val:>5.1f} | NetEV:{ev_str:>7s}{ev_flag} | "
                f"Veto:{veto:>15s} | Stop:{stop_str:>8s} | TP1:{tp1_str:>8s} | "
                f"VaR:{var_str:>5s} | Kelly:{r.get('Kelly_Pct','-'):>5s} | "
                f"Lot:{r.get('Pozisyon_Lot','-'):>6} | "
                f"BT:{r.get('BT_WinRate','-'):>5s} | Elliott:{r.get('M_Elliott','-'):>15s}",
                color
            )
    else:
        cprint("  ⚠️  Bu gün Conviction A/A+ hissesi bulunamadı. Riski azaltın.", C.YELLOW)

    # ── SABAH ÇIKIŞ PROTOKOLÜ ─────────────────────────────────────────────────
    if len(top_candidates) > 0:
        best = top_candidates.iloc[0]
        cprint(f"\n  📋 SABAH ÇIKIŞ PROTOKOLÜ — {best['Hisse']}:", C.CYAN, bold=True)
        cprint(f"     🟢 Gap ≥%1.5  → Açılışta TP1'de %40 sat, kalan için Chandelier Stop izle", C.DIM)
        cprint(f"     🟡 Gap %0-1.5 → 5dk bekle, alım baskısı varsa tut, yoksa %50 çık", C.DIM)
        cprint(f"     🟠 Gap -%0-1  → Anında %50 çık, 5dk sonra piyasayı değerlendir", C.DIM)
        cprint(f"     🔴 Gap <%−1   → TAMAMINI ANINDA KAPAT — kayıp limitini koru!", C.RED)

    # ── KARAR KILAVUZU ────────────────────────────────────────────────────────
    cprint("\n" + "─"*105, C.YELLOW)
    cprint("📖 v7.3 KARAR KILAVUZU (kanıt-kilitli):", C.CYAN, bold=True)
    cprint("  A+ (68+) + Veto YOK + VaR<%2 + NetEV>+0.05  → Tam pozisyon (Kelly önerisi)", C.GREEN)
    cprint("  A  (55+) + Veto YOK + VaR<%3 + NetEV>+0.05  → %75 pozisyon",                  C.CYAN)
    cprint("  B+ (43+) + Veto≤1   + VaR<%3                → %50 pozisyon (deneme girişi)",   C.YELLOW)
    cprint("  B  (32+) veya Veto≥2 veya NetEV<0           → Geç — risk/ödül yeterli değil", C.YELLOW)
    cprint("  C/D veya VaR Alarm veya NegatifEV veto      → KESİNLİKLE GIRME",              C.RED)
    cprint("\n⚠️  EVRENSEL KURALLAR:", C.RED, bold=True)
    cprint("  • NetEV satırı negatifse: sistem İÇİNDE BULUNAN matematik bu işlemi", C.DIM)
    cprint("    para kaybettiriyor diyor — teknik tablo ne gösterirse göstersin girme.", C.DIM)
    cprint("  • AI_OOS_Isabet %50'nin altındaysa model bu hissede kanıt üretmemiş demektir.", C.DIM)
    cprint("  • Elliott W5/ABC sinyali varsa sistem otomatik veto koyar — dinle.", C.DIM)
    cprint("  • Conflict_Ceza > 10 ise modüller çelişiyor → skor güvenilmez.", C.DIM)
    cprint("  • Backtest A/A+ + StatEdge A/A+ olmadan A+ conviction bile riskli.", C.DIM)
    cprint("  • Aynı anda 3+ hissede A+ skor varsa portföy ısısını kontrol et.", C.DIM)
    cprint("  • Piyasada sürpriz gelişme varsa tüm açık pozisyonları kapat.", C.RED)
    cprint("  • v7.3: Tüm başarı oranları İŞLEM MALİYETİ (%{:.2f} gidiş-dönüş) SONRASI".format(CFG.get('TX_COST_ROUNDTRIP_PCT', 0.25)), C.DIM)
    cprint("    hesaplanır — rapor artık gerçekçi nettir.", C.DIM)
    cprint("═"*105 + "\n", C.GREEN)
    _print_sniper_preview(df)

# =============================================================================
# 17. ANA PROGRAM
# =============================================================================
def main():
    total_start = time.time()
    total_cores = cpu_count()

    banner("🌙 BIST OVERNIGHT TARAMA SİSTEMİ v7.3 — HEDGE FUND GRADE + REALISM PATCH", C.CYAN)
    now = datetime.datetime.now()
    cprint(f"  [Saat]     {now.strftime('%H:%M:%S')} | "
           f"{'⚡ KAPANIŞA YAKIN — İDEAL ÇALIŞMA ZAMANI!' if 17 <= now.hour <= 18 else '⏰ İdeal çalışma saati: 17:40-17:55'}", C.YELLOW)
    cprint(f"  [Donanım]  {total_cores} CPU Çekirdeği", C.YELLOW)
    cprint(f"  [AI]       XGBoost + LightGBM + RF + GBM + MLP | Purged Walk-Forward doğrulama (v7.3)", C.YELLOW)
    cprint(f"  [v5/6]     Wyckoff+VSA+Harmonik(MTF) | SMC | BacktestVal | Microstructure | Kelly+VaR", C.GREEN)
    cprint(f"  [v7 YENİ]  ElliottWave | MarketProfile(TPO) | MultiDiverjans | FibConfluence", C.CYAN)
    cprint(f"  [v7 YENİ]  StatisticalEdge | Intermarket | ★ Regime-Adaptive MasterDecisionEngine ★", C.CYAN)
    cprint(f"  [v7.3]     REALISM: Maliyet modeli | Net EV | Kanıt-kilitli A/A+ | Kısmi bar düzeltmesi", C.MAGENTA)
    if is_pre_close_now():
        cprint("  [v7.3]     ⚠️ Kapanış öncesi mod aktif: son barın hacmi günsonuna projeksiyonlanıyor", C.ORANGE)
    cprint(f"  [Portföy]  {CFG['PORTFOLIO_SIZE']:,}₺ | Max Pozisyon:%{CFG['MAX_POSITION_PCT']*100:.0f} | "
           f"VaR Limit:%{CFG['MAX_OVERNIGHT_VAR_PCT']} | Conviction: A+/A/B+/B/C/D", C.YELLOW)
    print()

    tv = TvDatafeed()

    cprint(">>> BIST100 Referans Verisi İndiriliyor...", C.DIM)
    bist_df = safe_api_call(tv.get_hist, symbol=CFG["BIST100_SYMBOL"],
                             exchange='BIST', interval=Interval.in_daily, n_bars=200)
    if bist_df is not None:
        bist_df.columns = [str(c).lower() for c in bist_df.columns]

    regime_detector = MarketRegimeDetector(tv)
    regime = regime_detector.detect()
    print()

    scan_results = run_all_scans_parallel()
    print()

    top_candidates = aggregate_results(scan_results, regime)

    if top_candidates.empty:
        cprint("❌ Filtreleri geçen hisse bulunamadı.", C.RED, bold=True)
        return

    banner(f"ADIM 3: {len(top_candidates)} ADAY — v7.3 HEDGE FUND GRADE + REALISM ANALİZ", C.BLUE)
    cprint("  [v4-6] Overnight|Mum|GapStats|AI|MTF|SMC|Backtest|Microstructure|Kelly+VaR", C.DIM)
    cprint("  [v7]   ElliottWave|MarketProfile|Diverjans|Fibonacci|StatEdge|Intermarket", C.CYAN)
    cprint("  [v7.3] Maliyet-sonrası Net EV | AI OOS isabeti | Kanıt-kilitli A/A+", C.MAGENTA)
    cprint("  [★]    Regime-Adaptive MasterDecisionEngine → Conviction A+/A/B+/B/C/D\n", C.GREEN)

    ai_engine = OvernightAIEngine()

    total_cands = len(top_candidates)
    analysis_workers = min(CFG["MAX_WORKERS_SCAN"], total_cands)

    # ── TV BAĞLANTI HAVUZU ──────────────────────────────────────────────────────
    # Her worker için ayrı TvDatafeed nesnesi önceden oluşturulur.
    # Böylece uyarı sadece analysis_workers kadar (1 kez değil her istekte) görünür.
    import queue as _queue, logging as _logging
    # tvDatafeed uyarılarını sadece 1 kez göster
    _tv_logger = _logging.getLogger("tvDatafeed.main")
    _tv_logger.setLevel(_logging.ERROR)   # WARNING bastır, sadece ERROR göster

    tv_pool = _queue.Queue()
    for _ in range(analysis_workers):
        tv_pool.put(TvDatafeed())
    _tv_logger.setLevel(_logging.WARNING)  # Sonraki olası uyarılar için geri aç

    # ── RATE LIMIT KORUMASI ────────────────────────────────────────────────────
    # Aynı anda en fazla 4 API isteği gönderilir (TradingView rate limit koruması).
    # MAX_WORKERS_SCAN değişmez, sadece eş zamanlı API isteği sınırlanır.
    _api_semaphore = threading.Semaphore(4)

    def _analyze_worker(args):
        """Thread-safe hisse analizi — havuzdan TV bağlantısı alır, bitince geri bırakır."""
        idx, row = args
        sym = row['symbol']

        # Havuzdan bağlantı al (boşalana kadar bekler)
        tv_local = tv_pool.get()
        try:
            cprint(f"  [{idx+1:2d}/{total_cands}] {sym} analiz ediliyor...", C.DIM)

            # API isteğini semaphore ile yavaşlat (rate limit koruması)
            with _api_semaphore:
                time.sleep(CFG["API_SLEEP"])   # Mevcut API_SLEEP değerini kullan
                result = analyze_stock_overnight(row, tv_local, ai_engine, bist_df)
        finally:
            tv_pool.put(tv_local)   # Bağlantıyı her halükarda havuza geri bırak

        if result:
            ai_t  = result.pop('_ai_time', 0)
            grade = result.get('Conviction_Grade', '-')
            score = result.get('Conviction_Skor', 0)
            veto  = result.get('Veto', '?')
            try:
                var_val = float(str(result.get('Gece_VaR','%0')).replace('%','') or 0)
                var_tag = " 🔴VaR!" if var_val > CFG["MAX_OVERNIGHT_VAR_PCT"] else ""
            except:
                var_tag = ""
            grade_color = (C.GREEN if grade in ('A+','A') else
                           C.YELLOW if grade in ('B+','B') else C.RED)
            cprint(
                f"       ✅ [{grade}] {score:>5.1f}puan | "
                f"Veto:{veto:>15s} | "
                f"Elliott:{result.get('M_Elliott','-'):>12s} | "
                f"BT:{result.get('BT_WinRate','-'):>5s} | "
                f"VaR:{result.get('Gece_VaR','-')}{var_tag} | "
                f"SMC:{result.get('SMC_Sinyal','-')[:12]} | "
                f"Div:{result.get('Diverjans','-')[:10]} ({ai_t:.1f}sn)",
                grade_color
            )
            return (idx, result)
        else:
            cprint(f"       ⬜ Elendi (manipülasyon/veri/math/R-R filtresi)", C.DIM)
            return (idx, None)

    cprint(f"  ⚡ {total_cands} hisse {analysis_workers} worker | max 4 eş zamanlı API isteği ile analiz ediliyor...", C.CYAN, bold=True)
    raw_results = []
    with ThreadPoolExecutor(max_workers=analysis_workers) as executor:
        args_list = [(idx, row) for idx, row in top_candidates.iterrows()]
        futures = {executor.submit(_analyze_worker, args): args[0] for args in args_list}
        for future in as_completed(futures):
            try:
                raw_results.append(future.result(timeout=120))
            except Exception:
                pass

    # Orijinal sıralamayı koru (raporun tutarlı olması için)
    raw_results.sort(key=lambda x: x[0])
    final_data = [r for _, r in raw_results if r is not None]

    total_time = time.time() - total_start
    print()
    print_final_report(final_data, regime, total_time)



# =============================================================================
# KAPANIŞA YAKIN — EK İMPORTLAR
# (tarama_v7'de bulunmayan; kapanışa_yakın.py'nin gerektirdiği kütüphaneler)
# =============================================================================
try:
    import yfinance as yf
except ImportError:
    _pip_install_smart("yfinance")
    import yfinance as yf

from sklearn.model_selection import train_test_split as train_test_split

# pandas_ta ve lgb zaten tarama_v7 tarafından yüklendi;
# burada tekrar import etmeye gerek yok.

# =============================================================================
# KAPANIŞA YAKIN — FONKSİYONLAR
# (orijinal kapanışa_yakın.py'den kopyalandı; yalnızca isim çakışmasını
#  önlemek için fonksiyon adlarına kk_ ön eki eklendi)
# =============================================================================
def kk_get_yahoo_data(symbol):
    ticker = f"{symbol}.IS"
    stock = yf.Ticker(ticker)
    df = stock.history(period="730d", interval="1h")

    if df is None or df.empty:
        raise ValueError(f"Veri çekilemedi. {symbol} sembolü hatalı olabilir.")

    df = df.reset_index()
    df.rename(columns={'Datetime': 'date', 'Date': 'date', 'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'}, inplace=True)

    if df['date'].dt.tz is not None:
        df['date'] = df['date'].dt.tz_convert('Europe/Istanbul').dt.tz_localize(None)
    else:
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize('UTC').dt.tz_convert('Europe/Istanbul').dt.tz_localize(None)

    df = df.set_index('date').between_time('09:55', '18:15').reset_index()
    return df

def kk_feature_engineering(df):
    df['date_only'] = df['date'].dt.date

    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['vol_price'] = df['typical_price'] * df['volume']

    df['cum_vol'] = df.groupby('date_only')['volume'].cumsum()
    df['cum_vol_price'] = df.groupby('date_only')['vol_price'].cumsum()
    df['VWAP'] = df['cum_vol_price'] / df['cum_vol']
    df['vwap_distance_pct'] = ((df['close'] - df['VWAP']) / df['VWAP']) * 100

    df['RSI'] = ta.rsi(df['close'], length=14)

    df['vol_ma_5'] = df['volume'].rolling(window=5).mean()
    df['volume_surge_pct'] = ((df['volume'] - df['vol_ma_5']) / df['vol_ma_5']) * 100

    daily_closes = df.groupby('date_only')['close'].last().shift(1).reset_index()
    daily_closes.rename(columns={'close': 'prev_day_close'}, inplace=True)
    df = pd.merge(df, daily_closes, on='date_only', how='left')
    df['from_prev_close_pct'] = ((df['close'] - df['prev_day_close']) / df['prev_day_close']) * 100

    df.dropna(inplace=True)
    return df

def kk_create_target_variable(df):
    """
    v7.3 REALISM FIX: Eski hedef "ertesi sabah en yükseği ≥2% üstünde" idi.
    Bu hedef ihtimalleri sistematik olarak şişiriyordu: sabah high'ından satış
    yapacağınızı varsayıyor ama gerçek strateji AÇILIŞTA satıyor.
    Yeni hedef, birebir gerçek stratejiyle aynı: ertesi günün İLK BAR
    AÇILIŞI, bugünkü kapanışın maliyet üstünde mi?
    (Tek yön maliyeti ~%0.125; gidiş-dönüş %0.25 CFG'den okunur.)
    """
    df['hour'] = df['date'].dt.hour

    eod_data = df[df['hour'] >= 17].groupby('date_only').last().reset_index()

    # v7.3: ertesi günün açılışı = o günün ilk barının open değeri
    day_open = (df.sort_values('date')
                  .groupby('date_only')['open'].first()
                  .reset_index()
                  .rename(columns={'open': 'next_day_open', 'date_only': 'next_date'}))

    trading_days = pd.DataFrame({'date_only': sorted(df['date_only'].unique())})
    trading_days['next_date'] = trading_days['date_only'].shift(-1)

    model_df = pd.merge(eod_data, trading_days, on='date_only', how='left')
    model_df = pd.merge(model_df, day_open, on='next_date', how='inner')

    cost_mult = 1 + CFG.get("TX_COST_ROUNDTRIP_PCT", 0.25) / 200.0  # tek yön maliyet
    model_df['target'] = np.where(
        model_df['next_day_open'] > model_df['close'] * cost_mult, 1, 0
    )
    return model_df

def kk_train_and_predict(model_df, current_features):
    features = ['vwap_distance_pct', 'RSI', 'volume_surge_pct', 'from_prev_close_pct']
    X = model_df[features]
    y = model_df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)

    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.01,
        'num_leaves': 15,
        'max_depth': 4,
        'min_data_in_leaf': 20,
        'verbose': -1
    }

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_eval],
        num_boost_round=150,
        callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)]
    )

    latest_data = current_features[features].iloc[-1:]
    prob = model.predict(latest_data)[0]

    return prob



# =============================================================================
# 18. v7.4 PRO TERMINAL: PAKET YÖNETİCİSİ & VERİ YAKALAYICI (PYTHON 3.13 UYUMLU)
# =============================================================================
GUI_REQUIRED_PACKAGES = [
    # (pip paketi, python import adı, zorunlu_mu)
    ("bottleneck>=1.5.0",                           "bottleneck",           False),
    ("tradingview-screener",                        "tradingview_screener", False),
    ("pandas_ta",                                   "pandas_ta",            False),
    ("scikit-learn",                                "sklearn",              True),
    ("tabulate",                                    "tabulate",             True),
    ("joblib",                                      "joblib",               True),
    ("xgboost",                                     "xgboost",              False),
    ("lightgbm",                                    "lightgbm",             True),
    ("git+https://github.com/rongardF/tvdatafeed",  "tvDatafeed",           False),
    ("yfinance",                                    "yfinance",             True),
    ("openpyxl",                                    "openpyxl",             False),
]

def _module_available(module_name):
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False

def install_required_packages(log_fn=print):
    log_fn("📦 PAKET KONTROLÜ (Python 3.13 + Dahili Fallback Destekli) " + "─" * 28)
    missing = []
    for pkg, mod, is_strict in GUI_REQUIRED_PACKAGES:
        if _module_available(mod):
            log_fn(f"  ✅ {pkg} (kurulu)")
        else:
            missing.append((pkg, mod, is_strict))

    if not missing:
        log_fn("  🎉 Tüm paketler kurulu ve doğrulandı.")
        return True

    log_fn(f"  📥 {len(missing)} paket kontrol ediliyor / kuruluyor...")
    all_strict_ok = True
    for pkg, mod, is_strict in missing:
        log_fn(f"  ⏳ kuruluyor: {pkg}")
        ok = _pip_install_smart(pkg)
        importlib.invalidate_caches()
        if ok and _module_available(mod):
            log_fn(f"  ✅ {pkg} — KURULDU")
        else:
            if not is_strict:
                log_fn(f"  🛡️ {pkg} — DAHİLİ MOTOR AKTİF (harici pakete gerek yok)")
            else:
                log_fn(f"  ❌ {pkg} — KURULAMADI (pip install {pkg})")
                all_strict_ok = False

    if all_strict_ok:
        log_fn("  🎉 Sistem taramaya tamamen hazır.")
    return all_strict_ok


# =============================================================================
# 19. v7.4 PRO TERMINAL: PİPELINE VE CANLI VERİ KÖPRÜSÜ
# =============================================================================
_ALIM_HISSELERI = []
_SON_ANALIZ_VERILERI = []
_SON_ASAMA2_VERILERI = []
_SON_REJIM = "BULL"
_SON_SURE = 0.0

def run_stage2(hisseler, callback_fn=None):
    """Aşama 2 — Kapanışa Yakın Saatlik Momentum & LightGBM Gap-Up Olasılık Analizi."""
    global _SON_ASAMA2_VERILERI
    _SON_ASAMA2_VERILERI = []

    if not hisseler:
        print("\n[!] v7.3 ALİM LİSTESİ boş — Kapanışa Yakın (Aşama 2) analizi atlandı.")
        return []

    print("\n\n" + "█"*75)
    print("█" + " "*73 + "█")
    print("█" + "    KAPANIŞA YAKIN — SAATLİK MOMENTUM & GAP-UP ANALİZİ (AŞAMA 2)     " + " "*4 + "█")
    print("█" + ("    Hedef Adaylar (" + str(len(hisseler)) + " hisse): " + ", ".join(hisseler)).ljust(73) + "█")
    print("█" + "    v7.3 Realism: Hedef = Ertesi gün İLK AÇILIŞ > Kapanış + Maliyet     " + " "*2 + "█")
    print("█" + " "*73 + "█")
    print("█"*75)
    print(f"\n[!] Toplam {len(hisseler)} hisse için saatlik Yahoo Finance + LightGBM modeli çalıştırılıyor...\n")

    analiz_sonuclari = []

    for hisse in hisseler:
        print(f"{'='*55}")
        print(f"HEDEF: {hisse} Saatlik Veri Çekiliyor & Eğitiliyor...")
        try:
            df          = kk_get_yahoo_data(hisse)
            df_features = kk_feature_engineering(df)
            df_model    = kk_create_target_variable(df_features)

            if len(df_model) < 50:
                print(f"[-] {hisse} pas geçildi: Yeterli tarihsel veri yok ({len(df_model)} gün).")
            else:
                olasilik = kk_train_and_predict(df_model, df_features)
                yuzde    = round(olasilik * 100, 2)
                son_row  = df_features.iloc[-1]
                vwap_dist = round(float(son_row.get('vwap_distance_pct', 0.0)), 2)
                rsi_1h    = round(float(son_row.get('RSI', 50.0)), 1)
                vol_surge = round(float(son_row.get('volume_surge_pct', 0.0)), 1)
                prev_chg  = round(float(son_row.get('from_prev_close_pct', 0.0)), 2)

                durum = "🔥 GÜÇLÜ ONAY" if yuzde >= 60 else ("✅ ONAYLI" if yuzde >= 52 else "⚠️ ZAYIF")
                print(f"[+] {hisse} Tamamlandı -> Açılışta Net Kazanma Olasılığı: %{yuzde} ({durum})")

                item = {
                    "Hisse"               : hisse,
                    "Eğitim Günü"         : len(df_model),
                    "Gap-Up Olasılığı (%)": yuzde,
                    "Saatlik RSI"         : rsi_1h,
                    "VWAP Uzaklık (%)"    : vwap_dist,
                    "Hacim Patlaması (%)" : vol_surge,
                    "Günlük Değişim (%)"  : prev_chg,
                    "Aşama 2 Kararı"      : durum,
                }
                analiz_sonuclari.append(item)
        except Exception as e:
            print(f"[!] {hisse} analizinde hata atlandı: {e}")
            continue

    if analiz_sonuclari:
        analiz_sonuclari = sorted(
            analiz_sonuclari,
            key=lambda x: x["Gap-Up Olasılığı (%)"],
            reverse=True
        )
        _SON_ASAMA2_VERILERI = analiz_sonuclari
        print("\n\n" + "#"*65)
        print(" "*12 + "KAPANIŞ MOMENTUM LİDERLİK TABLOSU (AŞAMA 2)")
        print("#"*65)
        print(tabulate(analiz_sonuclari, headers="keys", tablefmt="fancy_grid"))
        print("#"*65 + "\n")
    else:
        print("\n[-] Listelenen hisselerin hiçbirinden geçerli bir Aşama 2 sonucu üretilemedi.")

    if callback_fn:
        try:
            callback_fn(analiz_sonuclari)
        except Exception:
            pass
    return analiz_sonuclari


def run_single_stock_deep_dive(sym, stage2_enabled=True, callback_stage1=None, callback_stage2=None):
    """Tek bir hisseyi 50 taramayı beklemeden doğrudan 15 modül + Aşama 2 ile analiz eder."""
    global _SON_ANALIZ_VERILERI, _SON_ASAMA2_VERILERI, _SON_REJIM, _SON_SURE
    t0 = time.time()
    sym = sym.strip().upper().replace(".IS", "")
    banner(f"🔍 TEK HİSSE DERİN ANALİZ MODU: {sym}", C.CYAN)

    tv = TvDatafeed()
    cprint(">>> BIST100 Referans Verisi ve Piyasa Rejimi Kontrol Ediliyor...", C.DIM)
    bist_df = safe_api_call(tv.get_hist, symbol=CFG["BIST100_SYMBOL"],
                             exchange='BIST', interval=Interval.in_daily, n_bars=250)
    if bist_df is not None:
        bist_df.columns = [str(c).lower() for c in bist_df.columns]

    regime_detector = MarketRegimeDetector(tv)
    regime = regime_detector.detect()
    _SON_REJIM = regime

    cprint(f">>> {sym} Günlük Verisi İndiriliyor...", C.CYAN)
    df_sym = safe_api_call(tv.get_hist, symbol=sym, exchange='BIST',
                           interval=Interval.in_daily, n_bars=30)
    if df_sym is None or df_sym.empty:
        cprint(f"❌ {sym} için TradingView verisi alınamadı! Sembol adını kontrol edin.", C.RED, bold=True)
        return

    df_sym.columns = [str(c).lower() for c in df_sym.columns]
    close_price = float(df_sym['close'].iloc[-1])
    prev_close = float(df_sym['close'].iloc[-2]) if len(df_sym) > 1 else close_price
    change_pct = ((close_price - prev_close) / (prev_close + 1e-9)) * 100

    row = {
        'symbol': sym,
        'close': close_price,
        'change': round(change_pct, 2),
        'Kaynaklar': ['Manuel_Analiz'],
        'Tarama_Sayisi': 1,
        'Agirlikli_Skor': 10,
        'regime': regime
    }

    ai_engine = OvernightAIEngine()
    cprint(f">>> {sym} için 15 Modül + AI Ensemble + MTF + SMC + Kelly/VaR Hesaplanıyor...", C.YELLOW)

    # Tek hisse analizinde likidite/gap hard filtrelerinin kullanıcıya gösterilmesi için esnek mod
    old_manip = CFG["MANIP_HARD_FILTER"]
    old_min_math = CFG["MIN_MATH_SIGNALS"]
    old_min_tl = CFG["MIN_AVG_TRADED_TL"]
    old_max_gap = CFG["MAX_TODAY_GAP_PCT"]
    try:
        CFG["MANIP_HARD_FILTER"] = False
        CFG["MIN_MATH_SIGNALS"] = 0
        CFG["MIN_AVG_TRADED_TL"] = 0
        CFG["MAX_TODAY_GAP_PCT"] = 99.0
        res = analyze_stock_overnight(row, tv, ai_engine, bist_df)
    finally:
        CFG["MANIP_HARD_FILTER"] = old_manip
        CFG["MIN_MATH_SIGNALS"] = old_min_math
        CFG["MIN_AVG_TRADED_TL"] = old_min_tl
        CFG["MAX_TODAY_GAP_PCT"] = old_max_gap

    total_time = time.time() - t0
    _SON_SURE = total_time

    if res:
        res.pop('_ai_time', None)
        res['Tarama_Sayisi'] = 1
        res['Agirlikli_Skor'] = 10
        res['Kaynak_Taramalar'] = "Manuel Derin Analiz"
        _SON_ANALIZ_VERILERI = [res]
        print_final_report([res], regime, total_time)
        if callback_stage1:
            callback_stage1([res], regime, total_time)
        if stage2_enabled:
            run_stage2([sym], callback_fn=callback_stage2)
    else:
        cprint(f"❌ {sym} analizi tamamlanamadı (yetersiz veri).", C.RED, bold=True)


def run_full_pipeline(run_stage2_enabled=True, callback_stage1=None, callback_stage2=None, callback_sniper=None,
                      run_timesfm_enabled=True, callback_timesfm=None):
    """
    TAM GÜNLÜK AKIŞ:
      Aşama 1 → v7.3 tarama (50 tarama + 15 modül + Master Decision Engine)
      Aşama 2 → Kapanışa Yakın analizi (yalnızca ALİM LİSTESİ, opsiyonel)
    """
    global _ALIM_HISSELERI, _SON_ANALIZ_VERILERI, _SON_ASAMA2_VERILERI, _SON_REJIM, _SON_SURE, _SON_TIMESFM_VERILERI
    _ALIM_HISSELERI = []
    _SON_ANALIZ_VERILERI = []
    _SON_ASAMA2_VERILERI = []
    _SON_TIMESFM_VERILERI = []
    _orijinal_pfr = print_final_report

    def _patched_pfr(final_data, regime, total_time):
        global _ALIM_HISSELERI, _SON_ANALIZ_VERILERI, _SON_REJIM, _SON_SURE
        _SON_REJIM = regime
        _SON_SURE = total_time
        if final_data:
            sniper_annotate(final_data)   # v7.5: kopyalar alınmadan ÖNCE Sniper alanları eklenir
            import pandas as _pd
            _df = _pd.DataFrame(final_data)
            if '_conviction_score' in _df.columns:
                if '_net_ev' in _df.columns:
                    _df = _df.sort_values(['_conviction_score', '_net_ev'], ascending=False).reset_index(drop=True)
                else:
                    _df = _df.sort_values('_conviction_score', ascending=False).reset_index(drop=True)
            _SON_ANALIZ_VERILERI = _df.to_dict('records')
            if CFG.get("SNIPER_ENABLED", True) and "_sn_tier" in _df.columns:
                # v7.5: Aşama-2 yalnızca Sniper kapılarından geçen kısa listeye uygulanır
                _sn = _df[_df["_sn_tier"].isin(["TAM_ONAY", "KOSULLU"])].sort_values("_sn_score", ascending=False)
                _ALIM_HISSELERI = _sn.head(int(CFG.get("SNIPER_MAX_PICKS", 2)) + 2)["Hisse"].tolist()
            else:
                if "Conviction_Grade" in _df.columns:
                    _top = _df[_df["Conviction_Grade"].isin(["A+", "A", "B+"])]
                else:
                    _top = _df.head(5)
                _ALIM_HISSELERI = _top.head(6)["Hisse"].tolist()
        else:
            _SON_ANALIZ_VERILERI = []
            _ALIM_HISSELERI = []

        _orijinal_pfr(final_data, regime, total_time)
        if callback_stage1:
            try:
                callback_stage1(_SON_ANALIZ_VERILERI, regime, total_time)
            except Exception:
                pass

    globals()['print_final_report'] = _patched_pfr
    try:
        if CFG.get("SNIPER_ENABLED", True):
            try:   # v7.5: önceki seçimlerin gerçek sonucunu ölç + karneyi göster
                sniper_journal_update()
                sniper_journal_summary()
            except Exception:
                pass
        main()
        if run_stage2_enabled:
            run_stage2(_ALIM_HISSELERI, callback_fn=callback_stage2)
        else:
            print("\n[!] Aşama 2 kullanıcı tarafından devre dışı bırakıldı.")
        if CFG.get("SNIPER_ENABLED", True):
            try:   # v7.5: FİNAL KARAR — 1-2 hisse veya "bugün işlem yok"
                _sel = sniper_select(_SON_ANALIZ_VERILERI,
                                     _SON_ASAMA2_VERILERI if run_stage2_enabled else None)
                print_sniper_final(_sel, stage2_used=bool(run_stage2_enabled and _SON_ASAMA2_VERILERI))
                sniper_journal_append(_sel)
                if callback_sniper:
                    callback_sniper(_sel)
            except Exception as _sn_err:
                print(f"⚠️ Sniper final karar hatası: {_sn_err}")
        if run_timesfm_enabled and CFG.get("TIMESFM_ENABLED", True):
            try:   # v7.6: Aşama 3 — çıktıdaki TÜM hisseler (Sniper RED dahil) için TimesFM tahmini
                run_timesfm_stage(_SON_ANALIZ_VERILERI, callback_fn=callback_timesfm)
            except Exception as _tf_err:
                print(f"⚠️ TimesFM tahmin katmanı hatası: {_tf_err}")
    finally:
        globals()['print_final_report'] = _orijinal_pfr


# =============================================================================
# 19b. v7.6 TIMESFM TAHMİN KATMANI (AŞAMA 3)
#
#  Tarama + Sniper + Aşama-2 BİTTİKTEN SONRA, ekrana çıkan TÜM hisselere (Sniper'da
#  TAM ONAY / KOŞULLU / RED fark etmeksizin) Google Research'ün TimesFM zaman-serisi
#  modeliyle geçmiş fiyat verisinden YÜKSELİŞ TAHMİNİ yapar ve ayrı bir tablo basar.
#
#  ÖNEMLİ: Bu katman hiçbir mevcut tarama / modül / AI / Sniper kararını DEĞİŞTİRMEZ.
#  Yalnızca onların çıktısını okur ve yanına "ek görüş" üretir.
#  TimesFM tek değişkenli (yalnızca geçmiş fiyat), sıfır-atış (zero-shot) bir modeldir:
#  haber, hacim, gap yapısı ya da hissenin KENDİ açılış istatistiğini bilmez.
#  Tahmin hedefi "D+1 KAPANIŞ"tır (açılış değil) — bu yüzden Sniper'ın yerine değil,
#  yanında okunmalıdır.
# =============================================================================
CFG.update({
    "TIMESFM_ENABLED"     : True,                              # False → bu katman tamamen atlanır
    "TIMESFM_REPO"        : "google/timesfm-2.5-200m-pytorch", # Hugging Face model deposu
    "TIMESFM_HORIZON"     : 5,                                 # Kaç iş günü ilerisi tahmin edilsin (D+1 her zaman ayrıca verilir)
    "TIMESFM_CONTEXT"     : 512,                               # Modele verilecek son N günlük kapanış (32'nin katı)
    "TIMESFM_MIN_HISTORY" : 120,                               # Bundan az günlük veri varsa hisse atlanır
    "TIMESFM_MAX_STOCKS"  : 40,                                # Tek seferde en çok kaç hisse
    "TIMESFM_UP_PROB"     : 0.55,                              # "YÜKSELİŞ" için min. P(D+1 > bugünkü fiyat)
    "TIMESFM_STRONG_PROB" : 0.70,                              # "GÜÇLÜ YÜKSELİŞ" için min. olasılık
    "TIMESFM_STRONG_PCT"  : 0.50,                              # "GÜÇLÜ YÜKSELİŞ" için min. D+1 beklenen getiri (%)
})

_SON_TIMESFM_VERILERI = []
_TIMESFM_STATE = {"model": None, "lock": threading.Lock()}
_TF_LEVELS = np.arange(1, 10) / 10.0          # TimesFM kantilleri: 0.1 ... 0.9

TIMESFM_COLUMNS = (
    "Hisse", "Sniper", "Fiyat (₺)", "D+1 Tahmin (₺)", "D+1 Beklenen (%)",
    "D+1 Alt/Üst q10/q90 (%)", "P(D+1 Yükseliş) (%)", "P(D+1 ≥ Hedef) (%)",
    "Ufuk (gün)", "Ufuk Beklenen (%)", "P(Ufuk Yükseliş) (%)",
    "TimesFM Kararı", "Sniper Uyumu",
)


def _ensure_timesfm(log_fn=print):
    """
    timesfm + torch hazır mı? Değilse kurmayı dener.
    Başarısız olursa False döner → yalnızca bu katman atlanır, tarama sonuçları etkilenmez.
    """
    if _module_available("timesfm") and _module_available("torch"):
        return True

    log_fn("📦 TimesFM paketleri kontrol ediliyor / kuruluyor (ilk seferde birkaç dakika sürebilir)...")
    if not _module_available("torch"):
        log_fn("  ⏳ kuruluyor: torch (büyük bir indirme olabilir)")
        _pip_install_smart("torch")
        importlib.invalidate_caches()
    if not _module_available("timesfm"):
        log_fn("  ⏳ kuruluyor: git+https://github.com/google-research/timesfm.git")
        _pip_install_smart("git+https://github.com/google-research/timesfm.git")
        importlib.invalidate_caches()

    ok_torch = _module_available("torch")
    ok_tf = _module_available("timesfm")
    if ok_torch and ok_tf:
        log_fn("  ✅ TimesFM kuruldu.")
        return True
    if not ok_torch:
        log_fn("  ❌ torch kurulamadı → elle: pip install torch")
    if not ok_tf:
        log_fn("  ❌ timesfm kurulamadı → elle: pip install git+https://github.com/google-research/timesfm.git")
        log_fn("     (Git yüklü olmalı. Python 3.13'te paket kurulamazsa Python 3.11 ile ayrı bir ortam deneyin.)")
    return False


def _timesfm_load_model(log_fn=print):
    """Modeli bir kez yükler ve önbelleğe alır (sonraki taramalarda tekrar yüklenmez)."""
    with _TIMESFM_STATE["lock"]:
        if _TIMESFM_STATE["model"] is not None:
            return _TIMESFM_STATE["model"]
        import torch
        import timesfm
        try:
            # Dosyanın başındaki OMP_NUM_THREADS=1 ayarı yalnızca torch'u kısıtlar;
            # burada sadece torch için çekirdek sayısı açılır (diğer motorlara dokunulmaz).
            torch.set_num_threads(max(1, (cpu_count() or 2) // 2))
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        log_fn(f"🔮 TimesFM modeli yükleniyor ({CFG['TIMESFM_REPO']}) — ilk çalıştırmada ağırlıklar indirilir...")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(CFG["TIMESFM_REPO"])
        model.compile(
            timesfm.ForecastConfig(
                max_context=1024,
                max_horizon=256,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _TIMESFM_STATE["model"] = model
        return model


def _tf_fetch_history(sym):
    """Hissenin günlük (düzeltilmiş) kapanış serisi. Önce Yahoo, olmazsa TradingView."""
    n_ctx = int(CFG["TIMESFM_CONTEXT"])
    min_hist = int(CFG["TIMESFM_MIN_HISTORY"])
    s = None
    try:
        df = yf.Ticker(f"{sym}.IS").history(period="5y", interval="1d", auto_adjust=True)
        if df is not None and not df.empty:
            s = pd.to_numeric(df["Close"], errors="coerce")
    except Exception:
        s = None

    if s is None or s.dropna().shape[0] < min_hist:
        try:
            _tvl = TvDatafeed()
            d2 = safe_api_call(_tvl.get_hist, symbol=sym, exchange='BIST',
                               interval=Interval.in_daily, n_bars=n_ctx + 60)
            if d2 is not None and not d2.empty:
                d2.columns = [str(c).lower() for c in d2.columns]
                s = pd.to_numeric(d2["close"], errors="coerce")
        except Exception:
            pass

    if s is None:
        return None
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0]
    if len(s) < min_hist:
        return None
    return s.tail(n_ctx).astype(float)


def _tf_prob_above(qvals, threshold):
    """9 kantilden (q10..q90) P(fiyat > eşik) yaklaşığı. Uçlarda %10–%90 arasına sıkışır."""
    q = np.sort(np.asarray(qvals, dtype=float))
    cdf = float(np.interp(threshold, q, _TF_LEVELS))
    return float(np.clip(1.0 - cdf, 0.0, 1.0))


def _tf_quantiles(q_row):
    """(H, K) kantil matrisinden (H, 9) q10..q90 çıkarır; desteklenmeyen düzende None."""
    k = q_row.shape[-1]
    if k >= 10:
        return q_row[:, 1:10]      # 0. kanal = ortalama, 1..9 = q10..q90
    if k == 9:
        return q_row
    return None


def _tf_decision(d1_pct, p_up):
    up_p = float(CFG["TIMESFM_UP_PROB"])
    st_p = float(CFG["TIMESFM_STRONG_PROB"])
    st_c = float(CFG["TIMESFM_STRONG_PCT"])
    if p_up is None:   # kantil yoksa yalnızca beklenen getiriye bak
        return ("↗️ YÜKSELİŞ" if d1_pct > 0.3 else "↘️ DÜŞÜŞ" if d1_pct < -0.3 else "➡️ NÖTR")
    if p_up >= st_p and d1_pct >= st_c:
        return "📈 GÜÇLÜ YÜKSELİŞ"
    if p_up >= up_p and d1_pct > 0:
        return "↗️ YÜKSELİŞ"
    if p_up <= (1 - st_p) and d1_pct <= -st_c:
        return "📉 GÜÇLÜ DÜŞÜŞ"
    if p_up <= (1 - up_p) and d1_pct < 0:
        return "↘️ DÜŞÜŞ"
    return "➡️ NÖTR"


def _tf_agreement(rec, decision):
    """Sniper kararı ile TimesFM yönünü yan yana yorumlar (Sniper kararını DEĞİŞTİRMEZ)."""
    sn_ok = rec.get("_sn_tier") in ("TAM_ONAY", "KOSULLU")
    tf_up = "YÜKSELİŞ" in decision
    tf_dn = "DÜŞÜŞ" in decision
    if sn_ok and tf_up:
        return "✅ UYUMLU (ikisi de olumlu)"
    if sn_ok and tf_dn:
        return "⚠️ ÇELİŞKİ (Sniper olumlu, TimesFM düşüş)"
    if sn_ok:
        return "➖ Sniper olumlu, TimesFM nötr"
    if tf_up:
        return "👀 Sniper RED, yalnız TimesFM olumlu"
    return "⛔ İkisi de olumlu değil"


def _tf_build_rows(records, series_map, point, quant, syms, H, T):
    rows = []
    rec_by_sym = {str(r.get("Hisse")): r for r in records}
    for i, sym in enumerate(syms):
        rec = rec_by_sym.get(sym, {})
        last = float(series_map[sym].iloc[-1])
        d1_pt = float(point[i, 0])
        d1_pct = (d1_pt / last - 1.0) * 100.0
        hz_pct = (float(point[i, H - 1]) / last - 1.0) * 100.0

        qs = _tf_quantiles(quant[i]) if quant is not None else None
        if qs is not None:
            q1, qh = qs[0], qs[H - 1]
            lo = (float(q1[0]) / last - 1.0) * 100.0
            hi = (float(q1[-1]) / last - 1.0) * 100.0
            p_up1 = _tf_prob_above(q1, last)
            p_tgt = _tf_prob_above(q1, last * (1.0 + T / 100.0))
            p_upH = _tf_prob_above(qh, last)
            band, s_p1, s_pt, s_pH = f"{lo:+.2f} / {hi:+.2f}", round(p_up1 * 100, 1), round(p_tgt * 100, 1), round(p_upH * 100, 1)
        else:
            p_up1 = None
            band, s_p1, s_pt, s_pH = "-", "-", "-", "-"

        decision = _tf_decision(d1_pct, p_up1)
        rows.append({
            "Hisse": sym,
            "Sniper": str(rec.get("Sniper", "-")),
            "Fiyat (₺)": round(last, 2),
            "D+1 Tahmin (₺)": round(d1_pt, 2),
            "D+1 Beklenen (%)": round(d1_pct, 2),
            "D+1 Alt/Üst q10/q90 (%)": band,
            "P(D+1 Yükseliş) (%)": s_p1,
            "P(D+1 ≥ Hedef) (%)": s_pt,
            "Ufuk (gün)": H,
            "Ufuk Beklenen (%)": round(hz_pct, 2),
            "P(Ufuk Yükseliş) (%)": s_pH,
            "TimesFM Kararı": decision,
            "Sniper Uyumu": _tf_agreement(rec, decision),
        })

    def _k(r):
        p = r["P(D+1 Yükseliş) (%)"]
        return (p if isinstance(p, (int, float)) else -1.0, r["D+1 Beklenen (%)"])
    rows.sort(key=_k, reverse=True)
    return rows


def print_timesfm_table(rows):
    T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
    H = int(rows[0]["Ufuk (gün)"]) if rows else int(CFG["TIMESFM_HORIZON"])
    print("\n\n" + "#" * 78)
    print(" " * 14 + "TIMESFM YÜKSELİŞ TAHMİNİ TABLOSU (AŞAMA 3)")
    print("#" * 78)
    print(tabulate([{k: r[k] for k in TIMESFM_COLUMNS} for r in rows],
                   headers="keys", tablefmt="fancy_grid"))
    print("#" * 78)
    print(f"  • Hedef = D+1 KAPANIŞ ≥ bugünkü fiyat × (1+%{T:g}) | Ufuk = D+{H} (iş günü)")
    print("  • P(...) değerleri TimesFM kantillerinden (q10–q90) yaklaşık hesaplanır; uçlarda %10–%90'a sıkışır.")
    print("  • Tabloda Sniper'ın TAM ONAY / KOŞULLU / RED fark etmeksizin tüm hisseler vardır; "
          "bu tablo Sniper kararını DEĞİŞTİRMEZ.")
    print("  • TimesFM yalnızca geçmiş fiyata bakar (haber/hacim/gap bilmez) ve AÇILIŞI değil KAPANIŞI tahmin eder. "
          "Yatırım tavsiyesi değildir.")
    print("#" * 78 + "\n")


def run_timesfm_stage(records, callback_fn=None):
    """
    Aşama 3: records (Aşama-1 sonuç kayıtları) içindeki TÜM hisseler için TimesFM tahmini.
    Sniper'da RED olanlar da dahildir. Hata olursa yalnızca bu katman atlanır.
    """
    global _SON_TIMESFM_VERILERI
    _SON_TIMESFM_VERILERI = []

    syms = []
    for r in (records or []):
        s = str(r.get("Hisse", "")).strip().upper()
        if s and s not in syms:
            syms.append(s)
    syms = syms[: int(CFG["TIMESFM_MAX_STOCKS"])]

    if not syms:
        print("\n[!] TimesFM: tahmin edilecek hisse yok — Aşama 3 atlandı.")
        if callback_fn:
            try: callback_fn([])
            except Exception: pass
        return []

    banner(f"🔮 AŞAMA 3: TIMESFM YÜKSELİŞ TAHMİNİ — {len(syms)} hisse (Sniper RED dahil)", C.MAGENTA)

    rows = []
    try:
        if not _ensure_timesfm(log_fn=print):
            print("[-] TimesFM kurulamadığı için Aşama 3 atlandı (tarama sonuçları etkilenmedi).")
            return []

        # 1) Geçmiş veriler
        print(f"[+] {len(syms)} hisse için günlük geçmiş veri çekiliyor...")
        series_map = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for sym, ser in zip(syms, ex.map(_tf_fetch_history, syms)):
                if ser is None:
                    print(f"[-] {sym} pas geçildi: yeterli günlük geçmiş veri yok.")
                else:
                    series_map[sym] = ser
        ok_syms = [s for s in syms if s in series_map]
        if not ok_syms:
            print("[-] Hiçbir hisse için yeterli geçmiş veri bulunamadı — Aşama 3 atlandı.")
            return []

        # 2) Model + toplu tahmin
        model = _timesfm_load_model(log_fn=print)
        H = max(1, int(CFG["TIMESFM_HORIZON"]))
        T = float(CFG.get("SNIPER_TARGET_GAP_PCT", 1.0))
        print(f"[+] TimesFM tahmin üretiyor: {len(ok_syms)} hisse × {H} gün ufuk...")
        inputs = [series_map[s].values.astype(np.float32) for s in ok_syms]
        with _TIMESFM_STATE["lock"]:
            point, quant = model.forecast(horizon=H, inputs=inputs)
        point = np.asarray(point, dtype=float)
        quant = np.asarray(quant, dtype=float) if quant is not None else None
        H = min(H, point.shape[1])

        rows = _tf_build_rows(records, series_map, point, quant, ok_syms, H, T)
    except Exception as e:
        print(f"[!] TimesFM Aşama 3 hatası (tarama sonuçları etkilenmedi): {e}")
        traceback.print_exc(file=sys.stdout)
        rows = []

    if rows:
        _SON_TIMESFM_VERILERI = rows
        print_timesfm_table(rows)
    else:
        print("\n[-] TimesFM'den geçerli bir tahmin üretilemedi.")

    if callback_fn:
        try:
            callback_fn(rows)
        except Exception:
            pass
    return rows


# =============================================================================
# 20. v7.4 PRO TERMINAL MASAÜSTÜ UYGULAMASI (Çok Sekmeli Analitik Kokpit)
# =============================================================================
import re as _re
import queue as _pyqueue

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    HAS_TKINTER = True
except Exception:
    HAS_TKINTER = False

_ANSI_RE = _re.compile(r'\x1b\[[0-9;]*m')

class _QueueWriter:
    """sys.stdout yerine geçerek print çıktısını kuyruğa satır satır yazar."""
    def __init__(self, q):
        self._q = q
        self._buf = ""
        self._lock = threading.Lock()
    def write(self, s):
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._q.put(("LOG", line))
        return len(s)
    def flush(self):
        with self._lock:
            if self._buf:
                self._q.put(("LOG", self._buf))
                self._buf = ""
    def isatty(self):
        return False


class TaramaUygulamasi:
    """
    BIST Overnight Tarama v7.4 PRO TERMINAL — Hedge Fund Grade Analitik Kokpit
    Özellikler:
      • 6 Sekmeli Profesyonel Arayüz:
        1) 🏆 Genel Bakış & Master Tablo (Sıralanabilir, filtreli interaktif Treeview)
        2) 🔍 Hisse Röntgeni & İşlem Kartı (15 Modül Görsel Barlar + Kademeli TP/Stop + Sabah Çıkış Planı)
        3) 🔬 15 Modül & İstihbarat Matrisi (Tüm modüller ve SMC/Diverjans/Fib detayları)
        4) 🛡️ Portföy Dağılımı & Kelly/VaR Simülatörü (Sermaye dağılımı, toplam portföy ısısı)
        5) ⚡ Aşama 2: Kapanış Momentum & Gap-Up Liderlik Tablosu
        6) ⚙️ Gelişmiş Parametreler & Canlı Sistem Logları
      • Tek Hisse Hızlı Röntgen (50 taramayı beklemeden istediğiniz BIST hissesini anında analiz)
      • Excel (.xlsx), CSV (.csv) ve TXT Rapor Dışa Aktarımı
      • Canlı BIST Seans Saati ve İdeal Pencere (17:40-17:55) Geri Sayım Sayacı
    """

    BG       = "#0d1117"
    PANEL    = "#161b22"
    CARD     = "#1c2128"
    BORDER   = "#30363d"
    LOG_BG   = "#090c10"
    FG       = "#e6edf3"
    DIM      = "#8b949e"
    ACCENT   = "#238636"
    ACCENT_H = "#2ea043"
    BLUE     = "#1f6feb"
    CYAN     = "#38bdf8"
    GREEN    = "#3fb950"
    YELLOW   = "#d29922"
    ORANGE   = "#f0883e"
    RED      = "#f85149"
    PURPLE   = "#a371f7"

    MODULE_META = [
        ("M_OvernightGap", "1. Overnight Gap İstatistiği",  "Tarihsel açılış boşluğu kazanma oranı ve tutarlılığı"),
        ("M_KapanisGucu",  "2. Kapanış Gücü (Close Str)",   "Barın gün içi zirveye yakınlığı ve gövde oranı"),
        ("M_Mum",          "3. Mum Formasyonları",          "8 boğacıl overnight mum formasyonu taraması"),
        ("M_AI",           "4. AI Ensemble (Purged WF)",    "RF+GBM+ET+MLP+XGB+LGB dürüst OOS gap tahmini"),
        ("M_Math",         "5. Elite Math Sinyalleri",      "SuperTrend, AlphaTrend, WaveTrend, Squeeze, Birikim"),
        ("M_MTF",          "6. MTF Wyckoff + VSA + Harm",   "15dk / 1sa / 4sa çoklu zaman dilimi kurumsal iz"),
        ("M_SMC",          "7. Smart Money Concepts",       "BOS, CHoCH, Order Block, FVG, Liquidity Sweep"),
        ("M_Backtest",     "8. Hisseye Özel Net Backtest",  "Son 60 günde benzer sinyallerin maliyet-sonrası başarısı"),
        ("M_Mikro",        "9. Piyasa Mikroyapısı",         "VWAP sapması, alım baskısı, fiyat verimliliği, delta"),
        ("M_Elliott",      "10. Elliott Dalga Konumu",      "W3 çekirdek / başlangıç ödülü, W5 ve ABC düzeltme cezası"),
        ("M_Profile",      "11. Market Profile (TPO)",      "POC, VAH ve VAL değer bölgesi konumlanması"),
        ("M_Diverjans",    "12. Çoklu İndikatör Diverjans", "RSI, MACD, OBV, CMF ve CCI boğacıl uyumsuzlukları"),
        ("M_Fibonacci",    "13. Fibonacci Confluence",      "Retracement ve Extension kümeleşme bölgeleri"),
        ("M_StatEdge",     "14. İstatistiksel Edge (Z)",    "200 günlük dağılımda yüzdelik dilim ve Z-skoru"),
        ("M_Intermarket",  "15. Intermarket & Göreli Güç",  "BIST100'e karşı 5 ve 20 günlük RS + endeks uyumu"),
    ]

    def __init__(self, root):
        self.root = root
        self._running = False
        self._start_time = None
        self._last_tick = 0.0
        self._report_lines = []
        self._last_report_path = None
        self._logq = _pyqueue.Queue()

        self.data_records = []
        self.stage2_records = []
        self.timesfm_records = []
        self.stock_map = {}
        self.current_regime = "BULL"
        self.last_scan_time = 0.0

        root.title("🌙 BIST Overnight Tarama Sistemi v7.5 SNIPER — Hedge Fund Grade + Realism Patch")
        root.geometry("1440x900")
        root.minsize(1180, 740)
        root.configure(bg=self.BG)
        root.protocol("WM_DELETE_WINDOW", self._cikis)

        self._setup_styles()
        self._build_ui()
        self._update_clock()
        self.root.after(60, self._poll)

        self._log("🌙 BIST OVERNIGHT TARAMA SİSTEMİ v7.4 PRO TERMINAL — Hazır.")
        self._log("   • Tam Tarama: 50 TradingView taraması + 15 Hedge Fund modülü + Master Decision Engine.")
        self._log("   • Hızlı Tek Hisse Röntgeni: Sağ üstteki kutuya sembol (örn. THYAO) yazıp anında analiz edebilirsiniz.")
        self._log("   • Tüm hesaplamalar v7.3 Realism Patch (işlem maliyeti sonrası Net EV ve Purged Walk-Forward AI) ile çalışır.")
        self._log("")

    # ── TTK STİLLERİ ────────────────────────────────────────────────────────
    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background=self.BG, foreground=self.FG, font=("Segoe UI", 9))
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=self.PANEL, foreground=self.DIM,
                        padding=(14, 8), font=("Segoe UI", 10, "bold"), borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", self.BLUE), ("active", self.CARD)],
                  foreground=[("selected", "#ffffff"), ("active", self.FG)])

        style.configure("Treeview",
                        background=self.LOG_BG,
                        foreground=self.FG,
                        fieldbackground=self.LOG_BG,
                        rowheight=28,
                        borderwidth=0,
                        font=("Consolas", 9))
        style.configure("Treeview.Heading",
                        background=self.PANEL,
                        foreground=self.CYAN,
                        font=("Segoe UI", 9, "bold"),
                        relief="flat",
                        padding=(6, 6))
        style.map("Treeview",
                  background=[("selected", "#1f3a5f")],
                  foreground=[("selected", "#ffffff")])
        style.map("Treeview.Heading",
                  background=[("active", self.CARD)])

        style.configure("Horizontal.TProgressbar",
                        troughcolor=self.LOG_BG,
                        background=self.GREEN,
                        bordercolor=self.BORDER,
                        lightcolor=self.GREEN,
                        darkcolor=self.GREEN)

    # ── ANA ARAYÜZ İNŞASI ───────────────────────────────────────────────────
    def _build_ui(self):
        # 1. ÜST HEADER & CANLI SAAT BAR
        header = tk.Frame(self.root, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1)
        header.pack(fill="x", padx=12, pady=(10, 6))

        title_box = tk.Frame(header, bg=self.PANEL)
        title_box.pack(side="left", padx=14, pady=8)
        tk.Label(title_box, text="🌙 BIST OVERNIGHT TARAMA v7.4 PRO",
                 font=("Segoe UI", 16, "bold"), bg=self.PANEL, fg=self.FG).pack(anchor="w")
        tk.Label(title_box,
                 text="Hedge Fund Grade Overnight Gap Sistem  •  15 Modül  •  Purged WF AI  •  Kanıt-Kilitli Conviction & Net EV",
                 font=("Segoe UI", 9), bg=self.PANEL, fg=self.DIM).pack(anchor="w")

        clock_box = tk.Frame(header, bg=self.PANEL)
        clock_box.pack(side="right", padx=14, pady=8)
        self.lbl_clock = tk.Label(clock_box, text="--:--:--", font=("Consolas", 14, "bold"),
                                  bg=self.PANEL, fg=self.CYAN)
        self.lbl_clock.pack(anchor="e")
        self.lbl_session = tk.Label(clock_box, text="Seans durumu hesaplanıyor...",
                                    font=("Segoe UI", 9, "bold"), bg=self.PANEL, fg=self.YELLOW)
        self.lbl_session.pack(anchor="e")

        # 2. KONTROL & AKSİYON ÇUBUĞU
        ctrl = tk.Frame(self.root, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        ctrl.pack(fill="x", padx=12, pady=(0, 6))

        # Sol: Portföy & Ana Butonlar
        left_ctrl = tk.Frame(ctrl, bg=self.CARD)
        left_ctrl.pack(side="left", padx=10, pady=8)

        tk.Label(left_ctrl, text="Portföy (₺):", bg=self.CARD, fg=self.FG,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(4, 4))
        self.portfoy_var = tk.StringVar(value=f"{CFG['PORTFOLIO_SIZE']:,}".replace(",", "."))
        tk.Entry(left_ctrl, textvariable=self.portfoy_var, width=12,
                 font=("Consolas", 10, "bold"), bg=self.LOG_BG, fg=self.GREEN,
                 insertbackground=self.FG, relief="flat", justify="center",
                 highlightbackground=self.BORDER, highlightthickness=1).pack(side="left", padx=(0, 10), ipady=3)

        self.pre_close_var = tk.BooleanVar(value=bool(CFG.get("PRE_CLOSE_MODE", True)))
        tk.Checkbutton(left_ctrl, text="Kısmi Bar Hacim Projeksiyonu",
                       variable=self.pre_close_var, bg=self.CARD, fg=self.FG,
                       activebackground=self.CARD, activeforeground=self.FG,
                       selectcolor=self.LOG_BG, font=("Segoe UI", 9)).pack(side="left", padx=6)

        self.stage2_var = tk.BooleanVar(value=True)
        tk.Checkbutton(left_ctrl, text="Aşama 2 (Saatlik LGBM)",
                       variable=self.stage2_var, bg=self.CARD, fg=self.FG,
                       activebackground=self.CARD, activeforeground=self.FG,
                       selectcolor=self.LOG_BG, font=("Segoe UI", 9)).pack(side="left", padx=6)

        self.timesfm_var = tk.BooleanVar(value=bool(CFG.get("TIMESFM_ENABLED", True)))
        tk.Checkbutton(left_ctrl, text="TimesFM Tahmini",
                       variable=self.timesfm_var, bg=self.CARD, fg=self.FG,
                       activebackground=self.CARD, activeforeground=self.FG,
                       selectcolor=self.LOG_BG, font=("Segoe UI", 9)).pack(side="left", padx=6)

        self._btn_start = tk.Button(left_ctrl, text="🚀 TAM TARAMAYI BAŞLAT",
                                    font=("Segoe UI", 10, "bold"),
                                    bg=self.ACCENT, fg="#ffffff",
                                    activebackground=self.ACCENT_H, activeforeground="#ffffff",
                                    relief="flat", cursor="hand2", padx=14, pady=5,
                                    command=self.taramayi_baslat)
        self._btn_start.pack(side="left", padx=(10, 6))

        # Sağ: Tek Hisse Analizi & Dışa Aktar
        right_ctrl = tk.Frame(ctrl, bg=self.CARD)
        right_ctrl.pack(side="right", padx=10, pady=8)

        tk.Label(right_ctrl, text="Tek Hisse:", bg=self.CARD, fg=self.DIM,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 4))
        self.single_sym_var = tk.StringVar(value="THYAO")
        sym_entry = tk.Entry(right_ctrl, textvariable=self.single_sym_var, width=9,
                             font=("Consolas", 10, "bold"), bg=self.LOG_BG, fg=self.CYAN,
                             insertbackground=self.FG, relief="flat", justify="center",
                             highlightbackground=self.BORDER, highlightthickness=1)
        sym_entry.pack(side="left", padx=(0, 6), ipady=3)
        sym_entry.bind("<Return>", lambda e: self.tek_hisse_analiz_baslat())

        self._btn_single = tk.Button(right_ctrl, text="🔍 HİSSE ANALİZ ET",
                                     font=("Segoe UI", 9, "bold"),
                                     bg=self.BLUE, fg="#ffffff",
                                     activebackground="#388bfd", activeforeground="#ffffff",
                                     relief="flat", cursor="hand2", padx=10, pady=5,
                                     command=self.tek_hisse_analiz_baslat)
        self._btn_single.pack(side="left", padx=(0, 10))

        tk.Button(right_ctrl, text="📊 Excel (.xlsx)", bg=self.PANEL, fg=self.GREEN,
                  font=("Segoe UI", 9, "bold"), activebackground=self.BORDER,
                  relief="flat", padx=9, pady=5, cursor="hand2",
                  command=self.excel_kaydet).pack(side="left", padx=2)

        tk.Button(right_ctrl, text="📄 CSV", bg=self.PANEL, fg=self.CYAN,
                  font=("Segoe UI", 9, "bold"), activebackground=self.BORDER,
                  relief="flat", padx=9, pady=5, cursor="hand2",
                  command=self.csv_kaydet).pack(side="left", padx=2)

        tk.Button(right_ctrl, text="💾 TXT Rapor", bg=self.PANEL, fg=self.FG,
                  font=("Segoe UI", 9), activebackground=self.BORDER,
                  relief="flat", padx=9, pady=5, cursor="hand2",
                  command=self.raporu_farkli_kaydet).pack(side="left", padx=2)

        # 3. KPI ÖZET KARTLARI BANDI
        kpi_frame = tk.Frame(self.root, bg=self.BG)
        kpi_frame.pack(fill="x", padx=12, pady=(0, 6))
        for i in range(7):
            kpi_frame.columnconfigure(i, weight=1)

        self.kpi_regime   = self._make_kpi_card(kpi_frame, 0, "PİYASA REJİMİ", "Bekleniyor", "BIST100 Trend Analizi", self.CYAN)
        self.kpi_scanned  = self._make_kpi_card(kpi_frame, 1, "ANALİZ EDİLEN ADAY", "0 Hisse", "50 Tarama + Filtre Sonrası", self.FG)
        self.kpi_aplus    = self._make_kpi_card(kpi_frame, 2, "A+ / A CONVICTION", "0 / 0", "Kanıt-Kilitli Onaylı", self.GREEN)
        self.kpi_best     = self._make_kpi_card(kpi_frame, 3, "EN GÜÇLÜ ADAY", "-", "Skor & Net EV Lideri", self.YELLOW)
        self.kpi_netev    = self._make_kpi_card(kpi_frame, 4, "ORT. NET BEKLENEN (EV)", "%0.00", "Komisyon & Slippage Sonrası", self.PURPLE)
        self.kpi_heat     = self._make_kpi_card(kpi_frame, 5, "ÖNERİLEN PORTFÖY TAHSİSİ", "0 ₺ (%0)", "Kelly + VaR Kısıtlı Toplam", self.ORANGE)
        self.kpi_sniper   = self._make_kpi_card(kpi_frame, 6, "🎯 SNIPER SEÇİMİ", "Bekleniyor", "Açılışta ≥ %1 hedefi", self.GREEN)

        # 4. İLERLEME ÇUBUĞU VE DURUM SATIRI
        prog_frame = tk.Frame(self.root, bg=self.BG)
        prog_frame.pack(fill="x", padx=12, pady=(0, 6))
        self._status_var = tk.StringVar(value="Durum: Hazır — Tam tarama veya tek hisse analizi başlatabilirsiniz.")
        tk.Label(prog_frame, textvariable=self._status_var, bg=self.BG, fg=self.DIM,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.progress = ttk.Progressbar(prog_frame, orient="horizontal", mode="determinate", length=320)
        self.progress.pack(side="right", padx=(10, 0))

        # 5. ÇOK SEKMELİ ANA NOTEBOOK
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        self.tab_main     = tk.Frame(self.notebook, bg=self.BG)
        self.tab_xray     = tk.Frame(self.notebook, bg=self.BG)
        self.tab_modules  = tk.Frame(self.notebook, bg=self.BG)
        self.tab_risk     = tk.Frame(self.notebook, bg=self.BG)
        self.tab_stage2   = tk.Frame(self.notebook, bg=self.BG)
        self.tab_timesfm  = tk.Frame(self.notebook, bg=self.BG)
        self.tab_settings = tk.Frame(self.notebook, bg=self.BG)
        self.tab_logs     = tk.Frame(self.notebook, bg=self.BG)

        self.notebook.add(self.tab_main,     text=" 🏆 1. Master Tablo ")
        self.notebook.add(self.tab_xray,     text=" 🔍 2. Hisse Röntgeni & İşlem Planı ")
        self.notebook.add(self.tab_modules,  text=" 🔬 3. 15 Modül & İstihbarat ")
        self.notebook.add(self.tab_risk,     text=" 🛡️ 4. Portföy & Kelly/VaR ")
        self.notebook.add(self.tab_stage2,   text=" ⚡ 5. Aşama 2 (Saatlik Gap-Up) ")
        self.notebook.add(self.tab_timesfm,  text=" 🔮 5b. TimesFM Tahmini ")
        self.notebook.add(self.tab_settings, text=" ⚙️ 6. Parametre Ayarları ")
        self.notebook.add(self.tab_logs,     text=" 💻 7. Canlı Konsol Logu ")

        self._build_tab_main()
        self._build_tab_xray()
        self._build_tab_modules()
        self._build_tab_risk()
        self._build_tab_stage2()
        self._build_tab_timesfm()
        self._build_tab_settings()
        self._build_tab_logs()

    def _make_kpi_card(self, parent, col, title, val, sub, color):
        card = tk.Frame(parent, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=10, pady=6)
        card.grid(row=0, column=col, sticky="nsew", padx=3)
        tk.Label(card, text=title, font=("Segoe UI", 8, "bold"), bg=self.PANEL, fg=self.DIM).pack(anchor="w")
        lbl_val = tk.Label(card, text=val, font=("Consolas", 13, "bold"), bg=self.PANEL, fg=color)
        lbl_val.pack(anchor="w", pady=(2, 1))
        lbl_sub = tk.Label(card, text=sub, font=("Segoe UI", 8), bg=self.PANEL, fg=self.DIM)
        lbl_sub.pack(anchor="w")
        return (lbl_val, lbl_sub)

    # ── SEKME 1: MASTER CONVICTION TABLOSU ──────────────────────────────────
    def _build_tab_main(self):
        filter_bar = tk.Frame(self.tab_main, bg=self.PANEL, pady=6, padx=10)
        filter_bar.pack(fill="x", pady=(6, 4))

        tk.Label(filter_bar, text="Filtre:", bg=self.PANEL, fg=self.FG,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))

        self.filter_grade_var = tk.StringVar(value="TÜMÜ")
        for g_opt in ["TÜMÜ", "🎯 Sadece Sniper", "Sadece A+ / A", "A+ / A / B+", "Pozitif Net EV (>0)"]:
            tk.Radiobutton(filter_bar, text=g_opt, variable=self.filter_grade_var, value=g_opt,
                           bg=self.PANEL, fg=self.FG, activebackground=self.PANEL,
                           activeforeground=self.CYAN, selectcolor=self.LOG_BG,
                           font=("Segoe UI", 9), command=self._refresh_main_table).pack(side="left", padx=6)

        tk.Label(filter_bar, text="│  Hisse Ara:", bg=self.PANEL, fg=self.DIM,
                 font=("Segoe UI", 9)).pack(side="left", padx=(12, 4))
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *a: self._refresh_main_table())
        tk.Entry(filter_bar, textvariable=self.search_var, width=12,
                 bg=self.LOG_BG, fg=self.FG, insertbackground=self.FG,
                 relief="flat", font=("Consolas", 9)).pack(side="left", padx=4, ipady=2)

        tk.Label(filter_bar, text="💡 İpucu: Satıra çift tıklayarak 'Hisse Röntgeni & İşlem Planı' sekmesine gidebilirsiniz. Sütun başlıklarına tıklayarak sıralayın.",
                 bg=self.PANEL, fg=self.CYAN, font=("Segoe UI", 8, "italic")).pack(side="right", padx=6)

        # Treeview
        tree_fr = tk.Frame(self.tab_main, bg=self.BG)
        tree_fr.pack(fill="both", expand=True)

        cols = (
            "Sira", "Hisse", "Fiyat", "Conviction_Grade", "Conviction_Skor", "Sniper", "Gap1_P",
            "Net_EV", "AI_Guven", "AI_OOS_Isabet", "Gap_WinRate", "Ort_Gap",
            "Kapaniş_Gucu", "BT_WinRate", "Stop_Loss", "TP1", "TP2", "R/R",
            "Gece_VaR", "Kelly_Pct", "Pozisyon_TL", "Pozisyon_Lot", "Veto"
        )
        headers = {
            "Sira": "#",
            "Hisse": "Hisse",
            "Fiyat": "Fiyat (₺)",
            "Conviction_Grade": "Derece",
            "Conviction_Skor": "Skor",
            "Sniper": "🎯 Sniper",
            "Gap1_P": "P(açılış≥%1)",
            "Net_EV": "Net EV (%)",
            "AI_Guven": "AI Olasılık",
            "AI_OOS_Isabet": "AI OOS",
            "Gap_WinRate": "Gap WR",
            "Ort_Gap": "Ort. Gap",
            "Kapaniş_Gucu": "Kap. Gücü",
            "BT_WinRate": "BT WR (Net)",
            "Stop_Loss": "Stop (₺)",
            "TP1": "TP1 (₺)",
            "TP2": "TP2 (₺)",
            "R/R": "R/R",
            "Gece_VaR": "VaR95",
            "Kelly_Pct": "Kelly",
            "Pozisyon_TL": "Önerilen ₺",
            "Pozisyon_Lot": "Lot",
            "Veto": "Veto Durumu"
        }
        widths = {
            "Sira": 38, "Hisse": 68, "Fiyat": 72, "Conviction_Grade": 58, "Conviction_Skor": 60, "Sniper": 92, "Gap1_P": 165,
            "Net_EV": 76, "AI_Guven": 74, "AI_OOS_Isabet": 64, "Gap_WinRate": 64, "Ort_Gap": 70,
            "Kapaniş_Gucu": 85, "BT_WinRate": 78, "Stop_Loss": 70, "TP1": 70, "TP2": 70, "R/R": 56,
            "Gece_VaR": 62, "Kelly_Pct": 60, "Pozisyon_TL": 92, "Pozisyon_Lot": 60, "Veto": 125
        }

        self.tree_main = ttk.Treeview(tree_fr, columns=cols, show="headings", selectmode="browse")
        ys = ttk.Scrollbar(tree_fr, orient="vertical", command=self.tree_main.yview)
        xs = ttk.Scrollbar(tree_fr, orient="horizontal", command=self.tree_main.xview)
        self.tree_main.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)

        for c in cols:
            self.tree_main.heading(c, text=headers[c], command=lambda _c=c: self._sort_treeview(self.tree_main, _c, False))
            self.tree_main.column(c, width=widths.get(c, 75), anchor="center")

        self.tree_main.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        tree_fr.rowconfigure(0, weight=1)
        tree_fr.columnconfigure(0, weight=1)

        # Renk etiketleri
        self.tree_main.tag_configure("grade_aplus", foreground="#3fb950", background="#0d2115")
        self.tree_main.tag_configure("grade_a",     foreground="#38bdf8", background="#0c1d2e")
        self.tree_main.tag_configure("grade_bplus", foreground="#e3b341", background="#241d0c")
        self.tree_main.tag_configure("grade_b",     foreground="#d29922")
        self.tree_main.tag_configure("grade_low",   foreground="#f85149")

        self.tree_main.bind("<Double-1>", self._on_main_row_double_click)
        self.tree_main.bind("<<TreeviewSelect>>", self._on_main_row_select)

    # ── SEKME 2: HİSSE RÖNTGENİ & İŞLEM KARTI ───────────────────────────────
    def _build_tab_xray(self):
        top_bar = tk.Frame(self.tab_xray, bg=self.PANEL, padx=12, pady=8)
        top_bar.pack(fill="x", pady=(6, 6))

        tk.Label(top_bar, text="İncelenen Hisse:", bg=self.PANEL, fg=self.FG,
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 8))
        self.xray_combo_var = tk.StringVar()
        self.xray_combo = ttk.Combobox(top_bar, textvariable=self.xray_combo_var, state="readonly",
                                       width=16, font=("Consolas", 10, "bold"))
        self.xray_combo.pack(side="left", padx=(0, 12))
        self.xray_combo.bind("<<ComboboxSelected>>", lambda e: self._render_xray(self.xray_combo_var.get()))

        self.lbl_xray_header = tk.Label(top_bar, text="Henüz bir hisse seçilmedi — Tablo 1'den bir hisseye tıklayın veya tarama başlatın.",
                                        bg=self.PANEL, fg=self.CYAN, font=("Segoe UI", 11, "bold"))
        self.lbl_xray_header.pack(side="left", padx=10)

        body = tk.Frame(self.tab_xray, bg=self.BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Sol Panel: 15 Modül Görsel Puan Çubukları
        left_p = tk.Frame(body, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=14, pady=10)
        left_p.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        tk.Label(left_p, text="🔬 15 HEDGE FUND MODÜLÜ SKOR DAĞILIMI (0 - 10 Ölçeği)",
                 bg=self.PANEL, fg=self.CYAN, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))

        self.mod_bars_frame = tk.Frame(left_p, bg=self.PANEL)
        self.mod_bars_frame.pack(fill="both", expand=True)

        self.mod_bar_widgets = {}
        for r_idx, (col_key, title, desc) in enumerate(self.MODULE_META):
            row_f = tk.Frame(self.mod_bars_frame, bg=self.PANEL, pady=3)
            row_f.pack(fill="x")
            tk.Label(row_f, text=f"{title:<30}", font=("Consolas", 9, "bold"),
                     bg=self.PANEL, fg=self.FG, width=30, anchor="w").pack(side="left")
            canvas = tk.Canvas(row_f, width=220, height=14, bg=self.LOG_BG,
                               highlightbackground=self.BORDER, highlightthickness=1)
            canvas.pack(side="left", padx=8)
            val_lbl = tk.Label(row_f, text="- / 10", font=("Consolas", 9, "bold"),
                               bg=self.PANEL, fg=self.DIM, width=16, anchor="w")
            val_lbl.pack(side="left", padx=4)
            tk.Label(row_f, text=desc, font=("Segoe UI", 8),
                     bg=self.PANEL, fg=self.DIM, anchor="w").pack(side="left", fill="x", expand=True)
            self.mod_bar_widgets[col_key] = (canvas, val_lbl)

        # Sağ Panel: İşlem Planı, Seviyeler ve Sabah Çıkış Protokolü
        right_p = tk.Frame(body, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=14, pady=10)
        right_p.grid(row=0, column=1, sticky="nsew")

        tk.Label(right_p, text="🎯 İŞLEM PLANI, SEVİYELER & SABAH ÇIKIŞ PROTOKOLÜ",
                 bg=self.PANEL, fg=self.GREEN, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))

        self.xray_text = tk.Text(right_p, wrap="word", bg=self.LOG_BG, fg=self.FG,
                                 font=("Consolas", 9), relief="flat", padx=10, pady=10,
                                 state="disabled")
        self.xray_text.pack(fill="both", expand=True)
        self.xray_text.tag_configure("h1", foreground=self.CYAN, font=("Consolas", 10, "bold"))
        self.xray_text.tag_configure("good", foreground=self.GREEN, font=("Consolas", 9, "bold"))
        self.xray_text.tag_configure("warn", foreground=self.YELLOW, font=("Consolas", 9, "bold"))
        self.xray_text.tag_configure("bad", foreground=self.RED, font=("Consolas", 9, "bold"))
        self.xray_text.tag_configure("dim", foreground=self.DIM)

    # ── SEKME 3: 15 MODÜL & İSTİHBARAT MATRİSİ ──────────────────────────────
    def _build_tab_modules(self):
        pane = tk.PanedWindow(self.tab_modules, orient="vertical", bg=self.BORDER, sashwidth=4)
        pane.pack(fill="both", expand=True, pady=6)

        # Üst yarı: 15 Modül Puan Tablosu
        f1 = tk.Frame(pane, bg=self.BG)
        tk.Label(f1, text="🔬 TABLO 2: 15 MODÜL SKOR KIRILIMI (0-10)",
                 bg=self.BG, fg=self.CYAN, font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=6, pady=4)

        mod_cols = (
            "Hisse", "Conviction_Grade", "Conviction_Skor",
            "M_OvernightGap", "M_KapanisGucu", "M_Mum", "M_AI", "M_Math",
            "M_MTF", "M_SMC", "M_Backtest", "M_Mikro",
            "M_Elliott", "M_Profile", "M_Diverjans", "M_Fibonacci",
            "M_StatEdge", "M_Intermarket"
        )
        mod_headers = {
            "Hisse": "Hisse", "Conviction_Grade": "Derece", "Conviction_Skor": "Skor",
            "M_OvernightGap": "Gapİst", "M_KapanisGucu": "KapGüç", "M_Mum": "Mum",
            "M_AI": "AI", "M_Math": "Math", "M_MTF": "MTF", "M_SMC": "SMC",
            "M_Backtest": "Backtest", "M_Mikro": "Mikro", "M_Elliott": "Elliott",
            "M_Profile": "TPO_Prof", "M_Diverjans": "Diverjans", "M_Fibonacci": "Fib",
            "M_StatEdge": "StatEdge", "M_Intermarket": "InterMkt"
        }

        tf1 = tk.Frame(f1, bg=self.BG)
        tf1.pack(fill="both", expand=True)
        self.tree_mods = ttk.Treeview(tf1, columns=mod_cols, show="headings", height=9)
        ys1 = ttk.Scrollbar(tf1, orient="vertical", command=self.tree_mods.yview)
        xs1 = ttk.Scrollbar(tf1, orient="horizontal", command=self.tree_mods.xview)
        self.tree_mods.configure(yscrollcommand=ys1.set, xscrollcommand=xs1.set)
        for c in mod_cols:
            w = 95 if c == "M_Elliott" else 65
            self.tree_mods.heading(c, text=mod_headers[c], command=lambda _c=c: self._sort_treeview(self.tree_mods, _c, False))
            self.tree_mods.column(c, width=w, anchor="center")
        self.tree_mods.grid(row=0, column=0, sticky="nsew")
        ys1.grid(row=0, column=1, sticky="ns")
        xs1.grid(row=1, column=0, sticky="ew")
        tf1.rowconfigure(0, weight=1)
        tf1.columnconfigure(0, weight=1)
        pane.add(f1)

        # Alt yarı: İstihbarat Paneli
        f2 = tk.Frame(pane, bg=self.BG)
        tk.Label(f2, text="🏦 TABLO 3: KURUMSAL İSTİHBARAT PANELİ (SMC • Diverjans • Fibonacci • Mikroyapı • İstatistiksel Edge)",
                 bg=self.BG, fg=self.PURPLE, font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=6, pady=4)

        intel_cols = (
            "Hisse", "Aktif_Sinyal", "Mum_Formasyon", "SMC_Sinyal",
            "Diverjans", "Fib_Seviye", "VWAP_Durum", "Alim_Basinci",
            "RS_BIST5d", "RS_BIST20d", "BT_WinRate", "BT_AvgRet", "BT_Etiket",
            "Stat_Edge", "POC", "VAH", "VAL"
        )
        tf2 = tk.Frame(f2, bg=self.BG)
        tf2.pack(fill="both", expand=True)
        self.tree_intel = ttk.Treeview(tf2, columns=intel_cols, show="headings", height=9)
        ys2 = ttk.Scrollbar(tf2, orient="vertical", command=self.tree_intel.yview)
        xs2 = ttk.Scrollbar(tf2, orient="horizontal", command=self.tree_intel.xview)
        self.tree_intel.configure(yscrollcommand=ys2.set, xscrollcommand=xs2.set)
        for c in intel_cols:
            w = 130 if c in ("Aktif_Sinyal", "Mum_Formasyon", "SMC_Sinyal", "BT_Etiket", "VWAP_Durum") else 78
            self.tree_intel.heading(c, text=c.replace("_", " "), command=lambda _c=c: self._sort_treeview(self.tree_intel, _c, False))
            self.tree_intel.column(c, width=w, anchor="center")
        self.tree_intel.grid(row=0, column=0, sticky="nsew")
        ys2.grid(row=0, column=1, sticky="ns")
        xs2.grid(row=1, column=0, sticky="ew")
        tf2.rowconfigure(0, weight=1)
        tf2.columnconfigure(0, weight=1)
        pane.add(f2)

    # ── SEKME 4: PORTFÖY & KELLY/VAR SİMÜLATÖRÜ ─────────────────────────────
    def _build_tab_risk(self):
        top_r = tk.Frame(self.tab_risk, bg=self.PANEL, padx=12, pady=8)
        top_r.pack(fill="x", pady=(6, 6))

        tk.Label(top_r, text="🛡️ PORTFÖY RİSK YÖNETİMİ & FRACTIONAL KELLY POZİSYON BÜYÜKLÜĞÜ SİMÜLATÖRÜ",
                 bg=self.PANEL, fg=self.ORANGE, font=("Segoe UI", 10, "bold")).pack(side="left")

        tk.Button(top_r, text="🔄 Yeni Portföy Tutarına Göre Yeniden Hesapla",
                  bg=self.BLUE, fg="#ffffff", font=("Segoe UI", 9, "bold"),
                  relief="flat", padx=10, pady=4, cursor="hand2",
                  command=self._recalc_portfolio_allocations).pack(side="right")

        risk_cols = (
            "Hisse", "Conviction_Grade", "Fiyat", "Net_EV", "ATR",
            "Stop_Loss", "Chandelier_Stop", "Gece_VaR", "Kelly_Pct",
            "Pozisyon_TL", "Pozisyon_Lot", "Portfoy_Payi", "Maks_Risk_TL", "Manipulasyon"
        )
        risk_headers = {
            "Hisse": "Hisse", "Conviction_Grade": "Derece", "Fiyat": "Fiyat (₺)",
            "Net_EV": "Net EV", "ATR": "ATR (₺)", "Stop_Loss": "ATR Stop",
            "Chandelier_Stop": "Chandelier", "Gece_VaR": "Gece VaR95",
            "Kelly_Pct": "Kelly Oranı", "Pozisyon_TL": "Önerilen Tutar",
            "Pozisyon_Lot": "Önerilen Lot", "Portfoy_Payi": "Portföy Payı",
            "Maks_Risk_TL": "VaR95 Riski (₺)", "Manipulasyon": "Likidite & Manipülasyon"
        }

        tfr = tk.Frame(self.tab_risk, bg=self.BG)
        tfr.pack(fill="both", expand=True)
        self.tree_risk = ttk.Treeview(tfr, columns=risk_cols, show="headings")
        ysr = ttk.Scrollbar(tfr, orient="vertical", command=self.tree_risk.yview)
        xsr = ttk.Scrollbar(tfr, orient="horizontal", command=self.tree_risk.xview)
        self.tree_risk.configure(yscrollcommand=ysr.set, xscrollcommand=xsr.set)

        for c in risk_cols:
            w = 140 if c == "Manipulasyon" else 95
            self.tree_risk.heading(c, text=risk_headers[c], command=lambda _c=c: self._sort_treeview(self.tree_risk, _c, False))
            self.tree_risk.column(c, width=w, anchor="center")

        self.tree_risk.grid(row=0, column=0, sticky="nsew")
        ysr.grid(row=0, column=1, sticky="ns")
        xsr.grid(row=1, column=0, sticky="ew")
        tfr.rowconfigure(0, weight=1)
        tfr.columnconfigure(0, weight=1)

    # ── SEKME 5: AŞAMA 2 (KAPANIŞA YAKIN SAATLİK LGBM) ──────────────────────
    def _build_tab_stage2(self):
        top_s2 = tk.Frame(self.tab_stage2, bg=self.PANEL, padx=12, pady=8)
        top_s2.pack(fill="x", pady=(6, 6))

        tk.Label(top_s2,
                 text="⚡ AŞAMA 2: KAPANIŞA YAKIN SAATLİK MOMENTUM & LIGHTGBM GAP-UP OLASILIK LİDERLİK TABLOSU",
                 bg=self.PANEL, fg=self.GREEN, font=("Segoe UI", 10, "bold")).pack(side="left")

        tk.Button(top_s2, text="▶️ Seçili / Alım Listesi Hisseleri İçin Aşama 2'yi Şimdi Çalıştır",
                  bg=self.ACCENT, fg="#ffffff", font=("Segoe UI", 9, "bold"),
                  relief="flat", padx=10, pady=4, cursor="hand2",
                  command=self.asama2_manuel_calistir).pack(side="right")

        s2_cols = (
            "Sira", "Hisse", "Gap-Up Olasılığı (%)", "Aşama 2 Kararı",
            "Saatlik RSI", "VWAP Uzaklık (%)", "Hacim Patlaması (%)",
            "Günlük Değişim (%)", "Eğitim Günü"
        )
        tfs2 = tk.Frame(self.tab_stage2, bg=self.BG)
        tfs2.pack(fill="both", expand=True)
        self.tree_s2 = ttk.Treeview(tfs2, columns=s2_cols, show="headings")
        yss2 = ttk.Scrollbar(tfs2, orient="vertical", command=self.tree_s2.yview)
        self.tree_s2.configure(yscrollcommand=yss2.set)

        for c in s2_cols:
            self.tree_s2.heading(c, text=c, command=lambda _c=c: self._sort_treeview(self.tree_s2, _c, False))
            self.tree_s2.column(c, width=135, anchor="center")

        self.tree_s2.grid(row=0, column=0, sticky="nsew")
        yss2.grid(row=0, column=1, sticky="ns")
        tfs2.rowconfigure(0, weight=1)
        tfs2.columnconfigure(0, weight=1)

    # ── SEKME 5b: TIMESFM YÜKSELİŞ TAHMİNİ (v7.6) ───────────────────────────
    def _build_tab_timesfm(self):
        top_tf = tk.Frame(self.tab_timesfm, bg=self.PANEL, padx=12, pady=8)
        top_tf.pack(fill="x", pady=(6, 6))

        tk.Label(top_tf,
                 text="🔮 AŞAMA 3: TIMESFM YÜKSELİŞ TAHMİNİ — çıktıdaki tüm hisseler (Sniper RED dahil)",
                 bg=self.PANEL, fg=self.GREEN, font=("Segoe UI", 10, "bold")).pack(side="left")

        tk.Button(top_tf, text="▶️ TimesFM'i Mevcut Sonuçlar İçin Şimdi Çalıştır",
                  bg=self.ACCENT, fg="#ffffff", font=("Segoe UI", 9, "bold"),
                  relief="flat", padx=10, pady=4, cursor="hand2",
                  command=self.timesfm_manuel_calistir).pack(side="right")

        tf_cols = ("Sira",) + tuple(TIMESFM_COLUMNS)
        tftf = tk.Frame(self.tab_timesfm, bg=self.BG)
        tftf.pack(fill="both", expand=True)
        self.tree_tf = ttk.Treeview(tftf, columns=tf_cols, show="headings")
        ys_tf = ttk.Scrollbar(tftf, orient="vertical", command=self.tree_tf.yview)
        xs_tf = ttk.Scrollbar(tftf, orient="horizontal", command=self.tree_tf.xview)
        self.tree_tf.configure(yscrollcommand=ys_tf.set, xscrollcommand=xs_tf.set)

        wide = {"TimesFM Kararı": 150, "Sniper Uyumu": 270, "Sniper": 130, "D+1 Alt/Üst q10/q90 (%)": 170, "Sira": 45, "Hisse": 80}
        for c in tf_cols:
            self.tree_tf.heading(c, text=c, command=lambda _c=c: self._sort_treeview(self.tree_tf, _c, False))
            self.tree_tf.column(c, width=wide.get(c, 125), anchor="center", stretch=False)
        self.tree_tf.tag_configure("up", foreground=self.GREEN)
        self.tree_tf.tag_configure("down", foreground=self.RED)

        self.tree_tf.grid(row=0, column=0, sticky="nsew")
        ys_tf.grid(row=0, column=1, sticky="ns")
        xs_tf.grid(row=1, column=0, sticky="ew")
        tftf.rowconfigure(0, weight=1)
        tftf.columnconfigure(0, weight=1)

        tk.Label(self.tab_timesfm,
                 text="TimesFM yalnızca geçmiş fiyata bakar (haber/hacim/gap bilmez) ve D+1 KAPANIŞI tahmin eder. "
                      "Sniper kararını değiştirmez; ek görüş olarak okuyun. Yatırım tavsiyesi değildir.",
                 bg=self.BG, fg=self.DIM, font=("Segoe UI", 8)).pack(anchor="w", padx=12, pady=(2, 6))

    # ── SEKME 6: GELİŞMİŞ PARAMETRE AYARLARI ────────────────────────────────
    def _build_tab_settings(self):
        frm = tk.Frame(self.tab_settings, bg=self.PANEL, padx=20, pady=16,
                       highlightbackground=self.BORDER, highlightthickness=1)
        frm.pack(fill="both", expand=True, pady=8)

        tk.Label(frm, text="⚙️ v7.3 REALISM PATCH & PORTFÖY RİSK PARAMETRELERİ",
                 bg=self.PANEL, fg=self.CYAN, font=("Segoe UI", 12, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 14))

        self.cfg_vars = {}
        settings_spec = [
            ("SNIPER_MODE",           "🎯 Sniper Modu (NORMAL / STRICT / ULTRA)", "ULTRA = en az hata ama çoğu gün işlem yok; NORMAL = daha çok aday (varsayılan: STRICT)"),
            ("SNIPER_TARGET_GAP_PCT", "🎯 Hedef Açılış Kârı (%)",              "Ertesi açılışta aranan min. kâr; maliyet sonrası net %1 için 1.25 girin (varsayılan: 1.0)"),
            ("SNIPER_MAX_PICKS",      "🎯 Günlük Maks. Önerilen Hisse",         "Final listedeki en çok hisse sayısı (varsayılan: 2)"),
            ("TX_COST_ROUNDTRIP_PCT", "Gidiş-Dönüş İşlem Maliyeti (%)",       "Komisyon + BSMV + açılış/kapanış slippage toplamı (varsayılan: 0.25)"),
            ("MIN_AVG_TRADED_TL",     "Min. 20 Günlük Ort. Hacim (₺)",         "Sığ tahtaları elemek için alt likidite eşiği (varsayılan: 5000000)"),
            ("MAX_TODAY_GAP_PCT",     "Bugünkü Maks. Açılış Gap'i (%)",        "Bugün zaten yüksek gap-up açılmış hisseleri ele (varsayılan: 4.0)"),
            ("MAX_CHANGE_BUY",        "Gün İçi Maks. Yükseliş Limiti (%)",     "Tavan yakını aşırı uzanmış hisseleri ele (varsayılan: 6.5)"),
            ("MIN_CHANGE_BUY",        "Gün İçi Min. Değişim Limiti (%)",       "Gün içi belirgin düşen hisseleri ele (varsayılan: -1.0)"),
            ("MIN_NET_EV_PCT",        "A/A+ İçin Min. Net Beklenen Getiri (%)", "Kanıt kilidi: A/A+ için minimum Net EV (varsayılan: 0.05)"),
            ("AI_MIN_PROB_FOR_A",     "A/A+ İçin Min. AI Olasılığı (0-1)",     "Kanıt kilidi: A/A+ için minimum AI gap olasılığı (varsayılan: 0.55)"),
            ("BT_MIN_NET_WR_FOR_A",   "A/A+ İçin Min. Net Backtest WR (0-1)",  "Kanıt kilidi: A/A+ için maliyet sonrası BT kazanma oranı (varsayılan: 0.50)"),
            ("MAX_OVERNIGHT_VAR_PCT", "Maks. Gece VaR95 Limiti (%)",           "Bu eşiğin üstündeki hisseler VaR-Alarm vetosu yer (varsayılan: 3.0)"),
            ("KELLY_FRACTION",        "Fractional Kelly Çarpanı (0-1)",        "Tam Kelly'nin ne kadarının kullanılacağı (varsayılan: 0.25 = Çeyrek Kelly)"),
            ("MAX_POSITION_PCT",      "Tek Hisse Maks. Portföy Payı (0-1)",    "Tek pozisyona yatırılabilecek maksimum sermaye oranı (varsayılan: 0.15)"),
            ("TOP_N_BULL",            "Boğa Rejiminde İncelenecek Aday Sayısı","50 tarama sonrası derin analize girecek hisse sayısı (varsayılan: 20)"),
            ("TOP_N_BEAR",            "Ayı Rejiminde İncelenecek Aday Sayısı", "Ayı rejiminde derin analize girecek hisse sayısı (varsayılan: 15)"),
            ("MAX_WORKERS_SCAN",      "Paralel Tarama Worker Sayısı",          "Aynı anda çalışan thread sayısı (varsayılan: 8)"),
        ]

        for idx, (k, label_txt, help_txt) in enumerate(settings_spec, start=1):
            tk.Label(frm, text=label_txt + ":", bg=self.PANEL, fg=self.FG,
                     font=("Segoe UI", 9, "bold")).grid(row=idx, column=0, sticky="w", pady=5, padx=(0, 12))
            v = tk.StringVar(value=str(CFG.get(k, "")))
            self.cfg_vars[k] = v
            tk.Entry(frm, textvariable=v, width=14, font=("Consolas", 10, "bold"),
                     bg=self.LOG_BG, fg=self.GREEN, insertbackground=self.FG,
                     relief="flat", justify="center",
                     highlightbackground=self.BORDER, highlightthickness=1).grid(row=idx, column=1, sticky="w", pady=5, padx=(0, 16), ipady=2)
            tk.Label(frm, text=help_txt, bg=self.PANEL, fg=self.DIM,
                     font=("Segoe UI", 9)).grid(row=idx, column=2, sticky="w", pady=5)

        btn_row = tk.Frame(frm, bg=self.PANEL)
        btn_row.grid(row=len(settings_spec)+2, column=0, columnspan=3, sticky="w", pady=(18, 4))

        tk.Button(btn_row, text="✅ Ayarları Kaydet ve Motor Konfigürasyonuna Uygula",
                  bg=self.ACCENT, fg="#ffffff", font=("Segoe UI", 10, "bold"),
                  relief="flat", padx=16, pady=6, cursor="hand2",
                  command=self._apply_settings).pack(side="left", padx=(0, 10))

        tk.Button(btn_row, text="↩️ Varsayılan v7.3 Realism Ayarlarına Dön",
                  bg=self.CARD, fg=self.FG, font=("Segoe UI", 9),
                  relief="flat", padx=12, pady=6, cursor="hand2",
                  command=self._reset_settings).pack(side="left")

    # ── SEKME 7: CANLI KONSOL LOGU ──────────────────────────────────────────
    def _build_tab_logs(self):
        top_l = tk.Frame(self.tab_logs, bg=self.PANEL, padx=10, pady=6)
        top_l.pack(fill="x", pady=(6, 4))
        tk.Label(top_l, text="💻 CANLI MOTOR LOGLARI & TABULATE KONSOL ÇIKTISI",
                 bg=self.PANEL, fg=self.CYAN, font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Button(top_l, text="🧹 Logları Temizle", bg=self.CARD, fg=self.FG,
                  relief="flat", padx=10, pady=3, cursor="hand2",
                  command=self.ekrani_temizle).pack(side="right")

        log_fr = tk.Frame(self.tab_logs, bg=self.BG)
        log_fr.pack(fill="both", expand=True)
        self.txt = tk.Text(log_fr, wrap="none", bg=self.LOG_BG, fg=self.FG,
                           font=("Consolas", 9), relief="flat",
                           state="disabled", insertbackground=self.FG)
        ys = ttk.Scrollbar(log_fr, orient="vertical", command=self.txt.yview)
        xs = ttk.Scrollbar(log_fr, orient="horizontal", command=self.txt.xview)
        self.txt.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        log_fr.rowconfigure(0, weight=1)
        log_fr.columnconfigure(0, weight=1)

        self.txt.tag_configure("green",  foreground="#7ee787")
        self.txt.tag_configure("red",    foreground="#ff7b72")
        self.txt.tag_configure("orange", foreground="#ffa657")
        self.txt.tag_configure("yellow", foreground="#e3b341")
        self.txt.tag_configure("cyan",   foreground="#79c0ff")
        self.txt.tag_configure("dim",    foreground="#6e7681")
        self.txt.tag_configure("normal", foreground=self.FG)

    # ── CANLI SAAT VE SEANS DURUMU ──────────────────────────────────────────
    def _update_clock(self):
        now = datetime.datetime.now()
        self.lbl_clock.config(text=now.strftime("%d.%m.%Y  %H:%M:%S"))
        mins = now.hour * 60 + now.minute
        if 1055 <= mins <= 1080:
            self.lbl_session.config(text="⚡ ALTIN PENCERE (17:35-18:00) — OVERNIGHT TARAMA İÇİN EN İDEAL ZAMAN!", fg=self.GREEN)
        elif 580 <= mins < 1055:
            kalan = 1060 - mins
            saat, dk = divmod(kalan, 60)
            self.lbl_session.config(text=f"🟢 BIST Seansı Açık  •  İdeal 17:40 penceresine {saat}s {dk}dk kaldı", fg=self.CYAN)
        else:
            self.lbl_session.config(text="🌙 BIST Seansı Kapalı (Kapanış Sonrası Analiz Modu)", fg=self.YELLOW)
        self.root.after(1000, self._update_clock)

    # ── TABLO SIRALAMA & FİLTRELEME ─────────────────────────────────────────
    def _parse_sort_val(self, val):
        if val is None:
            return (-1, "")
        s = str(val).strip().replace("₺", "").replace("%", "").replace(",", "").replace("+", "")
        if s.startswith("1:"):
            s = s[2:]
        try:
            return (0, float(s))
        except Exception:
            return (1, str(val))

    def _sort_treeview(self, tree, col, reverse):
        items = [(self._parse_sort_val(tree.set(k, col)), k) for k in tree.get_children("")]
        items.sort(key=lambda t: t[0], reverse=reverse)
        for index, (_, k) in enumerate(items):
            tree.move(k, "", index)
        tree.heading(col, command=lambda: self._sort_treeview(tree, col, not reverse))

    def _refresh_main_table(self):
        for item in self.tree_main.get_children():
            self.tree_main.delete(item)

        grade_filter = self.filter_grade_var.get()
        q = self.search_var.get().strip().upper()

        cols = self.tree_main["columns"]
        rank = 0
        for rec in self.data_records:
            sym = str(rec.get("Hisse", ""))
            grade = str(rec.get("Conviction_Grade", "D"))
            net_ev = float(rec.get("_net_ev", 0.0))

            if q and q not in sym.upper():
                continue
            if grade_filter == "Sadece A+ / A" and grade not in ("A+", "A"):
                continue
            if grade_filter == "A+ / A / B+" and grade not in ("A+", "A", "B+"):
                continue
            if grade_filter == "Pozitif Net EV (>0)" and net_ev <= 0:
                continue
            if grade_filter == "🎯 Sadece Sniper" and rec.get("_sn_tier") not in ("TAM_ONAY", "KOSULLU"):
                continue

            rank += 1
            vals = []
            for c in cols:
                if c == "Sira":
                    vals.append(rank)
                else:
                    vals.append(rec.get(c, "-"))

            if grade == "A+":
                tag = "grade_aplus"
            elif grade == "A":
                tag = "grade_a"
            elif grade == "B+":
                tag = "grade_bplus"
            elif grade == "B":
                tag = "grade_b"
            else:
                tag = "grade_low"

            self.tree_main.insert("", "end", iid=sym, values=vals, tags=(tag,))

    def _populate_all_views(self):
        self.stock_map = {str(r.get("Hisse", "")): r for r in self.data_records}
        self._refresh_main_table()

        # Tablo 2 ve 3
        for t in (self.tree_mods, self.tree_intel, self.tree_risk):
            for item in t.get_children():
                t.delete(item)

        mod_cols = self.tree_mods["columns"]
        intel_cols = self.tree_intel["columns"]

        for rec in self.data_records:
            self.tree_mods.insert("", "end", values=[rec.get(c, "-") for c in mod_cols])
            self.tree_intel.insert("", "end", values=[rec.get(c, "-") for c in intel_cols])

        self._recalc_portfolio_allocations()

        # KPI güncelle
        regime_lbl = "🐂 BOĞA" if self.current_regime == "BULL" else "🐻 AYI"
        self.kpi_regime[0].config(text=regime_lbl, fg=self.GREEN if self.current_regime == "BULL" else self.RED)
        self.kpi_regime[1].config(text=f"Süre: {self.last_scan_time:.0f} sn")

        total_n = len(self.data_records)
        self.kpi_scanned[0].config(text=f"{total_n} Hisse")

        aplus_n = sum(1 for r in self.data_records if r.get("Conviction_Grade") == "A+")
        a_n     = sum(1 for r in self.data_records if r.get("Conviction_Grade") == "A")
        bplus_n = sum(1 for r in self.data_records if r.get("Conviction_Grade") == "B+")
        self.kpi_aplus[0].config(text=f"{aplus_n} A+  /  {a_n} A")
        self.kpi_aplus[1].config(text=f"+ {bplus_n} adet B+ Adayı")

        if self.data_records:
            best = self.data_records[0]
            self.kpi_best[0].config(text=f"{best.get('Hisse')} [{best.get('Conviction_Grade')}]")
            self.kpi_best[1].config(text=f"Skor: {best.get('Conviction_Skor')} | NetEV: {best.get('Net_EV')}")

            evs = [float(r.get("_net_ev", 0.0)) for r in self.data_records]
            mean_ev = float(np.mean(evs)) if evs else 0.0
            self.kpi_netev[0].config(text=f"{mean_ev:+.2f}%", fg=self.GREEN if mean_ev > 0 else self.RED)

            syms = [str(r.get("Hisse")) for r in self.data_records]
            self.xray_combo["values"] = syms
            self.xray_combo_var.set(syms[0])
            self._render_xray(syms[0])

        # v7.5: Aşama-1 sonrası Sniper ön durumu (final karar Aşama-2'den sonra güncellenir)
        try:
            _ok = [r for r in self.data_records if r.get("_sn_tier") in ("TAM_ONAY", "KOSULLU")]
            if _ok:
                self.kpi_sniper[0].config(text=f"{len(_ok)} ön onay", fg=self.YELLOW)
                self.kpi_sniper[1].config(text=", ".join(str(r.get("Hisse")) for r in _ok[:4]) + " (final bekleniyor)")
            elif self.data_records:
                self.kpi_sniper[0].config(text="ÖN ELEME: 0", fg=self.RED)
                self.kpi_sniper[1].config(text="Kapıları geçen aday yok")
        except Exception:
            pass

    def _recalc_portfolio_allocations(self):
        try:
            pf = float(str(self.portfoy_var.get()).replace("₺", "").replace(".", "").replace(",", ".").strip())
            if pf > 0:
                CFG["PORTFOLIO_SIZE"] = pf
        except Exception:
            pf = CFG["PORTFOLIO_SIZE"]

        for item in self.tree_risk.get_children():
            self.tree_risk.delete(item)

        total_alloc_tl = 0.0
        for rec in self.data_records:
            fiyat = float(rec.get("Fiyat", 1.0) or 1.0)
            kelly_str = str(rec.get("Kelly_Pct", "%0")).replace("%", "").strip()
            var_str   = str(rec.get("Gece_VaR", "%3")).replace("%", "").strip()
            try:
                kelly_pct = float(kelly_str) / 100.0
            except Exception:
                kelly_pct = 0.0
            try:
                var_pct = float(var_str)
            except Exception:
                var_pct = 3.0

            stop_val = rec.get("Stop_Loss")
            atr_dist = abs(fiyat - float(stop_val)) if isinstance(stop_val, (int, float)) else None

            pos = KellyVaREngine.calculate_position_size(pf, kelly_pct, fiyat, var_pct, atr_dist)
            pos_tl = pos["tl"]
            pos_lot = pos["lot"]
            pos_pct = pos["pct"]
            maks_risk_tl = pos_tl * (var_pct / 100.0)

            rec["Pozisyon_TL"] = f"{pos_tl:,.0f}₺"
            rec["Pozisyon_Lot"] = pos_lot

            if rec.get("Conviction_Grade") in ("A+", "A", "B+"):
                total_alloc_tl += pos_tl

            vals = (
                rec.get("Hisse", "-"),
                rec.get("Conviction_Grade", "-"),
                rec.get("Fiyat", "-"),
                rec.get("Net_EV", "-"),
                rec.get("ATR", "-"),
                rec.get("Stop_Loss", "-"),
                rec.get("Chandelier_Stop", "-"),
                rec.get("Gece_VaR", "-"),
                rec.get("Kelly_Pct", "-"),
                f"{pos_tl:,.0f} ₺",
                pos_lot,
                f"%{pos_pct:.1f}",
                f"{maks_risk_tl:,.0f} ₺",
                rec.get("Manipulasyon", "-")
            )
            self.tree_risk.insert("", "end", values=vals)

        alloc_pct = (total_alloc_tl / (pf + 1e-9)) * 100.0
        self.kpi_heat[0].config(text=f"{total_alloc_tl:,.0f} ₺ (%{alloc_pct:.0f})".replace(",", "."))
        self.kpi_heat[1].config(text=f"A+/A/B+ Adayları Toplamı (Portföy: {pf:,.0f}₺)".replace(",", "."))

    # ── HİSSE RÖNTGENİ ÇİZİMİ ───────────────────────────────────────────────
    def _on_main_row_select(self, event):
        sel = self.tree_main.selection()
        if sel:
            sym = sel[0]
            self.xray_combo_var.set(sym)
            self._render_xray(sym)

    def _on_main_row_double_click(self, event):
        sel = self.tree_main.selection()
        if sel:
            sym = sel[0]
            self.xray_combo_var.set(sym)
            self._render_xray(sym)
            self.notebook.select(self.tab_xray)

    def _render_xray(self, sym):
        rec = self.stock_map.get(sym)
        if not rec:
            return

        grade = rec.get("Conviction_Grade", "-")
        skor  = rec.get("Conviction_Skor", 0)
        fiyat = rec.get("Fiyat", 0)
        net_ev = rec.get("Net_EV", "-")
        veto   = rec.get("Veto", "-")

        self.lbl_xray_header.config(
            text=f"📌 {sym}  │  Fiyat: {fiyat} ₺  │  Conviction: [{grade}] ({skor} Puan)  │  Net EV: {net_ev}  │  Veto: {veto}"
        )

        # 15 Modül Barlarını Güncelle
        for col_key, _, _ in self.MODULE_META:
            canvas, lbl = self.mod_bar_widgets[col_key]
            raw_str = str(rec.get(col_key, "0"))
            num_part = raw_str.split("(")[0].strip()
            try:
                val = float(num_part)
            except Exception:
                val = 0.0
            val = max(0.0, min(10.0, val))

            canvas.delete("all")
            fill_w = int((val / 10.0) * 218)
            color = self.GREEN if val >= 7.0 else (self.CYAN if val >= 5.0 else (self.YELLOW if val >= 3.5 else self.RED))
            if fill_w > 0:
                canvas.create_rectangle(1, 1, fill_w, 13, fill=color, outline="")
            lbl.config(text=raw_str, fg=color)

        # Sağ Röntgen Metni
        self.xray_text.configure(state="normal")
        self.xray_text.delete("1.0", "end")

        def w(line="", tag=None):
            if tag:
                self.xray_text.insert("end", line + "\n", tag)
            else:
                self.xray_text.insert("end", line + "\n")

        w(f"═══ {sym} MASTER DECISION KARAR ÖZETİ ═══", "h1")
        w(f"• Conviction Derecesi : {grade} ({skor} / 100  {rec.get('Guven_Araligi','')})", "good" if grade in ("A+", "A") else "warn")
        w(f"• Karar Açıklaması    : {rec.get('Conviction_Label', '-')}")
        w(f"• Piyasa Rejimi       : {rec.get('Regime', '-')}  |  Çelişki Cezası: {rec.get('Conflict_Ceza', '0')}")
        w(f"• Hard Veto Durumu    : {veto}", "bad" if veto != "✅Yok" else "good")
        w(f"• Veri Bar Durumu     : {rec.get('Veri_Notu', '-')}")
        w()

        w("═══ GERÇEKÇİLİK (REALISM PATCH) KANIT METRİKLERİ ═══", "h1")
        w(f"• Net Beklenen Getiri : {net_ev} (Komisyon+Slippage düşülmüş)", "good" if not str(net_ev).startswith("-") else "bad")
        w(f"• Tarihsel Gap WR     : {rec.get('Gap_WinRate', '-')}  |  Ortalama Gap: {rec.get('Ort_Gap', '-')}")
        w(f"• AI Gap-Up Olasılığı : {rec.get('AI_Guven', '-')}  |  Purged WF OOS İsabet: {rec.get('AI_OOS_Isabet', '-')}")
        w(f"• Hisse Net Backtest  : WR {rec.get('BT_WinRate', '-')}  |  Ort. Net: {rec.get('BT_AvgRet', '-')} ({rec.get('BT_Etiket', '-')})")
        w(f"• İstatistiksel Edge  : {rec.get('Stat_Edge', '-')} ({rec.get('Percentile', '-')})")
        w()

        w("═══ KADEMELİ HEDEF (TP), STOP & POZİSYON PLANI ═══", "h1")
        w(f"• Giriş Fiyatı (Kap.) : {fiyat} ₺")
        w(f"• ATR Stop-Loss       : {rec.get('Stop_Loss', '-')} ₺   |   Chandelier Stop: {rec.get('Chandelier_Stop', '-')} ₺", "bad")
        w(f"• TP1 (Erken %40 Sat) : {rec.get('TP1', '-')} ₺", "good")
        w(f"• TP2 (Ana %40 Sat)   : {rec.get('TP2', '-')} ₺", "good")
        w(f"• TP3 (Uzun Koşu %20) : {rec.get('TP3', '-')} ₺   |   Risk/Ödül: {rec.get('R/R', '-')}", "good")
        w(f"• Market Profile TPO  : POC: {rec.get('POC', '-')} ₺  |  VAH: {rec.get('VAH', '-')} ₺  |  VAL: {rec.get('VAL', '-')} ₺")
        w(f"• Kelly Önerilen Poz. : {rec.get('Pozisyon_TL', '-')} ({rec.get('Pozisyon_Lot', '-')} Lot)  |  Gece VaR95: {rec.get('Gece_VaR', '-')}", "warn")
        w()

        w("═══ AKTİF SİNYALLER & KURUMSAL İZLER ═══", "h1")
        w(f"• Elite Math Sinyaller: {rec.get('Aktif_Sinyal', '-')}")
        w(f"• Mum Formasyonları   : {rec.get('Mum_Formasyon', '-')}")
        w(f"• Smart Money (SMC)   : {rec.get('SMC_Sinyal', '-')}")
        w(f"• Çoklu Diverjans     : {rec.get('Diverjans', '-')}")
        w(f"• Fibonacci Çakışma   : {rec.get('Fib_Seviye', '-')}")
        w(f"• VWAP & Alım Baskısı : {rec.get('VWAP_Durum', '-')}  |  Alım Basıncı: {rec.get('Alim_Basinci', '-')}")
        w()

        try:
            f_val = float(fiyat)
            g_strong = round(f_val * 1.015, 2)
            g_mod    = round(f_val * 1.005, 2)
            g_flat   = round(f_val * 0.990, 2)
            w("═══ 🌅 SABAH 09:55 - 10:05 AÇILIŞ ÇIKIŞ PROTOKOLÜ ═══", "h1")
            w(f"🟢 Güçlü Gap-Up (≥ {g_strong:.2f} ₺ / +%1.5 üstü):", "good")
            w(f"   → Açılışta TP1 ({rec.get('TP1','-')}) bölgesinden lotların %40'ını realize et, kalanı Chandelier Stop ile sür.")
            w(f"🟡 Orta Gap-Up ({g_mod:.2f} ₺ - {g_strong:.2f} ₺ arası):", "warn")
            w("   → İlk 5 dakika (10:05'e kadar) tahta alım baskısını izle; VWAP üstünde kalıyorsa TP1/TP2 bekle.")
            w(f"🟠 Yatay / Hafif Eksi Açılış ({g_flat:.2f} ₺ - {g_mod:.2f} ₺):", "warn")
            w("   → Overnight gap tezi gerçekleşmedi; pozisyonun %50'sini hemen kapat, kalanına sıkı stop koy.")
            w(f"🔴 Negatif Gap (< {g_flat:.2f} ₺ / -%1.0 altı veya Stop altı):", "bad")
            w("   → GECE STRATEJİSİNDE DİSİPLİN KURALI: Umut etme, pozisyonun TAMAMINI açılışta kapat!")
        except Exception:
            pass

        self.xray_text.configure(state="disabled")

    # ── AŞAMA 2 TABLOSUNU DOLDURMA ──────────────────────────────────────────
    def _update_sniper_kpi(self, sel):
        """v7.5: Final Sniper kararını KPI kartına yazar."""
        try:
            picks = sel.get("picks", [])
            if picks:
                self.kpi_sniper[0].config(text=" + ".join(str(p["hisse"]) for p in picks), fg=self.GREEN)
                self.kpi_sniper[1].config(text=" | ".join(
                    f"{p['hisse']}: P%{p['p']*100:.0f} alt%{p['lb']*100:.0f}" for p in picks))
            else:
                self.kpi_sniper[0].config(text="İŞLEM YOK", fg=self.RED)
                self.kpi_sniper[1].config(text=str(sel.get("reason", ""))[:70])
        except Exception:
            pass

    def _populate_stage2_view(self):
        for item in self.tree_s2.get_children():
            self.tree_s2.delete(item)
        cols = self.tree_s2["columns"]
        for idx, rec in enumerate(self.stage2_records, start=1):
            vals = []
            for c in cols:
                if c == "Sira":
                    vals.append(idx)
                else:
                    vals.append(rec.get(c, "-"))
            self.tree_s2.insert("", "end", values=vals)

    def _populate_timesfm_view(self):
        for item in self.tree_tf.get_children():
            self.tree_tf.delete(item)
        cols = self.tree_tf["columns"]
        for idx, rec in enumerate(self.timesfm_records, start=1):
            vals = [idx if c == "Sira" else rec.get(c, "-") for c in cols]
            dec = str(rec.get("TimesFM Kararı", ""))
            tag = "up" if "YÜKSELİŞ" in dec else ("down" if "DÜŞÜŞ" in dec else "")
            self.tree_tf.insert("", "end", values=vals, tags=(tag,) if tag else ())

    # ── AYARLARI UYGULAMA ───────────────────────────────────────────────────
    def _apply_settings(self):
        int_keys = {"TOP_N_BULL", "TOP_N_BEAR", "MAX_WORKERS_SCAN", "SNIPER_MAX_PICKS"}
        updated = 0
        for k, var in self.cfg_vars.items():
            raw_v = var.get().strip().replace(",", ".")
            try:
                if k == "SNIPER_MODE":
                    mv = raw_v.upper()
                    if mv in SNIPER_PRESETS:
                        CFG[k] = mv
                        updated += 1
                    continue
                if k in int_keys:
                    CFG[k] = int(float(raw_v))
                else:
                    CFG[k] = float(raw_v)
                updated += 1
            except Exception:
                pass
        self._recalc_portfolio_allocations()
        messagebox.showinfo("Ayarlar Güncellendi",
                            f"{updated} parametre motor konfigürasyonuna (CFG) başarıyla uygulandı.")

    def _reset_settings(self):
        defaults = {
            "TX_COST_ROUNDTRIP_PCT": 0.25,
            "MIN_AVG_TRADED_TL": 5_000_000,
            "MAX_TODAY_GAP_PCT": 4.0,
            "MAX_CHANGE_BUY": 6.5,
            "MIN_CHANGE_BUY": -1.0,
            "MIN_NET_EV_PCT": 0.05,
            "AI_MIN_PROB_FOR_A": 0.55,
            "BT_MIN_NET_WR_FOR_A": 0.50,
            "MAX_OVERNIGHT_VAR_PCT": 3.0,
            "KELLY_FRACTION": 0.25,
            "MAX_POSITION_PCT": 0.15,
            "TOP_N_BULL": 20,
            "TOP_N_BEAR": 15,
            "MAX_WORKERS_SCAN": 8,
            "SNIPER_MODE": "STRICT",
            "SNIPER_TARGET_GAP_PCT": 1.0,
            "SNIPER_MAX_PICKS": 2,
        }
        for k, val in defaults.items():
            CFG[k] = val
            if k in self.cfg_vars:
                self.cfg_vars[k].set(str(val))
        messagebox.showinfo("Varsayılan Ayarlar", "Tüm parametreler v7.3 Realism Patch varsayılanlarına döndürüldü.")

    # ── LOG VE KUYRUK YÖNETİMİ ──────────────────────────────────────────────
    def _log(self, mesaj):
        self._logq.put(("LOG", mesaj))

    def _tag_for(self, line):
        if any(m in line for m in ("✅", "🏆", "🥇", "🎉", "[+]")):
            return "green"
        if any(m in line for m in ("❌", "🔴", "[!]")):
            return "red"
        if any(m in line for m in ("⚠️", "🟠")):
            return "orange"
        if any(m in line for m in ("🟡", "⬜", "📊")):
            return "yellow"
        if any(m in line for m in ("━", "──", "═", "█", "│", "├", "└")):
            return "cyan"
        if line.startswith("     ") or line.startswith("   "):
            return "dim"
        return "normal"

    def _insert_log(self, line):
        line = _ANSI_RE.sub("", str(line))
        tag = self._tag_for(line)
        self.txt.configure(state="normal")
        self.txt.insert("end", line + "\n", tag)
        try:
            if int(self.txt.index("end-1c").split(".")[0]) > 6000:
                self.txt.delete("1.0", "2001.0")
        except Exception:
            pass
        self.txt.configure(state="disabled")
        self.txt.see("end")
        self._report_lines.append(line)

        # İlerleme çubuğunu log satırlarından otomatik tahmin et
        m_scan = _re.search(r"\[(\d+)/50\]", line)
        if m_scan:
            done_s = int(m_scan.group(1))
            self.progress["value"] = min(45, int(done_s / 50 * 45))
        m_an = _re.search(r"\[\s*(\d+)/(\d+)\].*analiz ediliyor", line)
        if m_an:
            cur_a, tot_a = int(m_an.group(1)), max(1, int(m_an.group(2)))
            self.progress["value"] = 45 + min(45, int(cur_a / tot_a * 45))

    def _poll(self):
        try:
            while True:
                item = self._logq.get_nowait()
                if isinstance(item, tuple):
                    kind, payload = item
                else:
                    kind, payload = "LOG", item

                if kind == "LOG":
                    self._insert_log(payload)
                elif kind == "STAGE1_DATA":
                    recs, reg, tot_t = payload
                    self.data_records = recs
                    self.current_regime = reg
                    self.last_scan_time = tot_t
                    self._populate_all_views()
                elif kind == "STAGE2_DATA":
                    self.stage2_records = payload
                    self._populate_stage2_view()
                elif kind == "SNIPER_DATA":
                    self._update_sniper_kpi(payload)
                elif kind == "TIMESFM_DATA":
                    self.timesfm_records = payload
                    self._populate_timesfm_view()
                elif kind == "DONE":
                    self.progress["value"] = 100
                    self._on_done()
        except _pyqueue.Empty:
            pass

        if self._running and self._start_time is not None:
            now = time.time()
            if now - self._last_tick >= 1.0:
                self._last_tick = now
                gecen = int(now - self._start_time)
                self._status_var.set(f"Durum: ANALİZ ÇALIŞIYOR...  ⏱️ {gecen // 60}dk {gecen % 60:02d}sn")
        self.root.after(60, self._poll)

    # ── AKSİYONLAR: TAM TARAMA / TEK HİSSE / MANUEL AŞAMA 2 ─────────────────
    def _sync_Quick_cfg(self):
        try:
            deger = float(str(self.portfoy_var.get())
                          .replace("₺", "").replace(".", "").replace(",", ".").strip())
            if deger > 0:
                CFG["PORTFOLIO_SIZE"] = deger
        except Exception:
            pass
        CFG["PRE_CLOSE_MODE"] = bool(self.pre_close_var.get())

    def taramayi_baslat(self):
        if self._running:
            return
        self._sync_Quick_cfg()
        stage2 = bool(self.stage2_var.get())
        self.timesfm_records = []          # v7.6: eski TimesFM sonuçları yeni taramada görünmesin
        self._populate_timesfm_view()

        self._running = True
        self._start_time = time.time()
        self._last_tick = 0.0
        self.progress["value"] = 2
        self._btn_start.config(state="disabled", text="⏳ TARAMA ÇALIŞIYOR...")
        self._btn_single.config(state="disabled")
        self._status_var.set("Durum: Başlatılıyor — paket kontrolü...")

        self._log("═" * 78)
        self._log(f"🌙 BIST OVERNIGHT TARAMA v7.4 PRO — {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}")
        self._log(f"   Portföy: {CFG['PORTFOLIO_SIZE']:,.0f} ₺ | Aşama 2: {'AÇIK' if stage2 else 'KAPALI'}".replace(",", "."))
        self._log("═" * 78)
        threading.Thread(target=self._worker_full, args=(stage2,), daemon=True).start()

    def _worker_full(self, stage2):
        q = self._logq
        try:
            q.put(("LOG", ""))
            q.put(("LOG", "📦 ADIM 1/2: GEREKLİ PAKETLER KONTROL EDİLİYOR / KURULUYOR..."))
            paketler_hazir = install_required_packages(log_fn=lambda m: q.put(("LOG", m)))
            if not paketler_hazir:
                q.put(("LOG", "❌ Eksik paket(ler) nedeniyle tarama DURDURULDU."))
                return

            q.put(("LOG", ""))
            q.put(("LOG", "🌙 ADIM 2/2: TAM TARAMA BAŞLIYOR — 50 Tarama + 15 Modül + Master Decision"))

            _old_stdout = sys.stdout
            _writer = _QueueWriter(q)
            sys.stdout = _writer
            try:
                run_full_pipeline(
                    run_stage2_enabled=stage2,
                    callback_stage1=lambda recs, reg, tt: q.put(("STAGE1_DATA", (recs, reg, tt))),
                    callback_stage2=lambda s2: q.put(("STAGE2_DATA", s2)),
                    callback_sniper=lambda sel: q.put(("SNIPER_DATA", sel)),
                    run_timesfm_enabled=bool(self.timesfm_var.get()),
                    callback_timesfm=lambda tf: q.put(("TIMESFM_DATA", tf))
                )
            finally:
                sys.stdout = _old_stdout
                _writer.flush()

            q.put(("LOG", ""))
            q.put(("LOG", "🏁 TARAMA TAMAMLANDI ✅"))
        except Exception as e:
            q.put(("LOG", f"❌ KRİTİK HATA: {e}"))
            q.put(("LOG", traceback.format_exc()))
        finally:
            q.put(("DONE", None))

    def tek_hisse_analiz_baslat(self):
        if self._running:
            return
        sym = self.single_sym_var.get().strip().upper()
        if not sym:
            messagebox.showwarning("Sembol Girin", "Lütfen analiz edilecek BIST hisse sembolünü (örn. THYAO, ASELS) girin.")
            return

        self._sync_Quick_cfg()
        stage2 = bool(self.stage2_var.get())

        self._running = True
        self._start_time = time.time()
        self._last_tick = 0.0
        self.progress["value"] = 15
        self._btn_start.config(state="disabled")
        self._btn_single.config(state="disabled", text="⏳ ANALİZ...")
        self._status_var.set(f"Durum: {sym} için 15 Modül + AI Derin Analiz çalışıyor...")

        threading.Thread(target=self._worker_single, args=(sym, stage2), daemon=True).start()

    def _worker_single(self, sym, stage2):
        q = self._logq
        try:
            paketler_hazir = install_required_packages(log_fn=lambda m: q.put(("LOG", m)))
            if not paketler_hazir:
                return
            _old_stdout = sys.stdout
            _writer = _QueueWriter(q)
            sys.stdout = _writer
            try:
                run_single_stock_deep_dive(
                    sym,
                    stage2_enabled=stage2,
                    callback_stage1=lambda recs, reg, tt: q.put(("STAGE1_DATA", (recs, reg, tt))),
                    callback_stage2=lambda s2: q.put(("STAGE2_DATA", s2))
                )
            finally:
                sys.stdout = _old_stdout
                _writer.flush()
            q.put(("LOG", "🏁 TEK HİSSE ANALİZİ TAMAMLANDI ✅"))
        except Exception as e:
            q.put(("LOG", f"❌ HATA: {e}"))
            q.put(("LOG", traceback.format_exc()))
        finally:
            q.put(("DONE", None))

    def asama2_manuel_calistir(self):
        if self._running:
            return
        hisseler = [r.get("Hisse") for r in self.data_records if r.get("_sn_tier") in ("TAM_ONAY", "KOSULLU")][:4]
        if not hisseler:
            hisseler = [r.get("Hisse") for r in self.data_records if r.get("Conviction_Grade") in ("A+", "A", "B+")][:8]
        if not hisseler and self.data_records:
            hisseler = [r.get("Hisse") for r in self.data_records[:5]]
        if not hisseler:
            sym = self.single_sym_var.get().strip().upper()
            if sym:
                hisseler = [sym]
            else:
                messagebox.showinfo("Hisse Yok", "Önce tarama çalıştırın veya sağ üstteki kutuya bir hisse sembolü yazın.")
                return

        self._running = True
        self._start_time = time.time()
        self._btn_start.config(state="disabled")
        self._btn_single.config(state="disabled")

        def _w():
            q = self._logq
            _old_stdout = sys.stdout
            _writer = _QueueWriter(q)
            sys.stdout = _writer
            try:
                run_stage2(hisseler, callback_fn=lambda s2: q.put(("STAGE2_DATA", s2)))
                q.put(("LOG", "🏁 AŞAMA 2 ANALİZİ TAMAMLANDI ✅"))
            finally:
                sys.stdout = _old_stdout
                _writer.flush()
                q.put(("DONE", None))

        threading.Thread(target=_w, daemon=True).start()

    def timesfm_manuel_calistir(self):
        if self._running:
            return
        if not self.data_records:
            messagebox.showinfo("Hisse Yok", "Önce tarama çalıştırın; TimesFM, tarama çıktısındaki hisselere uygulanır.")
            return

        self._running = True
        self._start_time = time.time()
        self._btn_start.config(state="disabled")
        self._btn_single.config(state="disabled")
        kayitlar = list(self.data_records)

        def _w():
            q = self._logq
            _old_stdout = sys.stdout
            _writer = _QueueWriter(q)
            sys.stdout = _writer
            try:
                run_timesfm_stage(kayitlar, callback_fn=lambda tf: q.put(("TIMESFM_DATA", tf)))
                q.put(("LOG", "🏁 TIMESFM TAHMİNİ TAMAMLANDI ✅"))
            except Exception as e:
                q.put(("LOG", f"❌ TimesFM hatası: {e}"))
            finally:
                sys.stdout = _old_stdout
                _writer.flush()
                q.put(("DONE", None))

        threading.Thread(target=_w, daemon=True).start()

    def _on_done(self):
        self._running = False
        self._btn_start.config(state="normal", text="🚀 TAM TARAMAYI BAŞLAT")
        self._btn_single.config(state="normal", text="🔍 HİSSE ANALİZ ET")
        gecen = int(time.time() - self._start_time) if self._start_time else 0
        self._start_time = None
        yol = self._rapor_kaydet()
        if yol:
            self._status_var.set(f"Durum: Tamamlandı ({gecen // 60}dk {gecen % 60:02d}sn)  │  Otomatik Rapor: {yol}")
        else:
            self._status_var.set(f"Durum: Tamamlandı ({gecen // 60}dk {gecen % 60:02d}sn)")

    # ── DIŞA AKTARMA (EXCEL / CSV / TXT) ────────────────────────────────────
    def excel_kaydet(self):
        if not self.data_records:
            messagebox.showinfo("Veri Yok", "Excel'e aktarmak için önce tarama veya hisse analizi çalıştırın.")
            return
        yol = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            initialfile=f"BIST_Overnight_Rapor_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.xlsx",
            title="Excel Raporu Olarak Kaydet",
            filetypes=[("Excel Dosyası", "*.xlsx")],
        )
        if not yol:
            return
        try:
            with pd.ExcelWriter(yol, engine="openpyxl") as writer:
                df_clean = pd.DataFrame([
                    {k: v for k, v in r.items() if not str(k).startswith("_")}
                    for r in self.data_records
                ])
                df_clean.to_excel(writer, sheet_name="Master_Conviction", index=False)
                if self.stage2_records:
                    pd.DataFrame(self.stage2_records).to_excel(writer, sheet_name="Asama2_Saatlik_GapUp", index=False)
                if self.timesfm_records:
                    pd.DataFrame(self.timesfm_records).to_excel(writer, sheet_name="TimesFM_Tahmin", index=False)
            self._status_var.set(f"Durum: Excel raporu kaydedildi → {yol}")
            messagebox.showinfo("Excel Kaydedildi", f"Detaylı Excel raporu başarıyla oluşturuldu:\n{yol}")
        except Exception as e:
            messagebox.showerror("Excel Hatası", f"Excel kaydedilemedi: {e}")

    def csv_kaydet(self):
        if not self.data_records:
            messagebox.showinfo("Veri Yok", "CSV'ye aktarmak için önce tarama veya hisse analizi çalıştırın.")
            return
        yol = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"BIST_Overnight_Rapor_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.csv",
            title="CSV Olarak Kaydet",
            filetypes=[("CSV Dosyası", "*.csv")],
        )
        if not yol:
            return
        try:
            df_clean = pd.DataFrame([
                {k: v for k, v in r.items() if not str(k).startswith("_")}
                for r in self.data_records
            ])
            df_clean.to_csv(yol, index=False, encoding="utf-8-sig")
            self._status_var.set(f"Durum: CSV kaydedildi → {yol}")
        except Exception as e:
            messagebox.showerror("CSV Hatası", f"CSV kaydedilemedi: {e}")

    def _rapor_kaydet(self):
        if not self._report_lines:
            return None
        try:
            try:
                base_dir = os.path.dirname(os.path.abspath(__file__))
            except Exception:
                base_dir = os.getcwd()
            klasor = os.path.join(base_dir, "tarama_raporlari")
            os.makedirs(klasor, exist_ok=True)
            zaman = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            yol = os.path.join(klasor, f"tarama_raporu_{zaman}.txt")
            with open(yol, "w", encoding="utf-8") as f:
                f.write("\n".join(self._report_lines))
            self._last_report_path = yol
            return yol
        except Exception as e:
            self._log(f"⚠️ Rapor kaydedilemedi: {e}")
            return None

    def raporu_farkli_kaydet(self):
        if not self._report_lines:
            messagebox.showinfo("Rapor", "Kaydedilecek rapor yok — önce tarama çalıştırın.")
            return
        yol = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=f"tarama_raporu_{datetime.datetime.now().strftime('%Y-%m-%d')}.txt",
            title="Raporu kaydet",
            filetypes=[("Metin dosyası", "*.txt"), ("Tüm dosyalar", "*.*")],
        )
        if yol:
            try:
                with open(yol, "w", encoding="utf-8") as f:
                    f.write("\n".join(self._report_lines))
                self._status_var.set(f"Durum: Rapor kaydedildi: {yol}")
            except Exception as e:
                messagebox.showerror("Hata", f"Kaydedilemedi: {e}")

    def ekrani_temizle(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")
        self._report_lines = []
        self._log("🧹 Log ekranı temizlendi.")

    def _cikis(self):
        if self._running:
            cevap = messagebox.askyesno("Çıkış",
                                         "Tarama şu anda ÇALIŞIYOR.\n"
                                         "Çıkarsanız işlem iptal edilir.\n\nÇıkmak istiyor musunuz?")
            if not cevap:
                return
        self.root.destroy()


# =============================================================================
# 21. ÇALIŞTIRMA — MASAÜSTÜ GUI (varsayılan) veya COLAB / JUPYTER / CLI MODU
# =============================================================================
def _can_open_gui():
    """Masaüstü ekranı (DISPLAY) var mı ve Jupyter/Colab dışında mıyız kontrol eder."""
    if "--cli" in sys.argv:
        return False
    # Jupyter / Google Colab / IPython kernel kontrolü
    if "ipykernel" in sys.modules or "google.colab" in sys.modules:
        return False
    # Linux/macOS headless sunucu kontrolü
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        return False
    return HAS_TKINTER

if __name__ == "__main__":
    if _can_open_gui():
        try:
            _root = tk.Tk()
            TaramaUygulamasi(_root)
            _root.mainloop()
        except Exception as _gui_err:
            print(f"⚠️ Grafik arayüz açılamadı ({_gui_err}) — Otomatik Konsol/Notebook moduna geçiliyor...\n")
            install_required_packages()
            run_full_pipeline(run_stage2_enabled=True)
    else:
        print("🖥️ Notebook / Colab / Konsol ortamı algılandı — Tarama doğrudan başlatılıyor...\n")
        install_required_packages()
        run_full_pipeline(run_stage2_enabled=True)
