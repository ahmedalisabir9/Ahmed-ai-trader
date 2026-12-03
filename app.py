# AHMED AI TRADER - single-file version (generated). Educational analysis only; never places trades.

# ======== config.py ========
# Central configuration, default settings and logging for AHMED AI TRADER.
import logging
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
HISTORY_FILE = DATA_DIR / "signal_history.csv"

BRAND = "AHMED AI TRADER"
TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h"]
TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}

# Yahoo Finance symbols (free, public, may be delayed). Add your own here.
MARKETS = {
    "Forex": {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X", "AUD/USD": "AUDUSD=X",
              "USD/CAD": "CAD=X", "USD/CHF": "CHF=X", "NZD/USD": "NZDUSD=X", "EUR/GBP": "EURGBP=X",
              "EUR/JPY": "EURJPY=X", "GBP/JPY": "GBPJPY=X", "AUD/JPY": "AUDJPY=X", "EUR/AUD": "EURAUD=X",
              "EUR/CAD": "EURCAD=X", "EUR/CHF": "EURCHF=X", "GBP/AUD": "GBPAUD=X", "GBP/CAD": "GBPCAD=X",
              "GBP/CHF": "GBPCHF=X", "AUD/CAD": "AUDCAD=X", "CAD/JPY": "CADJPY=X", "CHF/JPY": "CHFJPY=X",
              "NZD/JPY": "NZDJPY=X"},
    "Crypto": {"Bitcoin": "BTC-USD", "Ethereum": "ETH-USD", "Solana": "SOL-USD", "XRP": "XRP-USD",
               "Litecoin": "LTC-USD", "Dogecoin": "DOGE-USD", "Cardano": "ADA-USD", "BNB": "BNB-USD"},
    "Stocks": {"Apple": "AAPL", "Tesla": "TSLA", "Microsoft": "MSFT", "Amazon": "AMZN", "NVIDIA": "NVDA",
               "Google": "GOOGL", "Meta": "META"},
    "Commodities": {"Gold": "GC=F", "Silver": "SI=F", "Crude Oil": "CL=F"},
}
# Quotex OTC prices are made by the broker and are NOT publicly available. These entries use the REAL market
# price of the same pair as a rough PROXY and are always labelled as such in the app.
OTC_GROUP = "Quotex OTC (proxy)"
_OTC_SOURCE = {**MARKETS["Forex"], "USD/PKR": "PKR=X", "USD/INR": "INR=X", "USD/BDT": "BDT=X", "USD/BRL": "BRL=X",
               "USD/MXN": "MXN=X", "USD/TRY": "TRY=X", "USD/ZAR": "ZAR=X"}
MARKETS[OTC_GROUP] = {f"{name} OTC": sym for name, sym in _OTC_SOURCE.items()}
TRADE_TIMES = ["1 min", "2 min", "3 min", "5 min"]   # shortest real option is 1 min (no free data below that)
PAIRS = {name: (group, sym) for group, d in MARKETS.items() for name, sym in d.items()}

# trade time -> (candle size used, number of candles the trade lasts)
EXPIRY = {"1 min": ("1m", 1), "2 min": ("1m", 2), "3 min": ("1m", 3), "5 min": ("5m", 1),
          "15 min": ("15m", 1), "30 min": ("30m", 1), "1 hour": ("1h", 1)}

RISK_WARNING = ("Educational analysis only. Signals are rule-based indicator readings, not predictions "
                "and not guarantees. The score is NOT a probability of winning. Short-term and binary-style "
                "trading carries a high risk of losing your entire stake.")
QUOTEX_NOTE = ("Quotex (especially OTC) prices are broker-generated and can differ from the public market "
               "data shown here. Always compare before acting.")


@dataclass
class Settings:
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    rsi_extreme: int = 80        # BUY blocked above this RSI, SELL blocked below 100 - this
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    adx_period: int = 14
    min_adx: float = 20.0        # trend-strength threshold
    sr_lookback: int = 30        # candles used for support / resistance
    min_score: int = 60          # minimum alignment score for BUY / SELL
    horizon_bars: int = 3        # analysis horizon in candles
    payout_pct: float = 85.0     # binary-style payout used in backtests / stats
    cost_pct: float = 0.005      # spread/slippage as % of price
    chart_bars: int = 150
    drop_last_candle: bool = True  # ignore the still-forming candle

    def validate(self) -> list:
        e = []
        if not 2 <= self.ema_fast < self.ema_slow <= 200:
            e.append("EMA fast must be smaller than EMA slow (range 2-200).")
        if not 2 <= self.rsi_period <= 100:
            e.append("RSI period must be 2-100.")
        if not 50 <= self.rsi_extreme <= 100:
            e.append("RSI extreme must be 50-100.")
        if not (2 <= self.macd_fast < self.macd_slow <= 100 and 2 <= self.macd_signal <= 50):
            e.append("MACD: fast < slow (2-100) and signal 2-50.")
        if not 2 <= self.adx_period <= 100:
            e.append("ADX period must be 2-100.")
        if not 0 <= self.min_adx <= 60:
            e.append("Minimum ADX must be 0-60.")
        if not 5 <= self.sr_lookback <= 200:
            e.append("Support/resistance lookback must be 5-200.")
        if not 0 <= self.min_score <= 100:
            e.append("Minimum score must be 0-100.")
        if not 1 <= self.horizon_bars <= 50:
            e.append("Horizon must be 1-50 candles.")
        if not 50 <= self.payout_pct <= 100:
            e.append("Payout must be 50-100 %.")
        if not 0 <= self.cost_pct <= 1:
            e.append("Cost must be 0-1 % of price.")
        if not 50 <= self.chart_bars <= 1000:
            e.append("Chart candles must be 50-1000.")
        return e


def setup_logging() -> None:
    root = logging.getLogger()
    if any(getattr(h, "_ait", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers = [logging.StreamHandler()]
    try:
        LOG_DIR.mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler(LOG_DIR / "app.log", maxBytes=1_000_000, backupCount=2))
    except OSError:
        pass
    for h in handlers:
        h.setFormatter(fmt)
        h._ait = True
        root.addHandler(h)

# ======== indicators/technical.py ========
# Technical indicators. Every indicator is causal: the value at row i only uses rows <= i.
import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI (0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_g = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((avg_l == 0) & (avg_g > 0), 100.0)
    out = out.mask((avg_l == 0) & (avg_g == 0), 50.0)
    return out


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
                     axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return _wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average Directional Index = trend strength (not direction)."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    a = atr(df, n)
    plus_di = 100 * _wilder(plus_dm, n) / a
    minus_di = 100 * _wilder(minus_dm, n) / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder(dx, n)


def candle_pattern(df: pd.DataFrame) -> pd.Series:
    """+1 bullish (engulfing / hammer), -1 bearish (engulfing / shooting star), 0 none."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    po, pc = o.shift(), c.shift()
    bull_eng = (pc < po) & (c > o) & (c >= po) & (o <= pc)
    bear_eng = (pc > po) & (c < o) & (c <= po) & (o >= pc)
    hammer = (lower >= 2 * body) & (upper <= body) & ((h - l) > 0)
    star = (upper >= 2 * body) & (lower <= body) & ((h - l) > 0)
    bull = bull_eng | (hammer & ~star)
    bear = bear_eng | (star & ~hammer)
    return pd.Series(np.select([bull, bear], [1, -1], 0), index=df.index)


def warmup_bars(s) -> int:
    return int(max(3 * s.macd_slow + s.macd_signal, 3 * s.ema_slow, 3 * s.rsi_period,
                   3 * s.adx_period, s.sr_lookback + 1))


def add_indicators(df: pd.DataFrame, s) -> pd.DataFrame:
    out = df.copy()
    c = out["close"]
    out["ema_fast"] = ema(c, s.ema_fast)
    out["ema_slow"] = ema(c, s.ema_slow)
    out["rsi"] = rsi(c, s.rsi_period)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(c, s.macd_fast, s.macd_slow, s.macd_signal)
    out["adx"] = adx(out, s.adx_period)
    out["atr"] = atr(out, s.adx_period)
    out["support"] = out["low"].rolling(s.sr_lookback).min().shift(1)
    out["resistance"] = out["high"].rolling(s.sr_lookback).max().shift(1)
    out["pattern"] = candle_pattern(out)
    out["ready"] = np.arange(len(out)) >= warmup_bars(s)
    return out

# ======== signals/engine.py ========
# Transparent rule-based signal engine with a 0-100 indicator-alignment score.
# 
# The score measures how many indicators agree. It is NOT a probability of winning.
# Points: EMA 25 | RSI up to 20 | MACD 25 | ADX up to 15 | candle pattern 10 | S/R room 5.
# BUY/SELL needs EMA + RSI + MACD + trend strength (ADX) all aligned AND score >= min_score.
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ["ema_fast", "ema_slow", "rsi", "macd", "macd_signal", "macd_hist",
            "adx", "atr", "support", "resistance"]


@dataclass
class Signal:
    signal: str
    score: int
    trend: str
    entry_price: float
    bar_time: object = None
    confirmations: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


def trend_label(bias: int, adx_value: float, s) -> str:
    if bias == 0 or adx_value < s.min_adx:
        return "Sideways / weak trend"
    return ("Strong " if adx_value >= 2 * s.min_adx else "") + ("Uptrend" if bias > 0 else "Downtrend")


def evaluate_row(row, s, bar_time=None) -> Signal:
    price = float(row["close"])
    if not bool(row.get("ready", False)) or any(pd.isna(row[k]) for k in REQUIRED):
        return Signal("WAIT", 0, "Unknown", price, bar_time, [],
                      ["Insufficient data: indicators are still warming up."])
    bias = int(np.sign(row["ema_fast"] - row["ema_slow"]))
    if bias == 0:
        return Signal("WAIT", 0, trend_label(0, row["adx"], s), price, bar_time, [],
                      ["EMA fast equals EMA slow: no direction."])
    word = "BUY" if bias > 0 else "SELL"
    conf = []

    def add(name, ok, detail, pts, mx):
        conf.append({"Indicator": name, "Confirms": "YES" if ok else "NO", "Detail": detail,
                     "Points": round(pts, 1), "Max": mx})
        return pts

    rsi_v = row["rsi"]
    exhausted = rsi_v > s.rsi_extreme if bias > 0 else rsi_v < 100 - s.rsi_extreme
    rsi_ok = (rsi_v > 50 if bias > 0 else rsi_v < 50) and not exhausted
    rsi_detail = f"RSI {rsi_v:.1f}" + (" (exhausted move)" if exhausted else "")
    macd_ok = row["macd_hist"] * bias > 0
    adx_ok = row["adx"] >= s.min_adx
    pat = int(row["pattern"]) if not pd.isna(row.get("pattern", np.nan)) else 0
    room = (row["resistance"] - row["close"]) if bias > 0 else (row["close"] - row["support"])
    sr_ok = bool(room >= 0.5 * row["atr"] or room < 0)  # room to move, or a breakout

    total = 0.0
    total += add("EMA fast vs slow", True, f"EMA{s.ema_fast} {'>' if bias > 0 else '<'} EMA{s.ema_slow}", 25, 25)
    total += add("RSI", rsi_ok, rsi_detail,
                 (10 + 10 * min(abs(rsi_v - 50) / 20, 1)) if rsi_ok else 0, 20)
    total += add("MACD", macd_ok, f"histogram {row['macd_hist']:.5g}", 25 if macd_ok else 0, 25)
    total += add("Trend strength (ADX)", adx_ok, f"ADX {row['adx']:.1f} (min {s.min_adx:g})",
                 15 * min(row["adx"] / (2 * s.min_adx), 1) if adx_ok and s.min_adx > 0 else (15 if adx_ok else 0), 15)
    pat_txt = {1: "bullish pattern", -1: "bearish pattern", 0: "no pattern"}[pat]
    total += add("Candlestick pattern", pat == bias, pat_txt, 10 if pat == bias else 0, 10)
    total += add("Support / resistance room", sr_ok, "room to move" if sr_ok else "price near a barrier",
                 5 if sr_ok else 0, 5)

    score = int(round(min(total, 100)))
    core_ok = rsi_ok and macd_ok and adx_ok
    reasons = []
    if not rsi_ok:
        reasons.append("RSI does not confirm the EMA direction." if not exhausted else "RSI shows an exhausted move.")
    if not macd_ok:
        reasons.append("MACD conflicts with the EMA direction.")
    if not adx_ok:
        reasons.append("Trend is weak (ADX below minimum).")
    if core_ok and score < s.min_score:
        reasons.append(f"Score {score} is below the minimum {s.min_score}.")
    final = word if core_ok and score >= s.min_score else "WAIT"
    if final != "WAIT":
        reasons = [f"EMA, RSI, MACD and trend strength all confirm {word}."]
    return Signal(final, score, trend_label(bias, row["adx"], s), price, bar_time, conf, reasons)


def generate_signals(ind: pd.DataFrame, s) -> pd.DataFrame:
    """Signal for every row using only data up to that row (no look-ahead).
    Vectorised version of evaluate_row (same rules; a test checks they agree)."""
    g = {k: ind[k].to_numpy(dtype=float) for k in REQUIRED + ["close"]}
    pat = ind["pattern"].to_numpy()
    bias = np.sign(g["ema_fast"] - g["ema_slow"])
    has_nan = np.isnan(np.column_stack([g[k] for k in REQUIRED])).any(axis=1)
    valid = ind["ready"].to_numpy(bool) & ~has_nan & (bias != 0)
    long = bias > 0
    r = g["rsi"]
    exhausted = np.where(long, r > s.rsi_extreme, r < 100 - s.rsi_extreme)
    rsi_ok = np.where(long, r > 50, r < 50) & ~exhausted
    macd_ok = g["macd_hist"] * bias > 0
    adx_ok = g["adx"] >= s.min_adx
    if s.min_adx > 0:
        adx_pts = np.where(adx_ok, 15 * np.minimum(g["adx"] / (2 * s.min_adx), 1), 0.0)
    else:
        adx_pts = np.where(adx_ok, 15.0, 0.0)
    room = np.where(long, g["resistance"] - g["close"], g["close"] - g["support"])
    sr_ok = (room >= 0.5 * g["atr"]) | (room < 0)
    pts = 25.0
    pts = pts + np.where(rsi_ok, 10 + 10 * np.minimum(np.abs(r - 50) / 20, 1), 0.0)
    pts = pts + np.where(macd_ok, 25.0, 0.0)
    pts = pts + adx_pts
    pts = pts + np.where(pat == bias, 10.0, 0.0)
    pts = pts + np.where(sr_ok, 5.0, 0.0)
    score = np.where(valid, np.rint(np.minimum(np.nan_to_num(pts), 100)), 0).astype(int)
    go = valid & rsi_ok & macd_ok & adx_ok & (score >= s.min_score)
    sig = np.where(go, np.where(long, "BUY", "SELL"), "WAIT")
    return pd.DataFrame({"signal": sig, "score": score}, index=ind.index)

# ======== backtesting/engine.py ========
# Backtesting. SIMULATED results only - never real trading results.
# 
# No look-ahead: a signal uses data up to the close of candle i. The simulated entry is the OPEN of
# candle i+1 and the exit is the CLOSE of candle i+horizon. Signals whose exit is not yet available
# are not counted. Spread/slippage (cost_pct) is deducted from the price move; wins/losses are paid
# with a binary-style payout (win = +payout, loss = -1 stake, draw = 0).
from dataclasses import dataclass

import numpy as np
import pandas as pd


TRADE_COLS = ["signal_time", "signal", "entry_time", "entry", "exit_time", "exit", "outcome", "pnl"]


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    stats: dict
    equity: pd.Series


def simulate_trades(df: pd.DataFrame, signals: pd.DataFrame, s, non_overlapping: bool = True):
    h = s.horizon_bars
    n = len(df)
    opens, closes = df["open"].to_numpy(), df["close"].to_numpy()
    sig = signals["signal"].to_numpy()
    payout = s.payout_pct / 100.0
    rows, next_ok = [], 0
    for i in np.flatnonzero(sig != "WAIT"):
        if i >= n - h:                # last h candles cannot be resolved yet
            break
        if non_overlapping and i < next_ok:
            continue
        d = 1 if sig[i] == "BUY" else -1
        entry, exit_ = opens[i + 1], closes[i + h]
        net = d * (exit_ - entry) - entry * s.cost_pct / 100.0
        if net > 0:
            outcome, pnl = "WIN", payout
        elif net < 0:
            outcome, pnl = "LOSS", -1.0
        else:
            outcome, pnl = "DRAW", 0.0
        rows.append([df.index[i], sig[i], df.index[i + 1], entry, df.index[i + h], exit_, outcome, pnl])
        next_ok = i + h
    trades = pd.DataFrame(rows, columns=TRADE_COLS)
    return trades, compute_stats(trades, s, n)


def compute_stats(trades: pd.DataFrame, s, bars: int) -> dict:
    wins = int((trades["outcome"] == "WIN").sum())
    losses = int((trades["outcome"] == "LOSS").sum())
    draws = int((trades["outcome"] == "DRAW").sum())
    pnl = trades["pnl"].to_numpy() if len(trades) else np.array([])
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:] if len(equity) else equity
    gross_win, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "bars": bars, "signals": len(trades), "wins": wins, "losses": losses, "draws": draws,
        "win_rate": 100 * wins / (wins + losses) if wins + losses else None,
        "breakeven_win_rate": 100 / (1 + s.payout_pct / 100),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
        "net_pnl": float(pnl.sum()) if len(pnl) else 0.0,
        "max_drawdown": float((peak - equity).max()) if len(equity) else 0.0,
    }


def run_backtest(df: pd.DataFrame, s, non_overlapping: bool = True) -> BacktestResult:
    if len(df) < warmup_bars(s) + s.horizon_bars + 20:
        raise ValueError(f"Not enough candles: need at least {warmup_bars(s) + s.horizon_bars + 20}, got {len(df)}.")
    ind = add_indicators(df, s)
    signals = generate_signals(ind, s)
    trades, stats = simulate_trades(df, signals, s, non_overlapping)
    equity = pd.Series(trades["pnl"].cumsum().to_numpy(), index=trades["exit_time"]) if len(trades) else pd.Series(dtype=float)
    return BacktestResult(trades, stats, equity)

# ======== backtesting/optimizer.py ========
# Optimizer with a train/test split.
# 
# Settings are ranked using ONLY the first part of the candles (train). The best one is then judged on
# the last part (test) that was never used for choosing. Indicators are causal, so computing them on the
# full series leaks nothing. PASSED = still clearly above the break-even win rate on the test part.
# Passing is encouraging, NOT proof: confirm on a demo account first.
import math
from dataclasses import replace
from itertools import product

import pandas as pd


GRID = {"ema": [(5, 13), (9, 21), (12, 26), (21, 50)], "min_adx": [15, 20, 25, 30],
        "min_score": [50, 60, 70, 80], "horizon": [1, 2, 3, 5]}
MIN_CANDLES = 600


def wilson_lower(wins: int, n: int, z: float = 1.64) -> float:
    """Conservative win-rate estimate (%) that punishes small samples."""
    if n == 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - m) / d


def optimize(df: pd.DataFrame, base, train_frac=0.7, min_train_trades=40, min_test_trades=20,
             top=5, margin=3.0, horizons=None):
    """Returns (top_candidates_df, combos_tried). Row 0 (best on TRAIN only) gives the verdict."""
    if len(df) < MIN_CANDLES:
        raise ValueError(f"Need at least {MIN_CANDLES} candles, got {len(df)}.")
    split = int(len(df) * train_frac)
    breakeven = 100 / (1 + base.payout_pct / 100)
    rows, tried = [], 0
    for ef, es in GRID["ema"]:
        s1 = replace(base, ema_fast=ef, ema_slow=es)
        ind = add_indicators(df, s1)
        for adx_v, sc in product(GRID["min_adx"], GRID["min_score"]):
            s2 = replace(s1, min_adx=float(adx_v), min_score=sc)
            sigs = generate_signals(ind, s2)
            for h in (horizons or GRID["horizon"]):
                tried += 1
                s3 = replace(s2, horizon_bars=h)
                _, tr = simulate_trades(df.iloc[:split], sigs.iloc[:split], s3)
                n_tr = tr["wins"] + tr["losses"]
                if n_tr < min_train_trades:
                    continue
                _, te = simulate_trades(df.iloc[split:], sigs.iloc[split:], s3)
                n_te = te["wins"] + te["losses"]
                passed = bool(n_te >= min_test_trades and te["win_rate"] is not None
                              and te["win_rate"] >= breakeven + margin and te["net_pnl"] > 0)
                rows.append({"ema_fast": ef, "ema_slow": es, "min_adx": adx_v, "min_score": sc, "horizon": h,
                             "train_trades": n_tr, "train_win": tr["win_rate"],
                             "train_wilson": wilson_lower(tr["wins"], n_tr),
                             "test_trades": n_te, "test_win": te["win_rate"], "test_pnl": te["net_pnl"],
                             "breakeven": breakeven, "passed": passed})
    out = pd.DataFrame(rows)
    if out.empty:
        return out, tried
    return out.sort_values("train_wilson", ascending=False).head(top).reset_index(drop=True), tried

# ======== services/data_provider.py ========
# Market-data providers + CSV validation.
# 
# To add a data source: subclass DataProvider, implement fetch(), return a FetchResult.
# Never fabricate prices: if data cannot be fetched, return status "unavailable".
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd


log = logging.getLogger("data")
OHLC = ["open", "high", "low", "close"]
TIME_ALIASES = ["time", "datetime", "date", "timestamp", "gmt time", "local time"]
MAX_ROWS = 200_000


@dataclass
class FetchResult:
    df: object                      # DataFrame (UTC DatetimeIndex) or None
    source: str
    status: str                     # ok | stale | unavailable | csv
    message: str = ""
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    warnings: list = field(default_factory=list)


class DataProvider(ABC):
    name = "base"

    @abstractmethod
    def fetch(self, symbol: str, timeframe: str, drop_last: bool = True) -> FetchResult: ...


class YahooProvider(DataProvider):
    """Free public data via yfinance. May be delayed; 1m history is only ~5 days."""
    name = "Yahoo Finance (public, may be delayed)"
    PERIODS = {"1m": "5d", "5m": "30d", "15m": "30d", "30m": "30d", "1h": "180d"}

    def fetch(self, symbol, timeframe, drop_last=True):
        if timeframe not in self.PERIODS:
            return FetchResult(None, self.name, "unavailable", f"Unsupported timeframe {timeframe}")
        try:
            import yfinance as yf
            raw = yf.Ticker(symbol).history(period=self.PERIODS[timeframe], interval=timeframe,
                                            auto_adjust=False)
        except Exception as exc:  # network, rate limit, bad symbol ...
            log.warning("Yahoo fetch failed for %s %s: %s", symbol, timeframe, type(exc).__name__)
            return FetchResult(None, self.name, "unavailable", f"Could not reach the data source ({type(exc).__name__}).")
        if raw is None or raw.empty:
            return FetchResult(None, self.name, "unavailable", "The data source returned no candles (market closed or symbol unsupported).")
        df = raw.rename(columns=str.lower)
        if not set(OHLC).issubset(df.columns):
            return FetchResult(None, self.name, "unavailable", "Unexpected data format from source.")
        df = df[OHLC + (["volume"] if "volume" in df.columns else [])].dropna(subset=OHLC)
        idx = pd.DatetimeIndex(df.index)
        df.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).rename("time")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if drop_last and len(df) > 1:
            df = df.iloc[:-1]          # last candle may still be forming
        tfm = TF_MINUTES[timeframe]
        lag = (datetime.now(timezone.utc) - df.index[-1]).total_seconds() / 60 - tfm
        if lag > 3 * tfm + 15:
            return FetchResult(df, self.name, "stale",
                               f"Last closed candle is about {int(lag)} min old. Market may be closed or the feed delayed.")
        return FetchResult(df, self.name, "ok", "Public data - may be delayed ~15 min and differs from Quotex prices.")


def validate_ohlc(raw: pd.DataFrame):
    """Validate an uploaded OHLC table. Returns (clean_df | None, errors, warnings)."""
    errors, warns = [], []
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in TIME_ALIASES if c in df.columns), None)
    if tcol is None:
        errors.append("Missing time column (use one of: time, datetime, date, timestamp).")
    missing = [c for c in OHLC if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}.")
    if errors:
        return None, errors, warns
    df["time"] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    for c in OHLC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["time"] + OHLC)
    if n0 and (n0 - len(df)) / n0 > 0.05:
        errors.append(f"{n0 - len(df)} of {n0} rows have unreadable time or price values.")
    elif n0 != len(df):
        warns.append(f"Dropped {n0 - len(df)} unreadable rows.")
    bad = (df["high"] < df[["open", "close", "low"]].max(axis=1)) | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    bad |= (df[OHLC] <= 0).any(axis=1)
    if len(df) and bad.mean() > 0.01:
        errors.append(f"{int(bad.sum())} rows break OHLC rules (high must be the highest, low the lowest, prices > 0).")
    elif bad.any():
        warns.append(f"Dropped {int(bad.sum())} rows that break OHLC rules.")
        df = df[~bad]
    dups = df["time"].duplicated().sum()
    if dups:
        warns.append(f"Removed {int(dups)} duplicate timestamps.")
    df = df.drop_duplicates("time", keep="last").sort_values("time")
    if len(df) < 60:
        errors.append(f"Only {len(df)} valid candles; at least 60 are needed (200+ recommended).")
    if errors:
        return None, errors, warns
    keep = OHLC + (["volume"] if "volume" in df.columns else [])
    df = df.set_index("time")[keep]
    if len(df) > MAX_ROWS:
        warns.append(f"File truncated to the latest {MAX_ROWS} candles.")
        df = df.tail(MAX_ROWS)
    return df, errors, warns

# ======== services/history.py ========
# Signal history stored in a local CSV. Unresolved signals stay 'pending' - never win or loss.
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


log = logging.getLogger("history")
HISTORY_COLUMNS = ["id", "generated_at", "asset", "symbol", "timeframe", "signal", "entry_price", "score",
           "horizon_bars", "bar_time", "status", "exit_price", "outcome"]


def history_load(path: Path = HISTORY_FILE) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, dtype={c: "object" for c in ("id", "generated_at", "asset", "symbol", "timeframe", "signal", "bar_time", "status", "outcome")})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    except Exception as exc:
        log.error("Could not read history: %s", type(exc).__name__)
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    for c in HISTORY_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df["outcome"] = df["outcome"].astype("object")
    return df[HISTORY_COLUMNS]


def history_save(df: pd.DataFrame, path: Path = HISTORY_FILE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def log_signal(asset, symbol, tf, sig, s, path: Path = HISTORY_FILE) -> bool:
    """Append a BUY/SELL signal once per candle. Returns True if newly stored."""
    if sig.signal == "WAIT":
        return False
    bar = pd.Timestamp(sig.bar_time).isoformat()
    sid = f"{symbol}|{tf}|{s.horizon_bars}|{bar}"
    df = history_load(path)
    if (df["id"] == sid).any():
        return False
    row = {"id": sid, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "asset": asset, "symbol": symbol, "timeframe": tf, "signal": sig.signal,
           "entry_price": sig.entry_price, "score": sig.score, "horizon_bars": s.horizon_bars,
           "bar_time": bar, "status": "pending", "exit_price": None, "outcome": None}
    history_save(pd.concat([df, pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row]), path)
    return True


def resolve_pending(prices: pd.DataFrame, symbol, tf, path: Path = HISTORY_FILE) -> int:
    """Resolve pending signals once enough closed candles exist after the signal candle."""
    df = history_load(path)
    mask = (df["symbol"] == symbol) & (df["timeframe"] == tf) & (df["status"] == "pending")
    changed = 0
    for i in df.index[mask]:
        t = pd.Timestamp(df.at[i, "bar_time"])
        h = int(df.at[i, "horizon_bars"])
        if t < prices.index[0]:
            df.at[i, "status"] = "unresolvable"      # price history no longer available
            changed += 1
            continue
        pos = prices.index.searchsorted(t)
        if pos >= len(prices) or prices.index[pos] != t or pos + h >= len(prices):
            continue                                  # horizon not finished yet
        exit_p = float(prices["close"].iloc[pos + h])
        entry = float(df.at[i, "entry_price"])
        d = 1 if df.at[i, "signal"] == "BUY" else -1
        move = d * (exit_p - entry)
        df.at[i, "exit_price"] = exit_p
        df.at[i, "outcome"] = "WIN" if move > 0 else "LOSS" if move < 0 else "DRAW"
        df.at[i, "status"] = "resolved"
        changed += 1
    if changed:
        history_save(df, path)
    return changed


def history_stats(df: pd.DataFrame) -> dict:
    res = df[df["status"] == "resolved"]
    wins, losses = int((res["outcome"] == "WIN").sum()), int((res["outcome"] == "LOSS").sum())
    return {"total": len(df), "pending": int((df["status"] == "pending").sum()), "wins": wins,
            "losses": losses, "draws": int((res["outcome"] == "DRAW").sum()),
            "win_rate": 100 * wins / (wins + losses) if wins + losses else None}

# ======== services/notifier.py ========
# Optional Telegram alerts. Credentials come from the user (secrets/env/session) - never from code.
import logging
import re

import requests

log = logging.getLogger("telegram")


def format_signal_message(asset, tf, sig, horizon_text, risk) -> str:
    return (f"AHMED AI TRADER\n{asset} | {tf}\nSignal: {sig.signal}\nEntry reference: {sig.entry_price:.5g}\n"
            f"Horizon: {horizon_text}\nAlignment score: {sig.score}/100 (not a win probability)\n{risk}")


def send_message(token: str, chat_id: str, text: str, timeout: int = 10):
    if not re.fullmatch(r"\d{6,12}:[A-Za-z0-9_-]{30,}", token or ""):
        return False, "Invalid bot token format."
    if not re.fullmatch(r"-?\d+|@[A-Za-z0-9_]{5,}", str(chat_id or "")):
        return False, "Invalid chat id."
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": text[:3500]}, timeout=timeout)
    except requests.RequestException as exc:
        log.warning("Telegram request failed: %s", type(exc).__name__)   # never log the URL (contains token)
        return False, "Network error while contacting Telegram."
    if r.status_code != 200:
        return False, f"Telegram rejected the message (HTTP {r.status_code})."
    return True, "Sent."

# ======== components/styles.py ========
# Clean dark styling and HTML snippets (readable on any phone theme).
GREEN, RED, AMBER, BLUE = "#22e04a", "#ff4d5e", "#f5a524", "#4da3ff"

CSS = """
<style>
#MainMenu, footer {visibility:hidden;}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.stApp {background: radial-gradient(1000px 520px at 50% -10%, #0d3b1c 0%, #020805 65%) fixed;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:720px; padding:1.1rem 1rem 3rem 1rem;}
html, body, [class*="css"] {font-family:-apple-system,'Inter','Segoe UI',system-ui,sans-serif;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p, [data-testid="stExpander"] summary p,
[data-testid="stRadio"] p, [data-testid="stToggle"] p, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p {color:#e6edf7 !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#8fb39a !important;}

/* inputs */
[data-baseweb="select"] > div {background:#04140a !important; border:1px solid #14703a !important; border-radius:12px !important;}
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] input {color:#e6edf7 !important; -webkit-text-fill-color:#e6edf7 !important;}
[data-baseweb="select"] svg {fill:#8fb39a !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"] {background:#04140a !important;}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * {color:#e6edf7 !important; background:transparent;}
[data-baseweb="popover"] li:hover {background:#0f3a1f !important;}
input, textarea {color:#e6edf7 !important; -webkit-text-fill-color:#e6edf7 !important;}
[data-testid="stNumberInput"] > div > div, [data-testid="stTextInput"] > div > div {background:#04140a !important; border-radius:12px !important;}

/* buttons */
.stButton > button, .stDownloadButton > button {width:100%; border-radius:14px; font-weight:700; padding:.7rem 1rem; background:#04140a; border:1px solid #14703a;}
.stButton > button p, .stDownloadButton > button p {color:#e6edf7 !important;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {background:linear-gradient(135deg,#22e04a,#14b838); border:0; font-size:1.1rem; padding:.85rem 1rem;}
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p {color:#02120a !important;}

/* top menu = pills */
div[role="radiogroup"] {gap:.4rem; flex-wrap:wrap;}
div[role="radiogroup"] label {background:#04140a; border:1px solid #14703a; padding:.4rem 1rem; border-radius:14px;}
div[role="radiogroup"] label > div:first-child {display:none;}
div[role="radiogroup"] label:has(input:checked) {background:#22e04a; border-color:#22e04a; box-shadow:0 0 14px #22e04a88;}
div[role="radiogroup"] label:has(input:checked) p {color:#02120a !important; font-weight:800;}

/* cards */
[data-testid="stExpander"] {border:1px solid #0f5a2a !important; border-radius:14px; background:#03100a;}
.brand {font-size:1.7rem; font-weight:900; letter-spacing:.06em; color:#e6edf7; text-align:center; text-shadow:0 0 18px #22e04a88;}
.brand span {color:#22e04a;}
.sub {color:#8fb39a; font-size:.82rem; margin-bottom:.6rem; text-align:center;}
.banner {border:1px solid #22e04a88; border-radius:16px; text-align:center; padding:.6rem; margin:.3rem 0 .8rem; color:#22e04a; font-weight:800; letter-spacing:.12em; font-size:.8rem; box-shadow:0 0 18px #22e04a22 inset;}
.h2 {font-size:1.25rem; font-weight:800; margin:.4rem 0 .1rem 0;}
.muted {color:#8fb39a; font-size:.85rem; margin-bottom:.7rem;}
.hint {text-align:center; color:#8fb39a; padding:1.3rem 0; font-size:.95rem;}
.note {text-align:center; color:#f5a524; font-size:.85rem; margin:.5rem 0;}
.chip {display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.74rem; font-weight:600; margin:.5rem .35rem 0 0; border:1px solid;}
.chip.ok {color:#22e04a; border-color:#22e04a55; background:#22e04a12;}
.chip.stale {color:#f5a524; border-color:#f5a52455; background:#f5a52412;}
.chip.bad {color:#ff4d5e; border-color:#ff4d5e55; background:#ff4d5e12;}
.chip.info {color:#4da3ff; border-color:#4da3ff55; background:#4da3ff12;}
.trade {border-radius:22px; padding:1.4rem 1.2rem 1.1rem; background:linear-gradient(160deg,#05180c 0%,#03100a 100%); border:1px solid #0f5a2a; text-align:center; margin:.6rem 0;}
.trade.buy {border-color:#22e04a99; box-shadow:0 10px 36px #22e04a25;}
.trade.sell {border-color:#ff4d5e99; box-shadow:0 10px 36px #ff4d5e25;}
.trade.wait {border-color:#f5a52466;}
.trade .pair {color:#8fb39a; font-size:.9rem; letter-spacing:.04em;}
.trade .big {font-size:3.3rem; text-shadow:0 0 22px currentColor; font-weight:800; line-height:1.1; margin:.25rem 0;}
.trade .sub2 {font-size:1.05rem; font-weight:600; margin-bottom:.9rem; color:#e6edf7;}
.trade .meter {height:8px; border-radius:6px; background:#0f2a18; overflow:hidden; margin:.2rem 0 .3rem 0;}
.trade .meter div {height:100%;}
.trade .mlabel {font-size:.76rem; color:#8fb39a; margin-bottom:.9rem;}
.trade .grid {display:flex; gap:.6rem;}
.trade .grid > div {flex:1; background:#02100a; border-radius:12px; padding:.55rem .3rem;}
.trade .grid span {display:block; font-size:.7rem; color:#8fb39a;}
.trade .grid b {font-size:.92rem; color:#e6edf7;}
.trade .lean {font-size:.95rem; font-weight:700; margin:-.4rem 0 .8rem;}
.trade .why {margin-top:.8rem; font-size:.82rem; color:#b6d3c0;}
@media (max-width:480px) {.trade .big {font-size:2.7rem;}}
</style>
"""


def chip(text: str, kind: str) -> str:
    return f'<span class="chip {kind}">{text}</span>'


def trade_card(sig, pair, expiry, price_text, age_text, time_text="", lean="") -> str:
    kind = sig.signal
    color = {"BUY": GREEN, "SELL": RED}.get(kind, AMBER)
    cls = {"BUY": "buy", "SELL": "sell"}.get(kind, "wait")
    big = {"BUY": "&#9650; BUY", "SELL": "&#9660; SELL"}.get(kind, "&#9679; WAIT")
    sub = {"BUY": f"Trade UP for {expiry}", "SELL": f"Trade DOWN for {expiry}"}.get(kind, "No trade right now")
    why = " ".join(sig.reasons[:2])
    lean_html = ""
    if kind == "WAIT" and lean:
        arrow = "&#9650; UP" if lean == "UP" else "&#9660; DOWN"
        lean_html = f'<div class="lean" style="color:{GREEN if lean == "UP" else RED}">Market is leaning {arrow} (weak - not a trade)</div>'
    return (
        f'<div class="trade {cls}"><div class="pair">{pair} &middot; {expiry}</div>'
        f'<div class="big" style="color:{color}">{big}</div><div class="sub2">{sub}</div>{lean_html}'
        f'<div class="meter"><div style="width:{sig.score}%;background:{color}"></div></div>'
        f'<div class="mlabel">Signal strength {sig.score}/100 &middot; not a chance of winning</div>'
        f'<div class="grid"><div><span>Entry price</span><b>{price_text}</b></div>'
        f'<div><span>Signal time (PKT)</span><b>{time_text}</b></div>'
        f'<div><span>Updated</span><b>{age_text}</b></div></div>'
        f'<div class="why">{why}</div></div>'
    )

# ======== components/timer.py ========
# Browser-side countdown to the next candle (uses the phone clock, UTC candle boundaries).
def countdown_html(tf_minutes: int) -> str:
    return """<style>body{margin:0;background:transparent;font-family:-apple-system,'Segoe UI',system-ui,sans-serif;color:#e6edf7}
.b{border:1px solid #1d2f52;border-radius:16px;background:#0b1426;padding:.7rem .9rem;text-align:center}
.l{font-size:.75rem;color:#8aa0c0}.t{font-size:1.9rem;font-weight:800;letter-spacing:.04em}.s{font-size:.72rem;color:#8aa0c0}</style>
<div class="b"><div class="l" id="l">Next candle in</div><div class="t" id="t">--</div>
<div class="s">Tap <b>Get signal</b> about 5 seconds after a new candle starts</div></div>
<script>const P=""" + str(tf_minutes * 60) + """;
function f(n){n=Math.max(0,Math.floor(n));return n>=60?Math.floor(n/60)+":"+String(n%60).padStart(2,"0"):n+" s"}
function tick(){const now=Date.now()/1000,since=now%P,left=P-since,t=document.getElementById("t"),l=document.getElementById("l");
if(since<8){l.textContent="New candle started "+Math.floor(since)+" s ago";t.textContent="Tap Get signal";t.style.color="#00c076"}
else{l.textContent="Next candle in";t.textContent=f(left);t.style.color=left<=10?"#f5a524":"#e6edf7"}}
tick();setInterval(tick,250);</script>"""


def trade_timer_html(end_epoch: float, label: str) -> str:
    return """<style>body{margin:0;background:transparent;font-family:-apple-system,'Segoe UI',system-ui,sans-serif;color:#e6edf7}
.b{border:2px solid #22e04a;border-radius:18px;background:#03100a;padding:.8rem;text-align:center;box-shadow:0 0 22px #22e04a33}
.l{font-size:.8rem;color:#8fb39a}.t{font-size:2.6rem;font-weight:900;letter-spacing:.05em}</style>
<div class="b"><div class="l" id="l">""" + label + """</div><div class="t" id="t">--</div></div>
<script>const E=""" + str(int(end_epoch * 1000)) + """;
function f(n){n=Math.max(0,Math.ceil(n));return Math.floor(n/60)+":"+String(n%60).padStart(2,"0")}
function tick(){const left=(E-Date.now())/1000,t=document.getElementById("t"),l=document.getElementById("l");
if(left>0){t.textContent=f(left);t.style.color=left<=10?"#f5a524":"#22e04a"}
else{l.textContent="Trade time is over";t.textContent="Check result on Quotex";t.style.fontSize="1.3rem";t.style.color="#8fb39a"}}
tick();setInterval(tick,250);</script>"""

# ======== components/charts.py ========
# Plotly charts: candlesticks + EMA + support/resistance, RSI, MACD, equity curve.
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BG = "#0b1426"


def price_chart(ind: pd.DataFrame, title: str, bars: int, skip_weekends: bool = False) -> go.Figure:
    d = ind.tail(bars)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 increasing_line_color=GREEN, decreasing_line_color=RED, name="Price"), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["ema_fast"], name="EMA fast", line=dict(color=AMBER, width=1.4)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["ema_slow"], name="EMA slow", line=dict(color=BLUE, width=1.4)), 1, 1)
    for col, color, label in (("support", GREEN, "Support"), ("resistance", RED, "Resistance")):
        v = d[col].iloc[-1]
        if pd.notna(v):
            fig.add_hline(y=v, line_dash="dot", line_color=color, opacity=0.6, row=1, col=1,
                          annotation_text=label, annotation_position="top left")
    fig.add_trace(go.Scatter(x=d.index, y=d["rsi"], name="RSI", line=dict(color="#c792ea", width=1.3)), 2, 1)
    for y in (30, 50, 70):
        fig.add_hline(y=y, line_dash="dot", line_color="#3a4a6a", row=2, col=1)
    colors = [GREEN if v >= 0 else RED for v in d["macd_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=d.index, y=d["macd_hist"], marker_color=colors, name="MACD hist"), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["macd"], name="MACD", line=dict(color=BLUE, width=1.2)), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["macd_signal"], name="Signal", line=dict(color=AMBER, width=1.2)), 3, 1)
    if skip_weekends:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=720,
                      margin=dict(l=10, r=10, t=40, b=10), title=title, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.05), hovermode="x unified")
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


def equity_chart(equity: pd.Series, title: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=equity.index, y=equity.values, mode="lines", line=dict(color=GREEN, width=2),
                               fill="tozeroy", name="Cumulative P&L (stakes)"))
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=320,
                      margin=dict(l=10, r=10, t=40, b=10), title=title)
    return fig


def simple_chart(ind: pd.DataFrame, title: str, bars: int = 60, skip_weekends: bool = False) -> go.Figure:
    """Clean mobile chart: candles + the two EMAs only."""
    d = ind.tail(bars)
    fig = go.Figure(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                   increasing_line_color=GREEN, decreasing_line_color=RED, name="Price"))
    fig.add_trace(go.Scatter(x=d.index, y=d["ema_fast"], name="EMA fast", line=dict(color=AMBER, width=1.5)))
    fig.add_trace(go.Scatter(x=d.index, y=d["ema_slow"], name="EMA slow", line=dict(color=BLUE, width=1.5)))
    if skip_weekends:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=340, title=title,
                      margin=dict(l=6, r=6, t=40, b=6), xaxis_rangeslider_visible=False, dragmode=False,
                      legend=dict(orientation="h", y=1.12), showlegend=True)
    return fig

# ======== app.py ========
# AHMED AI TRADER - simple signal screen. Educational analysis only; never places trades.
import logging
import os
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components


setup_logging()
log = logging.getLogger("app")
st.set_page_config(page_title=BRAND, page_icon="📈", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

# keep the choices when moving between pages
for _k in ("pair", "expiry", "auto", "want", "page", "group", "expiry_b", "trade_end"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
if "settings" not in st.session_state:
    st.session_state.settings = Settings()
S: Settings = st.session_state.settings


def fmt_price(p: float) -> str:
    return f"{p:,.5f}" if abs(p) < 10 else f"{p:,.2f}"


@st.cache_data(ttl=15, show_spinner=False)
def cached_fetch(symbol: str, tf: str, drop_last: bool) -> FetchResult:
    return YahooProvider().fetch(symbol, tf, drop_last)


def get_dataset(sel: dict, tf: str):
    """Candles for a pair (live) or for an uploaded CSV."""
    if sel["market"] == "CSV Upload":
        if sel["upload"] is None:
            return None
        try:
            sel["upload"].seek(0)
            raw = pd.read_csv(sel["upload"])
        except Exception as exc:
            return FetchResult(None, "CSV upload", "unavailable", f"Could not read the CSV ({type(exc).__name__}).")
        df, errors, warns = validate_ohlc(raw)
        if errors:
            return FetchResult(None, "CSV upload", "unavailable", " ".join(errors))
        return FetchResult(df, "CSV upload", "csv", "Uploaded historical file - not live data.", warnings=warns)
    return cached_fetch(sel["symbol"], tf, S.drop_last_candle)


def pair_sel(pair: str) -> dict:
    group, symbol = PAIRS[pair]
    return dict(market=group, asset=pair, symbol=symbol, upload=None)


def telegram_creds():
    token, chat = st.session_state.get("tg_token"), st.session_state.get("tg_chat")
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = chat or os.environ.get("TELEGRAM_CHAT_ID")
    try:
        token = token or st.secrets.get("TELEGRAM_BOT_TOKEN")
        chat = chat or st.secrets.get("TELEGRAM_CHAT_ID")
    except Exception:
        pass
    return (token, chat) if token and chat else None


def show_html(html: str, height: int) -> None:
    """Small embedded HTML box (uses st.iframe on new Streamlit, the old API on older versions)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        st_components.html(html, height=height)


PKT = timezone(timedelta(hours=5))   # Pakistan time (no daylight saving)


def header():
    st.markdown('<div class="brand">AHMED <span>AI</span> TRADER</div>'
                '<div class="sub">Quotex signal helper &middot; no trades are placed</div>'
                '<div class="banner">REAL MARKET DATA &middot; HONEST PAST CHECK &middot; NO GUARANTEES</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ TRADE
def show_signal(pair: str, expiry: str):
    group, symbol = PAIRS[pair]
    tf, h = EXPIRY[expiry]
    s = replace(S, horizon_bars=h)
    with st.spinner(f"Analyzing market...  EMA · RSI · MACD · {pair}"):
        res = cached_fetch(symbol, tf, S.drop_last_candle)
    if res.df is None or len(res.df) < 50:
        st.error(f"No data for {pair} right now. {res.message} Try another pair, or tap Get signal again.")
        show_html(countdown_html(TF_MINUTES[tf]), 96)
        return
    ind = add_indicators(res.df, s)
    sig = evaluate_row(ind.iloc[-1], s, ind.index[-1])
    tfm = TF_MINUTES[tf]
    age = (datetime.now(timezone.utc) - (ind.index[-1] + timedelta(minutes=tfm))).total_seconds()
    too_old = age > max(2 * tfm, 3) * 60
    if too_old:
        sig.signal, sig.score = "WAIT", 0
        sig.reasons.insert(0, f"Market data is {int(age // 60)} min old - the market may be closed or the feed delayed.")
        if group in ("Forex", OTC_GROUP):
            sig.reasons.append("Forex is closed on weekends. Quotex OTC stays open but has no public price feed, so no signal. Crypto trades 24/7.")
    elif res.status == "ok":
        resolve_pending(res.df, symbol, tf)
        log_signal(pair, symbol, tf, sig, s)
    age_text = f"{int(max(age, 0))} s ago" if age < 120 else f"{int(age // 60)} min ago"
    sig_time = (ind.index[-1] + timedelta(minutes=tfm)).astimezone(PKT).strftime("%H:%M:%S")
    last = ind.iloc[-1]
    lean = "UP" if last["ema_fast"] > last["ema_slow"] else "DOWN" if last["ema_fast"] < last["ema_slow"] else ""
    st.markdown(trade_card(sig, pair, expiry, fmt_price(sig.entry_price), age_text, sig_time, lean), unsafe_allow_html=True)
    secs = tfm * h * 60
    end = st.session_state.get("trade_end", 0)
    if sig.signal != "WAIT" and st.button(f"▶ Start {expiry} trade timer", key="start_timer"):
        end = st.session_state["trade_end"] = time.time() + secs
    if end and time.time() < end + 30:
        show_html(trade_timer_html(end, "Trade ends in"), 120)
    else:
        show_html(countdown_html(tfm), 96)
    if group == OTC_GROUP:
        st.warning("OTC proxy: this uses the REAL market price of the pair as an estimate. Quotex OTC prices are made by "
                   "Quotex and can differ a lot (especially at night and on weekends). Treat this signal as weak.")
    if not too_old and age > tfm * 60:
        st.markdown('<div class="note">A newer candle has closed - tap Get signal for a fresh one.</div>', unsafe_allow_html=True)

    # honest past check for this exact pair + trade time
    try:
        bt = run_backtest(res.df, s).stats
    except ValueError:
        bt = None
    if bt and bt["wins"] + bt["losses"] >= 20:
        wr, be = bt["win_rate"], bt["breakeven_win_rate"]
        n = bt["wins"] + bt["losses"]
        if wr >= be + 3:
            st.success(f"Past check: {wr:.0f}% wins on the last {n} signals for {pair} ({expiry}). Needs {be:.0f}% to break even.")
        else:
            st.warning(f"Past check: only {wr:.0f}% wins on the last {n} signals for {pair} ({expiry}). "
                       f"Needs {be:.0f}% to break even - higher risk.")
    else:
        st.info("Not enough past signals on this pair to check how it performed.")
    st.caption(f"Past results are simulated on public data. {QUOTEX_NOTE}")

    kind = {"ok": "ok", "stale": "stale", "csv": "info", "unavailable": "bad"}[res.status]
    label = {"ok": "Live data", "stale": "Old data", "csv": "CSV", "unavailable": "No data"}[res.status]
    st.markdown(chip(f"● {label}", kind) + chip(f"Last candle {ind.index[-1]:%H:%M} UTC", "info") +
                chip(f"{tf} candles", "info"), unsafe_allow_html=True)

    with st.expander("📊 Chart"):
        st.plotly_chart(simple_chart(ind, f"{pair} - {tf}", 60, skip_weekends=group == "Forex"),
                        config={"displayModeBar": False})
    with st.expander("Why this signal?"):
        if sig.confirmations:
            st.dataframe(pd.DataFrame(sig.confirmations), hide_index=True)
        for r in sig.reasons:
            st.write("• " + r)
        st.caption("Strength shows how many indicators agree. It is not a probability of winning.")
    creds = telegram_creds()
    if creds and sig.signal != "WAIT" and st.button("Send to Telegram", key="tg_send"):
        ok, msg = send_message(creds[0], creds[1], format_signal_message(pair, tf, sig, expiry, RISK_WARNING))
        (st.success if ok else st.error)(msg)


def page_trade():
    st.markdown('<div class="muted" style="margin:0">SELECT PAIR</div>', unsafe_allow_html=True)
    pair = st.selectbox("Pair", list(PAIRS), key="pair", label_visibility="collapsed")
    st.markdown('<div class="muted" style="margin:.4rem 0 0">SELECT TRADE TIME</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry", label_visibility="collapsed")
    auto = st.toggle("Auto-update every 10 seconds", key="auto")
    if st.button("⚡ Get signal", type="primary", key="go"):
        st.cache_data.clear()
        st.session_state["want"] = True
    if not st.session_state.get("want"):
        st.markdown('<div class="hint">1. Choose a pair &nbsp; 2. Choose trade time &nbsp; 3. Tap <b>Get signal</b></div>',
                    unsafe_allow_html=True)
        return
    view = st.fragment(run_every=10)(show_signal) if auto else show_signal
    view(pair, expiry)


# ------------------------------------------------------------------ BEST PAIRS
def apply_best(pair, expiry, setup):
    st.session_state["pair"], st.session_state["expiry"] = pair, expiry
    st.session_state["settings"] = replace(st.session_state["settings"], **setup)
    st.session_state["page"], st.session_state["want"] = "Trade", True


def page_best():
    st.markdown('<div class="h2">Best pairs</div><div class="muted">Scans a group and shows which pairs held up on data '
                'the optimizer never saw. Most pairs will show "No edge" - that is a useful answer.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    group = c1.selectbox("Group", [g for g in MARKETS if g != OTC_GROUP], key="group")
    expiry = c2.selectbox("Trade time", TRADE_TIMES, key="expiry_b")
    if st.button("🔍 Find best pairs", type="primary", key="scan"):
        tf, h = EXPIRY[expiry]
        rows, items = [], list(MARKETS[group].items())
        prog = st.progress(0.0)
        for i, (pair, sym) in enumerate(items):
            prog.progress((i + 1) / len(items), text=pair)
            res = cached_fetch(sym, tf, S.drop_last_candle)
            if res.df is None:
                rows.append({"pair": pair, "verdict": "No data"})
                continue
            try:
                top, _ = optimize(res.df, replace(S, horizon_bars=h), horizons=[h])
            except ValueError:
                rows.append({"pair": pair, "verdict": "Too little data"})
                continue
            if top.empty:
                rows.append({"pair": pair, "verdict": "Too few signals"})
                continue
            b = top.iloc[0]
            setup = dict(ema_fast=int(b.ema_fast), ema_slow=int(b.ema_slow), min_adx=float(b.min_adx), min_score=int(b.min_score))
            sv = replace(S, horizon_bars=h, **setup)
            ind = add_indicators(res.df, sv)
            now = evaluate_row(ind.iloc[-1], sv, ind.index[-1])
            rows.append({"pair": pair, "verdict": "Passed" if b.passed else "No edge", "test_win": float(b.test_win) if pd.notna(b.test_win) else None,
                         "test_n": int(b.test_trades), "now": now.signal, "setup": setup})
        prog.empty()
        st.session_state["best"] = {"expiry": expiry, "rows": rows}
    best = st.session_state.get("best")
    if not best:
        return
    rows = best["rows"]
    rank = {"Passed": 0, "No edge": 1}
    rows = sorted(rows, key=lambda r: (rank.get(r["verdict"], 2), -(r.get("test_win") or 0)))
    st.dataframe(pd.DataFrame([{"Pair": r["pair"], "Result": ("✅ " if r["verdict"] == "Passed" else "❌ " if r["verdict"] == "No edge" else "") + r["verdict"],
                                "Past win %": round(r["test_win"], 1) if r.get("test_win") is not None else None,
                                "Signals tested": r.get("test_n"), "Signal now": r.get("now")} for r in rows]), hide_index=True)
    st.caption(f"Trade time {best['expiry']}. Past win % comes from the 30% of candles the optimizer never saw. "
               "Public data, not Quotex prices. Passed = encouraging, not proof - confirm on a demo account first.")
    passed = [r for r in rows if r["verdict"] == "Passed"]
    if not passed:
        st.warning("No pair passed for this trade time. Best action: no trade. Try another group or trade time.")
        return
    pick = st.selectbox("Open a passed pair in Trade", [r["pair"] for r in passed], key="pick_pair")
    r = next(x for x in passed if x["pair"] == pick)
    st.button("Open in Trade", type="primary", key="open_trade", on_click=apply_best, args=(pick, best["expiry"], r["setup"]))


# ------------------------------------------------------------------ HISTORY
def page_history():
    st.markdown('<div class="h2">History</div><div class="muted">Wins and losses are filled in only from real candles after your '
                'trade time. Unfinished signals stay "pending".</div>', unsafe_allow_html=True)
    h = history_load()
    if h.empty:
        st.info("No signals saved yet. BUY/SELL signals are saved automatically when you tap Get signal.")
        return
    if st.button("Update pending results", key="resolve"):
        n = 0
        for (sym, tf), _ in h[h["status"] == "pending"].groupby(["symbol", "timeframe"]):
            res = cached_fetch(sym, tf, S.drop_last_candle)
            if res.df is not None:
                n += resolve_pending(res.df, sym, tf)
        st.success(f"Updated {n} signal(s).")
        h = history_load()
    pick = st.selectbox("Pair", ["All"] + sorted(h["asset"].dropna().unique()), key="hist_pair")
    view = h if pick == "All" else h[h["asset"] == pick]
    stt = history_stats(view)
    c = st.columns(3)
    c[0].metric("Wins", stt["wins"]); c[1].metric("Losses", stt["losses"])
    c[2].metric("Win rate", f"{stt['win_rate']:.0f}%" if stt["win_rate"] is not None else "n/a")
    st.caption(f"{stt['total']} saved, {stt['pending']} pending, {stt['draws']} draws.")
    st.dataframe(view.iloc[::-1][["bar_time", "asset", "timeframe", "signal", "entry_price", "exit_price", "outcome", "status"]], hide_index=True)
    st.download_button("⬇ Export (CSV)", view.to_csv(index=False).encode(), file_name="signal_history.csv", mime="text/csv")
    st.caption("On the free server this list resets when the app restarts - export it now and then.")
    with st.expander("Delete all"):
        if st.checkbox("Yes, delete all saved signals") and st.button("Delete", key="wipe"):
            history_save(pd.DataFrame(columns=HISTORY_COLUMNS))
            st.rerun()


# ------------------------------------------------------------------ BACKTEST
def page_backtest():
    st.markdown('<div class="h2">Backtest</div><div class="muted">SIMULATED results on past data. Not real trading results.</div>',
                unsafe_allow_html=True)
    with st.expander("Use my own CSV file instead"):
        upload = st.file_uploader("CSV with time, open, high, low, close", type=["csv"])
    if upload is not None:
        sel = dict(market="CSV Upload", asset="My file", symbol="CSV:file", upload=upload)
        tfs = [st.selectbox("Candle size of this file", TIMEFRAMES, index=0)]
    else:
        pair = st.selectbox("Pair", list(PAIRS), key="bt_pair")
        sel = pair_sel(pair)
        tfs = st.multiselect("Candle sizes to test", TIMEFRAMES, default=["1m"])
    st.caption(f"Uses your Settings: {S.horizon_bars} candle(s) per trade, payout {S.payout_pct:g}%, cost {S.cost_pct:g}%.")
    if st.button("Run backtest", type="primary", key="runbt"):
        results = {}
        for t in tfs:
            res = get_dataset(sel, t)
            if res is None or res.df is None:
                st.error(f"{t}: {res.message if res else 'no file'}")
                continue
            try:
                results[t] = run_backtest(res.df, S)
            except ValueError as exc:
                st.error(f"{t}: {exc}")
        st.session_state["bt"] = (sel["asset"], results)
    bt = st.session_state.get("bt")
    if not bt or not bt[1]:
        return
    asset, results = bt
    rows = []
    for t, r in results.items():
        x = r.stats
        rows.append({"Candles": t, "Signals": x["signals"], "Wins": x["wins"], "Losses": x["losses"],
                     "Win %": round(x["win_rate"], 1) if x["win_rate"] is not None else None,
                     "Needs %": round(x["breakeven_win_rate"], 1),
                     "Profit factor": round(x["profit_factor"], 2) if x["profit_factor"] is not None else None,
                     "Net (stakes)": round(x["net_pnl"], 2), "Max drawdown": round(x["max_drawdown"], 2)})
    st.markdown(f"**{asset}** (simulated)")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    t = st.selectbox("Details for", list(results), key="bt_detail")
    r = results[t]
    if len(r.equity):
        st.plotly_chart(equity_chart(r.equity, f"Simulated profit/loss - {t}"), config={"displayModeBar": False})
        st.download_button("⬇ Download trades (CSV)", r.trades.to_csv(index=False).encode(), file_name=f"backtest_{t}.csv", mime="text/csv")
    else:
        st.info("No signals in this period.")


# ------------------------------------------------------------------ SETTINGS
def page_settings():
    st.markdown('<div class="h2">Settings</div><div class="muted">Advanced. The defaults are fine to start.</div>', unsafe_allow_html=True)
    with st.form("settings"):
        a, b, c = st.columns(3)
        ema_fast = a.number_input("EMA fast", 2, 200, S.ema_fast)
        ema_slow = b.number_input("EMA slow", 3, 200, S.ema_slow)
        rsi_period = c.number_input("RSI period", 2, 100, S.rsi_period)
        a, b, c = st.columns(3)
        macd_fast = a.number_input("MACD fast", 2, 100, S.macd_fast)
        macd_slow = b.number_input("MACD slow", 3, 100, S.macd_slow)
        macd_signal = c.number_input("MACD signal", 2, 50, S.macd_signal)
        a, b, c = st.columns(3)
        min_adx = a.number_input("Min trend strength (ADX)", 0.0, 60.0, float(S.min_adx), 1.0)
        min_score = b.number_input("Min strength score", 0, 100, S.min_score)
        horizon = c.number_input("Backtest candles/trade", 1, 50, S.horizon_bars)
        a, b, c = st.columns(3)
        sr = a.number_input("Support/resistance candles", 5, 200, S.sr_lookback)
        rsi_x = b.number_input("RSI exhaustion level", 50, 100, S.rsi_extreme)
        adx_p = c.number_input("ADX period", 2, 100, S.adx_period)
        a, b = st.columns(2)
        payout = a.number_input("Payout %", 50.0, 100.0, float(S.payout_pct), 1.0)
        cost = b.number_input("Cost (% of price)", 0.0, 1.0, float(S.cost_pct), 0.001, format="%.4f")
        drop = st.checkbox("Ignore the still-forming last candle (recommended)", S.drop_last_candle)
        if st.form_submit_button("Save settings", type="primary"):
            new = Settings(int(ema_fast), int(ema_slow), int(rsi_period), int(rsi_x), int(macd_fast), int(macd_slow),
                           int(macd_signal), int(adx_p), float(min_adx), int(sr), int(min_score), int(horizon),
                           float(payout), float(cost), S.chart_bars, bool(drop))
            errs = new.validate()
            if errs:
                for e in errs:
                    st.error(e)
            else:
                st.session_state.settings = new
                st.success("Saved.")
                st.rerun()
    if st.button("Reset to defaults", key="reset"):
        st.session_state.settings = Settings()
        st.rerun()
    st.markdown("**Telegram alerts (optional)**")
    st.caption("Better: put TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in Streamlit secrets. Values typed here stay only in this session.")
    tok = st.text_input("Bot token", type="password", value=st.session_state.get("tg_token", ""))
    chat = st.text_input("Chat ID", value=st.session_state.get("tg_chat", ""))
    if st.button("Save & send test message", key="tg_test"):
        st.session_state.tg_token, st.session_state.tg_chat = tok.strip(), chat.strip()
        ok, msg = send_message(tok.strip(), chat.strip(), "AHMED AI TRADER test message. No trading signal.")
        (st.success if ok else st.error)(msg)


# ------------------------------------------------------------------ MAIN
header()
page = st.radio("Menu", ["Trade", "Best Pairs", "History", "Backtest", "Settings"], horizontal=True,
                label_visibility="collapsed", key="page")
try:
    {"Trade": page_trade, "Best Pairs": page_best, "History": page_history,
     "Backtest": page_backtest, "Settings": page_settings}[page]()
except Exception:
    log.exception("Unhandled error on page %s", page)
    st.error("Something went wrong. Please tap Get signal again, or change the pair.")
st.caption("⚠ " + RISK_WARNING)
