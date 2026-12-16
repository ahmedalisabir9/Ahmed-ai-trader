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
}
PAIRS = {name: ("Forex", sym) for name, sym in MARKETS["Forex"].items()}
# Quotex OTC prices are made by Quotex and are NOT public. These use the REAL market price of the same pair as a rough
# PROXY and are always labelled that way in the app. They are never saved to the signal history.
_OTC_SOURCE = {**MARKETS["Forex"], "USD/PKR": "PKR=X", "USD/INR": "INR=X", "USD/BDT": "BDT=X", "USD/BRL": "BRL=X",
               "USD/MXN": "MXN=X", "USD/TRY": "TRY=X", "USD/ZAR": "ZAR=X"}
OTC_PAIRS = {f"{name} OTC": ("OTC", sym) for name, sym in _OTC_SOURCE.items()}
ALL_PAIRS = {**PAIRS, **OTC_PAIRS}
TRADE_TIMES = ["1 min", "2 min", "3 min", "5 min"]   # shortest real option is 1 min (no free data below that)

# trade time -> (candle size used, number of candles the trade lasts)
EXPIRY = {"1 min": ("1m", 1), "2 min": ("1m", 2), "3 min": ("1m", 3), "5 min": ("5m", 1),
          "15 min": ("15m", 1), "30 min": ("30m", 1), "1 hour": ("1h", 1)}

RISK_WARNING = ("Educational analysis only. Signals are rule-based indicator readings, not predictions "
                "and not guarantees. The score is NOT a probability of winning. Short-term and binary-style "
                "trading carries a high risk of losing your entire stake.")
QUOTEX_NOTE = ("Quotex live-market prices can differ slightly from the public data shown here, and Quotex OTC "
               "(weekend) markets are not covered. Always compare before acting.")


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
    min_score: int = 40          # minimum alignment score for BUY / SELL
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
    out["macd_hist_prev"] = out["macd_hist"].shift(1)
    out["bar_dir"] = np.sign(out["close"] - out["open"])
    out["bar_dir_prev"] = out["bar_dir"].shift(1)
    out["pattern"] = candle_pattern(out)
    out["ready"] = np.arange(len(out)) >= warmup_bars(s)
    return out

# ======== signals/engine.py ========
# Signal engine v2: fast-reacting weighted vote (UP vs DOWN) with a 0-100 strength score.
# 
# Seven checks vote UP (+1) or DOWN (-1); each has a weight (total 10). direction = sign(sum), strength =
# 100 * |sum| / 10 (x0.8 in a ranging market, ADX below the minimum). BUY/SELL needs strength >= min_score and
# no RSI exhaustion (RSI at an extreme while momentum fades). Because "price vs fast EMA", "MACD momentum" and
# the last two candles vote too, the signal turns quickly when the market turns. Strength shows how many checks
# agree - it is NOT a probability of winning. The same function (decide) drives the live card and the backtest,
# so they can never disagree.
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

W = {"trend": 1.5, "pos": 2.5, "macd": 1.5, "slope": 1.5, "rsi": 1.0, "bar": 1.5, "bar2": 1.0}
TOTAL = sum(W.values())
REQUIRED = ["close", "open", "ema_fast", "ema_slow", "rsi", "macd_hist", "macd_hist_prev", "adx", "bar_dir_prev"]


@dataclass
class Signal:
    signal: str
    score: int
    trend: str
    entry_price: float
    bar_time: object = None
    confirmations: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    lean: str = ""          # "UP" / "DOWN" / "" - which way the checks lean, even when the signal is WAIT


def trend_label(bias: int, adx_value: float, s) -> str:
    if bias == 0 or adx_value < s.min_adx:
        return "Sideways / weak trend"
    return ("Strong " if adx_value >= 2 * s.min_adx else "") + ("Uptrend" if bias > 0 else "Downtrend")


def tier(score: int) -> str:
    return "Strong" if score >= 70 else "Good" if score >= 55 else "Medium" if score >= 40 else "Weak"


def decide(a: dict, s) -> dict:
    """a: dict of equal-length float arrays (indicator columns). Returns arrays: net, d, score, go, ..."""
    v = {"trend": np.sign(a["ema_fast"] - a["ema_slow"]), "pos": np.sign(a["close"] - a["ema_fast"]),
         "macd": np.sign(a["macd_hist"]), "slope": np.sign(a["macd_hist"] - a["macd_hist_prev"]),
         "rsi": np.sign(a["rsi"] - 50.0), "bar": np.sign(a["close"] - a["open"]), "bar2": a["bar_dir_prev"]}
    net = sum(W[k] * v[k] for k in W)
    d = np.sign(net)
    raw = np.rint(100 * np.abs(net) / TOTAL)
    score = np.where(a["adx"] >= s.min_adx, raw, np.rint(raw * 0.8))
    # RSI extreme blocks a signal only when momentum is no longer pushing the same way (a strong trend may stay extreme)
    exhausted = (((d > 0) & (a["rsi"] > s.rsi_extreme) & (v["slope"] <= 0)) |
                 ((d < 0) & (a["rsi"] < 100 - s.rsi_extreme) & (v["slope"] >= 0)))
    valid = ~np.isnan(np.column_stack([a[k] for k in REQUIRED])).any(axis=1) & (a["ready"] > 0)
    score = np.where(valid, np.nan_to_num(score), 0).astype(int)
    go = valid & (d != 0) & (score >= s.min_score) & ~exhausted
    return {"v": v, "net": net, "d": np.where(valid, d, 0), "score": score, "exhausted": exhausted & valid,
            "valid": valid, "go": go}


def _arrays(ind_or_row):
    keys = REQUIRED + ["ready"]
    if isinstance(ind_or_row, pd.DataFrame):
        return {k: ind_or_row[k].to_numpy(dtype=float) for k in keys}
    return {k: np.array([float(ind_or_row[k])]) for k in keys}


def evaluate_row(row, s, bar_time=None) -> Signal:
    price = float(row["close"])
    wait_msg = ["Insufficient data: indicators are still warming up."]
    try:
        a = _arrays(row)
    except (KeyError, TypeError, ValueError):
        return Signal("WAIT", 0, "Unknown", price, bar_time, [], wait_msg)
    r = decide(a, s)
    if not r["valid"][0]:
        return Signal("WAIT", 0, "Unknown", price, bar_time, [], wait_msg)
    d, score = int(r["d"][0]), int(r["score"][0])
    word = {1: "UP", -1: "DOWN", 0: ""}[d]
    names = {"trend": f"EMA{s.ema_fast} vs EMA{s.ema_slow}", "pos": f"Price vs EMA{s.ema_fast}", "macd": "MACD histogram",
             "slope": "MACD momentum", "rsi": f"RSI {a['rsi'][0]:.0f}", "bar": "Last candle", "bar2": "Candle before"}
    says = {1: "UP", -1: "DOWN", 0: "FLAT"}
    conf = [{"Check": names[k], "Says": says[int(r["v"][k][0])], "Weight": W[k],
             "Agrees": "YES" if d != 0 and int(r["v"][k][0]) == d else "no"} for k in W]
    agree = [k for k in W if d != 0 and int(r["v"][k][0]) == d]
    trend = trend_label(int(r["v"]["trend"][0]), float(a["adx"][0]), s)
    if r["go"][0]:
        text = {"trend": "trend", "pos": "price", "macd": "MACD", "slope": "momentum", "rsi": "RSI",
                "bar": "last candle", "bar2": "candle before"}
        reasons = [f"{len(agree)} of 7 checks point {word} ({', '.join(text[k] for k in agree[:4])})."]
        return Signal("BUY" if d > 0 else "SELL", score, trend, price, bar_time, conf, reasons, word)
    if r["exhausted"][0]:
        reasons = [f"RSI is at an extreme ({a['rsi'][0]:.0f}); the {word} move may be exhausted."]
    elif d == 0:
        reasons = ["The checks cancel each other out."]
    else:
        reasons = [f"Mixed signals: strength {score} is below the minimum {s.min_score}."]
    return Signal("WAIT", score, trend, price, bar_time, conf, reasons, word)


def generate_signals(ind: pd.DataFrame, s) -> pd.DataFrame:
    """Signal for every row using only data up to that row (no look-ahead)."""
    r = decide(_arrays(ind), s)
    sig = np.where(r["go"], np.where(r["d"] > 0, "BUY", "SELL"), "WAIT")
    return pd.DataFrame({"signal": sig, "score": r["score"]}, index=ind.index)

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
        "min_score": [35, 45, 55, 65], "horizon": [1, 2, 3, 5]}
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

# ======== services/news.py ========
# Economic calendar from a public weekly JSON feed (Forex Factory calendar data).
# 
# Never invents events: if the feed cannot be read the result says so. How long news "lasts" is NOT in the
# feed - WINDOWS is a common rule of thumb (minutes before / after the release), not an exact figure.
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger("news")
FEED = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
WINDOWS = {"High": (15, 60), "Medium": (5, 30), "Low": (0, 0)}      # minutes before, after
RANK = {"High": 3, "Medium": 2, "Low": 1}


@dataclass
class NewsResult:
    events: list = field(default_factory=list)
    status: str = "ok"                 # ok | unavailable
    message: str = ""
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def parse_events(raw) -> list:
    out = []
    for e in raw if isinstance(raw, list) else []:
        try:
            impact = str(e.get("impact", "")).strip().title()
            if impact not in RANK:
                continue                                           # skips holidays / unknown
            t = datetime.fromisoformat(str(e["date"]))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            out.append({"time": t.astimezone(timezone.utc), "currency": str(e.get("country", "")).upper(),
                        "title": str(e.get("title", "")).strip(), "impact": impact,
                        "forecast": str(e.get("forecast", "") or ""), "previous": str(e.get("previous", "") or "")})
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(out, key=lambda x: x["time"])


def fetch_news(timeout: int = 10) -> NewsResult:
    try:
        r = requests.get(FEED, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 AHMED-AI-TRADER"})
        if r.status_code != 200:
            return NewsResult([], "unavailable", f"News feed answered with HTTP {r.status_code}.")
        events = parse_events(r.json())
    except (requests.RequestException, ValueError) as exc:
        log.warning("News fetch failed: %s", type(exc).__name__)
        return NewsResult([], "unavailable", "Could not read the news feed right now.")
    if not events:
        return NewsResult([], "unavailable", "The news feed had no events.")
    return NewsResult(events, "ok", "Source: public Forex Factory calendar feed (this week).")


def window(event):
    before, after = WINDOWS[event["impact"]]
    return event["time"] - timedelta(minutes=before), event["time"] + timedelta(minutes=after)


def pair_currencies(pair: str) -> set:
    return {c for c in pair.replace(" OTC", "").upper().split("/") if len(c) == 3}


def news_state(events: list, pair: str, now: datetime, include_medium: bool = True):
    """Returns {'event', 'phase': 'active'|'upcoming', 'start', 'end'} for the most relevant event, or None."""
    cur = pair_currencies(pair)
    keep = {"High", "Medium"} if include_medium else {"High"}
    active, upcoming = [], []
    for e in events:
        if e["currency"] not in cur or e["impact"] not in keep:
            continue
        s, en = window(e)
        if s <= now <= en:
            active.append((RANK[e["impact"]], e, s, en))
        elif 0 < (s - now).total_seconds() <= 3600:
            upcoming.append((s, e, s, en))
    if active:
        _, e, s, en = max(active, key=lambda x: x[0])
        return {"event": e, "phase": "active", "start": s, "end": en}
    if upcoming:
        _, e, s, en = min(upcoming, key=lambda x: x[0])
        return {"event": e, "phase": "upcoming", "start": s, "end": en}
    return None

# ======== services/market_time.py ========
# Forex session times (DST-aware) and the most active hours of a pair, from real candles.
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

PKT = timezone(timedelta(hours=5))
# name: (time zone, local open hour, local close hour)
SESSIONS = {"Sydney": ("Australia/Sydney", 7, 16), "Tokyo": ("Asia/Tokyo", 9, 18),
            "London": ("Europe/London", 8, 17), "New York": ("America/New_York", 8, 17)}
HOME = {"EUR": "London", "GBP": "London", "CHF": "London", "USD": "New York", "CAD": "New York",
        "JPY": "Tokyo", "AUD": "Sydney", "NZD": "Sydney"}


def session_windows(now_utc: datetime) -> dict:
    """Current-or-next weekday window of each session as (open_utc, close_utc)."""
    out = {}
    for name, (tzn, ho, hc) in SESSIONS.items():
        tz = ZoneInfo(tzn)
        local_day = now_utc.astimezone(tz).date()
        for d in range(-1, 5):
            day = local_day + timedelta(days=d)
            if day.weekday() >= 5:
                continue
            o = datetime(day.year, day.month, day.day, ho, tzinfo=tz).astimezone(timezone.utc)
            c = datetime(day.year, day.month, day.day, hc, tzinfo=tz).astimezone(timezone.utc)
            if c > now_utc:
                out[name] = (o, c)
                break
    return out


def overlap(a, b):
    o, c = max(a[0], b[0]), min(a[1], b[1])
    return (o, c) if o < c else None


def hourly_activity(df: pd.DataFrame, min_rows: int = 300):
    """Average candle size (% of price) for each hour of the day in Pakistan time. None if too little data."""
    if df is None or len(df) < min_rows:
        return None
    rng = (df["high"] - df["low"]) / df["close"] * 100
    hours = df.index.tz_convert(PKT).hour
    return rng.groupby(hours).mean().reindex(range(24)).fillna(0.0)


def merge_hours(hours) -> list:
    """[18, 19, 20, 3] -> [(3, 4), (18, 21)] as (start_hour, end_hour) ranges."""
    hs = sorted(set(hours))
    out = []
    for h in hs:
        if out and h == out[-1][1] % 24 and out[-1][1] - out[-1][0] < 24:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((h, h + 1))
    return out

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
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except OSError as exc:      # read-only server folder: keep the app running, just skip saving
        log.warning("Could not save history: %s", type(exc).__name__)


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
    history_save(pd.DataFrame(df.to_dict("records") + [row], columns=HISTORY_COLUMNS), path)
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
# Premium dark styling (readable on any phone theme) and HTML snippets.
GREEN, RED, AMBER, BLUE = "#2ee59d", "#ff5d73", "#e8c468", "#6fa8ff"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
#MainMenu, footer {visibility:hidden;}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.stApp {background: radial-gradient(900px 480px at 50% -12%, #1d2b3d 0%, #0b0e14 62%) fixed;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:700px; padding:1.2rem 1rem 3rem 1rem;}
html, body, [class*="css"] {font-family:'Inter',-apple-system,'Segoe UI',system-ui,sans-serif;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p, [data-testid="stExpander"] summary p,
[data-testid="stRadio"] p, [data-testid="stToggle"] p, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p {color:#eef2f7 !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#8d99ab !important;}

/* inputs */
[data-baseweb="select"] > div {background:#141a24 !important; border:1px solid #2a3547 !important; border-radius:14px !important;}
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] input {color:#eef2f7 !important; -webkit-text-fill-color:#eef2f7 !important;}
[data-baseweb="select"] svg {fill:#8d99ab !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"] {background:#141a24 !important;}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * {color:#eef2f7 !important; background:transparent;}
[data-baseweb="popover"] li:hover {background:#223048 !important;}
input, textarea {color:#eef2f7 !important; -webkit-text-fill-color:#eef2f7 !important;}
[data-testid="stNumberInput"] > div > div, [data-testid="stTextInput"] > div > div {background:#141a24 !important; border-radius:14px !important;}

/* buttons */
.stButton > button, .stDownloadButton > button {width:100%; border-radius:16px; font-weight:700; padding:.7rem 1rem; background:#141a24; border:1px solid #2a3547;}
.stButton > button p, .stDownloadButton > button p {color:#eef2f7 !important;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {background:linear-gradient(135deg,#f3d27a,#d4a238); border:0; font-size:1.1rem; padding:.9rem 1rem; box-shadow:0 8px 24px #d4a23833;}
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p {color:#1a1405 !important; font-weight:800; letter-spacing:.03em;}

/* pills (menu, pair, trade time) */
div[role="radiogroup"] {gap:.4rem; flex-wrap:wrap;}
div[role="radiogroup"] label {background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.1); padding:.38rem .85rem; border-radius:12px;}
div[role="radiogroup"] label > div:first-child {display:none;}
div[role="radiogroup"] label:has(input:checked) {background:#e8c468; border-color:#e8c468; box-shadow:0 4px 16px #e8c46844;}
div[role="radiogroup"] label:has(input:checked) p {color:#1a1405 !important; font-weight:800;}

/* ---- newer Streamlit (react-aria widgets) ---- */
[data-testid="stSelectbox"] [role="group"] {background:#141a24 !important; border:1px solid #2a3547 !important; border-radius:14px !important;}
[data-testid="stSelectbox"] input {color:#eef2f7 !important; -webkit-text-fill-color:#eef2f7 !important; background:transparent !important; font-weight:600;}
[data-testid="stSelectbox"] input::placeholder {color:#8d99ab !important; -webkit-text-fill-color:#8d99ab !important;}
[data-testid="stSelectbox"] button, [data-testid="stSelectbox"] button svg {color:#c9d3e0 !important; fill:#c9d3e0 !important; background:transparent !important;}
div:has(> [role="listbox"]) {background:#141a24 !important; border:1px solid #2a3547; border-radius:14px;}
[role="listbox"] {background:#141a24 !important;}
[role="option"], [role="option"] * {color:#eef2f7 !important; -webkit-text-fill-color:#eef2f7 !important;}
[role="option"][data-focused="true"], [role="option"]:hover {background:#223048 !important;}
[role="option"][aria-selected="true"] {background:#e8c46833 !important;}
[data-testid="stRadioOption"] {background:rgba(255,255,255,.04) !important; border:1px solid rgba(255,255,255,.12) !important; border-radius:12px !important; padding:.35rem .8rem !important; margin:0 !important;}
[data-testid="stRadioOption"] > div > div:first-child {display:none !important;}
[data-testid="stRadioOption"] p {color:#eef2f7 !important;}
[data-testid="stRadioOption"][data-selected="true"] {background:#e8c468 !important; border-color:#e8c468 !important; box-shadow:0 4px 16px #e8c46855;}
[data-testid="stRadioOption"][data-selected="true"] p {color:#1a1405 !important; font-weight:800;}
[data-testid="stRadio"] [role="radiogroup"] {display:flex; flex-wrap:wrap; gap:.4rem;}
div[data-testid="stElementContainer"]:has(> [data-testid="stButton"]), div[data-testid="stElementContainer"]:has(> [data-testid="stDownloadButton"]) {width:100% !important;}
div[data-testid="stButton"], div[data-testid="stDownloadButton"], .stButton {width:100% !important;}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {width:100% !important;}
[data-testid="stNumberInput"] [role="group"], [data-testid="stTextInput"] [data-baseweb], [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {background:#141a24 !important; color:#eef2f7 !important; -webkit-text-fill-color:#eef2f7 !important; border-radius:12px;}
[data-testid="stToolbar"] {opacity:.35;}

[data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-primaryFormSubmit"] {background:linear-gradient(135deg,#f3d27a,#d4a238) !important; border:0 !important; border-radius:14px !important;}
[data-testid="stFormSubmitButton"] button p {color:#1a1405 !important; font-weight:800;}
[data-testid="stCheckbox"] span[data-baseweb="checkbox"] > div:first-child {border-color:#e8c468 !important;}
/* alerts (success / warning / info / error) */
[data-testid="stAlert"] {background:rgba(255,255,255,.045) !important; border:1px solid rgba(255,255,255,.12) !important; border-left:4px solid #e8c468 !important; border-radius:14px !important;}
[data-testid="stAlert"] *, [data-testid="stAlert"] p {color:#eef2f7 !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {border-left-color:#2ee59d !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {border-left-color:#ff5d73 !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {border-left-color:#6fa8ff !important;}
[data-testid="stAlertContainer"] {background:rgba(255,255,255,.05) !important; border:1px solid rgba(255,255,255,.12) !important; border-radius:14px !important;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {background:#e8c46820 !important; border-color:#e8c46860 !important;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {background:#2ee59d1c !important; border-color:#2ee59d60 !important;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {background:#ff5d731c !important; border-color:#ff5d7360 !important;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {background:#6fa8ff1c !important; border-color:#6fa8ff60 !important;}
[data-testid="stAlertContainer"] * {color:#eef2f7 !important;}
/* event + session rows */
.ev {display:flex; gap:.8rem; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.09); border-radius:16px; padding:.7rem .8rem; margin:.45rem 0;}
.ev .evt {min-width:62px; text-align:center;} .ev .evt b {display:block; font-size:1.05rem; color:#eef2f7;} .ev .evt span {font-size:.68rem; color:#8d99ab;}
.ev .evh {font-weight:700; color:#eef2f7; font-size:.92rem;} .ev .evs {font-size:.74rem; color:#8d99ab; margin-top:.15rem;}
.ev .ccy {background:#2a3547; border-radius:6px; padding:.05rem .4rem; font-size:.72rem; margin-right:.35rem;}
.imp {font-size:.68rem; font-weight:700; border-radius:999px; padding:.05rem .5rem; margin-left:.3rem;}
.imp.High {color:#ff5d73; background:#ff5d7318;} .imp.Medium {color:#e8c468; background:#e8c46818;} .imp.Low {color:#8d99ab; background:#8d99ab18;}
.ses {display:flex; justify-content:space-between; align-items:center; padding:.55rem .2rem; border-bottom:1px solid rgba(255,255,255,.07); font-size:.9rem;}
.ses b {color:#eef2f7;} .ses span {color:#8d99ab; font-size:.8rem;} .ses .on {color:#2ee59d; font-weight:700;}

[data-testid="stExpander"] {border:1px solid rgba(255,255,255,.09) !important; border-radius:16px; background:rgba(255,255,255,.03);}
.brand {font-size:1.7rem; font-weight:800; letter-spacing:.14em; text-align:center; background:linear-gradient(90deg,#f3d27a,#ffffff 50%,#f3d27a); -webkit-background-clip:text; background-clip:text; color:transparent;}
.sub {color:#8d99ab; font-size:.8rem; margin:.1rem 0 .5rem; text-align:center; letter-spacing:.06em;}
.lbl {color:#8d99ab; font-size:.7rem; font-weight:700; letter-spacing:.16em; margin:.9rem 0 .35rem;}
.h2 {font-size:1.25rem; font-weight:800; margin:.4rem 0 .1rem 0;}
.muted {color:#8d99ab; font-size:.85rem; margin-bottom:.7rem;}
.hint {text-align:center; color:#8d99ab; padding:1.2rem 0; font-size:.95rem;}
.note {text-align:center; color:#e8c468; font-size:.85rem; margin:.5rem 0;}
.center {text-align:center;}
.chip {display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.74rem; font-weight:600; margin:.4rem .35rem 0 0; border:1px solid;}
.chip.ok {color:#2ee59d; border-color:#2ee59d55; background:#2ee59d12;}
.chip.stale {color:#e8c468; border-color:#e8c46855; background:#e8c46812;}
.chip.bad {color:#ff5d73; border-color:#ff5d7355; background:#ff5d7312;}
.chip.info {color:#9db7e6; border-color:#9db7e644; background:#9db7e610;}
.trade {border-radius:26px; padding:1.5rem 1.2rem 1.1rem; background:linear-gradient(160deg,rgba(255,255,255,.07) 0%,rgba(255,255,255,.02) 100%); border:1px solid rgba(255,255,255,.1); text-align:center; margin:.8rem 0; backdrop-filter:blur(8px);}
.trade.buy {border-color:#2ee59d88; box-shadow:0 14px 44px #2ee59d22;}
.trade.sell {border-color:#ff5d7388; box-shadow:0 14px 44px #ff5d7322;}
.trade.wait {border-color:#e8c46855;}
.trade .pair {color:#eef2f7; font-size:1.2rem; font-weight:700; letter-spacing:.04em;}
.trade .big {font-size:3.3rem; font-weight:800; line-height:1.1; margin:.3rem 0; text-shadow:0 0 26px currentColor;}
.trade .sub2 {font-size:1.02rem; font-weight:600; margin-bottom:.9rem; color:#eef2f7;}
.trade .lean {font-size:.92rem; font-weight:700; margin:-.4rem 0 .9rem;}
.trade .nc {display:flex; align-items:center; justify-content:center; gap:.7rem; margin:-.2rem 0 1rem; font-size:.95rem;}
.cndl {display:inline-flex; flex-direction:column; align-items:center; height:34px; justify-content:center;}
.cndl i {width:2px; height:34px; position:absolute; opacity:.9;}
.cndl b {width:14px; height:20px; border-radius:3px; position:relative;}
.picked {font-size:1.5rem; font-weight:800; letter-spacing:.06em; color:#e8c468; text-align:center; margin:.5rem 0 .2rem;}
.trade .meter {height:8px; border-radius:6px; background:rgba(255,255,255,.08); overflow:hidden; margin:.2rem 0 .3rem 0;}
.trade .meter div {height:100%; border-radius:6px;}
.trade .mlabel {font-size:.76rem; color:#8d99ab; margin-bottom:.9rem;}
.trade .grid {display:flex; gap:.6rem;}
.trade .grid > div {flex:1; background:rgba(0,0,0,.28); border-radius:14px; padding:.55rem .3rem;}
.trade .grid span {display:block; font-size:.68rem; color:#8d99ab;}
.trade .grid b {font-size:.92rem; color:#eef2f7;}
.trade .why {margin-top:.9rem; font-size:.82rem; color:#b4bfce;}
@media (max-width:480px) {.trade .big {font-size:2.7rem;} .brand {font-size:1.35rem;}}
</style>
"""


def chip(text: str, kind: str) -> str:
    return f'<span class="chip {kind}">{text}</span>'


def trade_card(sig, pair, expiry, price_text, age_text, time_text="", lean="", tf_label="", nc="") -> str:
    kind = sig.signal
    color = {"BUY": GREEN, "SELL": RED}.get(kind, AMBER)
    cls = {"BUY": "buy", "SELL": "sell"}.get(kind, "wait")
    big = {"BUY": "&#9650; BUY", "SELL": "&#9660; SELL"}.get(kind, "&#9679; WAIT")
    sub = {"BUY": f"Trade UP for {expiry}", "SELL": f"Trade DOWN for {expiry}"}.get(kind, "No trade right now")
    why = " ".join(sig.reasons[:2])
    tier_txt = "Strong" if sig.score >= 70 else "Good" if sig.score >= 55 else "Medium" if sig.score >= 40 else "Weak"
    lean_html = ""
    if kind == "WAIT" and lean:
        arrow = "&#9650; UP" if lean == "UP" else "&#9660; DOWN"
        lean_html = f'<div class="lean" style="color:{GREEN if lean == "UP" else RED}">Market is leaning {arrow} (weak - not a trade)</div>'
    ncol = {"GREEN": GREEN, "RED": RED}.get(nc, "#8d99ab")
    ntxt = {"GREEN": "<b style=\"color:%s\">GREEN</b> (up)" % GREEN, "RED": "<b style=\"color:%s\">RED</b> (down)" % RED}.get(
        nc, "unclear" + (f" (leaning {'green' if lean == 'UP' else 'red'}, weak)" if lean else ""))
    nc_html = (f'<div class="nc"><span class="cndl"><i style="background:{ncol}"></i><b style="background:{ncol}"></b></span>'
               f'<div>Next {tf_label} candle: {ntxt}</div></div>') if tf_label else ""
    return (
        f'<div class="trade {cls}"><div class="pair">{pair} &middot; {expiry}</div>'
        f'<div class="big" style="color:{color}">{big}</div><div class="sub2">{sub}</div>{lean_html}{nc_html}'
        f'<div class="meter"><div style="width:{sig.score}%;background:{color}"></div></div>'
        f'<div class="mlabel">Signal strength {sig.score}/100 &middot; {tier_txt} &middot; not a chance of winning</div>'
        f'<div class="grid"><div><span>Entry price</span><b>{price_text}</b></div>'
        f'<div><span>Signal time (PKT)</span><b>{time_text}</b></div>'
        f'<div><span>Updated</span><b>{age_text}</b></div></div>'
        f'<div class="why">{why}</div></div>'
    )

# ======== components/timer.py ========
# Browser-side countdown to the next candle (uses the phone clock, UTC candle boundaries).
def countdown_html(tf_minutes: int) -> str:
    return """<style>body{margin:0;background:transparent;font-family:-apple-system,'Segoe UI',system-ui,sans-serif;color:#e6edf7}
.b{border:1px solid #2a3547;border-radius:16px;background:#10151d;padding:.7rem .9rem;text-align:center}
.l{font-size:.75rem;color:#8d99ab}.t{font-size:1.9rem;font-weight:800;letter-spacing:.04em}.s{font-size:.72rem;color:#8d99ab}</style>
<div class="b"><div class="l" id="l">Next candle in</div><div class="t" id="t">--</div>
<div class="s">Tap <b>Get signal</b> about 5 seconds after a new candle starts</div></div>
<script>const P=""" + str(tf_minutes * 60) + """;
function f(n){n=Math.max(0,Math.floor(n));return n>=60?Math.floor(n/60)+":"+String(n%60).padStart(2,"0"):n+" s"}
function tick(){const now=Date.now()/1000,since=now%P,left=P-since,t=document.getElementById("t"),l=document.getElementById("l");
if(since<8){l.textContent="New candle started "+Math.floor(since)+" s ago";t.textContent="Tap Get signal";t.style.color="#2ee59d"}
else{l.textContent="Next candle in";t.textContent=f(left);t.style.color=left<=10?"#f5a524":"#e6edf7"}}
tick();setInterval(tick,250);</script>"""


def trade_timer_html(end_epoch: float, label: str) -> str:
    return """<style>body{margin:0;background:transparent;font-family:-apple-system,'Segoe UI',system-ui,sans-serif;color:#e6edf7}
.b{border:2px solid #e8c468;border-radius:18px;background:#10151d;padding:.8rem;text-align:center;box-shadow:0 0 22px #e8c46833}
.l{font-size:.8rem;color:#8d99ab}.t{font-size:2.6rem;font-weight:900;letter-spacing:.05em}</style>
<div class="b"><div class="l" id="l">""" + label + """</div><div class="t" id="t">--</div></div>
<script>const E=""" + str(int(end_epoch * 1000)) + """;
function f(n){n=Math.max(0,Math.ceil(n));return Math.floor(n/60)+":"+String(n%60).padStart(2,"0")}
function tick(){const left=(E-Date.now())/1000,t=document.getElementById("t"),l=document.getElementById("l");
if(left>0){t.textContent=f(left);t.style.color=left<=10?"#f5a524":"#e8c468"}
else{l.textContent="Trade time is over";t.textContent="Check result on Quotex";t.style.fontSize="1.3rem";t.style.color="#8d99ab"}}
tick();setInterval(tick,250);</script>"""

# ======== components/charts.py ========
# Plotly charts: candlesticks + EMA + support/resistance, RSI, MACD, equity curve.
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BG = "#0b0e14"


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
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=360,
                      title=dict(text=title, x=0.02, y=0.98, yanchor="top", font=dict(size=14, color="#eef2f7")),
                      margin=dict(l=6, r=6, t=70, b=6), xaxis_rangeslider_visible=False, dragmode=False,
                      legend=dict(orientation="h", x=0.02, y=1.0, yanchor="bottom", font=dict(color="#c9d3e0")), showlegend=True)
    return fig

# ======== app.py ========
# AHMED AI TRADER - forex signal screen. Educational analysis only; never places trades.
import html
import logging
import os
import time
import traceback
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as st_components


setup_logging()
log = logging.getLogger("app")
st.set_page_config(page_title=BRAND, page_icon="📈", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

# keep the choices when moving between pages
for _k in ("mode", "pair", "pair_otc", "expiry", "auto", "want", "page", "expiry_b", "trade_end", "bt_pair", "news_ccy", "news_low"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
if "settings" not in st.session_state:
    st.session_state.settings = Settings()
S: Settings = st.session_state.settings
st.session_state.setdefault("auto", True)       # live updates are on by default
PKT = timezone(timedelta(hours=5))   # Pakistan time (no daylight saving)


def fmt_price(p: float) -> str:
    return f"{p:,.5f}" if abs(p) < 10 else f"{p:,.3f}"


@st.cache_data(ttl=900, show_spinner=False)
def _news_raw() -> dict:
    r = fetch_news()
    return {"events": r.events, "status": r.status, "message": r.message, "fetched_at": r.fetched_at}


def cached_news():
    return NewsResult(**_news_raw())


@st.cache_data(ttl=5, show_spinner=False)
def _fetch_raw(symbol: str, tf: str, drop_last: bool) -> dict:
    # Only plain data (dict / DataFrame) goes through the cache: a class defined in this script cannot be
    # un-pickled when Streamlit re-runs just a fragment (auto-update), which used to crash the live view.
    r = YahooProvider().fetch(symbol, tf, drop_last)
    return {"df": r.df, "source": r.source, "status": r.status, "message": r.message,
            "fetched_at": r.fetched_at, "warnings": list(r.warnings)}


def cached_fetch(symbol: str, tf: str, drop_last: bool) -> FetchResult:
    return FetchResult(**_fetch_raw(symbol, tf, drop_last))


def show_html(html: str, height: int) -> None:
    """Small embedded HTML box (uses st.iframe on new Streamlit, the old API on older versions)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        st_components.html(html, height=height)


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


def forex_open() -> bool:
    """Approximate weekly forex hours: closed Friday ~22:00 UTC to Sunday ~22:00 UTC."""
    n = datetime.now(timezone.utc)
    return not (n.weekday() == 5 or (n.weekday() == 4 and n.hour >= 22) or (n.weekday() == 6 and n.hour < 22))


def header():
    status = chip("● Forex market open", "ok") if forex_open() else chip("● Forex market closed - opens Monday ~3 AM PKT", "stale")
    st.markdown('<div class="brand">AHMED AI TRADER</div><div class="sub">FOREX SIGNALS &middot; NO TRADES ARE PLACED</div>'
                f'<div class="center">{status}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ TRADE
def show_signal(pair: str, expiry: str, quiet: bool = False):
    group, symbol = ALL_PAIRS[pair]
    is_otc = group == "OTC"
    tf, h = EXPIRY[expiry]
    s = replace(S, horizon_bars=h)
    tfm = TF_MINUTES[tf]
    if quiet:
        res = cached_fetch(symbol, tf, S.drop_last_candle)
    else:
        with st.spinner(f"Analyzing {pair}...  EMA · RSI · MACD"):
            res = cached_fetch(symbol, tf, S.drop_last_candle)
    if res.df is None or len(res.df) < 50:
        st.error(f"No data for {pair} right now. {res.message} Try another pair, or tap Get signal again.")
        show_html(countdown_html(tfm), 96)
        return
    ind = add_indicators(res.df, s)
    sig = evaluate_row(ind.iloc[-1], s, ind.index[-1])
    age = (datetime.now(timezone.utc) - (ind.index[-1] + timedelta(minutes=tfm))).total_seconds()
    too_old = age > max(2 * tfm, 3) * 60
    if too_old:
        sig.signal, sig.score = "WAIT", 0
        sig.reasons.insert(0, f"Market data is {int(age // 60)} min old - the market is probably closed.")
        if is_otc:
            sig.reasons.append("Quotex OTC may be open, but there is no public price feed for it right now, so no signal.")

    # news gate: no technical signal during high-impact news for either currency
    news = cached_news()
    now_utc = datetime.now(timezone.utc)
    nstate = news_state(news.events, pair, now_utc, include_medium=True) if news.status == "ok" else None
    nhigh = news_state(news.events, pair, now_utc, include_medium=False) if news.status == "ok" else None
    if nhigh and nhigh["phase"] == "active" and sig.signal != "WAIT":       # only HIGH impact news pauses the signal
        e = nhigh["event"]
        sig.signal = "WAIT"
        sig.reasons = [f"News: {e['currency']} {e['title']} ({e['impact']} impact). Prices are unreliable until {nhigh['end'].astimezone(PKT):%H:%M} PKT."]

    # past check for this exact pair + trade time (simulated on public data)
    try:
        bt = run_backtest(res.df, s).stats
    except ValueError:
        bt = None
    n_past = (bt["wins"] + bt["losses"]) if bt else 0
    be = bt["breakeven_win_rate"] if bt else 54.0
    if not too_old and res.status == "ok" and not is_otc:      # OTC proxy signals are never saved as "verified" history
        resolve_pending(res.df, symbol, tf)
        log_signal(pair, symbol, tf, sig, s)

    age_text = f"{int(max(age, 0))} s ago" if age < 120 else f"{int(age // 60)} min ago"
    sig_time = (ind.index[-1] + timedelta(minutes=tfm)).astimezone(PKT).strftime("%H:%M:%S")
    nc = "GREEN" if sig.signal == "BUY" else "RED" if sig.signal == "SELL" else "UNCLEAR"
    st.markdown(trade_card(sig, pair, expiry, fmt_price(sig.entry_price), age_text, sig_time, sig.lean, tf, nc), unsafe_allow_html=True)
    if nstate:
        e = nstate["event"]
        when = "NOW" if nstate["phase"] == "active" else f"in {int((nstate['start'] - datetime.now(timezone.utc)).total_seconds() // 60)} min"
        st.warning(f"News {when}: {e['currency']} {e['title']} ({e['impact']} impact). Volatile roughly "
                   f"{nstate['start'].astimezone(PKT):%H:%M} to {nstate['end'].astimezone(PKT):%H:%M} PKT.")
    elif news.status != "ok":
        st.caption("News feed unavailable right now - check the economic calendar yourself before trading.")

    if is_otc:
        st.warning("OTC proxy: Quotex OTC prices are made by Quotex and are not public. This signal is estimated from the real "
                   "market price of the same pair, so it can be wrong. Treat it as low-confidence. No OTC accuracy is claimed.")
    secs = tfm * h * 60
    end = st.session_state.get("trade_end", 0)
    if sig.signal != "WAIT" and st.button(f"▶ Start {expiry} trade timer", key="start_timer"):
        end = st.session_state["trade_end"] = time.time() + secs
    if end and time.time() < end + 30:
        show_html(trade_timer_html(end, "Trade ends in"), 120)
    else:
        show_html(countdown_html(tfm), 96)
    if not too_old and age > tfm * 60:
        st.markdown('<div class="note">A newer candle has closed - tap Get signal for a fresh one.</div>', unsafe_allow_html=True)

    if bt and n_past >= 20:
        wr = bt["win_rate"]
        if wr >= be + 3:
            st.success(f"Past check: {wr:.0f}% wins on the last {n_past} signals for {pair} ({expiry}). Needs {be:.0f}% to break even.")
        else:
            st.warning(f"Past check: only {wr:.0f}% wins on the last {n_past} signals for {pair} ({expiry}). Needs {be:.0f}% to break even.")
    else:
        st.info("Not enough past signals on this pair to check how it performed.")
    st.caption("Past results are simulated on the real-market proxy, NOT on Quotex OTC prices." if is_otc
               else f"Past results are simulated on public data. {QUOTEX_NOTE}")

    with st.expander("📊 Chart"):
        st.plotly_chart(simple_chart(ind, f"{pair} - {tf}", 60, skip_weekends=True), config={"displayModeBar": False}, theme=None)
    with st.expander("Why this signal?"):
        if sig.confirmations:
            st.dataframe(pd.DataFrame(sig.confirmations), hide_index=True)
        for r in sig.reasons:
            st.write("• " + r)
        st.caption(f"Data: {res.source}. Last candle {ind.index[-1]:%H:%M} UTC. Strength shows how many indicators agree - it is not a probability of winning.")
    creds = telegram_creds()
    if creds and sig.signal != "WAIT" and st.button("Send to Telegram", key="tg_send"):
        ok, msg = send_message(creds[0], creds[1], format_signal_message(pair, tf, sig, expiry, RISK_WARNING))
        (st.success if ok else st.error)(msg)


@st.fragment(run_every=5)
def live_view(pair: str, expiry: str):
    show_signal(pair, expiry, quiet=True)


def page_trade():
    st.markdown('<div class="lbl">MARKET</div>', unsafe_allow_html=True)
    mode = st.radio("Market", ["Forex", "OTC"], horizontal=True, key="mode", label_visibility="collapsed")
    st.markdown('<div class="lbl">PAIR</div>', unsafe_allow_html=True)
    if mode == "OTC":
        pair = st.selectbox("Pair", list(OTC_PAIRS), key="pair_otc", label_visibility="collapsed")
    else:
        pair = st.selectbox("Pair", list(PAIRS), key="pair", label_visibility="collapsed")
    st.markdown(f'<div class="picked">{pair}</div>', unsafe_allow_html=True)
    st.markdown('<div class="lbl">TRADE TIME</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry", label_visibility="collapsed")
    auto = st.toggle("Live: update every 5 seconds", key="auto")
    if st.button("Get signal now", type="primary", key="go"):
        st.cache_data.clear()
        st.session_state["want"] = True
    if not (auto or st.session_state.get("want")):
        st.markdown('<div class="hint">Choose a pair and trade time, then tap <b>Get signal now</b></div>', unsafe_allow_html=True)
        return
    (live_view if auto else show_signal)(pair, expiry)


# ------------------------------------------------------------------ NEWS
IMPACT_ICON = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "⚪ Low"}


def page_news():
    st.markdown('<div class="h2">News</div><div class="muted">Big news makes prices jump, so technical signals are paused around it. '
                'Times are in Pakistan time (PKT).</div>', unsafe_allow_html=True)
    news = cached_news()
    if news.status != "ok":
        st.error(news.message + " Check an economic calendar yourself before trading.")
        return
    now = datetime.now(timezone.utc)
    ccys = ["All", "USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]
    ccy = st.radio("Currency", ccys, horizontal=True, key="news_ccy", label_visibility="collapsed")
    show_low = st.toggle("Show low impact too", key="news_low")
    ev = [e for e in news.events if (ccy == "All" or e["currency"] == ccy) and (show_low or e["impact"] != "Low")]
    upcoming = [e for e in ev if e["time"] + timedelta(minutes=WINDOWS[e["impact"]][1]) >= now]
    if not upcoming:
        st.info("No more events in the feed for this filter this week.")
        return
    nxt = next((e for e in upcoming if e["impact"] == "High"), upcoming[0])
    s, en = nxt["time"] - timedelta(minutes=WINDOWS[nxt["impact"]][0]), nxt["time"] + timedelta(minutes=WINDOWS[nxt["impact"]][1])
    mins = int((nxt["time"] - now).total_seconds() // 60)
    left = "happening now" if mins <= 0 else (f"in {mins} min" if mins < 120 else f"in {mins // 60} h {mins % 60} min")
    st.markdown(f'<div class="trade wait"><div class="pair">NEXT BIG EVENT</div><div class="sub2" style="margin-top:.4rem">{nxt["currency"]} · {nxt["title"]}</div>'
                f'<div class="lean" style="color:#e8c468">{IMPACT_ICON[nxt["impact"]]} · {nxt["time"].astimezone(PKT):%a %H:%M} PKT · {left}</div>'
                f'<div class="why">Volatile roughly {s.astimezone(PKT):%H:%M} to {en.astimezone(PKT):%H:%M} PKT (rule of thumb, not exact)</div></div>',
                unsafe_allow_html=True)
    cards = []
    for e in upcoming[:25]:
        a, b = e["time"] - timedelta(minutes=WINDOWS[e["impact"]][0]), e["time"] + timedelta(minutes=WINDOWS[e["impact"]][1])
        vol = f" &middot; Volatile {a.astimezone(PKT):%H:%M}-{b.astimezone(PKT):%H:%M}" if e["impact"] != "Low" else ""
        fp = " &middot; ".join(x for x in (f"Forecast {html.escape(e['forecast'])}" if e["forecast"] else "", f"Previous {html.escape(e['previous'])}" if e["previous"] else "") if x)
        cards.append(f'<div class="ev"><div class="evt"><b>{e["time"].astimezone(PKT):%H:%M}</b><span>{e["time"].astimezone(PKT):%a %d %b}</span></div>'
                     f'<div><div class="evh"><span class="ccy">{html.escape(e["currency"])}</span>{html.escape(e["title"])}<span class="imp {e["impact"]}">{e["impact"]}</span></div>'
                     f'<div class="evs">{fp}{vol}</div></div></div>')
    st.markdown("".join(cards), unsafe_allow_html=True)
    st.caption(f"{news.message} How long news affects prices is not in the feed; the windows are common rules of thumb "
               "(High: 15 min before to 60 min after, Medium: 5 before to 30 after).")


# ------------------------------------------------------------------ BEST TIME
def fmt_h(h: int) -> str:
    return f"{h % 24:02d}:00"


def page_besttime():
    st.markdown('<div class="h2">Best time to trade</div><div class="muted">Busy hours have bigger moves and cleaner trends. Quiet hours are '
                'choppy. All times are Pakistan time (PKT).</div>', unsafe_allow_html=True)
    now = datetime.now(timezone.utc)
    win = session_windows(now)
    st.markdown('<div class="lbl">FOREX SESSIONS</div>', unsafe_allow_html=True)
    rows = []
    for name in ("Sydney", "Tokyo", "London", "New York"):
        o, c = win[name]
        status = '<span class="on">● Open now</span>' if o <= now < c else f"<span>opens in {int((o - now).total_seconds() // 3600)} h</span>"
        rows.append(f'<div class="ses"><b>{name}</b><span>{o.astimezone(PKT):%a %H:%M} - {c.astimezone(PKT):%H:%M} PKT</span>{status}</div>')
    st.markdown("".join(rows), unsafe_allow_html=True)
    ov = overlap(win["London"], win["New York"])
    if ov:
        live = ov[0] <= now < ov[1]
        st.success(f"{'NOW: ' if live else ''}London + New York overlap: {ov[0].astimezone(PKT):%a %H:%M} to {ov[1].astimezone(PKT):%H:%M} PKT. "
                   "This is usually the busiest, most liquid time.")
    st.markdown('<div class="lbl">BEST HOURS FOR A PAIR</div>', unsafe_allow_html=True)
    pair = st.selectbox("Pair", list(PAIRS), key="bt_pair", label_visibility="collapsed")
    st.markdown(f'<div class="picked">{pair}</div>', unsafe_allow_html=True)
    res = cached_fetch(PAIRS[pair][1], "15m", True)
    act = hourly_activity(res.df) if res.df is not None else None
    if act is None or act.max() == 0:
        st.warning("Not enough recent data for this pair to measure its busy hours. Try again in a minute or pick another pair.")
        return
    top = [int(h) for h in act.sort_values(ascending=False).head(4).index]
    quiet = [int(h) for h in act.sort_values().head(4).index]
    cur_h = datetime.now(PKT).hour
    level = act.iloc[cur_h] / act.max()
    label = "🟢 Busy" if level >= 0.75 else "🟡 Normal" if level >= 0.5 else "🔴 Quiet"
    st.markdown(f'<div class="trade wait"><div class="pair">{pair} RIGHT NOW</div><div class="big" style="font-size:2.2rem;color:#e8c468">{label}</div>'
                f'<div class="sub2">{level * 100:.0f}% of this pair\'s busiest hour</div>'
                f'<div class="why">Best hours (PKT): {", ".join(f"{fmt_h(a)}-{fmt_h(b)}" for a, b in merge_hours(top))}<br>'
                f'Quietest (avoid): {", ".join(f"{fmt_h(a)}-{fmt_h(b)}" for a, b in merge_hours(quiet))}</div></div>', unsafe_allow_html=True)
    fig = go.Figure(go.Bar(x=[fmt_h(h) for h in range(24)], y=[float(v) for v in act.values],
                           marker_color=["#e8c468" if h in top else "#2a3547" for h in range(24)]))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#0b0e14", height=260, margin=dict(l=6, r=6, t=30, b=6),
                      title="Average candle size by hour (PKT)", dragmode=False)
    st.plotly_chart(fig, config={"displayModeBar": False}, theme=None)
    home = sorted({HOME[c] for c in pair_currencies(pair) if c in HOME})
    st.caption(f"Measured from the last ~30 days of 15-minute candles. {pair} is driven by the {' and '.join(home)} session(s). "
               "Busy does not mean profitable - it only means bigger moves.")


# ------------------------------------------------------------------ BEST PAIRS
def apply_best(pair, expiry, setup):
    st.session_state["mode"], st.session_state["pair"], st.session_state["expiry"] = "Forex", pair, expiry
    st.session_state["settings"] = replace(st.session_state["settings"], **setup)
    st.session_state["page"], st.session_state["want"] = "Trade", True


def page_best():
    st.markdown('<div class="h2">Best pairs</div><div class="muted">Checks every forex pair and shows which ones held up on data '
                'the optimizer never saw. Most pairs will show "No edge" - that is a useful answer.</div>', unsafe_allow_html=True)
    st.markdown('<div class="lbl">TRADE TIME</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry_b", label_visibility="collapsed")
    if st.button("Find best pairs", type="primary", key="scan"):
        tf, h = EXPIRY[expiry]
        rows, items = [], list(MARKETS["Forex"].items())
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
            rows.append({"pair": pair, "verdict": "Passed" if b.passed else "No edge",
                         "test_win": float(b.test_win) if pd.notna(b.test_win) else None,
                         "test_n": int(b.test_trades), "now": now.signal, "setup": setup})
        prog.empty()
        st.session_state["best"] = {"expiry": expiry, "rows": rows}
    best = st.session_state.get("best")
    if not best:
        return
    rank = {"Passed": 0, "No edge": 1}
    rows = sorted(best["rows"], key=lambda r: (rank.get(r["verdict"], 2), -(r.get("test_win") or 0)))
    st.dataframe(pd.DataFrame([{"Pair": r["pair"],
                                "Result": ("✅ " if r["verdict"] == "Passed" else "❌ " if r["verdict"] == "No edge" else "") + r["verdict"],
                                "Past win %": round(r["test_win"], 1) if r.get("test_win") is not None else None,
                                "Signals tested": r.get("test_n"), "Signal now": r.get("now")} for r in rows]), hide_index=True)
    st.caption(f"Trade time {best['expiry']}. Past win % comes from the 30% of candles the optimizer never saw. "
               "Public data, not Quotex prices. Passed = encouraging, not proof - confirm on a demo account first.")
    passed = [r for r in rows if r["verdict"] == "Passed"]
    if not passed:
        st.warning("No pair passed for this trade time. Best action: no trade. Try another trade time.")
        return
    pick = st.radio("Open a passed pair", [r["pair"] for r in passed], horizontal=True, key="pick_pair")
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
        sr = c.number_input("Support/resistance candles", 5, 200, S.sr_lookback)
        a, b, c = st.columns(3)
        rsi_x = a.number_input("RSI exhaustion level", 50, 100, S.rsi_extreme)
        adx_p = b.number_input("ADX period", 2, 100, S.adx_period)
        payout = c.number_input("Payout %", 50.0, 100.0, float(S.payout_pct), 1.0)
        cost = st.number_input("Cost (% of price)", 0.0, 1.0, float(S.cost_pct), 0.001, format="%.4f")
        drop = st.checkbox("Ignore the still-forming last candle (recommended)", S.drop_last_candle)
        if st.form_submit_button("Save settings", type="primary"):
            new = Settings(int(ema_fast), int(ema_slow), int(rsi_period), int(rsi_x), int(macd_fast), int(macd_slow),
                           int(macd_signal), int(adx_p), float(min_adx), int(sr), int(min_score), S.horizon_bars,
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
page = st.radio("Menu", ["Trade", "News", "Best Time", "Best Pairs", "History", "Settings"], horizontal=True,
                label_visibility="collapsed", key="page")
try:
    {"Trade": page_trade, "News": page_news, "Best Time": page_besttime, "Best Pairs": page_best,
     "History": page_history, "Settings": page_settings}[page]()
except Exception:
    log.exception("Unhandled error on page %s", page)
    st.error("Something went wrong. Please tap Get signal again, or change the pair.")
    with st.expander("Technical details (send a screenshot of this)"):
        st.code(traceback.format_exc())
st.caption("⚠ " + RISK_WARNING)
