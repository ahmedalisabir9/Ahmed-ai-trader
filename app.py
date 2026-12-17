# AHMED AI TRADER - single-file version. Educational analysis only; never places trades.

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
MARKETS["Forex"] = dict(sorted(MARKETS["Forex"].items()))      # pairs in A-Z order
PAIRS = {name: ("Forex", sym) for name, sym in MARKETS["Forex"].items()}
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
    min_score: int = 70          # minimum alignment score for BUY / SELL
    horizon_bars: int = 3        # analysis horizon in candles
    payout_pct: float = 85.0     # binary-style payout used in backtests / stats
    cost_pct: float = 0.005      # spread/slippage as % of price
    chart_bars: int = 150
    drop_last_candle: bool = True  # ignore the still-forming candle
    use_htf: bool = True         # higher-timeframe trend must agree with the signal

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


HTF_MINUTES = {1: 5, 5: 15, 15: 60, 30: 120, 60: 240}


def htf_bias(df: pd.DataFrame, s) -> pd.Series:
    """+1 / -1 = trend of a SLOWER timeframe, using only COMPLETED slow candles (no look-ahead).
    NaN while there is not enough data."""
    idx = df.index
    out = pd.Series(np.nan, index=idx)
    if len(idx) < 10:
        return out
    step = int(round(idx.to_series().diff().dropna().dt.total_seconds().median() / 60)) or 1
    rule = f"{HTF_MINUTES.get(step, step * 5)}min"
    c = df["close"].resample(rule, label="left", closed="left").last().dropna()
    if len(c) < 40:
        return out
    b = np.sign(ema(c, s.ema_fast) - ema(c, s.ema_slow))
    b = b.where(np.arange(len(b)) >= 30).shift(1)      # shift: a slow candle counts only after it closed
    return b.reindex(idx, method="ffill")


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
    out["macd_hist_prev"] = out["macd_hist"].shift(1)
    out["htf_bias"] = htf_bias(out, s) if getattr(s, "use_htf", True) else 0.0
    out["ready"] = np.arange(len(out)) >= warmup_bars(s)
    return out

# ======== signals/engine.py ========
# Transparent rule-based signal engine with a 0-100 indicator-alignment score.
#
# The score measures how many indicators agree. It is NOT a probability of winning.
# Points: EMA 20 | RSI up to 15 | MACD 20 | ADX up to 10 | higher timeframe 15 | momentum 10 | pattern 5 | S/R room 5.
# BUY/SELL needs EMA + RSI + MACD + trend strength (ADX) + higher-timeframe trend ALL aligned AND score >= min_score.
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ["ema_fast", "ema_slow", "rsi", "macd", "macd_signal", "macd_hist", "macd_hist_prev",
            "adx", "atr", "support", "resistance", "htf_bias"]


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
    htf_v = float(row["htf_bias"])
    htf_ok = True if not s.use_htf else bool(htf_v * bias > 0)
    htf_txt = "filter off" if not s.use_htf else ("slower timeframe is UP" if htf_v > 0 else "slower timeframe is DOWN" if htf_v < 0 else "slower timeframe is flat")
    mom_ok = bool((row["close"] - row["ema_fast"]) * bias > 0 and row["macd_hist"] * bias > row["macd_hist_prev"] * bias)
    pat = int(row["pattern"]) if not pd.isna(row.get("pattern", np.nan)) else 0
    room = (row["resistance"] - row["close"]) if bias > 0 else (row["close"] - row["support"])
    sr_ok = bool(room >= 0.5 * row["atr"] or room < 0)  # room to move, or a breakout

    total = 0.0
    total += add("EMA fast vs slow", True, f"EMA{s.ema_fast} {'>' if bias > 0 else '<'} EMA{s.ema_slow}", 20, 20)
    total += add("RSI", rsi_ok, rsi_detail,
                 (7.5 + 7.5 * min(abs(rsi_v - 50) / 20, 1)) if rsi_ok else 0, 15)
    total += add("MACD", macd_ok, f"histogram {row['macd_hist']:.5g}", 20 if macd_ok else 0, 20)
    total += add("Trend strength (ADX)", adx_ok, f"ADX {row['adx']:.1f} (min {s.min_adx:g})",
                 10 * min(row["adx"] / (2 * s.min_adx), 1) if adx_ok and s.min_adx > 0 else (10 if adx_ok else 0), 10)
    total += add("Higher timeframe", htf_ok, htf_txt, 15 if (htf_ok and s.use_htf) else 0, 15)
    total += add("Momentum", mom_ok, "price beyond fast EMA, MACD getting stronger" if mom_ok else "momentum fading",
                 10 if mom_ok else 0, 10)
    pat_txt = {1: "bullish pattern", -1: "bearish pattern", 0: "no pattern"}[pat]
    total += add("Candlestick pattern", pat == bias, pat_txt, 5 if pat == bias else 0, 5)
    total += add("Support / resistance room", sr_ok, "room to move" if sr_ok else "price near a barrier",
                 5 if sr_ok else 0, 5)

    score = int(round(min(total, 100)))
    core_ok = rsi_ok and macd_ok and adx_ok and htf_ok
    reasons = []
    if not rsi_ok:
        reasons.append("RSI does not confirm the EMA direction." if not exhausted else "RSI shows an exhausted move.")
    if not macd_ok:
        reasons.append("MACD conflicts with the EMA direction.")
    if not adx_ok:
        reasons.append("Trend is weak (ADX below minimum).")
    if not htf_ok:
        reasons.append("The slower (higher) timeframe trend disagrees.")
    if core_ok and score < s.min_score:
        reasons.append(f"Score {score} is below the minimum {s.min_score}.")
    final = word if core_ok and score >= s.min_score else "WAIT"
    if final != "WAIT":
        reasons = [f"EMA, RSI, MACD, trend strength and higher timeframe all confirm {word}."]
    return Signal(final, score, trend_label(bias, row["adx"], s), price, bar_time, conf, reasons)


def generate_signals(ind: pd.DataFrame, s) -> pd.DataFrame:
    """Signal for every row using only data up to that row (no look-ahead).
    Vectorised version of evaluate_row (same rules)."""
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
        adx_pts = np.where(adx_ok, 10 * np.minimum(g["adx"] / (2 * s.min_adx), 1), 0.0)
    else:
        adx_pts = np.where(adx_ok, 10.0, 0.0)
    htf_ok = (g["htf_bias"] * bias > 0) if s.use_htf else np.ones(len(bias), dtype=bool)
    mom_ok = ((g["close"] - g["ema_fast"]) * bias > 0) & (g["macd_hist"] * bias > g["macd_hist_prev"] * bias)
    room = np.where(long, g["resistance"] - g["close"], g["close"] - g["support"])
    sr_ok = (room >= 0.5 * g["atr"]) | (room < 0)
    pts = 20.0
    pts = pts + np.where(rsi_ok, 7.5 + 7.5 * np.minimum(np.abs(r - 50) / 20, 1), 0.0)
    pts = pts + np.where(macd_ok, 20.0, 0.0)
    pts = pts + adx_pts
    pts = pts + (np.where(htf_ok, 15.0, 0.0) if s.use_htf else 0.0)
    pts = pts + np.where(mom_ok, 10.0, 0.0)
    pts = pts + np.where(pat == bias, 5.0, 0.0)
    pts = pts + np.where(sr_ok, 5.0, 0.0)
    score = np.where(valid, np.rint(np.minimum(np.nan_to_num(pts), 100)), 0).astype(int)
    go = valid & rsi_ok & macd_ok & adx_ok & htf_ok & (score >= s.min_score)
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
        "min_score": [60, 70, 80, 90], "horizon": [1, 2, 3, 5]}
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
.trade .meter {height:8px; border-radius:6px; background:rgba(255,255,255,.08); overflow:hidden; margin:.2rem 0 .3rem 0;}
.trade .meter div {height:100%; border-radius:6px;}
.trade .mlabel {font-size:.76rem; color:#8d99ab; margin-bottom:.9rem;}
.trade .grid {display:flex; gap:.6rem;}
.trade .grid > div {flex:1; background:rgba(0,0,0,.28); border-radius:14px; padding:.55rem .3rem;}
.trade .grid span {display:block; font-size:.68rem; color:#8d99ab;}
.trade .grid b {font-size:.92rem; color:#eef2f7;}
.trade .why {margin-top:.9rem; font-size:.82rem; color:#b4bfce;}
.live {border-radius:18px; padding:.7rem .95rem; margin:.6rem 0; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.12); display:flex; justify-content:space-between; align-items:center; gap:.6rem;}
.live .l1 {font-size:.68rem; color:#8d99ab; letter-spacing:.08em; font-weight:700;}
.live .px {font-size:1.35rem; font-weight:800; color:#eef2f7;}
.live .tr {font-size:1.02rem; font-weight:800; text-align:right;}
.live .t2 {font-size:.72rem; color:#8d99ab; text-align:right;}
@keyframes blink {50% {opacity:.2}}
.live .dot {display:inline-block; width:8px; height:8px; border-radius:50%; background:#2ee59d; margin-right:.4rem; animation:blink 1s infinite;}
@media (max-width:480px) {.trade .big {font-size:2.7rem;} .brand {font-size:1.35rem;}}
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

def live_strip(price_text, cat, arrow, htf_text, now_text, auto) -> str:
    color = {"UP": GREEN, "DOWN": RED}.get(cat, AMBER)
    word = {"UP": "&#9650; UPTREND", "DOWN": "&#9660; DOWNTREND", "SIDEWAYS": "&#9679; SIDEWAYS", "WAIT": "&#9679; LOADING"}[cat]
    head = '<span class="dot"></span>LIVE &middot; updates every 5 s' if auto else "LIVE PRICE &middot; auto-update is off"
    return (f'<div class="live"><div><div class="l1">{head}</div>'
            f'<div class="px">{price_text} <span style="color:{color};font-size:.9rem">{arrow}</span></div></div>'
            f'<div><div class="tr" style="color:{color}">{word}</div>'
            f'<div class="t2">Slower timeframe: {htf_text}</div><div class="t2">{now_text} PKT</div></div></div>')


# ======== components/timer.py ========
# Browser-side countdown to the next candle (uses the phone clock, UTC candle boundaries).
def countdown_html(tf_minutes: int) -> str:
    return """<style>body{margin:0;background:transparent;font-family:-apple-system,'Segoe UI',system-ui,sans-serif;color:#e6edf7}
.b{border:1px solid #2a3547;border-radius:16px;background:#10151d;padding:.7rem .9rem;text-align:center}
.l{font-size:.75rem;color:#8d99ab}.t{font-size:1.9rem;font-weight:800;letter-spacing:.04em}.s{font-size:.72rem;color:#8d99ab}</style>
<div class="b"><div class="l" id="l">Next candle in</div><div class="t" id="t">--</div>
<div class="s">The signal is re-checked as soon as a candle closes</div></div>
<script>const P=""" + str(tf_minutes * 60) + """;
function f(n){n=Math.max(0,Math.floor(n));return n>=60?Math.floor(n/60)+":"+String(n%60).padStart(2,"0"):n+" s"}
function tick(){const now=Date.now()/1000,since=now%P,left=P-since,t=document.getElementById("t"),l=document.getElementById("l");
if(since<8){l.textContent="New candle started "+Math.floor(since)+" s ago";t.textContent="Fresh signal";t.style.color="#2ee59d"}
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
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=340, title=title,
                      margin=dict(l=6, r=6, t=40, b=6), xaxis_rangeslider_visible=False, dragmode=False,
                      legend=dict(orientation="h", y=1.12), showlegend=True)
    return fig

# ======== app.py ========
# AHMED AI TRADER - forex signal screen. Educational analysis only; never places trades.
import logging
import os
import time
from dataclasses import astuple, replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components


setup_logging()
log = logging.getLogger("app")
st.set_page_config(page_title=BRAND, page_icon="📈", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

# keep the choices when moving between pages
st.session_state.setdefault("auto", True)        # 5-second live update is ON by default
st.session_state.setdefault("want", True)        # show the signal as soon as the app opens
st.session_state.setdefault("pair", "EUR/USD")
for _k in ("pair", "expiry", "auto", "want", "page", "expiry_b", "trade_end"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
if "settings" not in st.session_state or not hasattr(st.session_state.settings, "use_htf"):
    st.session_state.settings = Settings()
S: Settings = st.session_state.settings
PKT = timezone(timedelta(hours=5))   # Pakistan time (no daylight saving)


def fmt_price(p: float) -> str:
    return f"{p:,.5f}" if abs(p) < 10 else f"{p:,.3f}"


@st.cache_data(ttl=5, show_spinner=False)
def cached_fetch(symbol: str, tf: str, drop_last: bool) -> FetchResult:
    return YahooProvider().fetch(symbol, tf, drop_last)


def show_html(html: str, height: int) -> None:
    """Small embedded HTML box (uses st.iframe on new Streamlit, the old API on older versions)."""
    try:
        if hasattr(st, "iframe"):
            st.iframe(html, height=height)
        else:
            st_components.html(html, height=height)
    except Exception:
        log.warning("Could not draw the timer box")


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
def show_signal(pair: str, expiry: str):
    symbol = PAIRS[pair][1]
    tf, h = EXPIRY[expiry]
    s = replace(S, horizon_bars=h)
    tfm = TF_MINUTES[tf]
    auto = bool(st.session_state.get("auto"))
    res = cached_fetch(symbol, tf, False)                 # includes the still-forming candle (for the LIVE strip)
    full = res.df
    if full is None or len(full) < 50:
        st.error(f"No data for {pair} right now. {res.message} It will retry by itself.")
        show_html(countdown_html(tfm), 96)
        return
    closed = full.iloc[:-1] if (S.drop_last_candle and len(full) > 1) else full
    ind_full = add_indicators(full, s)
    ind = ind_full.iloc[:len(closed)]                      # closed candles only: the signal uses these

    # ---- LIVE strip: price + trend right now, and a alert when the trend changes
    now_pkt = datetime.now(PKT).strftime("%H:%M:%S")
    lr = ind_full.iloc[-1]
    live_price = float(lr["close"])
    lb = int(np.sign(lr["ema_fast"] - lr["ema_slow"])) if pd.notna(lr["ema_fast"]) and pd.notna(lr["ema_slow"]) else 0
    if not bool(lr["ready"]) or pd.isna(lr["adx"]):
        cat = "WAIT"
    elif lb == 0 or lr["adx"] < s.min_adx:
        cat = "SIDEWAYS"
    else:
        cat = "UP" if lb > 0 else "DOWN"
    prev = st.session_state.get("live_prev")
    key = f"{pair}|{tf}"
    arrow = ""
    if prev and prev["key"] == key:
        arrow = "&#9650;" if live_price > prev["price"] else "&#9660;" if live_price < prev["price"] else "&#9644;"
        if cat != "WAIT" and prev["trend"] not in ("WAIT", cat):
            tlog = st.session_state.setdefault("trend_log", [])
            tlog.insert(0, f"{now_pkt} PKT | {pair} | {prev['trend']} -> {cat} | price {fmt_price(live_price)}")
            del tlog[20:]
            try:
                st.toast(f"Trend changed: {prev['trend']} -> {cat} ({pair})", icon="🔔")
            except Exception:
                pass
    st.session_state["live_prev"] = {"key": key, "trend": cat, "price": live_price}
    hb = lr["htf_bias"]
    htf_text = "UP" if (pd.notna(hb) and hb > 0) else "DOWN" if (pd.notna(hb) and hb < 0) else "-"
    st.markdown(live_strip(fmt_price(live_price), cat, arrow, htf_text, now_pkt, auto), unsafe_allow_html=True)

    # ---- signal (closed candles only)
    sig = evaluate_row(ind.iloc[-1], s, ind.index[-1])
    age = (datetime.now(timezone.utc) - (ind.index[-1] + timedelta(minutes=tfm))).total_seconds()
    too_old = age > max(2 * tfm, 3) * 60
    if too_old:
        sig.signal, sig.score = "WAIT", 0
        sig.reasons.insert(0, f"Market data is {int(age // 60)} min old - the market is probably closed.")

    # past check for this exact pair + trade time (simulated on public data); recomputed once per candle
    bt_key = (symbol, tf, h, str(ind.index[-1]), astuple(s))
    cache = st.session_state.setdefault("_bt", {})
    if bt_key not in cache:
        cache.clear()
        try:
            cache[bt_key] = run_backtest(closed, s).stats
        except ValueError:
            cache[bt_key] = None
    bt = cache[bt_key]
    n_past = (bt["wins"] + bt["losses"]) if bt else 0
    be = bt["breakeven_win_rate"] if bt else 54.0

    stamp = (symbol, tf, h, str(ind.index[-1]))
    if not too_old and res.status == "ok" and st.session_state.get("_logged") != stamp:
        resolve_pending(closed, symbol, tf)
        log_signal(pair, symbol, tf, sig, s)
        st.session_state["_logged"] = stamp

    age_text = f"{int(max(age, 0))} s ago" if age < 120 else f"{int(age // 60)} min ago"
    last = ind.iloc[-1]
    lean = "UP" if last["ema_fast"] > last["ema_slow"] else "DOWN" if last["ema_fast"] < last["ema_slow"] else ""
    sig_time = (ind.index[-1] + timedelta(minutes=tfm)).astimezone(PKT).strftime("%H:%M:%S")
    st.markdown(trade_card(sig, pair, expiry, fmt_price(sig.entry_price), age_text, sig_time, lean), unsafe_allow_html=True)

    secs = tfm * h * 60
    end = st.session_state.get("trade_end", 0)
    if sig.signal != "WAIT" and st.button(f"▶ Start {expiry} trade timer", key="start_timer"):
        end = st.session_state["trade_end"] = time.time() + secs
    if end and time.time() < end + 30:
        show_html(trade_timer_html(end, "Trade ends in"), 120)
    else:
        show_html(countdown_html(tfm), 96)
    if not auto and not too_old and age > tfm * 60:
        st.markdown('<div class="note">A newer candle has closed - tap Get signal for a fresh one.</div>', unsafe_allow_html=True)

    if bt and n_past >= 20:
        wr = bt["win_rate"]
        if wr >= be + 3:
            st.success(f"Past check: {wr:.0f}% wins on the last {n_past} signals for {pair} ({expiry}). Needs {be:.0f}% to break even.")
        else:
            st.warning(f"Past check: only {wr:.0f}% wins on the last {n_past} signals for {pair} ({expiry}). Needs {be:.0f}% to break even.")
    else:
        st.info("Not enough past signals on this pair to check how it performed.")
    st.caption(f"Past results are simulated on public data. {QUOTEX_NOTE}")

    tlog = st.session_state.get("trend_log")
    if tlog:
        with st.expander("🔔 Trend changes (this session)"):
            for line in tlog[:10]:
                st.write(line)
    with st.expander("📊 Chart"):
        st.plotly_chart(simple_chart(ind_full, f"{pair} - {tf}", 60, skip_weekends=True), config={"displayModeBar": False})
    with st.expander("Why this signal?"):
        if sig.confirmations:
            st.dataframe(pd.DataFrame(sig.confirmations), hide_index=True)
        for r in sig.reasons:
            st.write("• " + r)
        st.caption(f"Data: {res.source}. Last closed candle {ind.index[-1]:%H:%M} UTC. Strength shows how many indicators agree - it is not a probability of winning.")
    creds = telegram_creds()
    if creds and sig.signal != "WAIT" and st.button("Send to Telegram", key="tg_send"):
        ok, msg = send_message(creds[0], creds[1], format_signal_message(pair, tf, sig, expiry, RISK_WARNING))
        (st.success if ok else st.error)(msg)


def safe_signal(pair: str, expiry: str):
    """Errors inside an auto-refreshing block must never show a raw red crash - show a short note and retry."""
    try:
        show_signal(pair, expiry)
    except Exception as exc:
        log.exception("show_signal failed")
        st.warning(f"Update problem ({type(exc).__name__}). Retrying automatically...")


@st.fragment(run_every=5)
def live_view(pair: str, expiry: str):
    safe_signal(pair, expiry)


@st.fragment
def still_view(pair: str, expiry: str):
    safe_signal(pair, expiry)


def page_trade():
    st.markdown('<div class="lbl">PAIR</div>', unsafe_allow_html=True)
    pair = st.radio("Pair", list(PAIRS), horizontal=True, key="pair", label_visibility="collapsed")
    st.markdown('<div class="lbl">TRADE TIME</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry", label_visibility="collapsed")
    with st.expander("Options"):
        st.toggle("Auto-update every 5 seconds (live trend)", key="auto")
    if st.button("Get signal", type="primary", key="go"):
        st.cache_data.clear()
        st.session_state["want"] = True
    if not st.session_state.get("want"):
        st.markdown('<div class="hint">Choose a pair and trade time, then tap <b>Get signal</b></div>', unsafe_allow_html=True)
        return
    (live_view if st.session_state.get("auto") else still_view)(pair, expiry)


# ------------------------------------------------------------------ BEST PAIRS
def apply_best(pair, expiry, setup):
    st.session_state["pair"], st.session_state["expiry"] = pair, expiry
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
    rows = sorted(best["rows"], key=lambda r: (rank.get(r["verdict"], 2), -(r.get("test_win") or 0), r["pair"]))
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
        htf = st.checkbox("Higher-timeframe trend filter (recommended - fewer but cleaner signals)", S.use_htf)
        if st.form_submit_button("Save settings", type="primary"):
            new = replace(S, ema_fast=int(ema_fast), ema_slow=int(ema_slow), rsi_period=int(rsi_period),
                          rsi_extreme=int(rsi_x), macd_fast=int(macd_fast), macd_slow=int(macd_slow),
                          macd_signal=int(macd_signal), adx_period=int(adx_p), min_adx=float(min_adx),
                          sr_lookback=int(sr), min_score=int(min_score), payout_pct=float(payout),
                          cost_pct=float(cost), drop_last_candle=bool(drop), use_htf=bool(htf))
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
page = st.radio("Menu", ["Trade", "Best Pairs", "History", "Settings"], horizontal=True,
                label_visibility="collapsed", key="page")
try:
    {"Trade": page_trade, "Best Pairs": page_best, "History": page_history, "Settings": page_settings}[page]()
except Exception as exc:
    log.exception("Unhandled error on page %s", page)
    st.error(f"Something went wrong ({type(exc).__name__}). Please tap Get signal again, or change the pair.")
st.caption("⚠ " + RISK_WARNING)
