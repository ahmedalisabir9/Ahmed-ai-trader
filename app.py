# AHMED AI TRADER - simple version: ONE best trade at a time + history. Educational analysis only; never places trades.
import logging
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
HISTORY_FILE = DATA_DIR / "signal_history.csv"

BRAND = "AHMED AI TRADER"
TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}

# Yahoo Finance symbols (free, public, may be delayed).
FOREX = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X", "AUD/USD": "AUDUSD=X",
         "USD/CAD": "CAD=X", "USD/CHF": "CHF=X", "NZD/USD": "NZDUSD=X", "EUR/GBP": "EURGBP=X",
         "EUR/JPY": "EURJPY=X", "GBP/JPY": "GBPJPY=X", "AUD/JPY": "AUDJPY=X", "EUR/AUD": "EURAUD=X",
         "EUR/CAD": "EURCAD=X", "EUR/CHF": "EURCHF=X", "GBP/AUD": "GBPAUD=X", "GBP/CAD": "GBPCAD=X",
         "GBP/CHF": "GBPCHF=X", "AUD/CAD": "AUDCAD=X", "CAD/JPY": "CADJPY=X", "CHF/JPY": "CHFJPY=X",
         "NZD/JPY": "NZDJPY=X"}
TRADE_TIMES = ["1 min", "2 min", "3 min", "5 min"]
# trade time -> (candle size used, number of candles the trade lasts)
EXPIRY = {"1 min": ("1m", 1), "2 min": ("1m", 2), "3 min": ("1m", 3), "5 min": ("5m", 1)}
# higher timeframe used to confirm the bigger trend (trade only WITH it)
HTF = {"1m": "5m", "5m": "15m"}

RISK_WARNING = ("Educational analysis only. Signals are rule-based indicator readings, not predictions "
                "and not guarantees. The score is NOT a probability of winning. Short-term and binary-style "
                "trading carries a high risk of losing your entire stake.")
QUOTEX_NOTE = ("Quotex live-market prices can differ slightly from the public data shown here. "
               "Always compare before acting.")


@dataclass
class Settings:
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    rsi_extreme: int = 80
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    adx_period: int = 14
    min_adx: float = 22.0        # only trade when a real trend exists
    sr_lookback: int = 30
    min_score: int = 55          # stricter than before (was 40): more checks must agree
    horizon_bars: int = 3
    payout_pct: float = 85.0
    cost_pct: float = 0.005
    chart_bars: int = 150
    drop_last_candle: bool = True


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


# ======== app ========
import math
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import streamlit as st
import streamlit.components.v1 as st_components

setup_logging()
log = logging.getLogger("app")
st.set_page_config(page_title=BRAND, page_icon="📈", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

S = Settings()
PKT = timezone(timedelta(hours=5))   # Pakistan time


def fmt_price(p: float) -> str:
    return f"{p:,.5f}" if abs(p) < 10 else f"{p:,.3f}"


def show_html(html: str, height: int) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        st_components.html(html, height=height)


def forex_open() -> bool:
    n = datetime.now(timezone.utc)
    return not (n.weekday() == 5 or (n.weekday() == 4 and n.hour >= 22) or (n.weekday() == 6 and n.hour < 22))


def header():
    status = chip("● Forex market open", "ok") if forex_open() else chip("● Forex market closed - opens Monday ~3 AM PKT", "stale")
    st.markdown('<div class="brand">AHMED AI TRADER</div><div class="sub">ONE BEST TRADE AT A TIME &middot; NO TRADES ARE PLACED</div>'
                f'<div class="center">{status}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ SCANNER
def wilson_lower(wins: int, n: int, z: float = 1.64) -> float:
    """Conservative win-rate estimate (%) that punishes small samples."""
    if n == 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - m) / d


def htf_trend(df_h: pd.DataFrame, s, minutes: int, index) -> pd.Series:
    """Higher-timeframe trend (+1 up / -1 down), known only AFTER that candle closed (no look-ahead)."""
    tr = np.sign(ema(df_h["close"], s.ema_fast) - ema(df_h["close"], s.ema_slow))
    tr.index = tr.index + pd.Timedelta(minutes=minutes)
    tr = tr[~tr.index.duplicated(keep="last")].sort_index()
    return tr.reindex(index, method="ffill")


def analyse(pair: str, sym: str, tf: str, h: int):
    """Full check of one pair: live signal + higher-timeframe filter + past win rate on the same rules."""
    s = replace(S, horizon_bars=h)
    tfm = TF_MINUTES[tf]
    htf = HTF[tf]
    prov = YahooProvider()
    r = prov.fetch(sym, tf, S.drop_last_candle)
    if r.df is None or r.status != "ok" or len(r.df) < 300:
        return None
    rh = prov.fetch(sym, htf, S.drop_last_candle)
    if rh.df is None or len(rh.df) < 60:
        return None
    ind = add_indicators(r.df, s)
    sigs = generate_signals(ind, s)
    _, st0 = simulate_trades(r.df, sigs, s)          # same rules, no bigger-trend filter (for comparison)
    tr = htf_trend(rh.df, s, TF_MINUTES[htf], ind.index).to_numpy()
    raw = sigs["signal"].to_numpy()
    ok = ((raw == "BUY") & (tr > 0)) | ((raw == "SELL") & (tr < 0))
    sigs["signal"] = np.where(ok, raw, "WAIT")
    _, stt = simulate_trades(r.df, sigs, s)
    n = stt["wins"] + stt["losses"]
    win = stt["win_rate"]
    be = stt["breakeven_win_rate"]
    sig = evaluate_row(ind.iloc[-1], s, ind.index[-1])
    if sigs["signal"].iloc[-1] == "WAIT":
        sig.signal = "WAIT"
    age = (datetime.now(timezone.utc) - (ind.index[-1] + timedelta(minutes=tfm))).total_seconds()
    fresh = age <= max(2 * tfm, 3) * 60
    passed = bool(n >= 20 and win is not None and win >= be + 3 and stt["net_pnl"] > 0)
    return {"pair": pair, "symbol": sym, "sig": sig, "age": age, "fresh": fresh, "n": n, "win": win, "be": be,
            "wilson": wilson_lower(stt["wins"], n), "passed": passed, "ind": ind.tail(80),
            "n0": st0["wins"] + st0["losses"], "w0": st0["wins"], "win0": st0["win_rate"], "w": stt["wins"]}


def _safe_analyse(*a):
    try:
        return analyse(*a)
    except Exception:
        log.exception("analyse failed for %s", a[0])
        return None


def scan(expiry: str) -> dict:
    tf, h = EXPIRY[expiry]
    items = list(FOREX.items())
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = [f.result() for f in [ex.submit(_safe_analyse, p, sym, tf, h) for p, sym in items]]
    got = [r for r in results if r]
    good = [r for r in got if r["sig"].signal != "WAIT" and r["fresh"] and r["passed"]]
    good.sort(key=lambda r: -(0.6 * r["wilson"] + 0.4 * r["sig"].score))
    return {"expiry": expiry, "at": time.time(), "good": good, "checked": len(got), "total": len(items), "idx": 0, "all": got}


# ------------------------------------------------------------------ TRADE
def _next_trade():
    st.session_state["scan"]["idx"] += 1
    st.session_state["trade_end"] = 0


def page_trade():
    st.markdown('<div class="lbl">TRADE TIME</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry", label_visibility="collapsed")
    tf, h = EXPIRY[expiry]
    tfm = TF_MINUTES[tf]
    sc = st.session_state.get("scan")
    label = "🔍 Find best trade" if not sc else "🔄 Scan again"
    if st.button(label, type="primary", key="find"):
        with st.spinner("Checking all pairs - picking the single best trade..."):
            st.session_state["scan"] = sc = scan(expiry)
        st.session_state["trade_end"] = 0
    if not sc:
        st.markdown('<div class="hint">Choose trade time, then tap <b>Find best trade</b>. You get ONE trade at a time.</div>', unsafe_allow_html=True)
        return
    if sc["expiry"] != expiry:
        st.info("Trade time changed - tap Scan again.")
        return
    if sc["checked"] == 0:
        st.error("No market data right now (market closed or data source busy). Try again in a minute.")
        show_html(countdown_html(tfm), 96)
        return
    good, i = sc["good"], sc["idx"]
    if not good:
        st.warning("No safe trade right now. Best action: WAIT. Scan again after the next candle.")
        st.caption(f"Checked {sc['checked']} of {sc['total']} pairs. Only trades that agree with the bigger trend and whose pair "
                   "has a proven past win rate are shown.")
        show_html(countdown_html(tfm), 96)
        return
    if i >= len(good):
        st.info("That was the last good trade. Tap Scan again for fresh ones.")
        show_html(countdown_html(tfm), 96)
        return

    r = good[i]
    sig = r["sig"]
    age = r["age"]
    age_text = f"{int(max(age, 0))} s ago" if age < 120 else f"{int(age // 60)} min ago"
    sig_time = (r["ind"].index[-1] + timedelta(minutes=tfm)).astimezone(PKT).strftime("%H:%M:%S")
    nc = "GREEN" if sig.signal == "BUY" else "RED"
    st.markdown(trade_card(sig, r["pair"], expiry, fmt_price(sig.entry_price), age_text, sig_time, sig.lean, tf, nc), unsafe_allow_html=True)
    log_signal(r["pair"], r["symbol"], tf, sig, replace(S, horizon_bars=h))
    st.success(f"Past check on {r['pair']}: {r['win']:.0f}% wins in {r['n']} signals (needs {r['be']:.0f}% to break even). "
               "Bigger trend agrees.")
    st.caption(f"Trade {i + 1} of {len(good)} good trades found.")

    end = st.session_state.get("trade_end", 0)
    if st.button(f"▶ Start {expiry} trade timer", key="start_timer"):
        end = st.session_state["trade_end"] = time.time() + tfm * h * 60
    if end and time.time() < end + 30:
        show_html(trade_timer_html(end, "Trade ends in"), 120)
    else:
        show_html(countdown_html(tfm), 96)
    if age > tfm * 60:
        st.markdown('<div class="note">A newer candle has closed - tap Scan again for a fresh trade.</div>', unsafe_allow_html=True)

    st.button("Next trade ➜", key="next", on_click=_next_trade, disabled=(i + 1 >= len(good)))
    with st.expander("📊 Chart"):
        st.plotly_chart(simple_chart(r["ind"], f"{r['pair']} - {tf}", 60, skip_weekends=True), config={"displayModeBar": False}, theme=None)
    with st.expander("Why this trade?"):
        if sig.confirmations:
            st.dataframe(pd.DataFrame(sig.confirmations), hide_index=True)
        for x in sig.reasons:
            st.write("• " + x)
        st.caption("Strength shows how many indicators agree - it is not a probability of winning. " + QUOTEX_NOTE)


# ------------------------------------------------------------------ HISTORY
def page_history():
    st.markdown('<div class="h2">History</div><div class="muted">Wins and losses are filled in only from real candles after your '
                'trade time. Unfinished signals stay "pending".</div>', unsafe_allow_html=True)
    h = history_load()
    if h.empty:
        st.info("No trades saved yet. Every trade shown on the Trade page is saved here automatically.")
        return
    if st.button("Update pending results", key="resolve"):
        n = 0
        prov = YahooProvider()
        for (sym, tf), _ in h[h["status"] == "pending"].groupby(["symbol", "timeframe"]):
            res = prov.fetch(sym, tf, S.drop_last_candle)
            if res.df is not None:
                n += resolve_pending(res.df, sym, tf)
        st.success(f"Updated {n} trade(s).")
        h = history_load()
    stt = history_stats(h)
    c = st.columns(3)
    c[0].metric("Wins", stt["wins"]); c[1].metric("Losses", stt["losses"])
    c[2].metric("Win rate", f"{stt['win_rate']:.0f}%" if stt["win_rate"] is not None else "n/a")
    st.caption(f"{stt['total']} saved, {stt['pending']} pending, {stt['draws']} draws.")
    st.dataframe(h.iloc[::-1][["bar_time", "asset", "timeframe", "signal", "entry_price", "exit_price", "outcome", "status"]], hide_index=True)
    st.download_button("⬇ Export (CSV)", h.to_csv(index=False).encode(), file_name="signal_history.csv", mime="text/csv")
    st.caption("On the free server this list resets when the app restarts - export it now and then.")
    with st.expander("Delete all"):
        if st.checkbox("Yes, delete all saved trades") and st.button("Delete", key="wipe"):
            history_save(pd.DataFrame(columns=HISTORY_COLUMNS))
            st.rerun()


# ------------------------------------------------------------------ TEST (real data check)
def page_test():
    st.markdown('<div class="h2">Real-data test</div><div class="muted">Checks every pair on real Yahoo candles with the same rules '
                'as the app. Take a screenshot of the result table.</div>', unsafe_allow_html=True)
    expiry = st.radio("Trade time", TRADE_TIMES, horizontal=True, key="expiry_t", label_visibility="collapsed")
    if st.button("Run real-data test", type="primary", key="run_test"):
        with st.spinner("Testing all pairs on real data..."):
            st.session_state["test"] = scan(expiry)
    t = st.session_state.get("test")
    if not t:
        return
    if t["expiry"] != expiry:
        st.info("Trade time changed - tap Run real-data test.")
        return
    rows = t["all"]
    if not rows:
        st.error("No data received (market closed or data source busy). Try again later.")
        return
    be = rows[0]["be"]
    df = pd.DataFrame([{"Pair": r["pair"], "Signals (no filter)": r["n0"],
                        "Win % (no filter)": round(r["win0"], 1) if r["win0"] is not None else None,
                        "Signals (with filter)": r["n"],
                        "Win % (with filter)": round(r["win"], 1) if r["win"] is not None else None,
                        "Passed": "YES" if r["passed"] else "no"} for r in rows])
    st.dataframe(df.sort_values("Win % (with filter)", ascending=False, na_position="last"), hide_index=True)
    n0, w0 = sum(r["n0"] for r in rows), sum(r["w0"] for r in rows)
    n1, w1 = sum(r["n"] for r in rows), sum(r["w"] for r in rows)
    c = st.columns(3)
    c[0].metric("All pairs, no filter", f"{100 * w0 / n0:.1f}%" if n0 else "n/a", f"{n0} signals")
    c[1].metric("All pairs, with filter", f"{100 * w1 / n1:.1f}%" if n1 else "n/a", f"{n1} signals")
    c[2].metric("Break-even needs", f"{be:.1f}%")
    st.caption(f"{t['checked']} of {t['total']} pairs had data. Win % above break-even over many signals = good sign. "
               "Public Yahoo data, not Quotex prices.")
    st.download_button("⬇ Export (CSV)", df.to_csv(index=False).encode(), file_name="real_data_test.csv", mime="text/csv")


# ------------------------------------------------------------------ MAIN
header()
tab_trade, tab_hist, tab_test = st.tabs(["Trade", "History", "Test"])
try:
    with tab_trade:
        page_trade()
    with tab_hist:
        page_history()
    with tab_test:
        page_test()
except Exception:
    log.exception("Unhandled error")
    st.error("Something went wrong. Please tap the button again.")
    with st.expander("Technical details (send a screenshot of this)"):
        st.code(traceback.format_exc())
st.caption("⚠ " + RISK_WARNING)
