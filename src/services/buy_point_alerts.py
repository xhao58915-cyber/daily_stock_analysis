# -*- coding: utf-8 -*-
"""Runtime helpers for intraday buy-point alert rules.

A ``buy_point`` rule watches one symbol during the trading session, overlays the
latest realtime quote on top of closed daily bars, runs the shared rule-based
``StockTrendAnalyzer`` (MA alignment, MA5 bias, volume, MACD, RSI) and raises an
alert when the resulting system score and buy signal satisfy the configured
thresholds.

Design notes:
- The evaluator is self-contained and only depends on the existing data layer
  (``DatabaseManager`` daily bars, ``DataFetcherManager`` realtime quotes), so
  no analysis pipeline or notification code paths change.
- The notification text is produced here and carried in ``reason``/``message``
  so ``AlertWorker`` can forward it without special handling.
- Results follow the same dict contract as the other alert evaluators
  (``market_light_alerts`` / ``portfolio_alerts``) so history, cooldown and
  dry-run aggregation keep working unchanged.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from data_provider.base import normalize_stock_code
from src.core.trading_calendar import build_market_phase_context, get_market_for_stock
from src.report_language import normalize_report_language
from src.stock_analyzer import BuySignal, StockTrendAnalyzer, TrendAnalysisResult, TrendStatus

logger = logging.getLogger(__name__)

BUY_POINT_ALERT_TYPE = "buy_point"
BUY_POINT_ALERT_TYPES = frozenset({BUY_POINT_ALERT_TYPE})
BUY_POINT_DATA_SOURCE = "buy_point"

# Signals a buy-point rule may accept. Ordered strongest first.
BUY_POINT_SIGNAL_VALUES: Tuple[str, ...] = ("strong_buy", "buy")
DEFAULT_MIN_SCORE = 60
DEFAULT_MAX_BIAS_MA5 = 5.0
MAX_BIAS_MA5_LIMIT = 50.0

# StockTrendAnalyzer needs >= 20 bars; MA60 and MACD(26) are stable from ~60.
MIN_REQUIRED_BARS = 20
RECOMMENDED_BARS = 60
LOOKBACK_CALENDAR_DAYS = 120
FALLBACK_FETCH_DAYS = 90

# Phases in which a realtime quote reflects a live session bar.
SESSION_PHASES = frozenset({"intraday", "lunch_break", "closing_auction"})

# Closed daily bars only change once per trading day. Memoize them per
# ``(code, closed_bar_date)`` so a polling worker does not re-download the same
# history every cycle when the analysis DB has not been populated yet.
_DAILY_BARS_MEMO_MAX = 256
_daily_bars_memo: "OrderedDict[Tuple[str, str], Tuple[Optional[pd.DataFrame], str]]" = OrderedDict()
_daily_bars_memo_lock = threading.Lock()

_BULL_STATUSES = {TrendStatus.STRONG_BULL, TrendStatus.BULL}
_SIGNAL_BY_KEY = {
    "strong_buy": BuySignal.STRONG_BUY,
    "buy": BuySignal.BUY,
}
_SIGNAL_KEY_BY_ENUM = {enum_value: key for key, enum_value in _SIGNAL_BY_KEY.items()}


@dataclass
class BuyPointAlert:
    """Runtime alert for a single-symbol intraday buy-point rule."""

    stock_code: str
    min_score: int = DEFAULT_MIN_SCORE
    signals: Tuple[str, ...] = BUY_POINT_SIGNAL_VALUES
    max_bias_ma5: float = DEFAULT_MAX_BIAS_MA5
    require_bull_alignment: bool = True
    session_only: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    alert_type: str = BUY_POINT_ALERT_TYPE

    def __post_init__(self) -> None:
        self.stock_code = str(self.stock_code or "").strip()
        self.signals = tuple(self.signals or BUY_POINT_SIGNAL_VALUES)


def normalize_buy_point_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and canonicalize ``buy_point`` rule parameters.

    Accepted keys (all optional):
    - ``min_score``: integer in ``[0, 100]``; default 60.
    - ``signals``: list drawn from ``strong_buy`` / ``buy``; default both.
    - ``max_bias_ma5``: upper bound for ``(close - MA5) / MA5 * 100``; default 5.
    - ``require_bull_alignment``: require ``MA5 > MA10 > MA20``; default true.
    - ``session_only``: only evaluate during the trading session; default true.
    """
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be an object")

    min_score = _int_in_range(parameters.get("min_score", DEFAULT_MIN_SCORE), "min_score", 0, 100)

    raw_signals = parameters.get("signals")
    if raw_signals is None:
        raw_signals = list(BUY_POINT_SIGNAL_VALUES)
    if isinstance(raw_signals, str):
        raw_signals = [raw_signals]
    if not isinstance(raw_signals, (list, tuple)) or not raw_signals:
        raise ValueError("signals must be a non-empty list")
    signals: List[str] = []
    for raw_signal in raw_signals:
        signal = str(raw_signal or "").strip().lower()
        if signal not in BUY_POINT_SIGNAL_VALUES:
            raise ValueError(f"signals only supports {', '.join(BUY_POINT_SIGNAL_VALUES)}")
        if signal not in signals:
            signals.append(signal)
    signals.sort(key=BUY_POINT_SIGNAL_VALUES.index)

    max_bias = _float_in_range(
        parameters.get("max_bias_ma5", DEFAULT_MAX_BIAS_MA5),
        "max_bias_ma5",
        0.0,
        MAX_BIAS_MA5_LIMIT,
    )

    return {
        "min_score": min_score,
        "signals": signals,
        "max_bias_ma5": max_bias,
        "require_bull_alignment": _coerce_bool(parameters.get("require_bull_alignment", True), "require_bull_alignment"),
        "session_only": _coerce_bool(parameters.get("session_only", True), "session_only"),
    }


def buy_point_rule_from_parameters(
    stock_code: str,
    parameters: Dict[str, Any],
    *,
    metadata: Optional[Dict[str, Any]] = None,
    description: str = "",
) -> BuyPointAlert:
    """Build a runtime rule from already-normalized parameters."""
    params = normalize_buy_point_parameters(parameters or {})
    return BuyPointAlert(
        stock_code=stock_code,
        min_score=int(params["min_score"]),
        signals=tuple(params["signals"]),
        max_bias_ma5=float(params["max_bias_ma5"]),
        require_bull_alignment=bool(params["require_bull_alignment"]),
        session_only=bool(params["session_only"]),
        metadata=dict(metadata or {}),
        description=description,
    )


def buy_point_threshold(rule: BuyPointAlert) -> float:
    return float(rule.min_score)


def default_buy_point_rule_name(target: str, parameters: Dict[str, Any]) -> str:
    min_score = parameters.get("min_score", DEFAULT_MIN_SCORE)
    signals = "/".join(parameters.get("signals") or BUY_POINT_SIGNAL_VALUES)
    return f"{target} buy point score>={min_score} {signals}"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

QuoteLoader = Callable[[str], Any]
DailyLoader = Callable[[str, date, date], Optional[pd.DataFrame]]


def evaluate_buy_point_alert(
    rule: BuyPointAlert,
    *,
    cache: Optional[Dict[Any, Any]] = None,
    now: Optional[datetime] = None,
    quote_loader: Optional[QuoteLoader] = None,
    daily_loader: Optional[DailyLoader] = None,
    report_language: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate one buy-point rule and return the alert result contract."""
    code = normalize_stock_code(rule.stock_code)
    if not code:
        return _result(rule, triggered=False, observed_value=None, record_status="failed",
                       message=f"invalid stock code: {rule.stock_code!r}")

    market = get_market_for_stock(code) or "cn"
    phase_context = build_market_phase_context(market=market, current_time=now, trigger_source="alert")
    phase = phase_context.phase.value
    session_date = phase_context.session_date
    data_timestamp = datetime.combine(session_date, time.min)
    base_diag: Dict[str, Any] = {
        "code": code,
        "market": market,
        "phase": phase,
        "session_date": session_date.isoformat(),
        "is_partial_bar": bool(phase_context.is_partial_bar),
    }

    if rule.session_only and phase not in SESSION_PHASES:
        return _result(
            rule,
            triggered=False,
            observed_value=None,
            record_status="skipped",
            message=f"{code} market phase is {phase}; buy-point rules only evaluate during the trading session",
            data_timestamp=data_timestamp,
            diagnostics=base_diag,
        )

    # --- closed daily bars -------------------------------------------------
    closed_end = phase_context.effective_daily_bar_date
    closed_start = closed_end - timedelta(days=LOOKBACK_CALENDAR_DAYS)
    try:
        daily_df, daily_source = _cached(
            cache,
            ("buy_point_daily", code, closed_end.isoformat()),
            lambda: _load_closed_daily_bars(code, closed_start, closed_end, loader=daily_loader),
        )
    except Exception as exc:  # noqa: BLE001 - evaluator must never raise into the worker
        return _result(rule, triggered=False, observed_value=None, record_status="failed",
                       message=f"{code} daily data load failed: {_short(exc)}",
                       data_timestamp=data_timestamp, diagnostics=base_diag)
    base_diag["daily_source"] = daily_source
    base_diag["closed_bars"] = 0 if daily_df is None else int(len(daily_df))

    if daily_df is None or len(daily_df) < MIN_REQUIRED_BARS:
        got = 0 if daily_df is None else len(daily_df)
        return _result(
            rule,
            triggered=False,
            observed_value=None,
            record_status="degraded",
            message=f"{code} insufficient daily bars: need {MIN_REQUIRED_BARS}, got {got}",
            data_timestamp=data_timestamp,
            diagnostics=base_diag,
        )

    # --- realtime quote ----------------------------------------------------
    try:
        quote = _cached(cache, ("buy_point_quote", code), lambda: _load_quote(code, loader=quote_loader))
    except Exception as exc:  # noqa: BLE001
        return _result(rule, triggered=False, observed_value=None, record_status="failed",
                       message=f"{code} realtime quote failed: {_short(exc)}",
                       data_timestamp=data_timestamp, diagnostics=base_diag)

    price = _finite(getattr(quote, "price", None)) if quote is not None else None
    if quote is None or price is None or price <= 0:
        return _result(rule, triggered=False, observed_value=None, record_status="skipped",
                       message=f"{code} no realtime quote available",
                       data_timestamp=data_timestamp, diagnostics=base_diag)
    if getattr(quote, "is_stale", None) is True:
        stale_seconds = getattr(quote, "stale_seconds", None)
        return _result(rule, triggered=False, observed_value=None, record_status="skipped",
                       message=f"{code} realtime quote is stale ({stale_seconds}s)",
                       data_timestamp=data_timestamp,
                       diagnostics={**base_diag, "stale_seconds": stale_seconds})

    quote_source = getattr(getattr(quote, "source", None), "value", None) or str(getattr(quote, "source", "") or "")
    base_diag["quote_source"] = quote_source
    base_diag["quote_time"] = getattr(quote, "provider_timestamp", None) or getattr(quote, "fetched_at", None)

    # --- overlay the live bar and run the rule engine ------------------------
    work_df = daily_df
    volume_projection = None
    if phase_context.is_trading_day:
        work_df, volume_projection = _overlay_session_bar(daily_df, quote, code, session_date)
    if volume_projection:
        base_diag["volume_projection"] = volume_projection

    try:
        trend = StockTrendAnalyzer().analyze(work_df, code)
    except Exception as exc:  # noqa: BLE001
        return _result(rule, triggered=False, observed_value=None, record_status="failed",
                       message=f"{code} trend analysis failed: {_short(exc)}",
                       data_timestamp=data_timestamp, diagnostics=base_diag)

    conditions = _check_conditions(rule, trend)
    triggered = all(ok for _, ok, _ in conditions)
    stock_name = str(getattr(quote, "name", "") or "").strip() or code
    language = normalize_report_language(report_language or _config_report_language())

    diagnostics = {
        **base_diag,
        "name": stock_name,
        "price": price,
        "change_pct": _finite(getattr(quote, "change_pct", None)),
        "volume_ratio": _finite(getattr(quote, "volume_ratio", None)),
        "turnover_rate": _finite(getattr(quote, "turnover_rate", None)),
        "trend_status": trend.trend_status.value,
        "buy_signal": _SIGNAL_KEY_BY_ENUM.get(trend.buy_signal, trend.buy_signal.name.lower()),
        "signal_score": int(trend.signal_score),
        "ma5": round(trend.ma5, 3),
        "ma10": round(trend.ma10, 3),
        "ma20": round(trend.ma20, 3),
        "bias_ma5": round(trend.bias_ma5, 3),
        "volume_status": trend.volume_status.value,
        "macd_status": trend.macd_status.value,
        "rsi_12": round(trend.rsi_12, 2),
        "signal_reasons": list(trend.signal_reasons[:5]),
        "risk_factors": list(trend.risk_factors[:5]),
        "support_levels": [round(float(v), 3) for v in trend.support_levels[:3]],
        "resistance_levels": [round(float(v), 3) for v in trend.resistance_levels[:3]],
        "atr_stop_loss_long": _finite((trend.quant_factors or {}).get("atr_stop_loss_long")),
        "conditions": [{"name": name, "ok": ok, "detail": detail} for name, ok, detail in conditions],
        "bars_evaluated": int(len(work_df)),
    }

    if triggered:
        message = format_buy_point_message(
            rule=rule,
            trend=trend,
            quote=quote,
            stock_name=stock_name,
            phase_context=phase_context.to_dict(),
            language=language,
        )
    else:
        failed = "; ".join(detail for _, ok, detail in conditions if not ok)
        message = (
            f"{code} buy point not met: score {int(trend.signal_score)}/100, "
            f"signal {trend.buy_signal.name.lower()}; {failed}"
        )

    return _result(
        rule,
        triggered=triggered,
        observed_value=float(trend.signal_score),
        message=message,
        data_timestamp=data_timestamp,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def _check_conditions(rule: BuyPointAlert, trend: TrendAnalysisResult) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []

    score = int(trend.signal_score)
    checks.append(("min_score", score >= int(rule.min_score), f"score {score} vs min {int(rule.min_score)}"))

    signal_key = _SIGNAL_KEY_BY_ENUM.get(trend.buy_signal, trend.buy_signal.name.lower())
    checks.append(("signal", signal_key in rule.signals, f"signal {signal_key} not in {list(rule.signals)}"
                   if signal_key not in rule.signals else f"signal {signal_key}"))

    bias = float(trend.bias_ma5) if trend.bias_ma5 == trend.bias_ma5 else 0.0
    checks.append(("max_bias_ma5", bias <= float(rule.max_bias_ma5),
                   f"bias_ma5 {bias:+.2f}% vs max {float(rule.max_bias_ma5):.2f}%"))

    if rule.require_bull_alignment:
        is_bull = trend.trend_status in _BULL_STATUSES
        checks.append(("bull_alignment", is_bull, f"trend {trend.trend_status.value}"))
    return checks


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_closed_daily_bars(
    code: str,
    start: date,
    end: date,
    *,
    loader: Optional[DailyLoader] = None,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Return ``(closed_bars_df, source_label)``; DB first, fetcher fallback."""
    if loader is not None:
        df = loader(code, start, end)
        return _normalize_daily_frame(df, end), "custom"

    memo_key = (code, end.isoformat())
    with _daily_bars_memo_lock:
        memo_hit = _daily_bars_memo.get(memo_key)
        if memo_hit is not None:
            _daily_bars_memo.move_to_end(memo_key)
    if memo_hit is not None:
        return memo_hit

    df = _load_daily_from_db(code, start, end)
    df = _normalize_daily_frame(df, end)
    if df is not None and len(df) >= RECOMMENDED_BARS:
        return _memoize_daily_bars(memo_key, (df, "db"))

    fetched = _load_daily_from_fetcher(code)
    fetched = _normalize_daily_frame(fetched, end)
    if fetched is not None and (df is None or len(fetched) > len(df)):
        return _memoize_daily_bars(memo_key, (fetched, "fetcher"))
    if df is not None:
        return _memoize_daily_bars(memo_key, (df, "db"))
    # Nothing usable: do not memoize so the next cycle retries.
    return None, "none"


def _memoize_daily_bars(
    key: Tuple[str, str],
    value: Tuple[Optional[pd.DataFrame], str],
) -> Tuple[Optional[pd.DataFrame], str]:
    with _daily_bars_memo_lock:
        _daily_bars_memo[key] = value
        _daily_bars_memo.move_to_end(key)
        while len(_daily_bars_memo) > _DAILY_BARS_MEMO_MAX:
            _daily_bars_memo.popitem(last=False)
    return value


def clear_daily_bars_memo() -> None:
    """Drop memoized closed bars (tests and manual refresh)."""
    with _daily_bars_memo_lock:
        _daily_bars_memo.clear()


def _load_daily_from_db(code: str, start: date, end: date) -> Optional[pd.DataFrame]:
    try:
        from src.storage import DatabaseManager

        rows = DatabaseManager.get_instance().get_data_range(code, start, end)
    except Exception as exc:  # noqa: BLE001 - DB miss must not block the fetcher fallback
        logger.debug("[buy_point] daily bars from DB unavailable for %s: %s", code, exc)
        return None
    if not rows:
        return None
    return pd.DataFrame([row.to_dict() for row in rows])


def _load_daily_from_fetcher(code: str) -> Optional[pd.DataFrame]:
    try:
        from data_provider import DataFetcherManager

        result = DataFetcherManager().get_daily_data(code, days=FALLBACK_FETCH_DAYS)
    except Exception as exc:  # noqa: BLE001
        logger.debug("[buy_point] daily bars from fetcher unavailable for %s: %s", code, exc)
        return None
    if isinstance(result, tuple):
        result = result[0] if result else None
    return result if isinstance(result, pd.DataFrame) else None


def _normalize_daily_frame(df: Optional[pd.DataFrame], closed_end: date) -> Optional[pd.DataFrame]:
    if df is None or getattr(df, "empty", True):
        return None
    work = df.copy()
    if "date" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            return None
    parsed = pd.to_datetime(work["date"], errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_localize(None)
    work["date"] = parsed.dt.date
    work = work[work["date"].notna() & (work["date"] <= closed_end)]
    for column in ("open", "high", "low", "close", "volume", "amount", "pct_chg"):
        if column not in work.columns:
            work[column] = 0.0 if column != "close" else pd.NA
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work[work["close"].notna() & (work["close"] > 0)]
    if work.empty:
        return None
    work = work.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return work[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]


def _load_quote(code: str, *, loader: Optional[QuoteLoader] = None) -> Any:
    if loader is not None:
        return loader(code)
    from data_provider import DataFetcherManager

    return DataFetcherManager().get_realtime_quote(code, log_final_failure=False)


def _overlay_session_bar(
    df: pd.DataFrame,
    quote: Any,
    code: str,
    session_date: date,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Append (or replace) the live session bar built from the realtime quote.

    Intraday volume only covers the elapsed part of the session, which would
    read as "shrinking volume" to the analyzer. When the provider supplies a
    volume ratio (current pace vs. the 5-day average pace), the session bar
    volume is projected as ``volume_ratio * avg_volume_5d`` so the analyzer's
    volume classification compares like with like.
    """
    price = float(quote.price)
    prev_close = float(df.iloc[-1]["close"])
    open_p = _finite(getattr(quote, "open_price", None)) or _finite(getattr(quote, "pre_close", None)) or prev_close
    high_p = max(_finite(getattr(quote, "high", None)) or price, price)
    low_p = min(_finite(getattr(quote, "low", None)) or price, price)
    raw_volume = _finite(getattr(quote, "volume", None)) or 0.0
    amount = _finite(getattr(quote, "amount", None)) or 0.0
    pct = _finite(getattr(quote, "change_pct", None))
    if pct is None and prev_close > 0:
        pct = (price - prev_close) / prev_close * 100

    projection = None
    volume = raw_volume
    volume_ratio = _finite(getattr(quote, "volume_ratio", None))
    if volume_ratio is not None and volume_ratio > 0 and len(df) >= 5:
        avg_5d = float(df["volume"].iloc[-5:].mean())
        if avg_5d > 0:
            volume = volume_ratio * avg_5d
            projection = "volume_ratio"

    row = {
        "date": session_date,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": price,
        "volume": volume,
        "amount": amount,
        "pct_chg": pct if pct is not None else 0.0,
    }
    work = df[df["date"] < session_date].copy()
    work = pd.concat([work, pd.DataFrame([row])], ignore_index=True)
    return work, projection


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------

def format_buy_point_message(
    *,
    rule: BuyPointAlert,
    trend: TrendAnalysisResult,
    quote: Any,
    stock_name: str,
    phase_context: Optional[Dict[str, Any]] = None,
    language: str = "zh",
) -> str:
    language = normalize_report_language(language)
    code = normalize_stock_code(rule.stock_code) or rule.stock_code
    price = _finite(getattr(quote, "price", None)) or trend.current_price
    change_pct = _finite(getattr(quote, "change_pct", None))
    volume_ratio = _finite(getattr(quote, "volume_ratio", None))
    turnover = _finite(getattr(quote, "turnover_rate", None))
    phase_context = phase_context or {}
    local_time = str(phase_context.get("market_local_time") or "")
    clock = local_time[11:16] if len(local_time) >= 16 else ""
    partial = bool(phase_context.get("is_partial_bar"))
    atr_stop = _finite((trend.quant_factors or {}).get("atr_stop_loss_long"))
    reasons = [r for r in trend.signal_reasons if r][:4]
    risks = [r for r in trend.risk_factors if r][:3]

    if language == "en":
        signal_label = trend.buy_signal.name.replace("_", " ").title()
        lines = [
            f"Buy point | {stock_name} ({code})",
            _join(
                f"Price {price:.2f}" + (f" ({change_pct:+.2f}%)" if change_pct is not None else ""),
                f"Volume ratio {volume_ratio:.2f}" if volume_ratio is not None else None,
                f"Turnover {turnover:.2f}%" if turnover is not None else None,
            ),
            f"System score {int(trend.signal_score)}/100 · Signal {signal_label} · {trend.ma_alignment}",
            f"MA5 {trend.ma5:.2f} / MA10 {trend.ma10:.2f} / MA20 {trend.ma20:.2f} · Bias(MA5) {trend.bias_ma5:+.2f}%",
            f"Volume: {trend.volume_trend}" if trend.volume_trend else None,
            "Reasons:" if reasons else None,
            *[f"- {r}" for r in reasons],
            "Risks:" if risks else None,
            *[f"- {r}" for r in risks],
            _join(
                f"Reference entry {trend.ma5:.2f} (MA5) / {trend.ma10:.2f} (MA10)",
                f"Stop reference {trend.ma20:.2f} (MA20)" + (f" / {atr_stop:.2f} (ATR)" if atr_stop else ""),
            ),
            _join(
                f"Phase {phase_context.get('phase', 'unknown')}" + (f" {clock}" if clock else ""),
                "session bar is intraday and not final" if partial else None,
            ),
            "Rule-engine signal only: no LLM analysis or guardrails applied. Not investment advice.",
        ]
    else:
        signal_label = trend.buy_signal.value
        lines = [
            f"买点信号 | {stock_name}({code})",
            _join(
                f"现价 {price:.2f}" + (f"（{change_pct:+.2f}%）" if change_pct is not None else ""),
                f"量比 {volume_ratio:.2f}" if volume_ratio is not None else None,
                f"换手 {turnover:.2f}%" if turnover is not None else None,
            ),
            f"系统评分 {int(trend.signal_score)}/100 · 信号 {signal_label} · {trend.ma_alignment}",
            f"MA5 {trend.ma5:.2f} / MA10 {trend.ma10:.2f} / MA20 {trend.ma20:.2f} · 乖离率(MA5) {trend.bias_ma5:+.2f}%",
            f"量能：{trend.volume_trend}" if trend.volume_trend else None,
            "买入理由：" if reasons else None,
            *[f"- {r}" for r in reasons],
            "风险因素：" if risks else None,
            *[f"- {r}" for r in risks],
            _join(
                f"参考买点 {trend.ma5:.2f}（MA5）/ {trend.ma10:.2f}（MA10）",
                f"参考止损 {trend.ma20:.2f}（MA20）" + (f" / {atr_stop:.2f}（ATR）" if atr_stop else ""),
            ),
            _join(
                f"阶段 {_phase_label_zh(str(phase_context.get('phase', '')))}" + (f" {clock}" if clock else ""),
                "当日K线为盘中未收盘数据" if partial else None,
            ),
            "提示：本信号由规则引擎生成，未经 AI 分析与护栏校验，不构成投资建议。",
        ]
    return "\n".join(line for line in lines if line)


def _phase_label_zh(phase: str) -> str:
    return {
        "premarket": "盘前",
        "intraday": "盘中",
        "lunch_break": "午间休市",
        "closing_auction": "收盘集合竞价",
        "postmarket": "盘后",
        "non_trading": "非交易日",
    }.get(phase, phase or "未知")


def _join(*parts: Optional[str]) -> Optional[str]:
    kept = [p for p in parts if p]
    return "  ".join(kept) if kept else None


# ---------------------------------------------------------------------------
# Result / helpers
# ---------------------------------------------------------------------------

def _result(
    rule: BuyPointAlert,
    *,
    triggered: bool,
    observed_value: Optional[float],
    message: str,
    record_status: Optional[str] = None,
    data_timestamp: Optional[datetime] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    effective_status = "triggered" if triggered else "not_triggered"
    if record_status == "failed":
        effective_status = "evaluation_error"
    if triggered and record_status is None:
        record_status = "triggered"
    return {
        "rule_id": int(rule.metadata.get("persisted_rule_id", 0) or 0),
        "status": effective_status,
        "record_status": record_status,
        "triggered": triggered,
        "observed_value": observed_value,
        "threshold": buy_point_threshold(rule),
        "data_source": BUY_POINT_DATA_SOURCE,
        "data_timestamp": data_timestamp,
        "reason": message,
        "message": message,
        "diagnostics": json.dumps(diagnostics or {}, ensure_ascii=False, sort_keys=True, default=str),
    }


def _cached(cache: Optional[Dict[Any, Any]], key: Any, producer: Callable[[], Any]) -> Any:
    if cache is None:
        return producer()
    if key not in cache:
        cache[key] = producer()
    return cache[key]


def _config_report_language() -> str:
    try:
        from src.config import get_config

        return str(getattr(get_config(), "report_language", "zh") or "zh")
    except Exception:  # noqa: BLE001 - language is cosmetic; never block evaluation
        return "zh"


def _finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _short(exc: BaseException, limit: int = 160) -> str:
    text = str(exc) or type(exc).__name__
    return text[:limit]


def _int_in_range(value: Any, field_name: str, minimum: int, maximum: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field_name}: {value}") from exc
    if number < minimum or number > maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")
    return number


def _float_in_range(value: Any, field_name: str, minimum: float, maximum: float) -> float:
    number = _finite(value)
    if number is None:
        raise ValueError(f"invalid {field_name}: {value}")
    if number < minimum or number > maximum:
        raise ValueError(f"{field_name} must be between {minimum:g} and {maximum:g}")
    return number


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"invalid {field_name}: {value}")


__all__: Sequence[str] = (
    "BUY_POINT_ALERT_TYPE",
    "BUY_POINT_ALERT_TYPES",
    "BUY_POINT_DATA_SOURCE",
    "BUY_POINT_SIGNAL_VALUES",
    "BuyPointAlert",
    "buy_point_rule_from_parameters",
    "buy_point_threshold",
    "clear_daily_bars_memo",
    "default_buy_point_rule_name",
    "evaluate_buy_point_alert",
    "format_buy_point_message",
    "normalize_buy_point_parameters",
)
