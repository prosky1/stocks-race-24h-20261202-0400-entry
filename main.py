"""stocks-race-24h bot v2: combo strategy (trend + mean-reversion sleeves),
raw agent-fun/bars-replay/v1 protocol. Reads hello/batch/done NDJSON on
stdin, writes one reply per batch on stdout. Deterministic: no clock,
no network, no file writes, no randomness.
"""
import json
import sys

TOTAL_BARS = 1440

import math

SYMBOLS = ["NVDAX", "QQQX", "SPYX", "TSLAX"]
MIN_NOTIONAL = 1_000_000
QTY_SCALE = 8
PRICE_SCALE = 7
QUOTE_SCALE = 6


def unit_cost_price(qty, cost):
    if qty <= 0:
        return None
    return cost * 10 ** (QTY_SCALE + PRICE_SCALE) / (qty * 10**QUOTE_SCALE)


class Base:
    def __init__(self, p):
        self.p = p
        self.closes = {s: [] for s in SYMBOLS}
        self.highs = {s: [] for s in SYMBOLS}
        self.lows = {s: [] for s in SYMBOLS}
        self.cooldown_until = {s: -1 for s in SYMBOLS}
        self.entry_seq = {}
        self.peak_close = {}

    def _ingest(self, ctx):
        for sym in SYMBOLS:
            bar = ctx["bars"].get(sym)
            if bar is not None:
                self.closes[sym].append(float(bar["c"]))
                self.highs[sym].append(float(bar["h"]))
                self.lows[sym].append(float(bar["l"]))

    def _ret(self, sym, n):
        cs = self.closes[sym]
        if len(cs) <= n:
            return None
        return cs[-1] / cs[-1 - n] - 1.0

    def _sma(self, sym, n):
        cs = self.closes[sym]
        if len(cs) < n:
            return None
        return sum(cs[-n:]) / n

    def _stdev(self, sym, n):
        cs = self.closes[sym]
        if len(cs) < n:
            return None
        m = sum(cs[-n:]) / n
        var = sum((x - m) ** 2 for x in cs[-n:]) / n
        return math.sqrt(var)

    def _buy_order(self, ctx, sym, spent):
        p = self.p
        equity = ctx["equity"]
        cash = ctx["cash"] - spent
        if cash < MIN_NOTIONAL:
            return None
        notional = int(equity * p["size_frac"])
        held_val = 0
        pos = ctx["positions"].get(sym)
        if pos and pos[0] > 0:
            bar = ctx["latest"][sym]
            held_val = pos[0] * bar["c"] * 10**QUOTE_SCALE // 10 ** (QTY_SCALE + PRICE_SCALE)
        room = int(equity * 0.49) - held_val
        notional = min(notional, room, cash)
        if notional < MIN_NOTIONAL:
            return None
        return {"side": "buy", "symbol": sym, "amount": notional, "bps": p["max_slip_bps"]}

    def _sell_order(self, ctx, sym):
        pos = ctx["positions"].get(sym)
        if not pos or pos[0] <= 0:
            return None
        return {"side": "sell", "symbol": sym, "amount": pos[0], "bps": self.p["max_slip_bps"]}

    def _track_entries(self, ctx):
        for sym in SYMBOLS:
            pos = ctx["positions"].get(sym)
            held = pos is not None and pos[0] > 0
            if held and sym not in self.entry_seq:
                self.entry_seq[sym] = ctx["seq"]
                self.peak_close[sym] = self.closes[sym][-1] if self.closes[sym] else 0.0
            if held and self.closes[sym]:
                if self.closes[sym][-1] > self.peak_close.get(sym, 0.0):
                    self.peak_close[sym] = self.closes[sym][-1]
            if not held and sym in self.entry_seq:
                del self.entry_seq[sym]
                self.peak_close.pop(sym, None)
                self.cooldown_until[sym] = ctx["seq"] + self.p.get("cooldown", 15)

    def _pnl_frac(self, ctx, sym):
        pos = ctx["positions"].get(sym)
        if not pos or pos[0] <= 0 or not self.closes[sym]:
            return None
        uc = unit_cost_price(pos[0], pos[1])
        if uc is None or uc <= 0:
            return None
        return self.closes[sym][-1] / uc - 1.0

    def _can_enter(self, ctx, sym):
        if ctx["seq"] > ctx["last_seq"] - self.p.get("end_block", 90):
            return False
        if ctx["seq"] <= self.cooldown_until[sym]:
            return False
        held = sum(1 for s in SYMBOLS if ctx["positions"].get(s, (0, 0))[0] > 0)
        if held >= self.p["max_positions"]:
            return False
        return True


class Momentum(Base):
    """Multi-lookback trend: EMA fast>slow cross + ret filters; trailing + hard stop."""

    def __init__(self, p):
        super().__init__(p)
        self.ema_fast = {s: None for s in SYMBOLS}
        self.ema_slow = {s: None for s in SYMBOLS}
        self.prev_gap = {s: None for s in SYMBOLS}

    def _ema_update(self, sym, price, span, cur):
        if cur is None:
            return price
        k = 2.0 / (span + 1)
        return cur + k * (price - cur)

    def decide(self, ctx):
        p = self.p
        self._ingest(ctx)
        self._track_entries(ctx)
        orders = []
        spent = 0
        for sym in SYMBOLS:
            cs = self.closes[sym]
            if not cs:
                continue
            price = cs[-1]
            self.ema_fast[sym] = self._ema_update(sym, price, p["fast"], self.ema_fast[sym])
            self.ema_slow[sym] = self._ema_update(sym, price, p["slow"], self.ema_slow[sym])
        for sym in SYMBOLS:
            cs = self.closes[sym]
            if len(cs) < p["slow"] + 2:
                self.prev_gap[sym] = None
                continue
            gap = self.ema_fast[sym] - self.ema_slow[sym]
            prev = self.prev_gap[sym]
            held = ctx["positions"].get(sym, (0, 0))[0] > 0
            if held:
                pnl = self._pnl_frac(ctx, sym)
                peak = self.peak_close.get(sym, cs[-1])
                trail = cs[-1] / peak - 1.0 if peak > 0 else 0.0
                trail_lim = p["trail_stop"]
                if pnl is not None and pnl >= p.get("tighten_at", 99.0):
                    trail_lim = p.get("trail_tight", trail_lim)
                exit_now = (
                    (prev is not None and prev > 0 and gap <= 0)
                    or trail <= -trail_lim
                    or (pnl is not None and pnl <= -p["hard_stop"])
                    or (ctx["seq"] - self.entry_seq.get(sym, ctx["seq"]) >= p["max_hold"])
                )
                if exit_now:
                    o = self._sell_order(ctx, sym)
                    if o:
                        orders.append(o)
            else:
                if p.get("entry_mode", "cross") == "state":
                    cross_up = gap > 0
                else:
                    cross_up = prev is not None and prev <= 0 and gap > 0
                r_short = self._ret(sym, p["ret_short"])
                r_long = self._ret(sym, p["ret_long"])
                sd = self._stdev(sym, 60)
                vol_ok = sd is not None and cs[-1] > 0 and (sd / cs[-1]) >= p.get("min_vol", 0.0)
                regime_ok = True
                if p.get("regime_n"):
                    sma_r = self._sma(sym, p["regime_n"])
                    regime_ok = sma_r is not None and cs[-1] > sma_r
                if (
                    cross_up
                    and r_short is not None
                    and r_short >= p["ret_short_min"]
                    and r_long is not None
                    and r_long >= p["ret_long_min"]
                    and vol_ok
                    and regime_ok
                    and self._can_enter(ctx, sym)
                ):
                    o = self._buy_order(ctx, sym, spent)
                    if o:
                        orders.append(o)
                        spent += o["amount"]
            self.prev_gap[sym] = gap
        return orders


class MeanRev(Base):
    """Z-score dip buying with RSI confirmation and trend guard."""

    def __init__(self, p):
        super().__init__(p)
        self.rsi_gain = {s: None for s in SYMBOLS}
        self.rsi_loss = {s: None for s in SYMBOLS}
        self.rsi_val = {s: None for s in SYMBOLS}
        self.prev_close = {s: None for s in SYMBOLS}

    def _rsi_update(self, sym, price):
        n = self.p["rsi_n"]
        prev = self.prev_close[sym]
        self.prev_close[sym] = price
        if prev is None:
            return
        ch = price - prev
        gain = ch if ch > 0 else 0.0
        loss = -ch if ch < 0 else 0.0
        if self.rsi_gain[sym] is None:
            self.rsi_gain[sym] = gain
            self.rsi_loss[sym] = loss
        else:
            self.rsi_gain[sym] = (self.rsi_gain[sym] * (n - 1) + gain) / n
            self.rsi_loss[sym] = (self.rsi_loss[sym] * (n - 1) + loss) / n
        g, l = self.rsi_gain[sym], self.rsi_loss[sym]
        self.rsi_val[sym] = 50.0 if (g + l) == 0 else 100.0 * g / (g + l)

    def decide(self, ctx):
        p = self.p
        self._ingest(ctx)
        self._track_entries(ctx)
        for sym in SYMBOLS:
            if self.closes[sym]:
                self._rsi_update(sym, self.closes[sym][-1])
        orders = []
        spent = 0
        for sym in SYMBOLS:
            cs = self.closes[sym]
            n = p["z_n"]
            if len(cs) < max(n, p["trend_n"]) + 1:
                continue
            sma = self._sma(sym, n)
            sd = self._stdev(sym, n)
            if sma is None or sd is None or sd <= 0:
                continue
            z = (cs[-1] - sma) / sd
            rsi = self.rsi_val[sym]
            held = ctx["positions"].get(sym, (0, 0))[0] > 0
            if held:
                pnl = self._pnl_frac(ctx, sym)
                hold = ctx["seq"] - self.entry_seq.get(sym, ctx["seq"])
                exit_now = (
                    z >= p["z_exit"]
                    or (rsi is not None and rsi >= p["rsi_exit"])
                    or cs[-1] >= sma
                    or (pnl is not None and pnl <= -p["hard_stop"])
                    or (pnl is not None and pnl >= p.get("take_profit", 99.0))
                    or hold >= p["max_hold"]
                )
                if exit_now:
                    o = self._sell_order(ctx, sym)
                    if o:
                        orders.append(o)
            else:
                trend_ret = self._ret(sym, p["trend_n"])
                vol_ok = (sd / sma) >= p["min_vol"]
                if (
                    z <= p["z_entry"]
                    and rsi is not None
                    and rsi <= p["rsi_entry"]
                    and trend_ret is not None
                    and trend_ret >= p["trend_min"]
                    and vol_ok
                    and self._can_enter(ctx, sym)
                ):
                    o = self._buy_order(ctx, sym, spent)
                    if o:
                        orders.append(o)
                        spent += o["amount"]
        return orders


class Breakout(Base):
    """Donchian breakout with ATR trailing stop and regime filter."""

    def _atr(self, sym, n):
        cs, hs, ls = self.closes[sym], self.highs[sym], self.lows[sym]
        if len(cs) < n + 1:
            return None
        trs = []
        for i in range(len(cs) - n, len(cs)):
            tr = max(hs[i] - ls[i], abs(hs[i] - cs[i - 1]), abs(ls[i] - cs[i - 1]))
            trs.append(tr)
        return sum(trs) / n

    def decide(self, ctx):
        p = self.p
        self._ingest(ctx)
        self._track_entries(ctx)
        orders = []
        spent = 0
        for sym in SYMBOLS:
            cs, hs, ls = self.closes[sym], self.highs[sym], self.lows[sym]
            need = max(p["chan"], p["regime_n"], p["atr_n"] + 1)
            if len(cs) < need + 1:
                continue
            atr = self._atr(sym, p["atr_n"])
            if atr is None or atr <= 0:
                continue
            held = ctx["positions"].get(sym, (0, 0))[0] > 0
            if held:
                pnl = self._pnl_frac(ctx, sym)
                peak = self.peak_close.get(sym, cs[-1])
                chan_low = min(ls[-p["exit_chan"] :])
                exit_now = (
                    cs[-1] < chan_low
                    or cs[-1] <= peak - p["atr_mult"] * atr
                    or (pnl is not None and pnl <= -p["hard_stop"])
                    or (ctx["seq"] - self.entry_seq.get(sym, ctx["seq"]) >= p["max_hold"])
                )
                if exit_now:
                    o = self._sell_order(ctx, sym)
                    if o:
                        orders.append(o)
            else:
                chan_high = max(hs[-p["chan"] - 1 : -1])
                sma_reg = self._sma(sym, p["regime_n"])
                vol_ok = (atr / cs[-1]) >= p["min_atr_frac"]
                if (
                    cs[-1] > chan_high
                    and sma_reg is not None
                    and cs[-1] > sma_reg
                    and vol_ok
                    and self._can_enter(ctx, sym)
                ):
                    o = self._buy_order(ctx, sym, spent)
                    if o:
                        orders.append(o)
                        spent += o["amount"]
        return orders


class Rotation(Base):
    """Cross-sectional relative strength: hold top-K by trailing return, rebalance periodically."""

    def __init__(self, p):
        super().__init__(p)
        self.next_rebal = None
        self.pending_buys = None

    def decide(self, ctx):
        p = self.p
        self._ingest(ctx)
        self._track_entries(ctx)
        seq = ctx["seq"]
        if self.next_rebal is None:
            self.next_rebal = max(p["lookback"], ctx["start_seq"] + p["lookback"])
        orders = []
        # stop-loss check every bar
        for sym in SYMBOLS:
            if ctx["positions"].get(sym, (0, 0))[0] > 0:
                pnl = self._pnl_frac(ctx, sym)
                peak = self.peak_close.get(sym, 0.0)
                trail = self.closes[sym][-1] / peak - 1.0 if peak > 0 and self.closes[sym] else 0.0
                if (pnl is not None and pnl <= -p["hard_stop"]) or trail <= -p["trail_stop"]:
                    o = self._sell_order(ctx, sym)
                    if o:
                        orders.append(o)
        if orders:
            return orders
        if self.pending_buys is not None:
            buys = self.pending_buys
            self.pending_buys = None
            spent = 0
            for sym in buys:
                if ctx["positions"].get(sym, (0, 0))[0] > 0:
                    continue
                o = self._buy_order(ctx, sym, spent)
                if o:
                    orders.append(o)
                    spent += o["amount"]
            return orders
        if seq < self.next_rebal:
            return []
        self.next_rebal = seq + p["rebal"]
        if seq > ctx["last_seq"] - p.get("end_block", 90):
            return []
        ranked = []
        for sym in SYMBOLS:
            r = self._ret(sym, p["lookback"])
            sd = self._stdev(sym, 60)
            vol_ok = sd is not None and self.closes[sym] and (sd / self.closes[sym][-1]) >= p.get("min_vol", 0.0)
            if r is not None and vol_ok:
                ranked.append((r, sym))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        want = [s for r, s in ranked if r >= p["min_ret"]][: p["top_k"]]
        sells = []
        for sym in SYMBOLS:
            if ctx["positions"].get(sym, (0, 0))[0] > 0 and sym not in want:
                o = self._sell_order(ctx, sym)
                if o:
                    sells.append(o)
        if sells:
            self.pending_buys = want
            return sells
        spent = 0
        for sym in want:
            if ctx["positions"].get(sym, (0, 0))[0] > 0:
                continue
            o = self._buy_order(ctx, sym, spent)
            if o:
                orders.append(o)
                spent += o["amount"]
        return orders


class Combo(Base):
    """Three sleeves sharing one book: trend (state momentum), breakout, mean-reversion.

    One position per symbol, tagged by the sleeve that opened it; exits follow
    the owning sleeve. Trend sleeve takes a partial profit once per position.
    """

    def __init__(self, p):
        super().__init__(p)
        self.ema_fast = {s: None for s in SYMBOLS}
        self.ema_slow = {s: None for s in SYMBOLS}
        self.prev_gap = {s: None for s in SYMBOLS}
        self.rsi_gain = {s: None for s in SYMBOLS}
        self.rsi_loss = {s: None for s in SYMBOLS}
        self.rsi_val = {s: None for s in SYMBOLS}
        self.prev_close = {s: None for s in SYMBOLS}
        self.tag = {}
        self.partial_done = set()
        self.pyramided = set()

    def _ema(self, price, span, cur):
        if cur is None:
            return price
        k = 2.0 / (span + 1)
        return cur + k * (price - cur)

    def _rsi_update(self, sym, price):
        n = 14
        prev = self.prev_close[sym]
        self.prev_close[sym] = price
        if prev is None:
            return
        ch = price - prev
        gain = ch if ch > 0 else 0.0
        loss = -ch if ch < 0 else 0.0
        if self.rsi_gain[sym] is None:
            self.rsi_gain[sym] = gain
            self.rsi_loss[sym] = loss
        else:
            self.rsi_gain[sym] = (self.rsi_gain[sym] * (n - 1) + gain) / n
            self.rsi_loss[sym] = (self.rsi_loss[sym] * (n - 1) + loss) / n
        g, l = self.rsi_gain[sym], self.rsi_loss[sym]
        self.rsi_val[sym] = 50.0 if (g + l) == 0 else 100.0 * g / (g + l)

    def _atr(self, sym, n):
        cs, hs, ls = self.closes[sym], self.highs[sym], self.lows[sym]
        if len(cs) < n + 1:
            return None
        total = 0.0
        for i in range(len(cs) - n, len(cs)):
            total += max(hs[i] - ls[i], abs(hs[i] - cs[i - 1]), abs(ls[i] - cs[i - 1]))
        return total / n

    def _buy(self, ctx, sym, spent, frac):
        equity = ctx["equity"]
        cash = ctx["cash"] - spent
        if cash < MIN_NOTIONAL:
            return None
        held_val = 0
        pos = ctx["positions"].get(sym)
        if pos and pos[0] > 0:
            bar = ctx["latest"][sym]
            held_val = pos[0] * bar["c"] * 10**QUOTE_SCALE // 10 ** (QTY_SCALE + PRICE_SCALE)
        room = int(equity * 0.49) - held_val
        notional = min(int(equity * frac), room, cash)
        if notional < MIN_NOTIONAL:
            return None
        return {"side": "buy", "symbol": sym, "amount": notional, "bps": self.p["max_slip_bps"]}

    def decide(self, ctx):
        p = self.p
        self._ingest(ctx)
        # drop tags for closed positions
        for sym in list(self.tag):
            if ctx["positions"].get(sym, (0, 0))[0] <= 0:
                del self.tag[sym]
                self.partial_done.discard(sym)
                self.pyramided.discard(sym)
                self.cooldown_until[sym] = ctx["seq"] + p["cooldown"]
        self._track_entries(ctx)
        for sym in SYMBOLS:
            if self.closes[sym]:
                price = self.closes[sym][-1]
                self.ema_fast[sym] = self._ema(price, p["t_fast"], self.ema_fast[sym])
                self.ema_slow[sym] = self._ema(price, p["t_slow"], self.ema_slow[sym])
                self._rsi_update(sym, price)
        orders = []
        # --- exits ---
        for sym in SYMBOLS:
            pos = ctx["positions"].get(sym)
            if not pos or pos[0] <= 0:
                continue
            cs = self.closes[sym]
            if not cs:
                continue
            tag = self.tag.get(sym, "trend")
            pnl = self._pnl_frac(ctx, sym)
            peak = self.peak_close.get(sym, cs[-1])
            trail = cs[-1] / peak - 1.0 if peak > 0 else 0.0
            hold = ctx["seq"] - self.entry_seq.get(sym, ctx["seq"])
            exit_now = False
            partial_now = False
            if tag == "trend":
                gap = self.ema_fast[sym] - self.ema_slow[sym]
                prev = self.prev_gap[sym]
                trail_lim = p["t_trail"]
                if pnl is not None and pnl >= p["t_tighten_at"]:
                    trail_lim = p["t_trail_tight"]
                if (
                    pnl is not None
                    and pnl >= p["t_partial_at"]
                    and sym not in self.partial_done
                    and pos[0] >= 2
                ):
                    partial_now = True
                cross_down = prev is not None and prev > 0 and gap <= 0
                exit_now = (
                    (cross_down and p.get("t_cross_exit", True))
                    or trail <= -trail_lim
                    or (pnl is not None and pnl <= -p["t_hard_stop"])
                    or hold >= p["t_max_hold"]
                )
            elif tag == "breakout":
                atr = self._atr(sym, 14)
                exit_now = (
                    (atr is not None and cs[-1] <= peak - p["b_atr_mult"] * atr)
                    or (pnl is not None and pnl <= -p["b_hard_stop"])
                    or hold >= p["b_max_hold"]
                )
            else:  # meanrev
                sma = self._sma(sym, p["m_z_n"])
                sd = self._stdev(sym, p["m_z_n"])
                z = (cs[-1] - sma) / sd if (sma is not None and sd) else None
                rsi = self.rsi_val[sym]
                soft_exit = (
                    (z is not None and z >= p["m_z_exit"])
                    or (rsi is not None and rsi >= p["m_rsi_exit"])
                    or (sma is not None and cs[-1] >= sma)
                )
                # v2: a soft (reversion-complete) exit only fires once the
                # position is at least m_exit_min_pnl above water, so a
                # flat reversion does not bleed the round-trip cost;
                # hard stop, take-profit and max hold always fire.
                if soft_exit and pnl is not None and pnl < p.get("m_exit_min_pnl", -99.0):
                    soft_exit = False
                exit_now = (
                    soft_exit
                    or (pnl is not None and pnl >= p.get("m_take_profit", 99.0))
                    or (pnl is not None and pnl <= -p["m_hard_stop"])
                    or hold >= p["m_max_hold"]
                )
            if exit_now:
                o = self._sell_order(ctx, sym)
                if o:
                    orders.append(o)
            elif partial_now:
                half = pos[0] // 2
                if half > 0:
                    orders.append(
                        {"side": "sell", "symbol": sym, "amount": half, "bps": p["max_slip_bps"]}
                    )
                    self.partial_done.add(sym)
            elif (
                tag == "trend"
                and pnl is not None
                and pnl >= p.get("t_pyramid_at", 99.0)
                and sym not in self.pyramided
                and ctx["seq"] <= ctx["last_seq"] - p["end_block"]
            ):
                gap = self.ema_fast[sym] - self.ema_slow[sym]
                if gap > 0:
                    o = self._buy(ctx, sym, 0, p.get("t_pyramid_size", 0.0))
                    if o:
                        orders.append(o)
                        self.pyramided.add(sym)
        # --- entries ---
        spent = 0
        held = sum(1 for s in SYMBOLS if ctx["positions"].get(s, (0, 0))[0] > 0)
        sold_syms = {o["symbol"] for o in orders if o["side"] == "sell"}
        for sym in SYMBOLS:
            cs = self.closes[sym]
            if len(cs) < 241:
                self.prev_gap[sym] = (
                    self.ema_fast[sym] - self.ema_slow[sym]
                    if self.ema_fast[sym] is not None and self.ema_slow[sym] is not None
                    else None
                )
                continue
            gap = self.ema_fast[sym] - self.ema_slow[sym]
            if (
                ctx["positions"].get(sym, (0, 0))[0] <= 0
                and sym not in sold_syms
                and held < p["max_positions"]
                and ctx["seq"] <= ctx["last_seq"] - p["end_block"]
                and ctx["seq"] > self.cooldown_until[sym]
            ):
                sd60 = self._stdev(sym, 60)
                vol_frac = (sd60 / cs[-1]) if (sd60 is not None and cs[-1] > 0) else 0.0
                r120 = self._ret(sym, 120)
                r240 = self._ret(sym, 240)
                sma240 = self._sma(sym, 240)
                o = None
                tag = None
                # trend sleeve
                if (
                    gap > 0
                    and r120 is not None
                    and r120 >= p["t_ret120_min"]
                    and r240 is not None
                    and r240 >= p["t_ret240_min"]
                    and vol_frac >= p["t_min_vol"]
                    and (not p.get("t_regime") or (sma240 is not None and cs[-1] > sma240))
                ):
                    o = self._buy(ctx, sym, spent, p["t_size"])
                    tag = "trend"
                # breakout sleeve
                if o is None:
                    atr = self._atr(sym, 14)
                    chan_high = max(self.highs[sym][-p["b_chan"] - 1 : -1])
                    if (
                        cs[-1] > chan_high
                        and atr is not None
                        and (atr / cs[-1]) >= p["b_min_atr_frac"]
                        and sma240 is not None
                        and cs[-1] > sma240
                    ):
                        o = self._buy(ctx, sym, spent, p["b_size"])
                        tag = "breakout"
                # mean-reversion sleeve
                if o is None:
                    sma = self._sma(sym, p["m_z_n"])
                    sd = self._stdev(sym, p["m_z_n"])
                    rsi = self.rsi_val[sym]
                    if sma is not None and sd:
                        z = (cs[-1] - sma) / sd
                        if (
                            z <= p["m_z_entry"]
                            and rsi is not None
                            and rsi <= p["m_rsi_entry"]
                            and r240 is not None
                            and r240 >= p["m_trend_min"]
                            and vol_frac >= p["m_min_vol"]
                        ):
                            o = self._buy(ctx, sym, spent, p["m_size"])
                            tag = "meanrev"
                if o is not None:
                    orders.append(o)
                    spent += o["amount"]
                    self.tag[sym] = tag
                    held += 1
            self.prev_gap[sym] = gap
        return orders


DEFAULTS = {
    "momentum": {
        "fast": 12,
        "slow": 48,
        "ret_short": 30,
        "ret_short_min": 0.0015,
        "ret_long": 240,
        "ret_long_min": 0.0,
        "trail_stop": 0.008,
        "hard_stop": 0.006,
        "max_hold": 360,
        "size_frac": 0.30,
        "max_positions": 2,
        "cooldown": 15,
        "end_block": 90,
        "max_slip_bps": 60,
    },
    "meanrev": {
        "z_n": 60,
        "z_entry": -1.8,
        "z_exit": -0.2,
        "rsi_n": 14,
        "rsi_entry": 38.0,
        "rsi_exit": 55.0,
        "trend_n": 240,
        "trend_min": -0.01,
        "min_vol": 0.0015,
        "hard_stop": 0.007,
        "max_hold": 180,
        "size_frac": 0.25,
        "max_positions": 2,
        "cooldown": 15,
        "end_block": 90,
        "max_slip_bps": 60,
    },
    "breakout": {
        "chan": 90,
        "exit_chan": 30,
        "atr_n": 14,
        "atr_mult": 2.0,
        "min_atr_frac": 0.0006,
        "regime_n": 240,
        "hard_stop": 0.008,
        "max_hold": 480,
        "size_frac": 0.30,
        "max_positions": 2,
        "cooldown": 15,
        "end_block": 90,
        "max_slip_bps": 60,
    },
}

CLASSES = {
    "momentum": Momentum,
    "meanrev": MeanRev,
    "breakout": Breakout,
    "rotation": Rotation,
    "combo": Combo,
}

DEFAULTS["combo"] = {
    "t_fast": 20,
    "t_slow": 80,
    "t_ret120_min": 0.005,
    "t_ret240_min": 0.005,
    "t_min_vol": 0.002,
    "t_regime": True,
    "t_trail": 0.015,
    "t_tighten_at": 0.015,
    "t_trail_tight": 0.006,
    "t_partial_at": 0.015,
    "t_hard_stop": 0.01,
    "t_max_hold": 720,
    "t_size": 0.40,
    "b_chan": 240,
    "b_atr_mult": 4.0,
    "b_min_atr_frac": 0.0008,
    "b_hard_stop": 0.008,
    "b_max_hold": 480,
    "b_size": 0.30,
    "m_z_n": 60,
    "m_z_entry": -2.1,
    "m_z_exit": -0.2,
    "m_rsi_entry": 38.0,
    "m_rsi_exit": 55.0,
    "m_trend_min": -0.01,
    "m_min_vol": 0.0025,
    "m_hard_stop": 0.007,
    "m_max_hold": 180,
    "m_size": 0.25,
    "max_positions": 3,
    "cooldown": 15,
    "end_block": 90,
    "max_slip_bps": 60,
}

DEFAULTS["rotation"] = {
    "lookback": 240,
    "rebal": 60,
    "top_k": 2,
    "min_ret": 0.0,
    "min_vol": 0.0,
    "hard_stop": 0.01,
    "trail_stop": 0.015,
    "size_frac": 0.40,
    "max_positions": 2,
    "cooldown": 0,
    "end_block": 90,
    "max_slip_bps": 60,
}

STRATEGY_CLS = Combo
PARAMS = {'b_atr_mult': 4.0, 'b_chan': 100000, 'b_hard_stop': 0.008, 'b_max_hold': 480, 'b_min_atr_frac': 0.0008, 'b_size': 0.3, 'cooldown': 5, 'end_block': 90, 'm_hard_stop': 0.007, 'm_max_hold': 120, 'm_min_vol': 0.0025, 'm_rsi_entry': 38.0, 'm_rsi_exit': 55.0, 'm_size': 0.35, 'm_trend_min': -0.02, 'm_z_entry': -1.8, 'm_z_exit': -0.2, 'm_z_n': 60, 'max_positions': 3, 'max_slip_bps': 60, 't_cross_exit': False, 't_fast': 20, 't_hard_stop': 0.01, 't_max_hold': 480, 't_min_vol': 0.002, 't_partial_at': 0.02, 't_pyramid_at': 0.008, 't_pyramid_size': 0.2, 't_regime': False, 't_ret120_min': 0.005, 't_ret240_min': 0.0, 't_size': 0.45, 't_slow': 80, 't_tighten_at': 99.0, 't_trail': 0.008, 't_trail_tight': 0.006, 'm_exit_min_pnl': 0.002}


def _run(strategy_cls, params):
    strat = strategy_cls(params)
    latest = {}
    counter = [0]
    inp = sys.stdin.buffer
    out = sys.stdout
    while True:
        raw = inp.readline()
        if not raw:
            break
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            continue
        if kind == "done":
            break
        if kind != "batch":
            continue
        bars = {}
        for b in msg["bars"]:
            bar = {
                "symbol": b["symbol"],
                "t": b["t"],
                "o": int(b["o"]),
                "h": int(b["h"]),
                "l": int(b["l"]),
                "c": int(b["c"]),
                "o_depth": [int(x) for x in b["o_depth"]],
                "c_depth": [int(x) for x in b["c_depth"]],
            }
            bars[b["symbol"]] = bar
            latest[b["symbol"]] = bar
        acct = msg["account"]
        positions = {}
        for p in acct["positions"]:
            positions[p["symbol"]] = (int(p["qty"]), int(p["cost_quote_units"]))
        ctx = {
            "seq": msg["seq"],
            "t": msg["t"],
            "bars": bars,
            "fills": msg["fills"],
            "cash": int(acct["cash_quote_units"]),
            "equity": int(acct["equity_quote_units"]),
            "positions": positions,
            "latest": dict(latest),
            "last_seq": TOTAL_BARS - 1,
            "start_seq": 0,
        }
        orders = strat.decide(ctx) or []
        wire = []
        for o in orders[:16]:
            counter[0] += 1
            cid = "o%d" % counter[0]
            if o["side"] == "buy":
                wire.append(
                    {
                        "side": "buy",
                        "client_id": cid,
                        "symbol": o["symbol"],
                        "notional_quote_units": str(int(o["amount"])),
                        "max_slippage_bps": int(o["bps"]),
                    }
                )
            else:
                wire.append(
                    {
                        "side": "sell",
                        "client_id": cid,
                        "symbol": o["symbol"],
                        "qty": str(int(o["amount"])),
                        "max_slippage_bps": int(o["bps"]),
                    }
                )
        out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": wire}, separators=(",", ":")) + "\n")
        out.flush()


if __name__ == "__main__":
    _run(STRATEGY_CLS, PARAMS)
