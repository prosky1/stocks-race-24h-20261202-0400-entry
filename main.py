"""stocks-race-24h combo bot (reviser rewrite).

Raw NDJSON protocol agent-fun/bars-replay/v1 on stdin/stdout:
read the hello line once, answer every batch with one reply that
echoes the batch seq, stop on done. Each batch carries one bar per
symbol (a symbol may be absent for a minute), the fills of the orders
sent on the previous batch, and the account. Orders decided on a
batch fill at the open of the next bar.

Strategy: two long-only sleeves sharing one book (max 3 positions,
one per symbol). The trend sleeve (EMA20/EMA80 + 120-bar return +
volatility floor, 45% size, one pyramid, one partial take-profit,
trailing/hard/time exits) has entry priority over the mean-reversion
sleeve (z-score of the 60-bar window + Wilder RSI14, 25% size).
Every indicator is causal: it uses only bars up to the current bar.
Deterministic, standard library only, no file writes, no network,
no wall clock, no randomness.
"""

import json
import math
import sys

TOTAL_BARS = 1440
END_BLOCK_BARS = 90
COOLDOWN_BARS = 5
MAX_POSITIONS = 3
MAX_ORDERS_PER_REPLY = 16
MAX_SLIPPAGE_BPS = 60
MIN_NOTIONAL = 1000000  # 1 USDC in quote units (quote scale 6)
POSITION_CAP_BPS = 4900  # a buy may take a position to at most 49% of equity

TREND_FAST = 20
TREND_SLOW = 80
TREND_RET_N = 120
TREND_RET_MIN = 0.005
TREND_MIN_VOL = 0.002
TREND_SIZE_BPS = 4500
TREND_PYRAMID_AT = 0.008
TREND_PYRAMID_BPS = 2000
TREND_PARTIAL_AT = 0.02
TREND_TRAIL = 0.012
TREND_HARD_STOP = 0.01
TREND_MAX_HOLD = 720

MR_WINDOW = 60
MR_Z_ENTRY = -1.8
MR_Z_EXIT = -0.2
MR_RSI_PERIOD = 14
MR_RSI_ENTRY = 38.0
MR_RSI_EXIT = 55.0
MR_TREND_N = 240
MR_TREND_MIN = -0.01
MR_MIN_VOL = 0.002
MR_SIZE_BPS = 2500
MR_HARD_STOP = 0.007
MR_MAX_HOLD = 180

SYMBOL_ORDER = ("NVDAX", "QQQX", "SPYX", "TSLAX")
SLEEVE_TREND = "trend"
SLEEVE_MR = "mr"


def window_mean(values):
    return sum(values) / len(values)


def window_stdev(values):
    """Population standard deviation of a non-empty list."""
    mean = window_mean(values)
    return math.sqrt(sum((v - mean) * (v - mean) for v in values) / len(values))


def trailing_return(closes, span):
    """close / closes[-span] - 1, or None while history is short."""
    if len(closes) < span:
        return None
    past = closes[-span]
    if past == 0.0:
        return None
    return closes[-1] / past - 1.0


class SymbolState:
    """Per-symbol causal indicator state plus open-position bookkeeping."""

    def __init__(self, symbol, price_scale, qty_scale):
        self.symbol = symbol
        self.price_scale = price_scale
        self.qty_scale = qty_scale
        self.closes = []  # float USDC closes, one per bar seen
        self.last_close_int = None
        self.has_bar = False
        # EMA state (seeded with the first close)
        self.ema_fast = None
        self.ema_slow = None
        # Wilder RSI state
        self.prev_close = None
        self.rsi_changes = 0
        self.rsi_gain_sum = 0.0
        self.rsi_loss_sum = 0.0
        self.avg_gain = None
        self.avg_loss = None
        # position meta (None while flat)
        self.sleeve = None
        self.entry_seq = None
        self.peak_close_int = None
        self.pyramided = False
        self.partialed = False
        self.last_close_seq = None  # seq where the last position closed

    def on_bar(self, close_int):
        close = close_int / (10 ** self.price_scale)
        self.closes.append(close)
        self.last_close_int = close_int
        self.has_bar = True
        # EMA update, current bar included
        if self.ema_fast is None:
            self.ema_fast = close
            self.ema_slow = close
        else:
            kf = 2.0 / (TREND_FAST + 1)
            ks = 2.0 / (TREND_SLOW + 1)
            self.ema_fast = kf * close + (1.0 - kf) * self.ema_fast
            self.ema_slow = ks * close + (1.0 - ks) * self.ema_slow
        # Wilder RSI update
        if self.prev_close is not None:
            change = close - self.prev_close
            gain = change if change > 0.0 else 0.0
            loss = -change if change < 0.0 else 0.0
            self.rsi_changes += 1
            if self.avg_gain is None:
                self.rsi_gain_sum += gain
                self.rsi_loss_sum += loss
                if self.rsi_changes == MR_RSI_PERIOD:
                    self.avg_gain = self.rsi_gain_sum / MR_RSI_PERIOD
                    self.avg_loss = self.rsi_loss_sum / MR_RSI_PERIOD
            else:
                n = MR_RSI_PERIOD
                self.avg_gain = (self.avg_gain * (n - 1) + gain) / n
                self.avg_loss = (self.avg_loss * (n - 1) + loss) / n
        self.prev_close = close
        # trailing peak follows the close while a position is open
        if self.sleeve is not None and self.peak_close_int is not None:
            if close_int > self.peak_close_int:
                self.peak_close_int = close_int

    def rsi(self):
        if self.avg_gain is None or self.avg_loss is None:
            return None
        total = self.avg_gain + self.avg_loss
        if total == 0.0:
            return 50.0
        return 100.0 * self.avg_gain / total

    def window_stats(self):
        """(sma, stdev) over the last MR_WINDOW closes, or (None, None)."""
        if len(self.closes) < MR_WINDOW:
            return None, None
        window = self.closes[-MR_WINDOW:]
        return window_mean(window), window_stdev(window)

    def vol_ratio(self, stdev):
        if stdev is None or not self.closes or self.closes[-1] == 0.0:
            return None
        return stdev / self.closes[-1]

    def open_position(self, sleeve, seq):
        self.sleeve = sleeve
        self.entry_seq = seq
        self.peak_close_int = self.last_close_int
        self.pyramided = False
        self.partialed = False

    def close_position(self, seq):
        self.sleeve = None
        self.entry_seq = None
        self.peak_close_int = None
        self.pyramided = False
        self.partialed = False
        self.last_close_seq = seq

    def in_cooldown(self, seq):
        if self.last_close_seq is None:
            return False
        return seq - self.last_close_seq <= COOLDOWN_BARS


class ComboBot:
    def __init__(self, hello):
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.states = {}
        hello_symbols = []
        for item in hello["symbols"]:
            sym = item["symbol"]
            hello_symbols.append(sym)
            self.states[sym] = SymbolState(
                sym, int(item["price_scale"]), int(item["qty_scale"])
            )
        ordered = [s for s in SYMBOL_ORDER if s in self.states]
        ordered.extend(s for s in hello_symbols if s not in ordered)
        self.order = ordered
        self.order_counter = 0
        self.pending = {}  # client_id -> (symbol, kind, sleeve)
        self.pending_entry_sleeve = {}  # symbol -> sleeve of an unfilled entry buy

    # ----- account helpers -------------------------------------------------
    def position_value(self, state, qty):
        """Position value in quote units at the latest close."""
        if qty <= 0 or state.last_close_int is None:
            return 0
        divisor = 10 ** (state.qty_scale + state.price_scale - self.quote_scale)
        return qty * state.last_close_int // divisor

    def position_pnl(self, state, qty, cost):
        """Return vs average cost price, at the latest close (float)."""
        if qty <= 0 or cost <= 0 or state.last_close_int is None:
            return None
        avg_price_int = cost * (10 ** (state.qty_scale + state.price_scale)) / (
            qty * (10 ** self.quote_scale)
        )
        if avg_price_int == 0.0:
            return None
        return state.last_close_int / avg_price_int - 1.0

    def buy_notional(self, equity, cash_left, size_bps, state, held_qty):
        cap_room = equity * POSITION_CAP_BPS // 10000 - self.position_value(
            state, held_qty
        )
        wanted = equity * size_bps // 10000
        notional = min(wanted, cap_room, cash_left)
        if notional < MIN_NOTIONAL:
            return None
        return notional

    # ----- per-batch decision ----------------------------------------------
    def decide(self, batch):
        # Input guards: a malformed bar or account field must never crash
        # the bot (a crash fails the whole run). Bad bars are skipped,
        # missing account numbers default to zero, and a symbol with no
        # bar in this batch simply takes no decision this bar.
        try:
            seq = int(batch.get("seq", 0))
        except (TypeError, ValueError):
            seq = 0
        for state in self.states.values():
            state.has_bar = False
        bars = batch.get("bars", [])
        if isinstance(bars, list):
            for bar in bars:
                if not isinstance(bar, dict):
                    continue
                state = self.states.get(bar.get("symbol"))
                if state is None:
                    continue
                try:
                    close_int = int(bar["c"])
                except (KeyError, TypeError, ValueError):
                    continue
                if close_int <= 0:
                    continue
                state.on_bar(close_int)

        account = batch.get("account", {})
        if not isinstance(account, dict):
            account = {}
        try:
            cash = int(account.get("cash_quote_units", 0))
        except (TypeError, ValueError):
            cash = 0
        try:
            equity = int(account.get("equity_quote_units", 0))
        except (TypeError, ValueError):
            equity = 0
        held = {}
        positions = account.get("positions", [])
        if isinstance(positions, list):
            for pos in positions:
                if not isinstance(pos, dict):
                    continue
                try:
                    qty = int(pos["qty"])
                    cost = int(pos["cost_quote_units"])
                except (KeyError, TypeError, ValueError):
                    continue
                if qty > 0 and pos.get("symbol") in self.states:
                    held[pos["symbol"]] = (qty, cost)

        # confirm last reply's orders from this batch's fills
        fills = batch.get("fills", [])
        if not isinstance(fills, list):
            fills = []
        for fill in fills:
            if not isinstance(fill, dict):
                continue
            info = self.pending.pop(fill.get("client_id"), None)
            if info is None:
                continue
            sym, kind, _sleeve = info
            state = self.states.get(sym)
            if state is None:
                continue
            if fill.get("status") == "filled":
                if kind == "pyramid":
                    state.pyramided = True
                elif kind == "partial":
                    state.partialed = True
            else:
                if kind == "entry":
                    self.pending_entry_sleeve.pop(sym, None)

        # sync position meta with the account
        for sym in self.order:
            state = self.states[sym]
            if sym in held and state.sleeve is None:
                sleeve = self.pending_entry_sleeve.pop(sym, SLEEVE_TREND)
                state.open_position(sleeve, seq)
            elif sym not in held and state.sleeve is not None:
                state.close_position(seq)

        sells = []  # (symbol, qty, kind)
        sold_symbols = set()
        pyramid_buys = []  # (symbol, size_bps)

        # exits and partials first, in symbol order
        for sym in self.order:
            if sym not in held:
                continue
            state = self.states[sym]
            if not state.has_bar:
                continue
            qty, cost = held[sym]
            pnl = self.position_pnl(state, qty, cost)
            hold = seq - state.entry_seq if state.entry_seq is not None else 0
            close = state.closes[-1]
            sma, stdev = state.window_stats()
            full_exit = False
            if state.sleeve == SLEEVE_TREND:
                if (
                    state.peak_close_int is not None
                    and state.last_close_int <= state.peak_close_int * (1.0 - TREND_TRAIL)
                ):
                    full_exit = True
                elif pnl is not None and pnl <= -TREND_HARD_STOP:
                    full_exit = True
                elif hold >= TREND_MAX_HOLD:
                    full_exit = True
            else:  # mean-reversion sleeve owns the exit
                rsi = state.rsi()
                if stdev is not None and stdev > 0.0 and sma is not None:
                    if (close - sma) / stdev >= MR_Z_EXIT:
                        full_exit = True
                if not full_exit and rsi is not None and rsi >= MR_RSI_EXIT:
                    full_exit = True
                if not full_exit and sma is not None and close >= sma:
                    full_exit = True
                if not full_exit and pnl is not None and pnl <= -MR_HARD_STOP:
                    full_exit = True
                if not full_exit and hold >= MR_MAX_HOLD:
                    full_exit = True
            if full_exit:
                sells.append((sym, qty, "exit"))
                sold_symbols.add(sym)
                continue
            if state.sleeve == SLEEVE_TREND and pnl is not None:
                if not state.partialed and pnl >= TREND_PARTIAL_AT:
                    half = qty // 2
                    if half > 0:
                        sells.append((sym, half, "partial"))
                        sold_symbols.add(sym)
                        continue
                if (
                    not state.pyramided
                    and pnl >= TREND_PYRAMID_AT
                    and state.ema_fast is not None
                    and state.ema_slow is not None
                    and state.ema_fast > state.ema_slow
                ):
                    pyramid_buys.append(sym)

        buys = []  # (symbol, notional, kind, sleeve)
        cash_left = cash
        entries_blocked = seq > TOTAL_BARS - 1 - END_BLOCK_BARS
        full_exits = sum(1 for _sym, _qty, kind in sells if kind == "exit")
        open_after_sells = len(held) - full_exits

        def try_buy(sym, size_bps, kind, sleeve):
            nonlocal cash_left
            state = self.states[sym]
            held_qty = held[sym][0] if sym in held else 0
            notional = self.buy_notional(equity, cash_left, size_bps, state, held_qty)
            if notional is None:
                return False
            buys.append((sym, notional, kind, sleeve))
            cash_left -= notional
            return True

        # pyramids on trend positions
        if not entries_blocked:
            for sym in pyramid_buys:
                if sym in sold_symbols:
                    continue
                try_buy(sym, TREND_PYRAMID_BPS, "pyramid", SLEEVE_TREND)

        # new entries: trend sleeve first, then mean-reversion
        def entry_room():
            return open_after_sells + sum(1 for b in buys if b[2] == "entry")

        if not entries_blocked:
            for sym in self.order:
                if sym in held or sym in sold_symbols:
                    continue
                if entry_room() >= MAX_POSITIONS:
                    break
                state = self.states[sym]
                if not state.has_bar or state.in_cooldown(seq):
                    continue
                if state.ema_fast is None or state.ema_slow is None:
                    continue
                if not state.ema_fast > state.ema_slow:
                    continue
                ret = trailing_return(state.closes, TREND_RET_N)
                if ret is None or ret < TREND_RET_MIN:
                    continue
                ret240 = trailing_return(state.closes, MR_TREND_N)
                if ret240 is None or ret240 < 0.0:
                    continue
                _sma, stdev = state.window_stats()
                vol = state.vol_ratio(stdev)
                if vol is None or vol < TREND_MIN_VOL:
                    continue
                if try_buy(sym, TREND_SIZE_BPS, "entry", SLEEVE_TREND):
                    self.pending_entry_sleeve[sym] = SLEEVE_TREND
            for sym in self.order:
                if sym in held or sym in sold_symbols:
                    continue
                if any(b[0] == sym for b in buys):
                    continue
                if entry_room() >= MAX_POSITIONS:
                    break
                state = self.states[sym]
                if not state.has_bar or state.in_cooldown(seq):
                    continue
                sma, stdev = state.window_stats()
                if sma is None or stdev is None or stdev <= 0.0:
                    continue
                close = state.closes[-1]
                if (close - sma) / stdev > MR_Z_ENTRY:
                    continue
                rsi = state.rsi()
                if rsi is None or rsi > MR_RSI_ENTRY:
                    continue
                ret = trailing_return(state.closes, MR_TREND_N)
                if ret is None or ret < MR_TREND_MIN:
                    continue
                vol = state.vol_ratio(stdev)
                if vol is None or vol < MR_MIN_VOL:
                    continue
                if try_buy(sym, MR_SIZE_BPS, "entry", SLEEVE_MR):
                    self.pending_entry_sleeve[sym] = SLEEVE_MR

        # reply: sells first, then buys, each in symbol order. The
        # 16-order cap is applied to the spec list BEFORE client ids
        # are assigned, so a capped order never consumes an id or
        # leaves a stale pending entry behind.
        rank = {sym: i for i, sym in enumerate(self.order)}
        sells.sort(key=lambda item: rank[item[0]])
        buys.sort(key=lambda item: rank[item[0]])
        specs = []
        for sym, qty, kind in sells:
            if qty > 0:
                specs.append(("sell", sym, qty, kind, None))
        for sym, notional, kind, sleeve in buys:
            if notional >= MIN_NOTIONAL:
                specs.append(("buy", sym, notional, kind, sleeve))
        orders = []
        for side, sym, amount, kind, sleeve in specs[:MAX_ORDERS_PER_REPLY]:
            self.order_counter += 1
            client_id = "o%d" % self.order_counter
            if side == "sell":
                orders.append(
                    {
                        "side": "sell",
                        "client_id": client_id,
                        "symbol": sym,
                        "qty": str(amount),
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    }
                )
            else:
                orders.append(
                    {
                        "side": "buy",
                        "client_id": client_id,
                        "symbol": sym,
                        "notional_quote_units": str(amount),
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    }
                )
            self.pending[client_id] = (sym, kind, sleeve)
        return {"type": "reply", "seq": seq, "orders": orders}


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue  # a malformed line must not kill the bot
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "hello":
            try:
                bot = ComboBot(msg)
            except (KeyError, TypeError, ValueError):
                bot = None
        elif kind == "batch":
            if bot is None:
                continue
            try:
                reply = bot.decide(msg)
            except Exception:
                # Last-resort guard: still answer the batch (one reply
                # per batch is a hard protocol rule) with no orders.
                try:
                    seq = int(msg.get("seq", 0))
                except (TypeError, ValueError):
                    seq = 0
                reply = {"type": "reply", "seq": seq, "orders": []}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
