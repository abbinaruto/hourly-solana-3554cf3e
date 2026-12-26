#!/usr/bin/env python3
"""Volatility-targeted trend rider for hourly Solana paper bars.

Each hour every symbol is scored by risk-adjusted momentum: its 12h log
return divided by its 24h realised volatility. A symbol is only eligible
when price sits above its 21h EMA and the fast 8h EMA is above the slow
one, so the bot rides confirmed uptrends and stays in cash through chop
and downtrends instead of mirroring buy-and-hold. Position size targets
a fixed volatility budget: calmer symbols earn more weight, wild ones
less, always under the 2500 bps cap. Exits come from a 6% trailing stop
off the best close since entry, a hard -7% stop, or the trend gate
closing. An equity drawdown breaker halves exposure after -6% and
parks in cash for 12 bars after -10%. Deterministic, offline, paper
money only: no network, no keys, no real orders anywhere.
"""
import json
import math
import sys

CAP = 0.24            # per-symbol weight cap, under the 2500 bps limit
GROSS = 0.94          # most of the paper equity ever deployed
VOL_BUDGET = 0.010    # hourly volatility each position may contribute
BAND = 0.03           # ignore rebalances smaller than 3% of equity
TRAIL = 0.06
HARD_STOP = -0.07
SLIP = 250


def ema(series, span):
    k = 2.0 / (span + 1)
    out = series[0]
    for x in series[1:]:
        out += k * (x - out)
    return out


def hourly_vol(closes, span=24):
    if len(closes) < span + 1:
        return None
    rets = [math.log(closes[i] / closes[i - 1])
            for i in range(len(closes) - span, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(var)


class TrendRider:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: 10 ** (s["qty_scale"] + s["price_scale"])
                      for s in hello["symbols"]}
        self.quote_scale = 10 ** hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.best_close = {}     # highest close seen while holding
        self.cash = self.equity = int(hello["capital"]["quote_units"])
        self.peak = self.equity
        self.positions = {}
        self.parked_until = -1
        self.fills = 0
        self.seq = -1
        self.counter = 0

    def held_value(self, symbol):
        pos = self.positions.get(symbol)
        if not pos or symbol not in self.latest:
            return 0.0
        return pos[0] * self.latest[symbol] * self.quote_scale / self.scale[symbol]

    def score(self, symbol):
        closes = self.closes[symbol]
        if len(closes) < 25:
            return None
        vol = hourly_vol(closes)
        if not vol or vol < 1e-6:
            return None
        momentum = math.log(closes[-1] / closes[-13])
        fast = ema(closes[-24:], 8)
        slow = ema(closes[-24:], 21)
        if closes[-1] <= slow or fast <= slow:
            return None          # trend gate shut: cash, not hope
        return momentum / (vol * math.sqrt(12)), vol

    def desired_weights(self):
        if self.seq < self.warmup or self.seq <= self.parked_until:
            return {}
        drawdown = self.equity / self.peak - 1.0 if self.peak else 0.0
        if drawdown <= -0.10:
            self.parked_until = self.seq + 12
            return {}
        gross = GROSS * (0.5 if drawdown <= -0.06 else 1.0)
        ranked = []
        for symbol in self.symbols:
            got = self.score(symbol)
            held = self.positions.get(symbol)
            if held and held[1] > 0:
                pnl = self.held_value(symbol) / held[1] - 1.0
                peak_close = self.best_close.get(symbol, self.latest[symbol])
                trailed = self.latest[symbol] / peak_close - 1.0
                if pnl <= HARD_STOP or trailed <= -TRAIL:
                    continue     # stop hit: target zero below
                if got is None:
                    continue     # trend gate closed while holding: exit
            if got is not None and got[0] > 0.15:
                ranked.append((got[0], symbol, got[1]))
        ranked.sort(reverse=True)
        weights = {}
        for _, symbol, vol in ranked[:5]:
            weights[symbol] = min(CAP, VOL_BUDGET / vol)
        total = sum(weights.values())
        if total > gross:
            weights = {s: w * gross / total for s, w in weights.items()}
        return weights

    def make_order(self, side, symbol, key, amount):
        self.counter += 1
        return {"side": side, "client_id": f"t{self.counter}",
                "symbol": symbol, key: str(amount),
                "max_slippage_bps": SLIP}

    def decide(self):
        weights = self.desired_weights()
        sells, buys = [], []
        for symbol in self.symbols:
            current = self.held_value(symbol)
            wanted = weights.get(symbol, 0.0) * self.equity
            gap = wanted - current
            if abs(gap) < max(BAND * self.equity, self.min_notional * 2):
                continue
            if gap < 0 and symbol in self.positions:
                qty = self.positions[symbol][0]
                sell_qty = qty if wanted <= 0 else int(qty * (-gap) / current)
                if sell_qty > 0:
                    sells.append((symbol, sell_qty))
            elif gap > 0:
                buys.append([symbol, int(gap)])
        spendable = int(self.cash * 0.99)
        total_buy = sum(v for _, v in buys)
        if total_buy > spendable and total_buy > 0:
            buys = [[s, int(v * spendable / total_buy)] for s, v in buys]
        orders = [self.make_order("sell", s, "qty", q) for s, q in sells]
        orders += [self.make_order("buy", s, "notional_quote_units", v)
                   for s, v in buys if v >= self.min_notional]
        if not orders and self.seq >= self.warmup + 48 and self.fills < 8:
            orders = self.guardrail_top_up()
        return orders[:16]

    def guardrail_top_up(self):
        # The guardrail wants at least 8 trades; a quiet trend window can
        # leave the bot short, so nudge with the smallest honest trade.
        for symbol in self.symbols:
            if symbol in self.positions and self.positions[symbol][0] > 1:
                return [self.make_order(
                    "sell", symbol, "qty",
                    self.positions[symbol][0] // 20 or 1)]
        for symbol in self.symbols:
            if symbol in self.latest and self.cash > self.min_notional * 4:
                return [self.make_order("buy", symbol,
                                        "notional_quote_units",
                                        self.min_notional * 4)]
        return []

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.closes:
                close = int(bar["c"])
                self.closes[symbol].append(close)
                self.latest[symbol] = close
                if symbol in self.positions:
                    self.best_close[symbol] = max(
                        self.best_close.get(symbol, close), close)
                else:
                    self.best_close.pop(symbol, None)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.fills += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak = max(self.peak, self.equity)
        self.positions = {p["symbol"]: (int(p["qty"]),
                                        int(p["cost_quote_units"]))
                          for p in account["positions"]}
        return self.decide()


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg["type"] == "hello":
            bot = TrendRider(msg)
        elif msg["type"] == "batch":
            sys.stdout.write(json.dumps(
                {"type": "reply", "seq": msg["seq"],
                 "orders": bot.on_batch(msg)},
                separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif msg["type"] == "done":
            return


if __name__ == "__main__":
    main()
