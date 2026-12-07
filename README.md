# crypto-scanner

Binance scan four times a day (08:30, 12:30, 16:30 and 22:30 IST, just after each 4H candle closes), sent to Telegram. Research tool, not advice. No trades are placed and no exchange API keys are used.

Universe: the top 200 Binance USDT spot pairs by 24h volume. Stablecoins, leveraged tokens and Binance stock tokens are excluded. Pairs under $2M 24h volume are tagged "thin volume".

## What each message contains

Each section lists only signals whose 4H candle closed since the previous scheduled scan.

1. **🔴 4H breakdowns — SHORT (primary plan).** Signals from a deterministic port of *Breakout Pattern Setup [WillyAlgoTrader] v1.7.2* (`bps.py`, default inputs). Each line gives:
   - entry (next 4H open), SL (the opposite channel line), and TP1/TP2/TP3 at ⅓, ⅔ and 1× the measured move, with R for each
   - position size for 1% account risk
   - strength label, live status, current price, and tags: "late" (already past TP1), "price beyond SL", "thin volume", "tested large cap"

   Plan: take ⅓ off at each TP and move the SL to entry after TP1. Keep at most 3 shorts open at once.
2. **🟢 4H breakouts — LONG.** Same indicator, long side. Info only: the backtest found no edge.
3. **🗽 4H New-York-open breakout + weekly VWAP, tested top 25.** How it works:
   - Opening range: 09:30–13:30 New York, built from 15m candles.
   - Signal: the first 4H candle that closes outside the range, kept only if that close is on the same side of the weekly VWAP (anchored Monday 00:00 UTC).
   - Trade: SL on the other side of the range, target 2R from your entry, close after 10 days if neither hits.
   - At most 5 open. If there are more signals than free slots, take them in the order listed (earliest first, then most traded).
   - Tags: "SL already hit" and "2R target already hit".
4. **🗽 Same setup, rest of the top 200.** Info only.

**Weekend sessions (since 7 Dec 2026):** Saturday and Sunday New York sessions are scanned like weekdays. Their signals carry the tag 🟡 *weekend session — backtest lost (−0.15R/trade), go lighter*. They are shown so you can review them and take them with a smaller size, not because the backtest supports them.

## Evidence (backtests)

| Setup | Result | Status |
|---|---|---|
| 4H shorts, max 3 open (22 coins, Nov 2020 – Nov 2026, 0.1% fees) | +0.13R/trade; random shorts with the same stops and targets −0.01R; ~7 trades a month; worst drawdown −17R | Small edge, t ≈ 2. Last 12 months weak. Unproven |
| 4H longs (same pool) | +0.02R/trade | No edge, info only |
| NY-open + weekly VWAP, top 25 coins, max 5 open (Dec 2023 – Nov 2026, 0.14% costs) | +0.08R/trade; Rs 10,000 → ~28,000; worst drawdown −34%; every year positive | t ≈ 1.8. Unproven |
| NY-open on weekend sessions | −0.15R/trade | Lost money. Shown with the 🟡 tag only |
| NY-open, smaller coins | Weaker, deeper drawdowns | Info only |

What did not help: volume filters on the breakout, retest (limit) entries, same-day exits, session VWAP. 1H was never tested and 5m lost after fees, so both were dropped.

Caveats: spot data, today's coin list (survivorship bias), funding and squeezes not modelled. The shorts and the NY-open setup were not tested together, so keep total risk in mind.

## Verification

- The live BPS port reproduces the backtest port trade for trade, and it reproduces a TradingView chart exactly: ENAUSDT 5m, 17 Nov 2026 08:30 IST, Long, entry 0.1145, SL 0.1129, TP 0.1154 / 0.1163 / 0.1173. Pivot tie rule: ≥ left, > right.
- The live `nyo_signal()` matched the backtest signal for signal on 189 test days.

## Files

- `scanner.py`: the scan and the Telegram message
- `bps.py`: the Breakout Pattern Setup port
- `day_picker.py`: standalone ranking of coins most likely to have a big daily range (range only, not direction)

## Run

```
pip install numpy requests
python scanner.py --dry-run     # print only
python scanner.py               # send if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set
python day_picker.py            # daily range shortlist
```

Secrets are read from environment variables only. They are never written to files, logs or this repo.

Network access needed: `data-api.binance.vision`, `api.telegram.org` (and `api.coingecko.com` for `day_picker.py`).
