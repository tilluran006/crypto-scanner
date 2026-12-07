"""Crypto scanner v3: 4H BPS breakdown shorts + 4H BPS breakouts (info only) + the 4H New-York-open breakout
with a weekly-VWAP filter (tested top 25, and the rest of the top 200 as info), across Binance USDT spot pairs.
Deterministic: same candles in -> same list out. No trades are placed. No API keys needed for data.

Why shorts first (backtest 19 Nov 2026, 4H, 22 coins incl. mid/small/micro caps, Nov 2020 - Nov 2026, 0.1% fees):
  shorts +0.11R/trade (1,052 trades) vs random shorts with the same stop/target sizes -0.01R (edge t ~3.0);
  with max 3 open at once: +0.13R/trade, ~7 trades/month, worst drawdown -17R, longest losing streak 10.
  Longs on the same pool: +0.02R (nothing). Breakout-bar volume and build-up volume did NOT improve results.
  Last 12 months were weak (shorts ~+0.06R). Unproven, small edge.
  Re-test 1 Dec 2026 (50 liquid perps, Dec 2023 - Nov 2026, 0.14% costs): top-25 shorts, max 3 open +0.15R/trade
  (Rs 10,000 -> 14,440, drawdown -15%), but random shorts made +0.09R in that falling market; longs ~0R.

NY-open breakout (backtest 1 Dec 2026, 50 liquid perps, Dec 2023 - Nov 2026, 0.14% costs, weekdays only):
  opening range = 09:30-13:30 New York; first 4H close outside it; trade that way only if the close is on the
  same side of the weekly VWAP (anchored Monday 00:00 UTC); SL = other side of the range; target 2R; hold up
  to 10 days; max 5 open. Top 25 coins: +0.08R/trade, Rs 10,000 -> ~28,000, worst drawdown -34%, every year
  positive, t ~1.8 (unproven). Entering at 08:30 IST for overnight signals did not hurt (Rs ~34,700).
  Weekends lost (-0.15R/trade); same-day exits lost; retest entries did not help; smaller coins weaker.

Usage:  python scanner.py            (sends to Telegram if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set,
                                       otherwise prints and writes out/latest.txt)
        python scanner.py --dry-run  (never sends)
"""
import json, os, sys, time, html, statistics, datetime as dt, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from zoneinfo import ZoneInfo
from bps import signals as bps_signals

BASE = "https://data-api.binance.vision/api/v3"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SLOTS_IST = [(8, 30), (12, 30), (16, 30), (22, 30)]  # scheduled scan times (IST), just after the 4H closes
UNIVERSE_N = 200
MIN_QVOL = 2_000_000                          # 24h quote volume below this is marked "thin"
BARS_4H = 500
RISK_PCT = 1.0                                # account risk per trade, for the size column
MAX_OPEN = 3
NYO_MAX_OPEN = 5
NY = ZoneInfo("America/New_York")
# the 25 coins the NY-open breakout was tested on (most traded Binance perps, Dec 2023 - Nov 2026), spot symbols
NYO_ORDER = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "PEPEUSDT", "BNBUSDT", "SUIUSDT", "ZECUSDT",
             "ADAUSDT", "AVAXUSDT", "LINKUSDT", "WLDUSDT", "ORDIUSDT", "NEARUSDT", "LTCUSDT", "SHIBUSDT", "BCHUSDT",
             "FILUSDT", "BONKUSDT", "UNIUSDT", "ARBUSDT", "AAVEUSDT", "DOTUSDT", "TIAUSDT"]   # most traded first
NYO_TESTED = set(NYO_ORDER)

LARGE_CAPS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LINKUSDT",
              "LTCUSDT", "AVAXUSDT", "DOTUSDT", "TRXUSDT", "TONUSDT", "BCHUSDT", "SUIUSDT", "NEARUSDT"}
EVID_SHORT = "backtest 2020-26: +0.13R/trade with max 3 open, beat random shorts (t~2); last 12m weak. Unproven."
EVID_LONG = "backtest 2020-26: ~0R/trade (+0.02R) - info only, no edge"
EVID_NYO = ("backtest Dec 2023-Nov 2026, these 25 coins, max 5 open: +0.08R/trade, Rs 10,000 -> ~28,000, "
            "worst drawdown -34%, every year positive (t~1.8). Unproven.")
EVID_NYO_REST = "info only - not tested beyond the top 50; smaller coins were weaker in the backtest"

STABLE = {"USDC","FDUSD","TUSD","DAI","USDP","EUR","EURI","GBP","AUD","BRL","TRY","USD1","USDE","XUSD",
          "AEUR","PAXG","XAUT","WBTC","WBETH","BUSD","UST","USTC","FRAX","LUSD","GUSD","SUSD","PYUSD",
          "RLUSD","BFUSD","USDS","USDY","RWUSD","U"}


def get(path, retries=4):
    url = BASE + path
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "crypto-scanner/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def universe():
    info = get("/exchangeInfo?permissions=SPOT")
    # Binance tokenized stocks/ETFs carry permission group TRD_GRP_261 - exclude them
    trading = {s["symbol"]: s["baseAsset"] for s in info["symbols"]
               if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"
               and not any("TRD_GRP_261" in ps for ps in s.get("permissionSets", []))}
    rows = []
    for t in get("/ticker/24hr"):
        sym = t["symbol"]; base = trading.get(sym)
        if not base or not sym.isascii() or base in STABLE: continue
        if any(base.endswith(x) and len(base) > len(x) + 1 for x in ("UP", "DOWN", "BULL", "BEAR")): continue
        rows.append((sym, float(t["quoteVolume"]), float(t["lastPrice"]), float(t["priceChangePercent"])))
    rows.sort(key=lambda r: -r[1])
    return rows[:UNIVERSE_N]


def klines(sym, interval, limit):
    k = get(f"/klines?symbol={urllib.parse.quote(sym)}&interval={interval}&limit={limit}")
    now_ms = int(time.time() * 1000)
    k = [r for r in k if int(r[6]) < now_ms]          # closed bars only
    if not k: return None
    a = np.array([[float(r[i]) for i in (0, 1, 2, 3, 4, 5, 7)] for r in k])   # col 5 base vol (Pine 'volume'), col 6 quote vol
    return a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]


def window_start(now_ist):
    """Start of the 'new since last scan' window = previous scheduled slot (minus 20 min margin)."""
    today = now_ist.replace(hour=0, minute=0, second=0, microsecond=0)
    slots = sorted([today + dt.timedelta(days=-d, hours=h, minutes=m) for d in (0, 1) for h, m in SLOTS_IST])
    cur = max(s for s in slots if s <= now_ist + dt.timedelta(minutes=45))
    prev = max(s for s in slots if s < cur)
    return prev - dt.timedelta(minutes=20)


def fmt_px(x):
    if x >= 100: return f"{x:,.2f}"
    if x >= 1: return f"{x:.4f}"
    if x >= 0.01: return f"{x:.5f}"
    return f"{x:.8f}".rstrip("0")


def nyo_signal(sym, now_ist, wstart):
    """4H New-York-open breakout + weekly VWAP filter, same rules as the backtest. Weekend sessions are included
    but tagged (weekend=True): the backtest lost on them (-0.15R/trade), so the user takes them lighter.
    Opening range = 15m candles 09:30-13:30 NY. The first 4H block (closing 17:30, 21:30, 01:30, 05:30 NY) that
    CLOSES outside the range is the signal; it is kept only if that close is on the trade's side of the weekly VWAP
    (anchored Monday 00:00 UTC, typical price x base volume). Returns the newest signal closed since wstart."""
    try:
        k = klines(sym, "15m", 1000)
    except Exception:
        return None
    if k is None or len(k[0]) < 700: return None
    T, O, H, L, C, V, Q = k
    pos = {int(t): i for i, t in enumerate(T)}
    STEP = 15 * 60 * 1000
    now_ny = now_ist.astimezone(NY)
    for back in range(0, 4):
        d = (now_ny - dt.timedelta(days=back)).date()
        weekend = d.weekday() >= 5                            # Sat/Sun New York session: shown, tagged, take lighter
        op = dt.datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY).astimezone(dt.timezone.utc)
        op_ms = int(op.timestamp() * 1000)
        a = pos.get(op_ms)
        if a is None or a + 15 >= len(T) or int(T[a + 15]) != op_ms + 15 * STEP: continue   # range incomplete
        hi, lo = float(H[a:a + 16].max()), float(L[a:a + 16].min())
        for n in range(2, 6):                                 # 4H closes at range end + 4h ... + 16h
            ct_ms = op_ms + n * 4 * 3600 * 1000
            j = pos.get(ct_ms - STEP)                         # 15m candle that ends at the 4H close
            if j is None: break                               # not closed yet
            c = float(C[j]); side = 1 if c > hi else -1 if c < lo else 0
            if not side: continue
            when = dt.datetime.fromtimestamp(ct_ms / 1000, IST)
            if when < wstart: break                           # reported in an earlier scan
            wk = dt.datetime.fromtimestamp(int(T[j]) / 1000, dt.timezone.utc)
            wk0 = int((wk - dt.timedelta(days=wk.weekday())).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
            m = (T >= wk0) & (np.arange(len(T)) <= j)
            tp = (H[m] + L[m] + C[m]) / 3
            vwap = float((tp * V[m]).sum() / V[m].sum()) if V[m].sum() > 0 else float("nan")
            if not np.isfinite(vwap) or (c - vwap) * side <= 0:
                break                                         # weekly VWAP disagrees -> skip this coin today
            sl = lo if side > 0 else hi
            e0 = float(O[j + 1]) if j + 1 < len(O) else c       # backtest entry = next 15m open
            tp0 = e0 + side * 2 * abs(e0 - sl)
            after_h, after_l = H[j + 1:], L[j + 1:]
            sl_hit = bool(((after_l <= sl) if side > 0 else (after_h >= sl)).any())
            tp_hit = bool(((after_h >= tp0) if side > 0 else (after_l <= tp0)).any())
            last = float(C[-1]); risk = abs(last - sl) / last * 100
            return dict(sym=sym, side="LONG" if side > 0 else "SHORT", when=when, hi=hi, lo=lo, sl=sl, vwap=vwap,
                        signal_close=c, last=last, risk=risk, target=last + side * 2 * abs(last - sl),
                        size=RISK_PCT / risk * 100 if risk else 0, sl_hit=sl_hit or (last - sl) * side <= 0,
                        tp_hit=tp_hit, tested=sym in NYO_TESTED, weekend=weekend)
        # no signal (or none new) in this session -> look at the previous one only if still inside its window
    return None


def scan():
    now = dt.datetime.now(IST)
    wstart = window_start(now)
    uni = universe()
    syms = [u[0] for u in uni]
    meta = {u[0]: u for u in uni}

    def tf_signals(sym):
        try:
            k = klines(sym, "4h", BARS_4H)
        except Exception:
            return []
        if k is None: return []
        T, O, H, L, C, V, Q = k
        out = []
        for s in bps_signals(T, O, H, L, C, V):
            close_ist = dt.datetime.fromtimestamp((s["t"] + 4 * 3600e3) / 1000, IST)
            if close_ist < wstart: continue
            if s["status"] in ("SL HIT", "TP3 HIT", "BE EXIT", "TIMEOUT"): continue
            last = float(C[-1]); e = s["entry"]; side = s["side"]
            risk = abs(e - s["sl0"]) / e * 100
            out.append(dict(sym=sym, side="LONG" if side > 0 else "SHORT", when=close_ist,
                            entry=e, sl=s["sl0"], tps=s["tps"], risk=risk, last=last,
                            rr=[abs(t - e) / abs(e - s["sl0"]) if e != s["sl0"] else 0 for t in s["tps"]],
                            status=s["status"], strength=s["strength"],
                            late=(last - s["tps"][0]) * side >= 0,                  # already past TP1 -> don't chase
                            beyond_sl=(last - s["sl0"]) * side <= 0,
                            size=RISK_PCT / risk * 100 if risk else 0,              # position notional, % of account
                            from_entry=(last / e - 1) * 100 * side,
                            large=sym in LARGE_CAPS, thin=meta[sym][1] < MIN_QVOL))
        return out

    nyo_syms = sorted(set(syms) | NYO_TESTED)               # tested 25 are always scanned
    with ThreadPoolExecutor(8) as ex:
        sigs = [x for lst in ex.map(tf_signals, syms) for x in lst]
        nyo = [r for r in ex.map(lambda s: nyo_signal(s, now, wstart), nyo_syms) if r]
    return dict(now=now, wstart=wstart, n_uni=len(uni), n_liquid=sum(1 for u in uni if u[1] >= MIN_QVOL),
                sigs=sigs, nyo=nyo, btc=meta.get("BTCUSDT"))


def render(r):
    e = html.escape
    L = [f"<b>📊 Crypto scan — {r['now'].strftime('%d %b %Y, %H:%M')} IST</b>"]
    if r["btc"]:
        L.append(f"BTC {fmt_px(r['btc'][2])} ({r['btc'][3]:+.1f}% 24h) · universe {r['n_uni']} pairs ({r['n_liquid']} with ≥$2M volume)")
    L.append("")
    since = r["wstart"].strftime("%d %b %H:%M")

    def sig_line(x):
        icon = "🔴" if x["side"] == "SHORT" else "🟢"
        tags = []
        if x["large"]: tags.append("tested large cap")
        if x["late"]: tags.append("⚠️ past TP1 — late, don't chase")
        if x["beyond_sl"]: tags.append("⚠️ price beyond SL — invalid")
        if x["thin"]: tags.append("thin volume")
        if x["status"] != "ACTIVE": tags.append(x["status"])
        return (f"{icon} <b>{e(x['sym'])}</b> {x['side']} [{x['strength']}] closed {x['when'].strftime('%d %b %H:%M')} | "
                f"entry ≈ next 4H open (signal close {fmt_px(x['entry'])}) | SL {fmt_px(x['sl'])} (−{x['risk']:.1f}%) | "
                f"TP1 {fmt_px(x['tps'][0])} ({x['rr'][0]:.1f}R) TP2 {fmt_px(x['tps'][1])} ({x['rr'][1]:.1f}R) "
                f"TP3 {fmt_px(x['tps'][2])} ({x['rr'][2]:.1f}R) | size for {RISK_PCT:.0f}% risk ≈ {x['size']:.0f}% of account | "
                f"now {fmt_px(x['last'])} ({x['from_entry']:+.1f}%)" + (f" | {', '.join(tags)}" if tags else ""))

    order = lambda x: (x["late"] or x["beyond_sl"], not x["large"], -x["when"].timestamp())
    shorts = sorted([x for x in r["sigs"] if x["side"] == "SHORT"], key=order)
    longs = sorted([x for x in r["sigs"] if x["side"] == "LONG"], key=order)

    L.append(f"<b>🔴 4H breakdowns — SHORT (primary plan)</b> (since {since})")
    L.append(f"<i>{e(EVID_SHORT)}</i>")
    L.append(f"<i>Plan: short at next 4H open, SL as given, ⅓ off at each TP, SL → entry after TP1. "
             f"Max {MAX_OPEN} open at once — skip if your slots are full.</i>")
    L += [sig_line(x) for x in shorts[:15]] or ["  none"]
    if len(shorts) > 15: L.append(f"  … +{len(shorts) - 15} more")
    L.append("")

    L.append(f"<b>🟢 4H breakouts — LONG</b> (since {since}) — <i>{e(EVID_LONG)}</i>")
    L += [sig_line(x) for x in longs[:8]] or ["  none"]
    if len(longs) > 8: L.append(f"  … +{len(longs) - 8} more")
    L.append("")

    def nyo_line(x):
        icon = "🟢" if x["side"] == "LONG" else "🔴"
        tags = []
        if x["sl_hit"]: tags.append("⚠️ SL already hit — skip")
        elif x["tp_hit"]: tags.append("⚠️ 2R target already hit — missed, skip")
        if x["weekend"]: tags.append("🟡 weekend session — backtest lost (−0.15R/trade), go lighter")
        return (f"{icon} <b>{e(x['sym'])}</b> {x['side']} closed {x['when'].strftime('%d %b %H:%M')} | "
                f"NY range {fmt_px(x['lo'])} – {fmt_px(x['hi'])} | weekly VWAP {fmt_px(x['vwap'])} | "
                f"entry ≈ now {fmt_px(x['last'])} | SL {fmt_px(x['sl'])} (−{x['risk']:.1f}%) | "
                f"target 2R {fmt_px(x['target'])} | hold up to 10 days | "
                f"size for {RISK_PCT:.0f}% risk ≈ {x['size']:.0f}% of account" + (f" | {', '.join(tags)}" if tags else ""))

    # backtest order for the max-5 cap: earliest signal first, then the most traded coin
    nord = lambda x: (x["sl_hit"] or x["tp_hit"], x["when"].timestamp(),
                      NYO_ORDER.index(x["sym"]) if x["sym"] in NYO_TESTED else 99, x["sym"])
    tested = sorted([x for x in r["nyo"] if x["tested"]], key=nord)
    rest = sorted([x for x in r["nyo"] if not x["tested"]], key=nord)
    L.append(f"<b>🗽 4H New-York-open breakout + weekly VWAP — tested top 25</b> (since {since})")
    L.append(f"<i>{e(EVID_NYO)}</i>")
    L.append(f"<i>Plan: enter at market now (overnight signals: at your morning check, ~08:30 IST); SL = other side "
             f"of the NY opening range; target 2R from your entry; close after 10 days if neither hits. "
             f"Max {NYO_MAX_OPEN} open: if more signals than free slots, take them in the order listed "
             f"(earliest, then most traded) — that is how the backtest picked. Weekend-session signals are shown and "
             f"tagged 🟡: the backtest lost on them, so use a smaller size. "
             f"Not tested together with the shorts above — "
             f"keep total risk in mind.</i>")
    L += [nyo_line(x) for x in tested] or ["  none"]
    L.append("")
    L.append(f"<b>🗽 Same setup — rest of the top 200</b> — <i>{e(EVID_NYO_REST)}</i>")
    L += [nyo_line(x) for x in rest[:12]] or ["  none"]
    if len(rest) > 12: L.append(f"  … +{len(rest) - 12} more")
    L.append("")
    L.append("<i>Rule-based candidates, not advice. Spot data; funding and squeezes not modelled. "
             f"Risk a fixed {RISK_PCT:.0f}% per trade.</i>")
    return "\n".join(L)


def send_telegram(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN"); chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return False, "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set"
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 3900:
            chunks.append(cur); cur = ""
        cur += line + "\n"
    if cur: chunks.append(cur)
    for c in chunks:
        data = urllib.parse.urlencode({"chat_id": chat, "text": c, "parse_mode": "HTML",
                                       "disable_web_page_preview": "true"}).encode()
        for i in range(3):
            try:
                urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=30)
                break
            except Exception as ex:
                if i == 2:
                    return False, f"telegram error: {type(ex).__name__}"   # never print the token/URL
                time.sleep(2)
    return True, f"sent {len(chunks)} message(s)"


if __name__ == "__main__":
    t0 = time.time()
    res = scan()
    text = render(res)
    os.makedirs("out", exist_ok=True)
    open("out/latest.txt", "w").write(text)
    ok, msg = (False, "dry run") if "--dry-run" in sys.argv else send_telegram(text)
    print(text)
    ns = sum(1 for x in res["sigs"] if x["side"] == "SHORT"); nl = len(res["sigs"]) - ns
    nt = sum(1 for x in res["nyo"] if x["tested"])
    print(f"\n[scanner] 4H shorts {ns}, 4H longs {nl}, NY-open tested {nt}, NY-open rest {len(res['nyo']) - nt}, "
          f"{time.time() - t0:.0f}s, telegram: {msg}")
