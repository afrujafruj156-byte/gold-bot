#!/usr/bin/env python3
"""
GOLD 2PM POWER SNIPER - Python bot (XAU/USD, 5-minute chart)

স্ক্রিনশটের প্রথম ৪৮ লাইনের লজিক অনুযায়ী বানানো। বাকি লাইন না থাকায় যে অংশগুলো
অনুমান করা হয়েছে সেগুলোতে "ASSUMPTION" লেখা আছে।

Setup:
    pip install pandas numpy matplotlib
    export TWELVE_DATA_API_KEY="your_key"
    # Telegram (ঐচ্ছিক):
    export TELEGRAM_BOT_TOKEN="123:ABC..."
    export TELEGRAM_CHAT_ID="123456789"

Run:
    python gold_sniper_bot.py --once        # একবার চেক করে বের হবে
    python gold_sniper_bot.py --once --save-chart   # সাথে চার্ট signal_chart.png-এ সেভ হবে
    python gold_sniper_bot.py               # লাইভ: প্রতি ৫ মিনিটে নতুন ক্যান্ডেল চেক
    python gold_sniper_bot.py --backtest    # ইতিহাসের ডেটায় ব্যাকটেস্ট

শুধু শিক্ষা ও পরীক্ষার জন্য। এটা আর্থিক পরামর্শ নয়, লাভের গ্যারান্টিও নেই।
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import uuid

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# SETTINGS (স্ক্রিনশটের ডিফল্ট মান)
# ------------------------------------------------------------------
SYMBOL = "XAU/USD"
RR = 3.0                # "Risk Reward" = 3.0
TP_DISTANCE = 25.0      # "TP Distance ($)" = 25.0
MIN_SCORE = 3           # "Minimum Strong Setup Score" = 3
EMA_LEN = 20
RSI_LEN = 14
ATR_LEN = 14
DMI_LEN = 14
ADX_LEN = 14
ADX_MIN = 15            # স্ক্রিনশটে "adx > 15" দেখা যায়

ST_FACTOR = 3.0         # ta.supertrend(3.0, ...)
ST_ATR_LEN = 10         # ASSUMPTION: দ্বিতীয় প্যারামিটার কাটা ছিল
H1_EMA_LEN = 20         # ASSUMPTION: 1H EMA-র length দেখা যায়নি

WARMUP_BARS = 100       # ইন্ডিকেটর স্থির হওয়ার জন্য শুরুর ক্যান্ডেল বাদ


# ------------------------------------------------------------------
# INDICATORS (TradingView-এর মতো Wilder/RMA স্মুদিং)
# ------------------------------------------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(100.0).where(dn != 0, 100.0)


def true_range(df):
    pc = df["close"].shift()
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)


def atr(df, n):
    return rma(true_range(df), n)


def macd(close, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def dmi(df, n=14, adx_n=14):
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    plus = 100 * rma(plus_dm, n) / tr
    minus = 100 * rma(minus_dm, n) / tr
    dx = 100 * (plus - minus).abs() / (plus + minus).replace(0, np.nan)
    return plus, minus, rma(dx.fillna(0), adx_n)


def supertrend(df, factor, n):
    """Pine-এর মতো direction: -1 = uptrend (bullish), 1 = downtrend (bearish)."""
    a = atr(df, n).values
    hl2 = ((df["high"] + df["low"]) / 2).values
    close = df["close"].values
    ub = hl2 + factor * a
    lb = hl2 - factor * a
    fu, fl = ub.copy(), lb.copy()
    direction = np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or close[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or close[i - 1] < fl[i - 1]) else fl[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] > fu[i] else 1
        else:
            direction[i] = 1 if close[i] < fl[i] else -1
    return pd.Series(direction, index=df.index)


# ------------------------------------------------------------------
# DATA
# ------------------------------------------------------------------
def fetch(symbol, interval, size, api_key):
    q = urllib.parse.urlencode(
        {
            "symbol": symbol,
            "interval": interval,
            "outputsize": size,
            "timezone": "UTC",
            "order": "ASC",
            "apikey": api_key,
        }
    )
    url = f"https://api.twelvedata.com/time_series?{q}"
    with urllib.request.urlopen(url, timeout=25) as r:
        data = json.load(r)
    if data.get("status") == "error" or "values" not in data:
        raise RuntimeError(data.get("message", str(data)))
    df = pd.DataFrame(data["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")[["open", "high", "low", "close"]].astype(float)
    return df.sort_index()


def closed_only(df, minutes):
    """এখনো চলমান (ফর্ম হচ্ছে এমন) ক্যান্ডেল বাদ দেয়।"""
    now = pd.Timestamp.now("UTC").tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


# ------------------------------------------------------------------
# STRATEGY
# ------------------------------------------------------------------
def add_h1_trend(m5, h1):
    """প্রতিটি ৫ মিনিটের ক্যান্ডেলের সাথে শেষ *বন্ধ হওয়া* 1H ক্যান্ডেল জোড়া লাগায়
    (Pine-এর request.security(..., "60", close[1]) এর মতো, ভবিষ্যৎ ডেটা ছাড়া)।"""
    h = h1.copy()
    h["h1_ema"] = ema(h["close"], H1_EMA_LEN)
    h["avail"] = h.index + pd.Timedelta(hours=1)
    h = h[["avail", "close", "h1_ema"]].rename(columns={"close": "h1_close"})
    h = h.sort_values("avail")

    left = m5.copy()
    left.index.name = "time"
    left = left.reset_index()
    left["close_time"] = left["time"] + pd.Timedelta(minutes=5)

    # একই datetime unit নিশ্চিত করা
    h["avail"] = h["avail"].astype(left["close_time"].dtype)

    merged = pd.merge_asof(
        left.sort_values("close_time"),
        h,
        left_on="close_time",
        right_on="avail",
        direction="backward",
    )
    return merged.set_index("time").drop(columns=["close_time", "avail"])


def compute(m5, h1):
    df = add_h1_trend(m5, h1)
    df["ema20"] = ema(df["close"], EMA_LEN)
    df["rsi"] = rsi(df["close"], RSI_LEN)
    _, _, df["hist"] = macd(df["close"])
    df["plus_di"], df["minus_di"], df["adx"] = dmi(df, DMI_LEN, ADX_LEN)
    df["st_dir"] = supertrend(df, ST_FACTOR, ST_ATR_LEN)

    bull = df["h1_close"] > df["h1_ema"]
    bear = df["h1_close"] < df["h1_ema"]

    # Power score: প্রতিটি শর্ত মিললে ১ পয়েন্ট
    df["buy_score"] = (
        bull.astype(int)
        + (df["close"] > df["ema20"]).astype(int)
        + (df["rsi"] > 50).astype(int)
        + (df["hist"] > 0).astype(int)
        + ((df["plus_di"] > df["minus_di"]) & (df["adx"] > ADX_MIN)).astype(int)
        + (df["st_dir"] < 0).astype(int)  # ASSUMPTION: Supertrend স্কোরে ধরা হয়েছে
    )
    df["sell_score"] = (
        bear.astype(int)
        + (df["close"] < df["ema20"]).astype(int)
        + (df["rsi"] < 50).astype(int)
        + (df["hist"] < 0).astype(int)
        + ((df["minus_di"] > df["plus_di"]) & (df["adx"] > ADX_MIN)).astype(int)
        + (df["st_dir"] > 0).astype(int)
    )

    # ASSUMPTION: সিগন্যালের শর্ত। স্কোর >= MIN_SCORE এবং অপর পক্ষের চেয়ে বেশি।
    # একই দিকে টানা সিগন্যাল না দিয়ে শুধু নতুন সেটআপে দেয়।
    raw_buy = (df["buy_score"] >= MIN_SCORE) & (df["buy_score"] > df["sell_score"])
    raw_sell = (df["sell_score"] >= MIN_SCORE) & (df["sell_score"] > df["buy_score"])
    new_buy = raw_buy & ~raw_buy.shift(fill_value=False)
    new_sell = raw_sell & ~raw_sell.shift(fill_value=False)
    df["signal"] = np.where(new_buy, "BUY", np.where(new_sell, "SELL", ""))
    return df


def levels(side, entry):
    """ASSUMPTION: TP = TP_DISTANCE, SL = TP_DISTANCE / RR (অর্থাৎ 1:3 রিস্ক-রিওয়ার্ড)।"""
    sl_dist = TP_DISTANCE / RR
    if side == "BUY":
        return entry + TP_DISTANCE, entry - sl_dist
    return entry - TP_DISTANCE, entry + sl_dist


# ------------------------------------------------------------------
# BACKTEST
# ------------------------------------------------------------------
def simulate(df):
    """একসময়ে একটাই ট্রেড। একই ক্যান্ডেলে TP ও SL দুটোই ছুঁলে SL ধরা হয় (সতর্ক হিসাব)।
    স্প্রেড ও স্লিপেজ ধরা হয়নি।"""
    trades = []
    sig = df["signal"].values
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    idx = df.index
    n = len(df)
    i = 0
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        side, entry = sig[i], cl[i]
        tp, sl = levels(side, entry)
        result, j = None, i
        for j in range(i + 1, n):
            if side == "BUY":
                hit_sl, hit_tp = lo[j] <= sl, hi[j] >= tp
            else:
                hit_sl, hit_tp = hi[j] >= sl, lo[j] <= tp
            if hit_sl:
                result = -1.0
                break
            if hit_tp:
                result = RR
                break
        if result is None:
            break  # শেষে ট্রেড খোলা থেকে গেছে, গণনায় ধরা হয়নি
        trades.append({"time": idx[i], "side": side, "r": result, "exit": idx[j]})
        i = j + 1
    return pd.DataFrame(trades)


def print_stats(t):
    if t.empty:
        print("কোনো ট্রেড পাওয়া যায়নি।")
        return
    wins = (t["r"] > 0).sum()
    total = len(t)
    eq = t["r"].cumsum()
    dd = (eq.cummax() - eq).max()
    print(f"মোট ট্রেড   : {total}")
    print(f"জয়         : {wins}  ({wins / total * 100:.1f}%)")
    print(f"ব্রেক-ইভেন উইন রেট (RR={RR}): {100 / (1 + RR):.1f}%")
    print(f"মোট ফল      : {eq.iloc[-1]:+.1f} R")
    print(f"গড় প্রতি ট্রেড: {t['r'].mean():+.2f} R")
    print(f"সর্বোচ্চ ড্রডাউন: {dd:.1f} R")


def run_backtest(key):
    m5 = closed_only(fetch(SYMBOL, "5min", 5000, key), 5)
    h1 = closed_only(fetch(SYMBOL, "1h", 1500, key), 60)
    df = compute(m5, h1).iloc[WARMUP_BARS:]
    print(f"ডেটা: {df.index[0]} থেকে {df.index[-1]} ({len(df)} ক্যান্ডেল)")
    print_stats(simulate(df))


# ------------------------------------------------------------------
# NOTIFY + LIVE
# ------------------------------------------------------------------
TG_API = "https://api.telegram.org"


def make_chart(df, side=None, n=60):
    """শেষ n টা ক্যান্ডেলের চার্ট (PNG bytes) বানায়। matplotlib না থাকলে None।"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib নেই (pip install matplotlib)। চার্ট ছাড়াই চলবে।", file=sys.stderr)
        return None

    d = df.tail(n)
    x = np.arange(len(d))
    bg, fg, green, red = "#0b110e", "#cfe8d8", "#2ee38a", "#ff5c5c"

    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    col = np.where(d["close"] >= d["open"], green, red)
    ax.vlines(x, d["low"], d["high"], colors=col, linewidth=1)
    body_low = np.minimum(d["open"], d["close"])
    body_h = (d["close"] - d["open"]).abs().clip(lower=0.02)
    ax.bar(x, body_h, bottom=body_low, color=col, width=0.7)
    ax.plot(x, d["ema20"], color="#f0c060", linewidth=1.2, label="EMA20")

    title = f"{SYMBOL}  5m  |  {d.index[-1]} UTC"
    if side:
        entry = d["close"].iloc[-1]
        tp, sl = levels(side, entry)
        # ক্যান্ডেলগুলো যেন ছোট না হয়ে যায়, তাই Y-অক্ষ ক্যান্ডেলের পরিসরে সীমিত রাখা হয়।
        # TP/SL পরিসরের বাইরে হলে কিনারায় তীর চিহ্নসহ লেখা থাকে।
        pad = (d["high"].max() - d["low"].min()) * 0.15
        ylo, yhi = d["low"].min() - pad, d["high"].max() + pad
        ax.set_ylim(ylo, yhi)
        for y, c, name in ((entry, "#ffffff", "Entry"), (tp, green, "TP"), (sl, red, "SL")):
            inside = ylo <= y <= yhi
            if inside:
                ax.axhline(y, color=c, linestyle="--", linewidth=0.9, alpha=0.8)
            arrow = "" if inside else (" \u2191" if y > yhi else " \u2193")
            ax.text(
                len(d) + 8.5,
                min(max(y, ylo + pad * 0.3), yhi - pad * 0.3),
                f"{name} {y:.2f}{arrow}",
                color=c,
                va="center",
                ha="right",
                fontsize=8,
                bbox=dict(facecolor=bg, edgecolor=c, boxstyle="round,pad=0.2", linewidth=0.6),
            )
        off = (d["high"].max() - d["low"].min()) * 0.03
        if side == "BUY":
            ax.scatter([x[-1]], [d["low"].iloc[-1] - off], marker="^", color=green, s=140, zorder=5)
        else:
            ax.scatter([x[-1]], [d["high"].iloc[-1] + off], marker="v", color=red, s=140, zorder=5)
        title += f"  |  {side}"

    ax.set_title(title, color=fg, fontsize=11)
    ticks = x[:: max(1, len(d) // 8)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[i].strftime("%H:%M") for i in ticks])
    ax.set_xlim(-1, len(d) + 9)
    ax.tick_params(colors=fg, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#24342b")
    ax.grid(color="#1a2a21", linewidth=0.5)
    ax.legend(loc="upper left", facecolor=bg, edgecolor="#24342b", labelcolor=fg, fontsize=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _post_multipart(url, fields, file_field, filename, data, mime="image/png"):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
            f'filename="{filename}"\r\nContent-Type: {mime}\r\n\r\n'
        ).encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        url,
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    urllib.request.urlopen(req, timeout=30)


def notify(text, photo=None):
    print(text, flush=True)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    try:
        if photo:
            _post_multipart(
                f"{TG_API}/bot{token}/sendPhoto",
                {"chat_id": chat, "caption": text[:1000]},
                "photo",
                "chart.png",
                photo,
            )
        else:
            body = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
            urllib.request.urlopen(f"{TG_API}/bot{token}/sendMessage", data=body, timeout=20)
    except Exception as e:  # noqa: BLE001
        print("Telegram ত্রুটি:", e, file=sys.stderr)


def format_signal(row, ts):
    side = row["signal"]
    entry = row["close"]
    tp, sl = levels(side, entry)
    icon = "🟢" if side == "BUY" else "🔴"
    score = row["buy_score"] if side == "BUY" else row["sell_score"]
    return (
        f"{icon} {side} সিগন্যাল | {SYMBOL} (৫ মিনিট)\n"
        f"ক্যান্ডেল: {ts} UTC\n"
        f"Entry: {entry:.2f}\n"
        f"TP: {tp:.2f}\n"
        f"SL: {sl:.2f}\n"
        f"স্কোর: {int(score)}/6 | RSI {row['rsi']:.1f} | ADX {row['adx']:.1f}\n"
        f"⚠️ শুধু শিক্ষামূলক, আর্থিক পরামর্শ নয়।"
    )


def check_once(key, last_sent, save_chart=False, max_age_min=None):
    m5 = closed_only(fetch(SYMBOL, "5min", 400, key), 5)
    h1 = closed_only(fetch(SYMBOL, "1h", 200, key), 60)
    df = compute(m5, h1)
    ts = df.index[-1]
    row = df.iloc[-1]
    side = row["signal"] or None

    # পুরনো সিগন্যাল বাদ (যেমন সাপ্তাহিক ছুটির পর বা দেরিতে চলা রানে)
    if side and max_age_min is not None:
        now = pd.Timestamp.now("UTC").tz_localize(None)
        age = (now - (ts + pd.Timedelta(minutes=5))).total_seconds() / 60
        if age > max_age_min:
            print(f"[{ts}] সিগন্যাল {age:.0f} মিনিট পুরনো, বাদ দেওয়া হলো।", flush=True)
            side = None

    png = None
    if side or save_chart:
        png = make_chart(df, side)
    if save_chart and png:
        with open("signal_chart.png", "wb") as fh:
            fh.write(png)
        print("চার্ট সেভ হয়েছে: signal_chart.png", flush=True)

    if side and ts != last_sent:
        notify(format_signal(row, ts), png)
        return ts
    print(
        f"[{ts}] সিগন্যাল নেই | Buy {int(row['buy_score'])} / Sell {int(row['sell_score'])}",
        flush=True,
    )
    return last_sent


def load_state(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return pd.Timestamp(fh.read().strip())
    except Exception:  # noqa: BLE001
        return None


def save_state(path, ts):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(str(ts))


def sleep_to_next_candle():
    now = time.time()
    nxt = (now // 300 + 1) * 300 + 5  # পরের ৫ মিনিটের সীমানা + ৫ সেকেন্ড
    time.sleep(max(1, nxt - now))


def run_live(key):
    print("লাইভ মোড চালু। বন্ধ করতে Ctrl+C।", flush=True)
    last_sent = None
    while True:
        try:
            last_sent = check_once(key, last_sent)
        except Exception as e:  # noqa: BLE001
            print("ত্রুটি:", e, file=sys.stderr, flush=True)
        sleep_to_next_candle()


def main():
    p = argparse.ArgumentParser(description="GOLD 2PM POWER SNIPER bot")
    p.add_argument("--once", action="store_true", help="একবার চেক করে বের হবে")
    p.add_argument("--backtest", action="store_true", help="ব্যাকটেস্ট চালাবে")
    p.add_argument("--state-file", help="শেষ পাঠানো সিগন্যালের সময় এই ফাইলে রাখবে (বারবার একই সিগন্যাল এড়াতে)")
    p.add_argument("--max-age-min", type=float, help="এর চেয়ে পুরনো সিগন্যাল পাঠাবে না (মিনিটে)")
    p.add_argument("--save-chart", action="store_true", help="শেষ ক্যান্ডেলের চার্ট signal_chart.png হিসেবে সেভ করবে")
    args = p.parse_args()

    key = os.getenv("TWELVE_DATA_API_KEY")
    if not key:
        sys.exit("TWELVE_DATA_API_KEY সেট করা নেই।")

    if args.backtest:
        run_backtest(key)
    elif args.once:
        last = load_state(args.state_file) if args.state_file else None
        new = check_once(key, last, save_chart=args.save_chart, max_age_min=args.max_age_min)
        if args.state_file and new is not None and new != last:
            save_state(args.state_file, new)
    else:
        run_live(key)


if __name__ == "__main__":
    main()
