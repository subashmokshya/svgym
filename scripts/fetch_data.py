"""Freeze the public data the environment is built from.

Reads only public endpoints: Hyperliquid's candle API and Signalview's public
call ledger and feed. Run once; the output files are committed so that every
task is reproducible offline.

    python3 scripts/fetch_data.py
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

HL = "https://api.hyperliquid.xyz/info"
SV = "https://www.signalview.xyz/api/signals"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "svgym", "data")

MARKETS = ["BTC", "ETH", "SOL", "HYPE", "xyz:TSLA", "xyz:NVDA", "xyz:GOLD", "xyz:XYZ100"]
BARS = 1200          # 1h bars per market (~50 days)


def _post(url: str, body: dict) -> object:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "user-agent": "svgym-build"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"user-agent": "svgym-build"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def candles() -> dict:
    end = int(time.time() // 3600 * 3600 * 1000)
    start = end - BARS * 3600 * 1000
    out = {}
    for coin in MARKETS:
        rows = _post(HL, {"type": "candleSnapshot",
                          "req": {"coin": coin, "interval": "1h", "startTime": start, "endTime": end}})
        bars = [[int(r["t"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"])]
                for r in rows if r["T"] < end]          # closed bars only
        out[coin] = bars
        print(f"{coin}: {len(bars)} bars")
        time.sleep(0.3)
    return {"interval": "1h", "fetched_ms": end, "source": "Hyperliquid candleSnapshot", "markets": out}


def ledger(pages: int = 4) -> dict:
    entries, before = [], None
    for _ in range(pages):
        url = f"{SV}?op=agent_ledger&limit=100" + (f"&before_seq={before}" if before else "")
        got = _get(url).get("entries") or []
        if not got:
            break
        entries += [{"id": e["id"], "seq": e["seq"], "hash": e["hash"], "body": e["body"]} for e in got]
        before = got[-1]["seq"]
        time.sleep(0.3)
    entries.sort(key=lambda e: e["seq"])
    print(f"ledger: {len(entries)} entries, seq {entries[0]['seq']}..{entries[-1]['seq']}")
    return {"source": "Signalview public call ledger", "entries": entries}


def feeds() -> dict:
    out = {}
    for style in ("swing", "position"):
        d = _get(f"{SV}?op=agent_feed&style={style}&limit=100")
        out[style] = {"as_of_ms": d.get("as_of_ms"), "tf": d.get("tf"), "lines": d.get("lines") or []}
        print(f"feed {style}: {len(out[style]['lines'])} lines")
    return {"source": "Signalview public agent feed", "styles": out}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("candles", candles), ("ledger", ledger), ("feeds", feeds)):
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(fn(), f, separators=(",", ":"))
