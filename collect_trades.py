"""
Collecte des transactions (Data API v2) des marchés géopolitiques déjà en base,
agrégées par jour : volume en $, nombre de transactions, prix moyen pondéré du Oui.

Pourquoi : le volume FINAL d'un marché dépend de son issue (biais de sélection).
Le volume cumulé jusqu'à la date t, lui, est connu à la date t : on peut filtrer
dessus sans tricher. Les pics de volume quotidien servent aussi de mesure de
l'attention (proxy de l'effet médias).

Usage : python collect_trades.py [--min-volume 10000] [--tag geopolitics] [--min-trade 25]
Résultat : tables condition(market_id, condition_id) et daily(market_id, day, vol, n, vwap_yes)
"""
import argparse
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
session = requests.Session()
session.headers.update({"Accept-Encoding": "gzip", "User-Agent": "calibration-research/0.2"})


def get(url, params, retries=6):
    for i in range(retries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


def condition_ids(market_ids):
    """Récupère le condition_id de chaque marché via Gamma (par lots)."""
    out = {}
    ids = list(market_ids)
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        d = get(f"{GAMMA}/markets", [("id", x) for x in chunk] + [("limit", 50), ("closed", "true")])
        for m in d or []:
            if m.get("conditionId"):
                out[str(m["id"])] = m["conditionId"]
    return out


def daily_trades(cid, yes_token, min_trade):
    """Parcourt toutes les transactions d'un marché et les agrège par jour (UTC)."""
    agg = defaultdict(lambda: [0.0, 0, 0.0, 0.0])  # vol $, n, somme(prix_oui*vol), vol pondérable
    cursor = None
    while True:
        params = {"condition": cid, "filter_type": "CASH", "filter_amount": min_trade}
        if cursor:
            params["cursor"] = cursor
        else:
            params["limit"] = 1000
        d = get(f"{DATA}/trades", params)
        for t in d.get("data") or []:
            day = int(t["timestamp"]) // 86400
            cash = float(t["size"]) * float(t["price"])
            p_yes = float(t["price"]) if t.get("token_id") == yes_token else 1 - float(t["price"])
            a = agg[day]
            a[0] += cash
            a[1] += 1
            a[2] += p_yes * cash
            a[3] += cash
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
    return [(day, a[0], a[1], a[2] / a[3] if a[3] else None) for day, a in agg.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/polymarket.db")
    ap.add_argument("--min-volume", type=float, default=10_000)
    ap.add_argument("--tag", default="geopolitics")
    ap.add_argument("--min-trade", type=float, default=25, help="taille minimale d'une transaction en $")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS condition(market_id TEXT PRIMARY KEY, condition_id TEXT);
        CREATE TABLE IF NOT EXISTS daily(market_id TEXT, day INTEGER, vol REAL, n INTEGER, vwap_yes REAL,
            PRIMARY KEY(market_id, day));
        CREATE TABLE IF NOT EXISTS trades_done(market_id TEXT PRIMARY KEY);
    """)
    rows = con.execute(
        "SELECT id, yes_token FROM markets WHERE volume >= ? AND (',' || tags || ',') LIKE ?",
        (args.min_volume, f"%,{args.tag},%")).fetchall()
    tokens = dict(rows)
    known = dict(con.execute("SELECT market_id, condition_id FROM condition"))
    missing = [m for m in tokens if m not in known]
    if missing:
        print(f"condition_id à récupérer : {len(missing)}")
        new = condition_ids(missing)
        con.executemany("INSERT OR REPLACE INTO condition VALUES (?,?)", new.items())
        con.commit()
        known.update(new)
    done = {r[0] for r in con.execute("SELECT market_id FROM trades_done")}
    todo = [m for m in tokens if m in known and m not in done]
    print(f"{len(tokens)} marchés '{args.tag}' (volume final >= {args.min_volume:,.0f} $), {len(todo)} à collecter")

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(daily_trades, known[m], tokens[m], args.min_trade): m for m in todo}
        for i, f in enumerate(as_completed(futs), 1):
            mid = futs[f]
            try:
                days = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"  échec {mid}: {e}")
                continue
            con.executemany("INSERT OR REPLACE INTO daily VALUES (?,?,?,?,?)",
                            [(mid, d, v, n, p) for d, v, n, p in days])
            con.execute("INSERT OR IGNORE INTO trades_done VALUES (?)", (mid,))
            if i % 100 == 0:
                con.commit()
                print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f} s)")
    con.commit()
    n = con.execute("SELECT COUNT(DISTINCT market_id), COUNT(*), SUM(vol) FROM daily").fetchone()
    print(f"Terminé : {n[0]} marchés, {n[1]} jours de cotation, {n[2] / 1e6:,.0f} M$ de volume")


if __name__ == "__main__":
    main()
