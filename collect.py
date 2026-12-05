"""
Collecte des marchés Polymarket résolus (géopolitique, politique, économie, monde)
et de leur historique de prix quotidien.

Usage :
    python collect.py                 # collecte complète
    python collect.py --min-volume 50000

Résultat : base SQLite data/polymarket.db avec deux tables :
    markets(id, event_id, event_title, question, tags, created, end_date, closed_time,
            volume, liquidity, neg_risk, yes_token, outcome)
    prices(market_id, t, p)          -- prix du "Yes", un point par jour
"""
import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

# Catégories visées
TAGS = {
    "geopolitics": 100265,
    "politics": 2,
    "economy": 100328,
    "world": 101970,
}
# Catégories exclues (sport, crypto, divertissement...)
EXCLUDED_TAG_SLUGS = {
    "sports", "crypto", "crypto-prices", "bitcoin", "ethereum", "solana", "nba", "nfl",
    "soccer", "mlb", "nhl", "tennis", "esports", "pop-culture", "celebrities", "movies",
    "music", "awards", "tweet-markets", "mentions", "weather", "games",
}

session = requests.Session()
session.headers.update({"Accept-Encoding": "gzip", "User-Agent": "calibration-research/0.1"})


def get(url, params=None, retries=5):
    for i in range(retries):
        try:
            r = session.get(url, params=params, timeout=40)
            if r.status_code == 429:
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def fetch_closed_events(tag_id):
    """Parcourt toutes les pages d'événements clos pour un tag (pagination par curseur)."""
    cursor, out = None, []
    while True:
        params = {"closed": "true", "tag_id": tag_id, "limit": 100}
        if cursor:
            params["after_cursor"] = cursor
        d = get(f"{GAMMA}/events/keyset", params)
        out.extend(d.get("events", []))
        cursor = d.get("next_cursor")
        if not cursor or not d.get("events"):
            return out


def parse_market(m, ev, tag_slugs):
    """Garde uniquement les marchés binaires Oui/Non clairement résolus."""
    try:
        outcomes = json.loads(m.get("outcomes") or "[]")
        prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        tokens = json.loads(m.get("clobTokenIds") or "[]")
    except (ValueError, TypeError):
        return None
    if outcomes != ["Yes", "No"] or len(prices) != 2 or len(tokens) != 2:
        return None
    if m.get("umaResolutionStatus") != "resolved" or not m.get("closed"):
        return None
    if prices == [1.0, 0.0]:
        outcome = 1
    elif prices == [0.0, 1.0]:
        outcome = 0
    else:
        return None  # résolution 50/50 ou ambiguë
    return {
        "id": m["id"],
        "event_id": ev["id"],
        "event_title": ev.get("title"),
        "question": m.get("question"),
        "tags": ",".join(sorted(tag_slugs)),
        "created": m.get("startDate") or m.get("createdAt"),
        "end_date": m.get("endDate"),
        "closed_time": m.get("closedTime"),
        "volume": float(m.get("volumeNum") or m.get("volume") or 0),
        "liquidity": float(m.get("liquidityNum") or 0),
        "neg_risk": int(bool(m.get("negRisk"))),
        "yes_token": tokens[0],
        "outcome": outcome,
    }


def fetch_history(token):
    d = get(f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": 1440})
    return d.get("history", []) if d else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-volume", type=float, default=10_000)
    ap.add_argument("--db", default="data/polymarket.db")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(args.db)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS markets(
            id TEXT PRIMARY KEY, event_id TEXT, event_title TEXT, question TEXT, tags TEXT,
            created TEXT, end_date TEXT, closed_time TEXT, volume REAL, liquidity REAL,
            neg_risk INTEGER, yes_token TEXT, outcome INTEGER);
        CREATE TABLE IF NOT EXISTS prices(market_id TEXT, t INTEGER, p REAL,
            PRIMARY KEY(market_id, t));
    """)

    # 1. Événements clos par catégorie
    events = {}
    for name, tag_id in TAGS.items():
        evs = fetch_closed_events(tag_id)
        print(f"[{name}] {len(evs)} événements clos")
        for ev in evs:
            events[ev["id"]] = ev

    # 2. Filtrage des marchés
    markets = []
    for ev in events.values():
        slugs = {t.get("slug") for t in ev.get("tags") or [] if t.get("slug")}
        if slugs & EXCLUDED_TAG_SLUGS:
            continue
        for m in ev.get("markets") or []:
            row = parse_market(m, ev, slugs)
            if row and row["volume"] >= args.min_volume:
                markets.append(row)
    print(f"{len(events)} événements uniques -> {len(markets)} marchés binaires résolus "
          f"(volume >= {args.min_volume:,.0f} $)")

    con.executemany(
        "INSERT OR REPLACE INTO markets VALUES (:id,:event_id,:event_title,:question,:tags,"
        ":created,:end_date,:closed_time,:volume,:liquidity,:neg_risk,:yes_token,:outcome)",
        markets)
    con.commit()

    # 3. Historique de prix (on saute les marchés déjà collectés)
    done = {r[0] for r in con.execute("SELECT DISTINCT market_id FROM prices")}
    todo = [m for m in markets if m["id"] not in done]
    print(f"Historique de prix à collecter : {len(todo)} marchés")
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch_history, m["yes_token"]): m["id"] for m in todo}
        for i, f in enumerate(as_completed(futs), 1):
            mid = futs[f]
            try:
                hist = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"  échec {mid}: {e}")
                continue
            con.executemany("INSERT OR IGNORE INTO prices VALUES (?,?,?)",
                            [(mid, int(h["t"]), float(h["p"])) for h in hist])
            if i % 200 == 0:
                con.commit()
                print(f"  {i}/{len(todo)}")
    con.commit()
    n = con.execute("SELECT COUNT(DISTINCT market_id), COUNT(*) FROM prices").fetchone()
    print(f"Terminé : {n[0]} marchés avec historique, {n[1]} points de prix")


if __name__ == "__main__":
    main()
