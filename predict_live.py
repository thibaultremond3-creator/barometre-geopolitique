"""
Prédicteur en direct : marchés géopolitiques actifs de Polymarket -> probabilité ajustée.

Pour chaque marché Oui/Non actif et assez liquide :
  - prix actuel du marché (milieu de la fourchette achat/vente, sinon dernier prix)
  - probabilité ajustée par le modèle (model_v2.json, appris sur l'historique)
  - courbe ajustée sur tout l'historique du marché
  - alerte "pic d'attention" si le volume d'hier est très au-dessus de la normale
    ET que le prix vient de monter fortement (historiquement, ces hausses sont surévaluées)

Sorties :
  out/live/predictions.csv  -> privé : prix du marché ET probabilité ajustée (pour votre suivi)
  out/live/site_data.json   -> public : uniquement la probabilité et la courbe ajustées
  data/journal.csv          -> chaque exécution ajoute une ligne horodatée par marché ;
                               score_journal.py compare ensuite au marché une fois résolu.

Usage : python predict_live.py [--tag geopolitics] [--no-history] [--no-attention]
"""
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
S = requests.Session()
S.headers.update({"Accept-Encoding": "gzip", "User-Agent": "calibration-research/0.2"})
EPS = 1e-3
JOURNAL_COLS = ["run_ts", "market_id", "event_id", "question", "end_date", "horizon_jours", "volume", "prix_marche",
                "proba_ajustee", "ecart_pts", "dans_domaine", "attention_z", "alerte", "modele"]


def get(url, params=None, retries=5):
    for i in range(retries):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


class Model:
    def __init__(self, path="model_v2.json"):
        self.m = json.loads(Path(path).read_text())

    def adjust(self, p, horizon_days):
        p = min(max(p, EPS), 1 - EPS)
        lp = math.log(p / (1 - p))
        h = math.log1p(min(max(horizon_days, 0.0), self.m.get("horizon_cap", 1e9)))
        x = {"lp": lp, "h": h, "lp_h": lp * h}
        z = self.m["beta"][0]
        for i, name in enumerate(self.m["features"]):
            z += self.m["beta"][i + 1] * (x[name] - self.m["mu"][i]) / self.m["sd"][i]
        q = 1 / (1 + math.exp(-z))
        # on n'applique qu'une fraction de la correction (prudence, validée hors échantillon)
        return p + self.m.get("shrink", 1.0) * (q - p)


def active_markets(tag, min_volume):
    out, cursor = [], None
    while True:
        params = {"closed": "false", "active": "true", "tag_slug": tag, "limit": 100}
        if cursor:
            params["after_cursor"] = cursor
        d = get(f"{GAMMA}/events/keyset", params)
        for ev in d.get("events", []):
            for m in ev.get("markets") or []:
                try:
                    outcomes = json.loads(m.get("outcomes") or "[]")
                    tokens = json.loads(m.get("clobTokenIds") or "[]")
                    prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                except (ValueError, TypeError):
                    continue
                if outcomes != ["Yes", "No"] or len(tokens) != 2 or not m.get("acceptingOrders"):
                    continue
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
                if vol < min_volume or not m.get("endDate"):
                    continue
                bid, ask = m.get("bestBid"), m.get("bestAsk")
                if bid is not None and ask is not None and 0 < float(ask) - float(bid) <= 0.10:
                    price = (float(bid) + float(ask)) / 2
                elif m.get("lastTradePrice") is not None:
                    price = float(m["lastTradePrice"])
                else:
                    price = prices[0] if prices else None
                if price is None:
                    continue
                out.append({"market_id": m["id"], "event_id": ev["id"], "event": ev.get("title"),
                            "question": m.get("question"), "condition_id": m.get("conditionId"),
                            "yes_token": tokens[0], "end_date": m["endDate"], "volume": vol, "price": price,
                            "spread": (float(ask) - float(bid)) if bid is not None and ask is not None
                            and float(ask) > float(bid) else None})
        cursor = d.get("next_cursor")
        if not cursor or not d.get("events"):
            return out


def attention(cid, yes_token, now):
    """Volume quotidien des 9 derniers jours -> z-score d'hier + variation de prix d'hier."""
    start = now - 9 * 86400
    days, cursor = {}, None
    while True:
        params = {"condition": cid, "filter_type": "CASH", "filter_amount": 25}
        params.update({"cursor": cursor} if cursor else {"limit": 1000})
        d = get(f"{DATA}/trades", params)
        rows = d.get("data") or []
        for t in rows:
            if t["timestamp"] < start:
                continue
            day = int(t["timestamp"]) // 86400
            days[day] = days.get(day, 0.0) + float(t["size"]) * float(t["price"])
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor or not rows or min(t["timestamp"] for t in rows) < start:
            break
    today = int(now) // 86400
    lv = [math.log1p(days.get(today - k, 0.0)) for k in range(1, 9)]  # hier, avant-hier, ...
    base = lv[1:]
    mean = sum(base) / len(base)
    sd = (sum((x - mean) ** 2 for x in base) / (len(base) - 1)) ** 0.5
    return (lv[0] - mean) / (sd + 0.5), days.get(today - 1, 0.0)


def history(token):
    d = get(f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": 1440})
    return d.get("history", []) if d else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="geopolitics")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--no-attention", action="store_true")
    args = ap.parse_args()

    model = Model()
    now = time.time()
    run_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    mk = active_markets(args.tag, model.m["seuil_volume_gamma"])
    print(f"{len(mk)} marchés actifs '{args.tag}' au-dessus de {model.m['seuil_volume_gamma']:,.0f} $ de volume")

    rows, site = [], []
    for i, m in enumerate(mk, 1):
        end = datetime.fromisoformat(m["end_date"].replace("Z", "+00:00")).timestamp()
        horizon = (end - now) / 86400
        in_domain = 0.03 < m["price"] < 0.97 and horizon > 0
        adj = model.adjust(m["price"], horizon) if in_domain else m["price"]

        flag, att_z, vol_y = "", None, None
        hist = [] if args.no_history else history(m["yes_token"])
        if not args.no_attention and in_domain:
            try:
                att_z, vol_y = attention(m["condition_id"], m["yes_token"], now)
            except Exception:  # noqa: BLE001
                att_z = None
            if att_z is not None and att_z >= 2 and len(hist) >= 2:
                p0, p1 = hist[-2]["p"], hist[-1]["p"]
                l0 = math.log(max(p0, EPS) / max(1 - p0, EPS))
                l1 = math.log(max(p1, EPS) / max(1 - p1, EPS))
                if l1 - l0 >= 0.4:
                    flag = "hausse médiatique : historiquement surévaluée (~6 pts)"
                elif l1 - l0 <= -0.4:
                    flag = "baisse lors d'un pic d'attention"

        curve = []
        for h in hist:
            hz = (end - h["t"]) / 86400
            p = float(h["p"])
            curve.append([datetime.fromtimestamp(h["t"], timezone.utc).strftime("%Y-%m-%d"), round(p, 3),
                          round(model.adjust(p, hz) if 0.03 < p < 0.97 and hz > 0 else p, 3)])

        row = {"run_ts": run_ts, "market_id": m["market_id"], "event_id": m["event_id"], "question": m["question"],
               "end_date": m["end_date"], "horizon_jours": round(horizon, 1), "volume": round(m["volume"]),
               "prix_marche": round(m["price"], 4), "proba_ajustee": round(adj, 4),
               "ecart_pts": round(100 * (adj - m["price"]), 1), "dans_domaine": int(in_domain),
               "attention_z": None if att_z is None else round(att_z, 2), "alerte": flag,
               "modele": model.m["version"]}
        rows.append(row)
        site.append({"id": m["market_id"], "evenement": m["event"], "question": m["question"],
                     "echeance": m["end_date"][:10], "probabilite_ajustee": round(adj, 4),
                     "alerte": flag, "prix_marche": round(m["price"], 4),
                     "spread": None if m["spread"] is None else round(m["spread"], 4),
                     "horizon_jours": round(horizon, 1), "volume": round(m["volume"]),
                     "event_id": m["event_id"], "dans_domaine": int(in_domain), "courbe": curve})
        if i % 25 == 0:
            print(f"  {i}/{len(mk)}")

    out = Path("out/live")
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: -abs(r["ecart_pts"]))
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "site_data.json").write_text(json.dumps(
        {"genere_le": run_ts, "modele": model.m["version"], "marches": site}, ensure_ascii=False))

    journal = Path("data/journal.csv")
    new = not journal.exists()
    with open(journal, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} prédictions écrites ; journal : {journal}")


if __name__ == "__main__":
    main()
