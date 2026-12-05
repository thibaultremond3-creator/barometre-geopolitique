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
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from media import media_for_events

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
S = requests.Session()
S.headers.update({"Accept-Encoding": "gzip", "User-Agent": "calibration-research/0.2"})
EPS = 1e-3
MODEL_TAG = "v3-horizon+emb1"   # correction d'échéance + détection des emballements médiatiques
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


def daily_volumes(cid, now, days=16):
    """Volume échangé par jour UTC (YYYYMMDD -> $) sur les derniers jours."""
    start = now - days * 86400
    vols, cursor = {}, None
    while True:
        params = {"condition": cid, "filter_type": "CASH", "filter_amount": 25}
        params.update({"cursor": cursor} if cursor else {"limit": 1000})
        d = get(f"{DATA}/trades", params)
        rows = d.get("data") or []
        for t in rows:
            if t["timestamp"] < start:
                continue
            day = datetime.fromtimestamp(int(t["timestamp"]), timezone.utc).strftime("%Y%m%d")
            vols[day] = vols.get(day, 0.0) + float(t["size"]) * float(t["price"])
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor or not rows or min(t["timestamp"] for t in rows) < start:
            break
    return vols


def vol_z(vols, day):
    """z-score du volume d'un jour (datetime) par rapport aux 7 jours précédents."""
    lv = math.log1p(vols.get(day.strftime("%Y%m%d"), 0.0))
    base = [math.log1p(vols.get((day - timedelta(days=k)).strftime("%Y%m%d"), 0.0)) for k in range(1, 8)]
    mean = sum(base) / len(base)
    sd = (sum((x - mean) ** 2 for x in base) / (len(base) - 1)) ** 0.5
    return (lv - mean) / (sd + 0.5)


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def find_surge(hist, vols, med, price, now):
    """Cherche un EMBALLEMENT dans les 7 derniers jours : forte hausse de la cote en un jour (>= 0,4 en logit,
    soit ~10 pts autour de 50 %, et au moins 5 pts), le même jour qu'un pic d'attention (volume échangé, articles de presse ou
    pages vues Wikipédia : z >= 2), et dont plus de la moitié tient encore.
    Historiquement, ces hausses vont ~7 pts trop loin et se dégonflent en une semaine : on retire donc
    jusqu'à 7 pts (au plus la moitié du saut), dégressif sur 7 jours."""
    best = None
    for i in range(max(1, len(hist) - 7), len(hist)):
        p0, p1, t1 = float(hist[i - 1]["p"]), float(hist[i]["p"]), hist[i]["t"]
        if logit(p1) - logit(p0) < 0.4 or p1 - p0 < 0.05 or price < p0 + 0.5 * (p1 - p0):
            continue
        day = datetime.fromtimestamp(t1, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        keys = [day.strftime("%Y%m%d"), (day - timedelta(days=1)).strftime("%Y%m%d")]
        vz = max(vol_z(vols, day), vol_z(vols, day - timedelta(days=1))) if vols else None
        pz = max((med["presse"][k]["z"] for k in keys if k in med.get("presse", {})), default=None) if med else None
        wz = max((med["wiki"][k]["z"] for k in keys if k in med.get("wiki", {})), default=None) if med else None
        mz = max((z for z in (pz, wz) if z is not None), default=None)
        if not ((vz is not None and vz >= 2) or (mz is not None and mz >= 2)):
            continue
        age = max(0.0, (now - t1) / 86400)
        exces = min(0.07, 0.5 * (p1 - p0)) * max(0.0, 1 - age / 7)
        if exces >= 0.005:
            best = {"j": round(age, 1), "saut": round(100 * (p1 - p0), 1), "vol": None if vz is None else round(vz, 1),
                    "media": None if mz is None else round(mz, 1), "exces": round(100 * exces, 1)}
    return best


def history(token):
    d = get(f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": 1440})
    return d.get("history", []) if d else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="geopolitics")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--max-events", type=int, default=80)
    args = ap.parse_args()

    model = Model()
    now = time.time()
    run_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    mk = active_markets(args.tag, model.m["seuil_volume_gamma"])
    print(f"{len(mk)} marchés actifs '{args.tag}' au-dessus de {model.m['seuil_volume_gamma']:,.0f} $ de volume")

    # horizon et domaine de chaque marché
    for m in mk:
        m["end_ts"] = datetime.fromisoformat(m["end_date"].replace("Z", "+00:00")).timestamp()
        m["horizon"] = (m["end_ts"] - now) / 86400
        m["in_domain"] = 0.03 < m["price"] < 0.97 and m["horizon"] > 0

    # signal médiatique des événements les plus suivis
    medias = {}
    if not args.no_media:
        ev_vol, ev_title = {}, {}
        for m in mk:
            if m["in_domain"]:
                ev_vol[m["event_id"]] = ev_vol.get(m["event_id"], 0) + m["volume"]
                ev_title[m["event_id"]] = m["event"]
        top = sorted(ev_vol, key=lambda e: -ev_vol[e])[:args.max_events]
        try:
            medias = media_for_events([(e, ev_title[e]) for e in top])
        except Exception as e:  # noqa: BLE001
            print(f"médias indisponibles : {e}")
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    ykey = (today - timedelta(days=1)).strftime("%Y%m%d")

    rows, site, media_rows = [], [], []
    for eid, rec in medias.items():
        for src in ("presse", "wiki"):
            if ykey in rec[src]:
                media_rows.append({"date": ykey, "event_id": eid, "source": src, "requete": rec["mots"] if src == "presse"
                                   else rec["article"], **rec[src][ykey]})
    for i, m in enumerate(mk, 1):
        end, horizon, in_domain = m["end_ts"], m["horizon"], m["in_domain"]
        adj = model.adjust(m["price"], horizon) if in_domain else m["price"]

        flag, att_z, emb = "", None, None
        hist = [] if args.no_history else history(m["yes_token"])
        med = medias.get(m["event_id"])
        if not args.no_attention and in_domain:
            try:
                vols = daily_volumes(m["condition_id"], now)
                att_z = vol_z(vols, today - timedelta(days=1))
            except Exception:  # noqa: BLE001
                vols = None
            if len(hist) >= 2:
                emb = find_surge(hist, vols, med, m["price"], now)
            if emb:
                adj = max(EPS, m["price"] - emb["exces"] / 100)  # la hausse récente est jugée excessive
                flag = "emballement|" + "|".join(f"{k}={v}" for k, v in emb.items() if v is not None)

        curve = []
        for h in hist:
            hz = (end - h["t"]) / 86400
            p = float(h["p"])
            curve.append([datetime.fromtimestamp(h["t"], timezone.utc).strftime("%Y-%m-%d"), round(p, 3),
                          round(model.adjust(p, hz) if 0.03 < p < 0.97 and hz > 0 else p, 3)])
        if emb and curve:
            curve[-1][2] = round(adj, 3)

        msum = None
        if med:
            for src, lab in (("presse", "articles de presse"), ("wiki", "vues Wikipédia")):
                if ykey in med[src]:
                    msum = {"source": lab, "sujet": med["mots"] if src == "presse" else med["article"], **med[src][ykey]}
                    break
        row = {"run_ts": run_ts, "market_id": m["market_id"], "event_id": m["event_id"], "question": m["question"],
               "end_date": m["end_date"], "horizon_jours": round(horizon, 1), "volume": round(m["volume"]),
               "prix_marche": round(m["price"], 4), "proba_ajustee": round(adj, 4),
               "ecart_pts": round(100 * (adj - m["price"]), 1), "dans_domaine": int(in_domain),
               "attention_z": None if att_z is None else round(att_z, 2), "alerte": flag,
               "modele": MODEL_TAG}
        rows.append(row)
        site.append({"id": m["market_id"], "evenement": m["event"], "question": m["question"],
                     "echeance": m["end_date"][:10], "probabilite_ajustee": round(adj, 4),
                     "alerte": flag, "emb": emb, "media": msum, "prix_marche": round(m["price"], 4),
                     "spread": None if m["spread"] is None else round(m["spread"], 4),
                     "horizon_jours": round(horizon, 1), "volume": round(m["volume"]),
                     "event_id": m["event_id"], "dans_domaine": int(in_domain), "courbe": curve})
        if i % 25 == 0:
            print(f"  {i}/{len(mk)}")

    if media_rows:
        mf = Path("data/media.csv")
        new = not mf.exists()
        with open(mf, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["date", "event_id", "source", "requete", "n", "z", "ratio"])
            if new:
                w.writeheader()
            w.writerows(media_rows)

    out = Path("out/live")
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: -abs(r["ecart_pts"]))
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "site_data.json").write_text(json.dumps(
        {"genere_le": run_ts, "modele": MODEL_TAG, "marches": site}, ensure_ascii=False))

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
