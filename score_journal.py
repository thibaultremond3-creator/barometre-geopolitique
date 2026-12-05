"""
Score du journal de prédictions : bat-on Polymarket sur la durée ?

Pour chaque marché du journal qui est maintenant résolu, compare la probabilité ajustée
et le prix du marché AU MOMENT de chaque prédiction, avec le score de Brier
(moyenne de (proba - issue)², plus bas = meilleur). Chaque marché pèse le même poids.

Usage : python score_journal.py   -> affiche le bilan global et par mois, écrit out/live/score.json
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from predict_live import GAMMA, get


def resolutions(ids):
    res = {}
    ids = list(ids)
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        for m in get(f"{GAMMA}/markets", [("id", x) for x in chunk] + [("limit", 50), ("closed", "true")]) or []:
            if not m.get("closed") or m.get("umaResolutionStatus") != "resolved":
                continue
            prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            if prices == [1.0, 0.0]:
                res[str(m["id"])] = 1
            elif prices == [0.0, 1.0]:
                res[str(m["id"])] = 0
    return res


def main():
    rows = list(csv.DictReader(open("data/journal.csv")))
    rows = [r for r in rows if r["dans_domaine"] == "1"]
    res = resolutions({r["market_id"] for r in rows})
    by_market = defaultdict(list)
    for r in rows:
        if r["market_id"] in res:
            y = res[r["market_id"]]
            by_market[r["market_id"]].append(((float(r["prix_marche"]) - y) ** 2,
                                              (float(r["proba_ajustee"]) - y) ** 2, r["end_date"][:7], r["event_id"]))
    if not by_market:
        print(f"{len(rows)} prédictions, aucun marché encore résolu.")
        return
    per = {m: (sum(a for a, *_ in v) / len(v), sum(b for _, b, *_ in v) / len(v), v[0][2], v[0][3])
           for m, v in by_market.items()}
    bm = sum(a for a, *_ in per.values()) / len(per)
    bq = sum(b for _, b, *_ in per.values()) / len(per)
    # intervalle de confiance par bootstrap sur les événements
    ev = defaultdict(list)
    for a, b, _, e in per.values():
        ev[e].append(a - b)
    keys = list(ev)
    boots = []
    for _ in range(2000):
        s = [x for k in random.choices(keys, k=len(keys)) for x in ev[k]]
        boots.append(sum(s) / len(s))
    boots.sort()
    monthly = defaultdict(list)
    for a, b, mo, _ in per.values():
        monthly[mo].append(a - b)
    out = {"marches_resolus": len(per), "evenements": len(keys), "brier_marche": round(bm, 5),
           "brier_modele": round(bq, 5), "gain_pct": round(100 * (bm - bq) / bm, 2),
           "ic95_gain_abs": [round(boots[50], 5), round(boots[1949], 5)],
           "par_mois_resolution": {k: {"marches": len(v), "gain_moyen": round(sum(v) / len(v), 5)}
                                   for k, v in sorted(monthly.items())}}
    Path("out/live").mkdir(parents=True, exist_ok=True)
    Path("out/live/score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
