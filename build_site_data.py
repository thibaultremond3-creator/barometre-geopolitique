"""
Construit out/site/data.json pour le site public de suivi.

Le site n'affiche QUE nos probabilités ajustées, jamais les cotes du marché, ni de lien.
Le bilan face au marché est donné en agrégé (score de Brier global), sans cote par événement.

Entrées : data/journal.csv, out/live/site_data.json, out/live/predictions_<date>.csv (le plus récent)
Usage   : python build_site_data.py [nb_evenements=12]
"""
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from predict_live import GAMMA, get

N_EVENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
DAYS_CURVE = 120


def resolutions(ids):
    res = {}
    ids = list(ids)
    for i in range(0, len(ids), 50):
        for m in get(f"{GAMMA}/markets", [("id", x) for x in ids[i:i + 50]] + [("limit", 50), ("closed", "true")]) or []:
            if m.get("umaResolutionStatus") != "resolved":
                continue
            p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            y = 1 if p == [1.0, 0.0] else 0 if p == [0.0, 1.0] else None
            if y is not None:
                res[str(m["id"])] = (y, (m.get("closedTime") or m.get("endDate") or "")[:10], m.get("question"))
    return res


def main():
    journal = [r for r in csv.DictReader(open("data/journal.csv")) if r["dans_domaine"] == "1"]
    runs = sorted({r["run_ts"] for r in journal})
    live = json.loads(Path("out/live/site_data.json").read_text())
    latest = sorted(Path("out/live").glob("predictions_*.csv"))[-1]
    pred = {r["market_id"]: r for r in csv.DictReader(open(latest))}

    # ---- bilan sur les marchés résolus ----
    res = resolutions({r["market_id"] for r in journal})
    per = defaultdict(list)
    for r in journal:
        if r["market_id"] in res:
            y = res[r["market_id"]][0]
            per[r["market_id"]].append(((float(r["prix_marche"]) - y) ** 2, (float(r["proba_ajustee"]) - y) ** 2,
                                        r["event_id"], float(r["proba_ajustee"]), r["run_ts"]))
    rows = []
    for mid, v in per.items():
        y, day, q = res[mid]
        last = max(v, key=lambda x: x[4])
        rows.append({"id": mid, "question": q, "issue": y, "resolu_le": day,
                     "b_marche": sum(a for a, *_ in v) / len(v), "b_modele": sum(b for _, b, *_ in v) / len(v),
                     "event": v[0][2], "derniere_proba": round(last[3], 4), "n_jours": len(v)})
    rows.sort(key=lambda r: r["resolu_le"])
    bilan = {"marches_resolus": len(rows), "evenements": len({r["event"] for r in rows})}
    if rows:
        bm = sum(r["b_marche"] for r in rows) / len(rows)
        bq = sum(r["b_modele"] for r in rows) / len(rows)
        ev = defaultdict(list)
        for r in rows:
            ev[r["event"]].append(r["b_marche"] - r["b_modele"])
        keys = list(ev)
        random.seed(1)
        boots = sorted(
            (lambda s: sum(s) / len(s))([x for k in random.choices(keys, k=len(keys)) for x in ev[k]]) for _ in range(2000))
        bilan.update({"brier_marche": round(bm, 5), "brier_modele": round(bq, 5),
                      "gain_pct": round(100 * (bm - bq) / bm, 1),
                      "ic95_gain_pct": [round(100 * boots[50] / bm, 1), round(100 * boots[1949] / bm, 1)]})
        # gain cumulé dans le temps (par date de résolution)
        acc, cum = 0.0, []
        for i, r in enumerate(rows, 1):
            acc += r["b_marche"] - r["b_modele"]
            cum.append({"date": r["resolu_le"], "n": i, "gain_moyen": round(acc / i, 5)})
        bilan["evolution"] = cum
    resolus = [{"question": r["question"], "resolu_le": r["resolu_le"], "issue": "Oui" if r["issue"] else "Non",
                "notre_proba": r["derniere_proba"]} for r in reversed(rows)][:60]

    # ---- événements suivis : les plus actifs ----
    by_event = defaultdict(list)
    for m in live["marches"]:
        p = pred.get(m["id"])
        if not p or p["dans_domaine"] != "1":
            continue
        by_event[(p["event_id"], m["evenement"])].append((float(p["volume"]), m))
    ranked = sorted(by_event.items(), key=lambda kv: -sum(v for v, _ in kv[1]))[:N_EVENTS]
    events = []
    for (eid, title), lst in ranked:
        lst.sort(key=lambda x: x[1]["echeance"])
        events.append({"id": eid, "titre": title, "marches": [{
            "id": m["id"], "question": m["question"], "echeance": m["echeance"],
            "proba": m["probabilite_ajustee"], "alerte": m["alerte"],
            "courbe": m["courbe_ajustee"][-DAYS_CURVE:]} for _, m in lst[:8]]})

    out = {"maj": live["genere_le"], "modele": live["modele"], "debut_suivi": runs[0][:10] if runs else None,
           "executions": len(runs), "marches_suivis": sum(1 for r in pred.values() if r["dans_domaine"] == "1"),
           "bilan": bilan, "resolus": resolus, "evenements": events}
    Path("out/site").mkdir(parents=True, exist_ok=True)
    Path("out/site/data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps({k: v for k, v in out.items() if k not in ("evenements", "resolus")}, ensure_ascii=False)[:800])
    print("événements:", [e["titre"] for e in events])


if __name__ == "__main__":
    main()
