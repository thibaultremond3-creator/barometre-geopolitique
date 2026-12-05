"""
Construit out/site/data.json pour le site public.

Pour chaque question suivie : cote du marché, notre probabilité ajustée, écart, et un
INDICE D'OPPORTUNITÉ (0-100) qui résume si l'écart est exploitable :
  - écart net du coût d'entrée (demi-fourchette achat/vente) ;
  - concordance avec l'historique des marchés comparables (calibration_grid.json) ;
  - échéance (à moins d'un mois, le marché est bien calibré : signal réduit) ;
  - emballement médiatique récent (hausse + pic de volume : historiquement surévaluée).
L'indice est expérimental : aucun gain significatif n'est prouvé à ce jour.

Entrées : data/journal.csv, out/live/site_data.json, calibration_grid.json
Usage   : python build_site_data.py
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from predict_live import GAMMA, get

N_CURVE = 60
H_BANDS = [(-1, 30, "< 1 mois"), (30, 90, "1-3 mois"), (90, 180, "3-6 mois"), (180, 365, "6-12 mois")]
P_BANDS = [(0.03, 0.15, "3-15 %"), (0.15, 0.35, "15-35 %"), (0.35, 0.65, "35-65 %"), (0.65, 0.85, "65-85 %"),
           (0.85, 0.97, "85-97 %")]
GRID = {(r["horizon"], r["tranche"]): r for r in json.loads(Path("calibration_grid.json").read_text())}


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def sg(x, d=1):
    return ("+" if x > 0 else "−" if x < 0 else "") + fr(abs(x), d)


def cell_for(price, horizon):
    h = next((lab for a, b, lab in H_BANDS if a < horizon <= b), None)
    t = next((lab for a, b, lab in P_BANDS if a < price <= b), None)
    return GRID.get((h, t)) if h and t else None


def signal_v2(price, adj, horizon, spread, alerte):
    """Ancien indice (jusqu'au 5 déc. 2026), fondé sur la correction d'échéance. Conservé pour rejouer le simulateur."""
    gap = 100 * (adj - price)
    cell = cell_for(price, horizon)
    f = []
    if abs(gap) < 0.5:
        f.append({"s": "=", "t": "Pas de décalage notable",
                  "d": "À ce niveau de cote et à cette échéance, le modèle ne trouve rien à corriger."})
    else:
        f.append({"s": "+", "t": f"Le modèle déplace la cote de {sg(gap)} pts",
                  "d": f"À {round(horizon)} jours de l'échéance et à ce niveau de cote, les marchés échus du même type se sont "
                       f"réalisés {'plus' if gap > 0 else 'moins'} souvent qu'annoncé. Par prudence, seule la moitié de la "
                       f"correction apprise est appliquée."})
    cost = 100 * spread / 2 if spread is not None else 1.5
    net = max(0.0, abs(gap) - cost)
    score = min(60.0, net * 6)
    f.append({"s": "-" if cost >= 1.5 else "=", "t": f"Coût d'entrée : {fr(cost)} pt" + ("s" if cost >= 2 else ""),
              "d": (f"La fourchette achat/vente est de {fr(100 * spread)} pts : il faut en payer la moitié pour entrer. "
                    if spread is not None else "Fourchette achat/vente inconnue : coût estimé par défaut. ")
                   + f"Écart net restant : {fr(net)} pts."})
    if cell:
        c, n = cell["ecart_pts"], cell["n_evenements"]
        desc = (f"Sur {n} événements comparables (échéance {cell['horizon']}, cote {cell['tranche']}), la cote moyenne était de "
                f"{fr(100 * cell['prix_moyen'])} % et l'événement s'est produit {fr(100 * cell['frequence_reelle'])} % du temps.")
        if abs(gap) >= 0.5 and abs(c) >= 3 and c * gap > 0:
            score += 25 if n >= 50 else 10
            f.append({"s": "+", "t": "L'historique va dans le même sens" + ("" if n >= 50 else " (peu de cas)"), "d": desc})
        elif abs(gap) >= 0.5 and abs(c) >= 3 and c * gap < 0:
            score *= 0.4
            f.append({"s": "-", "t": "L'historique contredit le modèle",
                      "d": desc + " Le modèle, trop simple, corrige ici dans le sens inverse : signal fortement réduit."})
        else:
            f.append({"s": "=", "t": "Historique neutre", "d": desc + " Le marché y était à peu près juste."})
    else:
        f.append({"s": "=", "t": "Pas d'historique comparable",
                  "d": "Trop peu de marchés échus à cette échéance pour confirmer ou contredire le modèle."})
    if horizon < 30:
        score *= 0.5
        f.append({"s": "-", "t": "Échéance proche",
                  "d": "À moins d'un mois de l'échéance, le marché est historiquement très bien calibré : signal divisé par deux."})
    if alerte.startswith("hausse"):
        if gap > 0:
            score *= 0.5
            f.append({"s": "-", "t": "Emballement médiatique récent",
                      "d": "La cote vient de bondir avec un pic de volume. Historiquement, ces hausses vont environ 7 pts trop "
                           "loin et se dégonflent en une semaine : mauvais moment pour suivre la hausse."})
        else:
            score += 15
            f.append({"s": "+", "t": "Emballement médiatique récent",
                      "d": "La cote vient de bondir avec un pic de volume. Historiquement, ces hausses vont environ 7 pts trop "
                           "loin et se dégonflent en une semaine."})
    if spread is not None and spread > 0.06:
        score = min(score, 30)
        f.append({"s": "-", "t": "Marché peu liquide", "d": "Fourchette large : l'entrée et la sortie coûtent cher. Indice plafonné."})
    score = int(round(max(0, min(100, score))))
    niveau = "Fort" if score >= 75 else "Modéré" if score >= 50 else "Faible" if score >= 25 else "Aucun"
    sens = None if abs(gap) < 0.5 else ("oui" if gap > 0 else "non")
    return score, sens, niveau, f, cell


def niveau_de(score):
    return "Fort" if score >= 75 else "Modéré" if score >= 50 else "Faible" if score >= 25 else "Aucun"


def parse_emb(alerte):
    """'emballement|j=2|saut=12.3|vol=2.8|media=3.1|exces=5.2' -> dict (ou None)."""
    if not alerte or not alerte.startswith("emballement|"):
        return None
    return {k: float(v) for k, v in (x.split("=") for x in alerte.split("|")[1:])}


def signal(price, adj, horizon, spread, emb=None, media=None):
    """Indice actuel, recentré sur les EMBALLEMENTS : forte hausse récente + pic d'attention.
    Sans emballement, la seule correction d'échéance ne peut pas dépasser 49 (signal faible)."""
    med_txt = None
    if media and media.get("ratio"):
        med_txt = (f"Hier : {media['n']:,} {media['source']} sur « {media['sujet']} », soit {fr(media['ratio'])} fois la normale "
                   f"des 7 jours précédents.").replace(",", " ", 1) if media["n"] >= 1000 else \
                  f"Hier : {media['n']} {media['source']} sur « {media['sujet']} », soit {fr(media['ratio'])} fois la normale des 7 jours précédents."
    if not emb:
        score, sens, _, f, cell = signal_v2(price, adj, horizon, spread, "")
        if score > 49:
            score = 49
            f.append({"s": "-", "t": "Pas d'emballement : indice plafonné",
                      "d": "La correction d'échéance seule n'a pas fait ses preuves dans notre suivi. Sans hausse brutale "
                           "accompagnée d'un pic d'attention, l'indice ne dépasse pas 49."})
        if med_txt:
            hot = media["z"] >= 2
            f.append({"s": "=", "t": "Forte couverture, mais pas de bond de la cote" if hot else "Couverture médiatique normale",
                      "d": med_txt + (" Le sujet est très suivi, sans que la cote ait bondi : rien à corriger." if hot else "")})
        return score, sens, niveau_de(score), f, cell
    cell = cell_for(price, horizon)
    cost = 100 * spread / 2 if spread is not None else 1.5
    net = max(0.0, emb["exces"] - cost)
    score = min(60.0, net * 9)
    vol_ok = emb.get("vol") is not None and emb["vol"] >= 2
    med_ok = emb.get("media") is not None and emb["media"] >= 2
    age = "aujourd'hui" if emb["j"] < 1 else f"il y a {round(emb['j'])} jour" + ("s" if round(emb["j"]) > 1 else "")
    f = [{"s": "+", "t": f"Emballement : la cote a bondi de {sg(emb['saut'])} pts {age}",
          "d": f"Sur 199 hausses de ce type déjà échues, l'événement s'est produit environ 7 pts moins souvent que la cote ne "
               f"l'indiquait, et la cote est redescendue de 8,7 pts en une semaine. Nous retirons {fr(emb['exces'])} pts "
               f"(au plus la moitié du bond, de moins en moins chaque jour)."}]
    f.append({"s": "+" if vol_ok else "=", "t": "Pic de volume échangé" if vol_ok else "Volume échangé sans pic net",
              "d": "Le volume du jour du bond était très au-dessus de la normale du marché." if vol_ok
              else "Le volume n'a pas nettement dépassé la normale ce jour-là."})
    f.append({"s": "+" if med_ok else "=", "t": "Pic médiatique confirmé" if med_ok else "Pas de pic médiatique mesuré",
              "d": (med_txt or "Pas de mesure de couverture disponible pour ce sujet.")})
    score += 20 if (vol_ok and med_ok) else 10
    f.append({"s": "-" if cost >= 1.5 else "=", "t": f"Coût d'entrée : {fr(cost)} pt" + ("s" if cost >= 2 else ""),
              "d": f"Demi-fourchette à payer pour entrer. Excès net restant : {fr(net)} pts."})
    if spread is not None and spread > 0.06:
        score = min(score, 30)
        f.append({"s": "-", "t": "Marché peu liquide", "d": "Fourchette large : l'entrée et la sortie coûtent cher. Indice plafonné."})
    score = int(round(max(0, min(100, score))))
    return score, "non", niveau_de(score), f, cell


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


def bilan_from_journal(journal):
    res = resolutions({r["market_id"] for r in journal})
    per = defaultdict(list)
    for r in journal:
        if r["market_id"] in res:
            y = res[r["market_id"]][0]
            per[r["market_id"]].append(((float(r["prix_marche"]) - y) ** 2, (float(r["proba_ajustee"]) - y) ** 2,
                                        r["event_id"], float(r["proba_ajustee"]), r["run_ts"], float(r["prix_marche"])))
    rows = []
    for mid, v in per.items():
        y, day, q = res[mid]
        last = max(v, key=lambda x: x[4])
        rows.append({"question": q, "issue": y, "resolu_le": day, "event": v[0][2],
                     "b_marche": sum(a for a, *_ in v) / len(v), "b_modele": sum(b for _, b, *_ in v) / len(v),
                     "proba": round(last[3], 4), "prix": round(last[5], 4)})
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
        acc, cum = 0.0, []
        for i, r in enumerate(rows, 1):
            acc += r["b_marche"] - r["b_modele"]
            cum.append(round(100 * acc / i / bm, 2))
        bilan.update({"brier_marche": round(bm, 5), "brier_modele": round(bq, 5), "gain_pct": round(100 * (bm - bq) / bm, 1),
                      "ic95_gain_pct": [round(100 * boots[50] / bm, 1), round(100 * boots[1949] / bm, 1)],
                      "evolution_pct": cum})
    resolus = [{"q": r["question"], "le": r["resolu_le"], "issue": "Oui" if r["issue"] else "Non", "proba": r["proba"],
                "prix": r["prix"]} for r in reversed(rows)][:60]
    return bilan, resolus


def main():
    journal = [r for r in csv.DictReader(open("data/journal.csv")) if r["dans_domaine"] == "1"]
    runs = sorted({r["run_ts"] for r in journal})
    live = json.loads(Path("out/live/site_data.json").read_text())
    bilan, resolus = bilan_from_journal(journal)

    marches = []
    for m in live["marches"]:
        if not m.get("dans_domaine"):
            continue
        score, sens, niveau, facteurs, cell = signal(m["prix_marche"], m["probabilite_ajustee"], m["horizon_jours"],
                                                     m["spread"], m.get("emb"), m.get("media"))
        marches.append({
            "id": m["id"], "q": m["question"], "ev": m["evenement"], "ech": m["echeance"], "h": round(m["horizon_jours"]),
            "vol": m["volume"], "prix": m["prix_marche"], "proba": m["probabilite_ajustee"],
            "ecart": round(100 * (m["probabilite_ajustee"] - m["prix_marche"]), 1),
            "spread": m["spread"], "score": score, "sens": sens, "niveau": niveau, "facteurs": facteurs,
            "comp": None if not cell else {"h": cell["horizon"], "t": cell["tranche"], "prix": cell["prix_moyen"],
                                           "reel": cell["frequence_reelle"], "n": cell["n_evenements"]},
            "alerte": bool(m.get("emb")), "emb": m.get("emb"), "media": m.get("media"), "courbe": m["courbe"][-N_CURVE:]})
    marches.sort(key=lambda x: (-x["score"], -x["vol"]))

    out = {"maj": live["genere_le"], "modele": live["modele"], "debut_suivi": runs[0][:10] if runs else None,
           "executions": len({r[:10] for r in runs}), "bilan": bilan, "resolus": resolus, "marches": marches}
    Path("out/site").mkdir(parents=True, exist_ok=True)
    Path("out/site/data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    lv = defaultdict(int)
    for m in marches:
        lv[m["niveau"]] += 1
    print(len(marches), "marchés ;", dict(lv), "; bilan :", {k: v for k, v in bilan.items() if k != "evolution_pct"})


if __name__ == "__main__":
    main()
