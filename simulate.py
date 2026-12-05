"""
Simulateur de portefeuille fictif (aucun ordre réel) : que vaudraient 100 $ si l'on avait
suivi l'indice d'opportunité depuis le début du suivi ?

La simulation est REJOUÉE entièrement à chaque exécution, à partir de data/journal.csv
(un relevé par jour) : elle n'a donc pas d'état à sauvegarder.

Règles :
  - capital de départ : 100 $ ; mise fixe de 10 $ par position, tant qu'il reste du cash ;
  - l'indice est calculé avec les règles en vigueur à la date du relevé : jusqu'au 5 déc. 2026,
    correction d'échéance ; ensuite, indice recentré sur les emballements médiatiques ;
  - ENTRÉE : au premier relevé du jour où l'indice atteint 50 (modéré ou fort), une seule
    position par événement ; on achète le Oui si notre estimation est au-dessus de la cote,
    le Non sinon, au prix de la cote + le coût d'entrée (1,5 pt, demi-fourchette par défaut) ;
  - SORTIE : quand un relevé montre que la cote a rejoint notre estimation d'entrée (vente à
    la cote − coût), ou à la résolution du marché (1 $ ou 0 $ par part) ;
  - les positions ouvertes sont valorisées à la cote actuelle du marché (prix milieu, en direct).

Usage : python simulate.py   -> out/sim/sim.json
"""
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from build_site_data import parse_emb, signal, signal_v2
from predict_live import GAMMA, get

CAPITAL, MISE, SEUIL, COUT = 100.0, 10.0, 50, 0.015


def sig(r):
    """(indice, sens) d'une ligne du journal, avec les règles en vigueur à sa date."""
    px, adj, h = float(r["prix_marche"]), float(r["proba_ajustee"]), float(r["horizon_jours"])
    if "+emb" in r["modele"]:      # depuis le 5 déc. 2026 : indice recentré sur les emballements
        return signal(px, adj, h, None, parse_emb(r["alerte"]))[:2]
    return signal_v2(px, adj, h, None, r["alerte"])[:2]


def market_states(ids):
    """Cote actuelle (ouverts) et issue (résolus) des marchés donnés."""
    live, res = {}, {}
    ids = list(ids)
    for i in range(0, len(ids), 50):
        chunk = [("id", x) for x in ids[i:i + 50]] + [("limit", 50)]
        for m in get(f"{GAMMA}/markets", chunk) or []:
            bid, ask, last = m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice")
            if bid is not None and ask is not None and 0 < float(ask) - float(bid) <= 0.10:
                live[str(m["id"])] = (float(bid) + float(ask)) / 2
            elif last is not None:
                live[str(m["id"])] = float(last)
        for m in get(f"{GAMMA}/markets", chunk + [("closed", "true")]) or []:
            p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            if m.get("umaResolutionStatus") == "resolved" and p in ([1.0, 0.0], [0.0, 1.0]):
                res[str(m["id"])] = (int(p[0]), (m.get("closedTime") or m.get("endDate") or "")[:10])
    return live, res


def main():
    rows = [r for r in csv.DictReader(open("data/journal.csv")) if r["dans_domaine"] == "1"]
    # un relevé par jour : le premier de chaque date
    first_run = {}
    for r in rows:
        d = r["run_ts"][:10]
        first_run[d] = min(first_run.get(d, r["run_ts"]), r["run_ts"])
    snaps = defaultdict(dict)
    for r in rows:
        if r["run_ts"] == first_run[r["run_ts"][:10]]:
            snaps[r["run_ts"][:10]][r["market_id"]] = r
    days = sorted(snaps)

    # 1re passe : quelles positions seraient ouvertes (sans connaître les issues)
    cand = set()
    for d in days:
        for mid, r in snaps[d].items():
            if sig(r)[0] >= SEUIL:
                cand.add(mid)
    live, res = market_states(cand)

    cash, open_pos, closed, equity = CAPITAL, {}, [], []
    last_price = {}

    def settle(p, exit_price, date, motif):
        nonlocal cash
        proceeds = p["parts"] * exit_price
        cash += proceeds
        closed.append({**p, "sortie_le": date, "prix_sortie": round(exit_price, 4), "motif": motif,
                       "pnl": round(proceeds - p["mise"], 2)})

    for d in days:
        snap = snaps[d]
        for mid, r in snap.items():
            last_price[mid] = float(r["prix_marche"])
        # résolutions survenues avant ce relevé
        for mid in list(open_pos):
            if mid in res and res[mid][1] <= d:
                p = open_pos.pop(mid)
                y = res[mid][0]
                settle(p, float(y if p["cote"] == "Oui" else 1 - y), res[mid][1], "résolution")
        # sorties : la cote a rejoint notre estimation d'entrée
        for mid in list(open_pos):
            if mid in snap:
                p, px = open_pos[mid], float(snap[mid]["prix_marche"])
                side_px = px if p["cote"] == "Oui" else 1 - px
                if side_px >= p["cible"]:
                    settle(open_pos.pop(mid), max(0.0, side_px - COUT), d, "cible atteinte")
        # entrées, par indice décroissant
        sigs = []
        for mid, r in snap.items():
            px, adj = float(r["prix_marche"]), float(r["proba_ajustee"])
            sc, sens = sig(r)
            if sc >= SEUIL and sens:
                sigs.append((sc, mid, r, px, adj, sens))
        held_events = {p["event"] for p in open_pos.values()} | {c["event"] for c in closed}
        for sc, mid, r, px, adj, sens in sorted(sigs, key=lambda x: -x[0]):
            if cash < MISE or mid in open_pos or r["event_id"] in held_events or mid in res and res[mid][1] <= d:
                continue
            entry = (px if sens == "oui" else 1 - px) + COUT
            open_pos[mid] = {"id": mid, "event": r["event_id"], "q": r["question"], "cote": "Oui" if sens == "oui" else "Non",
                             "entree_le": d, "prix_entree": round(entry, 4), "cible": round(adj if sens == "oui" else 1 - adj, 4),
                             "mise": MISE, "parts": MISE / entry, "indice": sc, "echeance": r["end_date"][:10]}
            held_events.add(r["event_id"])
            cash -= MISE
        val = sum(p["parts"] * (last_price[m] if p["cote"] == "Oui" else 1 - last_price[m]) for m, p in open_pos.items())
        equity.append([d, round(cash + val, 2)])

    # aujourd'hui : résolutions depuis le dernier relevé, puis valorisation à la cote en direct
    today = datetime.now(timezone.utc)
    for mid in list(open_pos):
        if mid in res:
            p = open_pos.pop(mid)
            y = res[mid][0]
            settle(p, float(y if p["cote"] == "Oui" else 1 - y), res[mid][1], "résolution")
    positions = []
    for mid, p in open_pos.items():
        px = live.get(mid, last_price[mid])
        cur = px if p["cote"] == "Oui" else 1 - px
        positions.append({**p, "prix_actuel": round(cur, 4), "valeur": round(p["parts"] * cur, 2),
                          "pnl": round(p["parts"] * cur - p["mise"], 2), "en_direct": mid in live})
    total = cash + sum(p["valeur"] for p in positions)
    equity.append([today.strftime("%Y-%m-%d %H:%M"), round(total, 2)])
    for p in positions + closed:
        p["parts"] = round(p["parts"], 2)
        p.pop("event", None)
    out = {"maj": today.replace(microsecond=0).isoformat(), "debut": days[0] if days else None, "releves": len(days),
           "capital": CAPITAL, "mise": MISE, "seuil": SEUIL, "cout_pts": COUT * 100,
           "cash": round(cash, 2), "valeur": round(total, 2), "pnl": round(total - CAPITAL, 2),
           "pnl_pct": round(100 * (total - CAPITAL) / CAPITAL, 2),
           "pnl_realise": round(sum(c["pnl"] for c in closed), 2),
           "positions": sorted(positions, key=lambda p: -p["pnl"]), "closes": closed[::-1], "equity": equity}
    Path("out/sim").mkdir(parents=True, exist_ok=True)
    Path("out/sim/sim.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps({k: v for k, v in out.items() if k not in ("positions", "closes")}, ensure_ascii=False))
    for p in out["positions"]:
        print(" ", p["cote"], p["entree_le"], p["prix_entree"], "->", p["prix_actuel"], p["pnl"], p["q"][:60])
    for c in out["closes"]:
        print("  X", c["cote"], c["motif"], c["pnl"], c["q"][:60])


if __name__ == "__main__":
    main()
