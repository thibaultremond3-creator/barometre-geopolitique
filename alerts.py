"""
Surveillance horaire des EMBALLEMENTS intrajournaliers, dans les deux sens.

Toutes les heures, pour les marchés géopolitiques les plus échangés :
  1. cote de référence = médiane de la cote entre 30 h et 8 h avant maintenant ;
  2. on cherche dans les 8 dernières heures un écart brutal par rapport à cette référence :
     au moins 0,4 en logit (≈ 10 pts autour de 50 %) ET (au moins 5 pts, ou une cote multipliée/divisée
     par 1,5 avec au moins 1,5 pt d'écart pour les petites cotes) ;
  3. l'écart doit encore tenir à moitié, et le volume échangé sur 6 h doit dépasser 2 fois la normale ;
  4. une alerte par marché et par sens toutes les 24 h au plus.

Chaque alerte est ensuite SUIVIE : cote 24 h, 3 jours et 7 jours après. Le « gain du pari inverse »
(parier que l'emballement se dégonfle) est mesuré en points : c'est ce qui dira si la stratégie fonctionne.

Sorties : data/alerts.json (historique complet), docs/alerts.json (pour le site),
          out/new_alerts.md + out/new_alerts_title.txt s'il y a de nouvelles alertes (pour la notification).
Usage : python alerts.py [--window 8] [--top 300] [--dry-run]
"""
import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from predict_live import CLOB, DATA, active_markets, get

STORE = Path("data/alerts.json")
EPS = 1e-3


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def intraday(token, now, hours=30):
    d = get(f"{CLOB}/prices-history", {"market": token, "startTs": int(now - hours * 3600), "endTs": int(now), "fidelity": 10})
    return [(int(h["t"]), float(h["p"])) for h in (d or {}).get("history", [])]


def volume_ratio(cid, now):
    """Volume des 6 dernières heures / volume moyen par tranche de 6 h sur les 7 jours précédents."""
    start, recent, base, cursor = now - 7.25 * 86400, 0.0, 0.0, None
    for _ in range(40):
        params = {"condition": cid, "filter_type": "CASH", "filter_amount": 25}
        params.update({"cursor": cursor} if cursor else {"limit": 1000})
        d = get(f"{DATA}/trades", params)
        rows = d.get("data") or []
        for t in rows:
            ts, cash = int(t["timestamp"]), float(t["size"]) * float(t["price"])
            if ts >= now - 6 * 3600:
                recent += cash
            elif ts >= start:
                base += cash
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor or not rows or min(int(t["timestamp"]) for t in rows) < start:
            break
    avg = base / 28
    return (recent / avg if avg > 0 else None), recent


def detect(pts, now, window_h):
    """Renvoie None ou {base, pic, t_pic, prix, sens} si un emballement est en cours."""
    old = [p for t, p in pts if t < now - window_h * 3600]
    new = [(t, p) for t, p in pts if t >= now - window_h * 3600]
    if len(old) < 6 or len(new) < 3:
        return None
    base, prix = statistics.median(old), new[-1][1]
    t_pic, pic = max(new, key=lambda x: abs(logit(x[1]) - logit(base)))
    d = pic - base
    big = abs(d) >= 0.05 or (abs(d) >= 0.015 and max(pic, base) / max(min(pic, base), EPS) >= 1.5)
    if abs(logit(pic) - logit(base)) < 0.4 or not big:
        return None
    if (prix - base) * d <= 0 or abs(prix - base) < 0.5 * abs(d):   # déjà dégonflé de plus de moitié
        return None
    return {"base": round(base, 4), "pic": round(pic, 4), "t_pic": t_pic, "prix": round(prix, 4), "sens": "hausse" if d > 0 else "baisse"}


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=8)
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    now = time.time()
    iso = datetime.fromtimestamp(now, timezone.utc).replace(microsecond=0).isoformat()
    store = json.loads(STORE.read_text()) if STORE.exists() else []

    mk = [m for m in active_markets("geopolitics", 20_000) if 0.015 < m["price"] < 0.985]
    mk.sort(key=lambda m: -m["volume"])
    price_now = {m["market_id"]: m["price"] for m in mk}
    recent_keys = {(a["id"], a["sens"]) for a in store if now - a["ts"] < 24 * 3600}

    new = []
    for m in mk[:args.top]:
        try:
            det = detect(intraday(m["yes_token"], now), now, args.window)
        except Exception:  # noqa: BLE001
            continue
        if not det or (m["market_id"], det["sens"]) in recent_keys:
            continue
        try:
            ratio, vol6 = volume_ratio(m["condition_id"], now)
        except Exception:  # noqa: BLE001
            ratio, vol6 = None, 0.0
        if ratio is None or ratio < 2 or vol6 < 500:
            continue
        new.append({"id": m["market_id"], "event_id": m["event_id"], "q": m["question"], "ev": m["event"], "ts": int(now),
                    "date": iso, "echeance": m["end_date"][:10], **det, "saut_pts": round(100 * (det["pic"] - det["base"]), 1),
                    "vol_ratio": round(ratio, 1), "vol_6h": round(vol6), "suivi": {}})
    # au plus les 3 marchés les plus nets par événement (les séries de dates bougent ensemble)
    by_ev = {}
    for a in sorted(new, key=lambda a: -abs(a["saut_pts"])):
        by_ev.setdefault(a["event_id"], []).append(a)
    new = [a for lst in by_ev.values() for a in lst[:3]]

    # suivi des alertes passées : cote à +24 h, +3 j, +7 j ; gain du pari inverse en points
    for a in store:
        age_h = (now - a["ts"]) / 3600
        for key, h in (("h24", 24), ("h72", 72), ("h168", 168)):
            if key not in a["suivi"] and age_h >= h and a["id"] in price_now:
                p = price_now[a["id"]]
                a["suivi"][key] = {"prix": round(p, 4),
                                   "gain_inverse_pts": round(100 * (a["prix"] - p if a["sens"] == "hausse" else p - a["prix"]), 1)}
    store.extend(new)

    def bilan(key):
        g = [a["suivi"][key]["gain_inverse_pts"] for a in store if key in a["suivi"]]
        return {"n": len(g), "moyenne_pts": round(sum(g) / len(g), 2) if g else None,
                "part_gagnante": round(sum(x > 0 for x in g) / len(g), 2) if g else None}

    recent = []
    for a in sorted(store, key=lambda a: -a["ts"]):
        if now - a["ts"] > 14 * 86400:
            continue
        p = price_now.get(a["id"])
        move = a["prix"] - a["base"]
        recent.append({**a, "prix_actuel": None if p is None else round(p, 4),
                       "repli_pct": None if p is None or not move else round(100 * (a["prix"] - p) / move)})
    site = {"maj": iso, "marches_surveilles": min(len(mk), args.top), "alertes": recent,
            "bilan": {"h24": bilan("h24"), "h72": bilan("h72"), "h168": bilan("h168")}, "total": len(store)}

    print(f"{iso} : {min(len(mk), args.top)} marchés surveillés, {len(new)} nouvelle(s) alerte(s), {len(store)} au total")
    for a in new:
        print(f"  {a['sens']} {fr(100 * a['base'])} % -> {fr(100 * a['pic'])} % (maintenant {fr(100 * a['prix'])} %), "
              f"volume x{fr(a['vol_ratio'])} : {a['q']}")
    if args.dry_run:
        return
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(store, ensure_ascii=False, indent=0))
    Path("docs/alerts.json").write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")))
    Path("out").mkdir(exist_ok=True)
    for f in ("out/new_alerts.md", "out/new_alerts_title.txt"):
        Path(f).unlink(missing_ok=True)
    if new:
        top = max(new, key=lambda a: abs(a["saut_pts"]))
        title = f"Emballement : {top['q']} ({'+' if top['saut_pts'] > 0 else '−'}{fr(abs(top['saut_pts']))} pts)"
        if len(new) > 1:
            title += f" et {len(new) - 1} autre" + ("s" if len(new) > 2 else "")
        lines = ["@thibaultremond3-creator nouvelle alerte du baromètre.", ""]
        for a in sorted(new, key=lambda a: -abs(a["saut_pts"])):
            lines += [f"**{a['q']}**",
                      f"- Cote : {fr(100 * a['base'])} % → pic à {fr(100 * a['pic'])} % ({a['sens']} de {fr(abs(a['saut_pts']))} pts), "
                      f"maintenant {fr(100 * a['prix'])} %",
                      f"- Volume des 6 dernières heures : {fr(a['vol_ratio'])} fois la normale ({a['vol_6h']:,} $)".replace(",", " "),
                      f"- Échéance : {a['echeance']}", ""]
        lines += ["Détail et suivi : https://thibaultremond3-creator.github.io/barometre-geopolitique/#alertes", "",
                  "_Alerte automatique et expérimentale : rien ne prouve encore que ces emballements se dégonflent. Ce n'est pas un conseil._"]
        Path("out/new_alerts.md").write_text("\n".join(lines))
        Path("out/new_alerts_title.txt").write_text(title[:240])


if __name__ == "__main__":
    main()
