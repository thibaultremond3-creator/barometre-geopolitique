"""
Analyse v2 — marchés géopolitiques "intéressants", effet des pics d'attention, modèle d'ajustement.

1. Univers : marchés géopolitiques dont le volume CUMULÉ À LA DATE t dépasse un seuil
   (connu en direct, donc sans biais de sélection), prix entre 3 et 97 %.
2. Effet médias (proxy) : un "pic d'attention" = un jour où le volume échangé est très
   au-dessus de la normale du marché (z-score >= 2 sur le log du volume, vs les 7 jours d'avant).
   Question : quand le prix bouge fortement pendant un pic, ce mouvement se retourne-t-il
   ensuite (sur-réaction) ? Et l'issue finale confirme-t-elle le nouveau prix ?
3. Modèle : régression logistique sur des variables connues à la date t, apprise sur le
   passé, testée sur la période suivante. Mesure du gain cumulé dans le temps.

Toutes les variables utilisent des données ANTÉRIEURES au jour du prix (jour D) :
volume des jours < D, variation de prix entre D-1 et D.

Usage : python analyze_v2.py [seuil_volume_cumule]   -> out/v2_*.json
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import brier, fit_logistic, predict

DB = "data/polymarket.db"
OUT = Path("out")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
EPS = 1e-3


def lg(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load(min_cum):
    con = sqlite3.connect(DB)
    m = pd.read_sql("SELECT m.* FROM markets m JOIN trades_done t ON t.market_id = m.id", con)
    p = pd.read_sql("SELECT p.* FROM prices p JOIN trades_done t ON t.market_id = p.market_id", con)
    dly = pd.read_sql("SELECT * FROM daily", con)
    for c in ("end_date", "closed_time"):
        m[c] = pd.to_datetime(m[c], utc=True, errors="coerce", format="mixed")
    m = m.dropna(subset=["end_date", "closed_time"])
    # BIAIS DE CENSURE : un marché dont l'échéance n'est pas encore passée ne peut être
    # dans nos données que s'il s'est résolu Oui en avance. On ne garde donc que les marchés
    # dont l'échéance prévue est passée (avec 3 jours de marge pour la résolution).
    data_end = m["closed_time"].max()
    m = m[m["end_date"] <= data_end - pd.Timedelta(days=3)]

    # --- variables quotidiennes de volume, connues à la fin de chaque jour ---
    dly = dly.sort_values(["market_id", "day"])
    full = []
    for mid, g in dly.groupby("market_id"):
        days = np.arange(g["day"].min(), g["day"].max() + 1)
        s = g.set_index("day")["vol"].reindex(days, fill_value=0.0)
        f = pd.DataFrame({"market_id": mid, "day": days, "vol": s.values})
        f["cum"] = f["vol"].cumsum()
        lv = np.log1p(f["vol"])
        base = lv.shift(1).rolling(7, min_periods=3)
        f["att_z"] = (lv - base.mean()) / (base.std() + 0.5)
        full.append(f)
    vf = pd.concat(full)
    # on décale d'un jour : pour un prix observé le jour D on ne connaît que jusqu'à D-1
    vf["day"] = vf["day"] + 1
    vf = vf.rename(columns={"vol": "vol_prev", "cum": "cum_prev", "att_z": "att_prev"})

    p["day"] = p["t"] // 86400
    p = p.sort_values(["market_id", "t"]).drop_duplicates(["market_id", "day"], keep="last")
    df = p.merge(m, left_on="market_id", right_on="id").merge(vf, on=["market_id", "day"], how="left")
    df[["vol_prev", "cum_prev"]] = df[["vol_prev", "cum_prev"]].fillna(0.0)
    df["att_prev"] = df["att_prev"].fillna(0.0)
    df["ts"] = pd.to_datetime(df["t"], unit="s", utc=True)

    df = df.sort_values(["market_id", "ts"])
    df["lp"] = lg(df["p"].to_numpy())
    grp = df.groupby("market_id")["lp"]
    df["d1"] = df["lp"] - grp.shift(1)            # variation du jour (D-1 -> D)
    df["mom7"] = df["lp"] - grp.shift(7)
    df["fwd7"] = grp.shift(-7) - df["lp"]         # variation des 7 jours suivants (pour l'étude d'événement seulement)
    df[["d1", "mom7"]] = df[["d1", "mom7"]].fillna(0.0)
    df["horizon_days"] = (df["end_date"] - df["ts"]).dt.total_seconds() / 86400

    # retire les dernières 24 h et ce qui suit l'échéance
    df = df[(df["ts"] < df["closed_time"] - pd.Timedelta(days=1)) & (df["horizon_days"] > -1)]
    uni = df[(df["cum_prev"] >= min_cum) & (df["p"] > 0.03) & (df["p"] < 0.97)].copy()
    uni["w"] = 1.0 / uni.groupby("market_id")["p"].transform("size")
    return m, uni


def boot_mean(df, col, wcol="w", n=500):
    ev = df.groupby("event_id").apply(lambda x: pd.Series({"w": x[wcol].sum(), "s": (x[wcol] * x[col]).sum()}),
                                      include_groups=False).to_numpy()
    if len(ev) < 5:
        return [None, None]
    b = [ev[i].sum(0) for i in (rng.integers(0, len(ev), len(ev)) for _ in range(n))]
    return [round(float(x), 4) for x in np.percentile([x[1] / x[0] for x in b], [2.5, 97.5])]


def media_study(u):
    """Étude d'événement : forts mouvements de prix AVEC ou SANS pic d'attention."""
    big = u[u["d1"].abs() >= 0.4].copy()                 # ≈ 10 points de prix autour de 50 %
    big["avec_pic"] = np.where(big["att_prev"] >= 2, "avec pic d'attention", "sans pic")
    big["sens"] = np.where(big["d1"] > 0, "hausse", "baisse")
    big["residu"] = big["outcome"] - big["p"]             # issue réelle - prix après le mouvement
    big["w1"] = 1.0
    rows = []
    for (a, s), g in big.groupby(["avec_pic", "sens"]):
        gg = g.dropna(subset=["fwd7"])
        rows.append({
            "groupe": a, "sens": s, "n_mouvements": int(len(g)), "n_marches": int(g["market_id"].nunique()),
            "mouvement_moyen_pts": round(float(100 * (g["p"] - 1 / (1 + np.exp(-(g["lp"] - g["d1"])))).mean()), 1),
            # variation moyenne du prix dans les 7 jours suivants, en points
            "suite_7j_pts": round(float(100 * (1 / (1 + np.exp(-(gg["lp"] + gg["fwd7"]))) - gg["p"]).mean()), 1),
            "prix_apres": round(float(g["p"].mean()), 4),
            "frequence_reelle": round(float(g["outcome"].mean()), 4),
            "ecart_pts": round(float(100 * g["residu"].mean()), 1),
            "ic_ecart_pts": [None if x is None else round(100 * x, 1) for x in boot_mean(g, "residu", "w1")],
        })
    # référence : tous les jours (dérive normale des prix, ex. marchés « avant telle date »)
    base = u.dropna(subset=["fwd7"])
    rows.append({"groupe": "référence (tous les jours)", "sens": "-", "n_mouvements": int(len(base)),
                 "n_marches": int(base["market_id"].nunique()), "mouvement_moyen_pts": None,
                 "suite_7j_pts": round(float(100 * (1 / (1 + np.exp(-(base["lp"] + base["fwd7"]))) - base["p"]).mean()), 1),
                 "prix_apres": round(float(u["p"].mean()), 4), "frequence_reelle": round(float(u["outcome"].mean()), 4),
                 "ecart_pts": round(float(100 * (u["outcome"] - u["p"]).mean()), 1), "ic_ecart_pts": [None, None]})
    return pd.DataFrame(rows)


FEATS = ["lp", "lp_h", "h", "mom7", "att", "att_d1", "lcum"]


def feats(d, cols):
    h = np.log1p(d["horizon_days"].clip(lower=0).to_numpy())
    allf = {
        "lp": d["lp"].to_numpy(), "h": h, "lp_h": d["lp"].to_numpy() * h,
        "mom7": d["mom7"].clip(-4, 4).to_numpy(),
        "att": d["att_prev"].clip(-3, 6).to_numpy(),
        "att_d1": d["att_prev"].clip(0, 6).to_numpy() * d["d1"].clip(-3, 3).to_numpy(),
        "lcum": np.log10(d["cum_prev"].clip(lower=1).to_numpy()),
    }
    return np.column_stack([allf[c] for c in cols])


def model_test(u, m):
    # découpage par date d'ÉCHÉANCE (et non de clôture) pour éviter le même biais de censure :
    # apprentissage = marchés échus et clos avant la coupure ; test = marchés échus après.
    cut = m.loc[m["id"].isin(u["market_id"]), "end_date"].quantile(0.6)
    tr = u[(u["end_date"] < cut) & (u["closed_time"] < cut)]
    te = u[(u["end_date"] >= cut) & (u["ts"] >= cut)].copy()
    y_tr, w_tr = tr["outcome"].to_numpy(float), tr["w"].to_numpy()
    models = {"Horizon seul": ["lp", "lp_h", "h"],
              "Horizon + momentum + attention": FEATS}
    res, preds = [], {}
    for name, cols in models.items():
        mod = fit_logistic(feats(tr, cols), y_tr, w_tr, l2=1.0)
        te[name] = predict(mod, feats(te, cols))
        preds[name] = {"coefs": dict(zip(["const"] + cols, [round(float(x), 3) for x in mod[0]])),
                       "mu": [float(x) for x in mod[1]], "sd": [float(x) for x in mod[2]]}
    segs = {"Tous": te, "Échéance > 90 j": te[te["horizon_days"] > 90],
            "Échéance <= 90 j": te[te["horizon_days"] <= 90],
            "Après un pic d'attention": te[te["att_prev"] >= 2]}
    for seg, s in segs.items():
        y, w = s["outcome"].to_numpy(float), s["w"].to_numpy()
        bm = brier(s["p"].to_numpy(), y, w)
        for name in models:
            bq = brier(s[name].to_numpy(), y, w)
            g = s.assign(a=w * (s["p"] - y) ** 2, b=w * (s[name] - y) ** 2).groupby("event_id")[["w", "a", "b"]].sum().to_numpy()
            d = [(lambda x: (x[1] - x[2]) / x[0])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(1000)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            res.append({"segment": seg, "modele": name, "n_marches": int(s["market_id"].nunique()),
                        "n_evenements": int(s["event_id"].nunique()),
                        "brier_marche": round(bm, 5), "brier_modele": round(bq, 5),
                        "gain_pct": round(100 * (bm - bq) / bm, 1),
                        "ic_bas": round(float(lo), 5), "ic_haut": round(float(hi), 5),
                        "significatif": "oui" if lo > 0 else ("perte" if hi < 0 else "non")})
    # gain cumulé dans le temps (par mois de résolution), modèle "Horizon seul"
    best = "Horizon seul"
    te["mois"] = te["end_date"].dt.strftime("%Y-%m")
    te["d_brier"] = te["w"] * ((te["p"] - te["outcome"]) ** 2 - (te[best] - te["outcome"]) ** 2)
    mo = te.groupby("mois").agg(d=("d_brier", "sum"), n=("market_id", "nunique")).reset_index()
    mo["gain_cumule"] = mo["d"].cumsum().round(3)
    mo["d"] = mo["d"].round(3)
    return pd.DataFrame(res), preds, mo, str(cut.date())


def main():
    min_cum = float(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    m, u = load(min_cum)
    summary = {"seuil_volume_cumule": min_cum, "n_marches": int(u["market_id"].nunique()),
               "n_evenements": int(u["event_id"].nunique()), "n_jours_prix": int(len(u)),
               "taux_oui": round(float(u.groupby("market_id")["outcome"].first().mean()), 4),
               "part_jours_avec_pic": round(float((u["att_prev"] >= 2).mean()), 4)}
    media = media_study(u)
    res, preds, mo, cut = model_test(u, m)
    summary["date_coupure"] = cut
    out = {"resume": summary, "medias": media.to_dict("records"), "test": res.to_dict("records"),
           "gain_mensuel": mo.to_dict("records"), "modeles": preds}
    (OUT / f"v2_{int(min_cum)}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "modeles"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
