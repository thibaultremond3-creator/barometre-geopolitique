"""
Analyse de calibration de Polymarket sur les marchés résolus collectés par collect.py.

Principe : chaque jour de vie d'un marché donne une "prédiction" (le prix du Oui).
On compare ces prix à ce qui s'est réellement passé.

Précautions méthodologiques :
- On n'utilise PAS "X jours avant la clôture" : un marché "avant le 30 juin" qui se
  résout Oui ferme plus tôt, donc la date de clôture révèle l'issue (fuite d'information).
  L'horizon est mesuré par rapport à la date d'échéance prévue (end_date).
- On retire les dernières 24 h avant la clôture (prix qui reflètent déjà l'issue connue).
- Chaque marché pèse le même poids, quel que soit son nombre de jours de cotation.
- Intervalles de confiance par bootstrap groupé par ÉVÉNEMENT (les marchés d'un même
  événement sont corrélés).
- Test "peut-on battre le marché" : recalibration apprise sur le passé, évaluée sur
  une période postérieure (aucune information du futur).

Usage : python analyze.py  -> écrit out/results.json et des CSV dans out/
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = "data/polymarket.db"
OUT = Path("out")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
EPS = 1e-4


def load():
    con = sqlite3.connect(DB)
    m = pd.read_sql("SELECT * FROM markets", con)
    p = pd.read_sql("SELECT * FROM prices", con)
    for c in ("created", "end_date", "closed_time"):
        m[c] = pd.to_datetime(m[c], utc=True, errors="coerce", format="mixed")
    p["ts"] = pd.to_datetime(p["t"], unit="s", utc=True)
    df = p.merge(m, left_on="market_id", right_on="id", how="inner")
    df = df[df["closed_time"].notna() & df["end_date"].notna()]
    # retirer les prix des 24 dernières heures avant clôture
    df = df[df["ts"] < df["closed_time"] - pd.Timedelta(days=1)]
    df["p"] = df["p"].clip(EPS, 1 - EPS)
    df["horizon_days"] = (df["end_date"] - df["ts"]).dt.total_seconds() / 86400
    # momentum : variation du logit du prix sur les 7 derniers points (≈ 7 jours)
    df = df.sort_values(["market_id", "ts"])
    lg = np.log(df["p"] / (1 - df["p"]))
    df["mom7"] = (lg - lg.groupby(df["market_id"]).shift(7)).fillna(0.0)
    df = df[df["horizon_days"] > -1]  # quelques marchés dépassent légèrement l'échéance
    # poids : chaque marché = 1
    df["w"] = 1.0 / df.groupby("market_id")["p"].transform("size")
    return m, df


def brier(p, y, w):
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def calib_table(df, bins, label_col="bucket"):
    d = df.copy()
    d[label_col] = pd.cut(d["p"], bins, include_lowest=True)
    rows = []
    events = d["event_id"].unique()
    for b, g in d.groupby(label_col, observed=True):
        w = g["w"].to_numpy()
        price = np.sum(w * g["p"]) / w.sum()
        freq = np.sum(w * g["outcome"]) / w.sum()
        # bootstrap groupé par événement
        ev_groups = {e: gg for e, gg in g.groupby("event_id")}
        keys = list(ev_groups)
        sums = np.array([[ev_groups[k]["w"].sum(), (ev_groups[k]["w"] * ev_groups[k]["outcome"]).sum()]
                         for k in keys])
        boots = []
        for _ in range(400):
            idx = rng.integers(0, len(keys), len(keys))
            s = sums[idx].sum(0)
            boots.append(s[1] / s[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({
            "bucket": f"{b.left*100:.0f}-{b.right*100:.0f}%",
            "prix_moyen": round(float(price), 4),
            "frequence_reelle": round(float(freq), 4),
            "ic_bas": round(float(lo), 4),
            "ic_haut": round(float(hi), 4),
            "ecart": round(float(freq - price), 4),
            "n_marches": int(g["market_id"].nunique()),
            "n_evenements": int(g["event_id"].nunique()),
        })
    return pd.DataFrame(rows)


def segment(df, col, edges, labels):
    d = df.copy()
    d["seg"] = pd.cut(d[col], edges, labels=labels, include_lowest=True)
    rows = []
    for s, g in d.groupby("seg", observed=True):
        rows.append({
            "segment": str(s),
            "n_marches": int(g["market_id"].nunique()),
            "brier_marche": round(brier(g["p"].to_numpy(), g["outcome"].to_numpy(), g["w"].to_numpy()), 4),
            # biais de l'outsider : prix moyen vs fréquence réelle pour les prix < 15 %
            **longshot(g),
        })
    return pd.DataFrame(rows)


def longshot(g):
    ls = g[g["p"] < 0.15]
    fav = g[g["p"] > 0.85]
    out = {}
    for name, x in (("outsiders_<15%", ls), ("favoris_>85%", fav)):
        if len(x):
            w = x["w"]
            out[f"{name}_prix"] = round(float((w * x["p"]).sum() / w.sum()), 4)
            out[f"{name}_reel"] = round(float((w * x["outcome"]).sum() / w.sum()), 4)
            out[f"{name}_n"] = int(x["market_id"].nunique())
    return out


def logit(p):
    return np.log(p / (1 - p))


def features(d):
    """Uniquement des variables CONNUES à la date t (pas le volume final, qui révèle l'issue)."""
    lp = logit(d["p"].to_numpy())
    h = np.log1p(d["horizon_days"].clip(lower=0).to_numpy())
    mom = d["mom7"].to_numpy()          # variation du logit sur 7 jours (sur-réaction ?)
    return np.column_stack([lp, lp * h, h, mom, mom * h])


def fit_logistic(X, y, w, l2=1e-3, iters=50):
    """Régression logistique pondérée (Newton), sans dépendance externe."""
    X = np.column_stack([np.ones(len(X)), X])
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Xs = X.copy()
    Xs[:, 1:] = (X[:, 1:] - mu) / sd
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = Xs @ beta
        q = 1 / (1 + np.exp(-z))
        g = Xs.T @ (w * (q - y)) + l2 * beta
        H = (Xs * (w * q * (1 - q))[:, None]).T @ Xs + l2 * np.eye(len(beta))
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta, mu, sd


def predict(model, X):
    beta, mu, sd = model
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return 1 / (1 + np.exp(-(Xs @ beta)))


def recalibration_test(df, m):
    """Apprend une correction sur les marchés clos avant la date de coupure,
    l'évalue sur ceux clos après. Compare au prix brut du marché."""
    cut = m["closed_time"].quantile(0.7)
    train = df[df["closed_time"] < cut]
    # test : marchés CRÉÉS après la coupure aussi, pour éviter tout chevauchement
    test = df[(df["closed_time"] >= cut) & (df["ts"] >= cut)]
    res = {"date_coupure": str(cut.date()),
           "n_marches_train": int(train["market_id"].nunique()),
           "n_marches_test": int(test["market_id"].nunique())}
    if len(test) == 0 or len(train) == 0:
        return res
    y_tr, w_tr = train["outcome"].to_numpy(float), train["w"].to_numpy()
    y_te, w_te = test["outcome"].to_numpy(float), test["w"].to_numpy()

    # Modèle 1 : simple recalibration du prix (Platt)
    m1 = fit_logistic(features(train)[:, :1], y_tr, w_tr)
    p1 = predict(m1, features(test)[:, :1])
    # Modèle 2 : + horizon et volume
    m2 = fit_logistic(features(train), y_tr, w_tr)
    p2 = predict(m2, features(test))

    p_mkt = test["p"].to_numpy()
    b_mkt, b1, b2 = brier(p_mkt, y_te, w_te), brier(p1, y_te, w_te), brier(p2, y_te, w_te)

    # bootstrap groupé par événement sur la différence de Brier (modèle 2 - marché)
    t = test.assign(d_mkt=w_te * (p_mkt - y_te) ** 2, d_m2=w_te * (p2 - y_te) ** 2,
                    d_m1=w_te * (p1 - y_te) ** 2)
    agg = t.groupby("event_id")[["w", "d_mkt", "d_m1", "d_m2"]].sum().to_numpy()
    diffs1, diffs2 = [], []
    for _ in range(1000):
        s = agg[rng.integers(0, len(agg), len(agg))].sum(0)
        diffs1.append((s[2] - s[1]) / s[0])
        diffs2.append((s[3] - s[1]) / s[0])
    res.update({
        "brier_marche": round(b_mkt, 5),
        "brier_recalib_simple": round(b1, 5),
        "brier_recalib_horizon_volume": round(b2, 5),
        "gain_simple_pct": round(100 * (b_mkt - b1) / b_mkt, 2),
        "gain_hv_pct": round(100 * (b_mkt - b2) / b_mkt, 2),
        "ic95_diff_simple": [round(float(x), 5) for x in np.percentile(diffs1, [2.5, 97.5])],
        "ic95_diff_hv": [round(float(x), 5) for x in np.percentile(diffs2, [2.5, 97.5])],
        "coefficients_hv": [round(float(x), 4) for x in m2[0]],
    })
    return res


def momentum_table(df):
    """Après une forte hausse/baisse sur 7 jours, le marché a-t-il sur-réagi ?
    écart = fréquence réelle - prix. Si le marché sur-réagit à la hausse, l'écart est négatif."""
    edges = [-50, -2, -1, -0.3, 0.3, 1, 2, 50]
    labels = ["forte baisse", "baisse", "légère baisse", "stable", "légère hausse", "hausse", "forte hausse"]
    d = df.assign(seg=pd.cut(df["mom7"], edges, labels=labels))
    d = d[(d["p"] > 0.05) & (d["p"] < 0.95)]  # zone où une correction a du sens
    rows = []
    for s, g in d.groupby("seg", observed=True):
        w = g["w"].to_numpy()
        price = np.sum(w * g["p"]) / w.sum()
        freq = np.sum(w * g["outcome"]) / w.sum()
        ev = g.groupby("event_id").apply(lambda x: pd.Series({
            "w": x["w"].sum(), "r": (x["w"] * (x["outcome"] - x["p"])).sum()}), include_groups=False).to_numpy()
        boots = [ev[i].sum(0) for i in (rng.integers(0, len(ev), len(ev)) for _ in range(400))]
        lo, hi = np.percentile([b[1] / b[0] for b in boots], [2.5, 97.5])
        rows.append({"variation_7j": str(s), "prix_moyen": round(float(price), 4),
                     "frequence_reelle": round(float(freq), 4), "ecart": round(float(freq - price), 4),
                     "ic_bas": round(float(lo), 4), "ic_haut": round(float(hi), 4),
                     "n_marches": int(g["market_id"].nunique())})
    return pd.DataFrame(rows)


def main():
    import sys
    min_vol = float(sys.argv[1]) if len(sys.argv) > 1 else 0
    m, df = load()
    m = m[m["volume"] >= min_vol]
    df = df[df["volume"] >= min_vol]
    summary = {
        "n_marches": int(df["market_id"].nunique()),
        "n_evenements": int(df["event_id"].nunique()),
        "n_points_prix": int(len(df)),
        "periode": [str(df["ts"].min().date()), str(df["ts"].max().date())],
        "taux_oui": round(float(m.loc[m["id"].isin(df["market_id"]), "outcome"].mean()), 4),
        "brier_global_marche": round(brier(df["p"].to_numpy(), df["outcome"].to_numpy(), df["w"].to_numpy()), 5),
    }

    bins = [0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, 1]
    cal = calib_table(df, bins)
    hz = segment(df, "horizon_days", [-1, 7, 30, 90, 180, 10_000],
                 ["< 1 semaine", "1 sem - 1 mois", "1-3 mois", "3-6 mois", "> 6 mois"])
    vol = segment(df.assign(vol=df["volume"]), "vol", [0, 1e5, 1e6, 1e7, 1e12],
                  ["10k-100k $", "100k-1M $", "1M-10M $", "> 10M $"])

    # calibration par horizon (courbes séparées)
    cal_h = {}
    for name, (a, b) in {"court (< 1 mois)": (-1, 30), "moyen (1-6 mois)": (30, 180),
                         "long (> 6 mois)": (180, 1e5)}.items():
        sub = df[(df["horizon_days"] > a) & (df["horizon_days"] <= b)]
        cal_h[name] = calib_table(sub, [0, .05, .1, .2, .35, .5, .65, .8, .9, .95, 1]).to_dict("records")

    rec = recalibration_test(df, m)
    mom = momentum_table(df)
    mom.to_csv(OUT / "momentum.csv", index=False)

    cal.to_csv(OUT / "calibration.csv", index=False)
    hz.to_csv(OUT / "par_horizon.csv", index=False)
    vol.to_csv(OUT / "par_volume.csv", index=False)
    results = {"resume": summary, "calibration": cal.to_dict("records"),
               "par_horizon": hz.to_dict("records"), "par_volume": vol.to_dict("records"),
               "calibration_par_horizon": cal_h, "momentum": mom.to_dict("records"),
               "test_recalibration": rec, "volume_min": min_vol}
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
