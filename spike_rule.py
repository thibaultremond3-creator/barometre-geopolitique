"""
Règle ciblée « pic médiatique » : après une forte hausse du prix accompagnée d'un pic
d'attention (volume >> normale), on retire une fraction k de la hausse.
k est appris sur la période d'apprentissage, puis testé sur la période suivante.
On évalue la règle sur les jours concernés et pendant les 7 jours qui suivent le pic.

Usage : python spike_rule.py [seuil_volume_cumule]  -> out/spike_rule_<seuil>.json
"""
import json, sys
import numpy as np, pandas as pd
from analyze_v2 import load
from analyze import brier

rng = np.random.default_rng(3)
min_cum = float(sys.argv[1]) if len(sys.argv) > 1 else 10_000
m, u = load(min_cum)
u = u.sort_values(["market_id", "ts"])
# repère les pics-hausse et propage leur effet sur les 7 jours suivants
u["spike_up"] = ((u["att_prev"] >= 2) & (u["d1"] >= 0.4)).astype(int)
u["spike_jump"] = np.where(u["spike_up"] == 1, u["d1"], np.nan)
u["jours_depuis"] = u.groupby("market_id")["spike_up"].cumsum()
u["last_jump"] = u.groupby("market_id")["spike_jump"].ffill()
u["n_since"] = u.groupby(["market_id", "jours_depuis"]).cumcount()
s = u[(u["jours_depuis"] > 0) & (u["n_since"] <= 7)].copy()

cut = m.loc[m["id"].isin(u["market_id"]), "end_date"].quantile(0.6)
tr = s[(s["end_date"] < cut) & (s["closed_time"] < cut)]
te = s[(s["end_date"] >= cut) & (s["ts"] >= cut)]

def adj(d, k):
    return 1 / (1 + np.exp(-(d["lp"] - k * d["last_jump"])))

def b(d, q):
    w = np.ones(len(d))
    return brier(q, d["outcome"].to_numpy(float), w)

ks = np.round(np.arange(0, 1.01, 0.05), 2)
train_scores = {float(k): b(tr, adj(tr, k).to_numpy()) for k in ks}
k_best = min(train_scores, key=train_scores.get)
bm, bq = b(te, te["p"].to_numpy()), b(te, adj(te, k_best).to_numpy())
ev = te.assign(a=(te["p"] - te["outcome"]) ** 2, c=(adj(te, k_best) - te["outcome"]) ** 2, w=1.0) \
       .groupby("event_id")[["w", "a", "c"]].sum().to_numpy()
d = [(lambda x: (x[1] - x[2]) / x[0])(ev[rng.integers(0, len(ev), len(ev))].sum(0)) for _ in range(2000)]
lo, hi = np.percentile(d, [2.5, 97.5])
out = {"seuil_volume_cumule": min_cum, "k_appris": k_best,
       "train": {"jours": int(len(tr)), "marches": int(tr["market_id"].nunique()), "pics": int(tr["spike_up"].sum())},
       "test": {"jours": int(len(te)), "marches": int(te["market_id"].nunique()), "evenements": int(te["event_id"].nunique()),
                "pics": int(te["spike_up"].sum()), "brier_marche": round(bm, 5), "brier_regle": round(bq, 5),
                "gain_pct": round(100 * (bm - bq) / bm, 1), "ic95_gain_abs": [round(float(lo), 5), round(float(hi), 5)],
                "significatif": "oui" if lo > 0 else ("perte" if hi < 0 else "non")}}
json.dump(out, open(f"out/spike_rule_{int(min_cum)}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
