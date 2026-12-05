"""
Entraîne le modèle de production (model_v2.json) sur les marchés géopolitiques corrigés
des biais de sélection et de censure. Horizon plafonné à 180 jours (au-delà, trop peu de
marchés résolus pour apprendre quoi que ce soit) et forte régularisation.
Usage : python train_model.py
"""
import json, sqlite3
import numpy as np, pandas as pd
from analyze_v2 import load
from analyze import fit_logistic, predict

H_CAP = 180
m, u = load(10_000)
h = np.log1p(u["horizon_days"].clip(0, H_CAP).to_numpy())
lp = u["lp"].to_numpy()
X = np.column_stack([lp, lp * h, h])
mod = fit_logistic(X, u["outcome"].to_numpy(float), u["w"].to_numpy(), l2=50.0)
con = sqlite3.connect("data/polymarket.db")
r = pd.read_sql("select m.id, m.volume, sum(d.vol) tv from markets m join daily d on d.market_id=m.id group by m.id", con)
ratio = float((r.volume / r.tv)[r.tv > 1000].median())
model = {"version": "v2.1-horizon-prudent", "features": ["lp", "lp_h", "h"], "horizon_cap": H_CAP,
         "beta": [float(x) for x in mod[0]], "mu": [float(x) for x in mod[1]], "sd": [float(x) for x in mod[2]],
         "entraine_sur": {"marches": int(u["market_id"].nunique()), "evenements": int(u["event_id"].nunique()),
                          "jours": int(len(u)), "periode": [str(u["ts"].min().date()), str(u["ts"].max().date())]},
         "seuil_volume_trades": 10000, "ratio_volume_gamma_sur_trades": round(ratio, 3),
         "seuil_volume_gamma": round(10000 * ratio, -2),
         "statut": "expérimental : aucun gain significatif hors échantillon à ce jour"}
json.dump(model, open("model_v2.json", "w"), indent=1)
print(json.dumps(model, indent=1))
for hz in (7, 30, 90, 180, 365):
    row = []
    for p in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95):
        hh = np.log1p(min(hz, H_CAP)); l = np.log(p / (1 - p))
        row.append(f"{p:.2f}->{predict(mod, np.array([[l, l*hh, hh]]))[0]:.3f}")
    print(hz, " ".join(row))
