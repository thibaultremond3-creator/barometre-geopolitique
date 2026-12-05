"""
Conversion du journal entre le CSV local et des documents compacts (un par exécution),
pour le stocker dans la base du tableau de bord.

  python journal_tools.py export data/journal.csv out/journal_docs   -> un JSON par run_ts
  python journal_tools.py import <dossier_de_json> data/journal.csv   -> reconstruit le CSV
"""
import csv, json, sys
from pathlib import Path

COLS = ["market_id", "event_id", "end_date", "horizon_jours", "prix_marche", "proba_ajustee", "dans_domaine", "alerte"]
FULL = ["run_ts", "market_id", "event_id", "question", "end_date", "horizon_jours", "volume", "prix_marche",
        "proba_ajustee", "ecart_pts", "dans_domaine", "attention_z", "alerte", "modele"]


def export(src, out):
    runs = {}
    for r in csv.DictReader(open(src)):
        runs.setdefault((r["run_ts"], r["modele"]), []).append([r[c] for c in COLS])
    Path(out).mkdir(parents=True, exist_ok=True)
    for (ts, model), rows in runs.items():
        doc = {"run_ts": ts, "modele": model, "colonnes": COLS, "lignes": rows}
        Path(out, ts[:19].replace(":", "-") + ".json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        print(ts, len(rows))


def imp(folder, dst):
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FULL)
        w.writeheader()
        for p in sorted(Path(folder).glob("*.json")):
            d = json.loads(p.read_text())
            for row in d["lignes"]:
                r = dict(zip(d["colonnes"], row))
                r.update({"run_ts": d["run_ts"], "modele": d["modele"], "question": "", "volume": "", "ecart_pts": "", "attention_z": ""})
                w.writerow(r)


if __name__ == "__main__":
    {"export": export, "import": imp}[sys.argv[1]](sys.argv[2], sys.argv[3])
