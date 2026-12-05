# Baromètre géopolitique

Probabilités ajustées sur des questions géopolitiques, à partir des cotes publiques de marchés de prédiction,
corrigées des biais mesurés sur l'historique. Le site public (dossier `docs/`) n'affiche que les probabilités ajustées.

## Fonctionnement
Chaque jour, GitHub Actions (`.github/workflows/daily.yml`) :
1. `predict_live.py` : relève les marchés géopolitiques actifs, mesure la couverture médiatique de chaque événement
   (`media.py` : articles de presse GDELT et pages vues Wikipédia, historisés dans `data/media.csv`), détecte les
   emballements (bond de la cote + pic d'attention) et calcule les probabilités ajustées ; ajoute une ligne horodatée
   par marché à `data/journal.csv` ;
2. `score_journal.py` : compare, sur les marchés résolus, notre erreur à celle du marché (score de Brier) -> `out/live/score.json` ;
3. `build_site_data.py` : calcule l'indice d'opportunité de chaque question (écart net du coût d'entrée, accord avec
   l'historique de `calibration_grid.json`, échéance, emballement médiatique) et prépare `docs/data.json`, lu par le site ;
4. enregistre le tout dans le dépôt.

Lancement manuel : onglet **Actions** > « Suivi quotidien » > **Run workflow**.

## Recherche (hors suivi quotidien)
`collect.py`, `collect_trades.py`, `analyze.py`, `analyze_v2.py`, `spike_rule.py`, `train_model.py` : collecte de
l'historique, études de calibration et d'effet médias, entraînement du modèle (`model_v2.json`).
