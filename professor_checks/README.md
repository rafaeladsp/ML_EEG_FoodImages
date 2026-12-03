# Professor recommendations: 35-subject EEG decoding

Start with **decodage_temporel_prof.ipynb** for the requested point-by-point analysis.
The complete 35-subject temporal summary and figure are in `temporal_results/`.
See `TEMPORAL_README.md` for exact windows, alignment and preprocessing limits.
`recommandations_prof.ipynb` is the earlier fixed-500-ms-window comparison,
retained as a separate exploratory benchmark; it is not the temporal analysis.

## Observations, not significance claims

Temporal smoothing gives a modest visual gain for some food-judgement curves
and the response-side control. Judgement peaks remain roughly 0.53–0.54 AUC.
The response-side control reaches approximately 0.88 AUC with smoothing.
High-pass filtering on the available epochs generally reduces performance.
Amplitude rejection changes few trials and has little visible effect.
These are descriptive observations: shuffled-label controls and corrected
cluster tests have not been performed for this temporal comparison.
AUC values are not accuracy percentages. Filtering continuous data would be
preferable to epoch-level filtering. Centered smoothing is noncausal.

Only group summaries and the earlier small fixed-window detail are tracked.
Temporal per-subject CSV/JSON caches stay local; rerun the notebook to regenerate
them for statistics. Public protocol records the input size and code fingerprint;
no EEG, ratings or machine-specific data path is included.

## Earlier fixed-window protocol

# Les quatre recommandations du professeur — 35 sujets

Classification Oui/Non (santé, goût, envie de manger) et contrôle du côté de réponse.
Référence : LDA shrinkage sans z-score par électrode, cinq plis par image identiques entre variantes.

1. Moyenne glissante centrée de 11 points (42,97 ms à 256 Hz).
2. Passe-haut à 1, 2 et 3 Hz, testés séparément.
3. Rejet de chaque essai dépassant ±100 µV sur une électrode, dans la fenêtre de décodage de 500 ms.
4. Gauche/droite déduit de YN/NY et Yes/No, vérifié contre resp_position, sur les essais health de choice et réaligné par response_time.

Les étiquettes de chaque question sont propagées aux trois vues de chaque image ; celles-ci restent dans le même pli. Le contrôle de main utilise une seule vue par image.

Fenêtres fixées : display 200–700 ms ; choice 500–1000 ms ; main −400 à +100 ms autour de la réponse. L’AUC est le critère principal (référence théorique 0,5). L’accuracy est aussi fournie, mais dépend du déséquilibre des classes. Aucune performance n’est garantie.

Les signaux sont traités comme des volts, conformément à la convention EEG et aux amplitudes observées ; le fichier ne précise pas explicitement l’unité. Filtrage réalisé sur les epochs entières disponibles, avec effets de bord possibles : le continu serait préférable. Filtres non causaux et lissage centré : ne pas en déduire un début d’effet précis. Le rejet change les essais évalués. Résultats exploratoires, pas de test de significativité ni sélection du meilleur filtre sur ces scores.


Ouvrir `recommandations_prof.ipynb` pour lancer ou lire les résultats. Dépendances : numpy, pandas, xarray, netCDF4, scipy et scikit-learn. Le script ne modifie pas les anciens fichiers et charge un sujet à la fois. Les résultats par sujet sont écrits progressivement dans `results/detail.csv` ; relancer recalcule les sujets.
