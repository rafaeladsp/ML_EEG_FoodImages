# Comparer les alignements : question, réponse, HMP 3

Healthy? uniquement. Même LDA (lsqr, shrinkage auto), StandardScaler appris dans
chaque pli, mêmes essais et mêmes 5 plis par image (graine 0) pour les trois
alignements. Ce z-score conserve le protocole du professeur ; les anciens scripts
à normalisation commune ne sont pas modifiés.

Les essais sont appariés par recording + epoch, puis vérifiés par image, réponse,
question et numéro d'essai. On conserve leur intersection valide, avec au moins
10 Yes et 10 No. Les limites de la fenêtre autour de la réponse peuvent réduire
les effectifs. Voir participants.csv pour les exclusions. La sélection porte sur
les 112 enregistrements du professeur ; elle n'ajoute pas une liste externe
 d'exclusions et n'est pas une confirmation indépendante.

Chaque alignement utilise 38 fenêtres de 5 échantillons (~19,5 ms à 256 Hz),
−250 à +488 ms environ, comme le notebook HMP. La réponse est alignée sur
response_time (temps quantifié sur la grille EEG), sans interpolation.
Les offsets identiques se rapportent à des événements différents : ils ne sont
pas le même instant physique. Ce test compare des représentations dans des
fenêtres relatives, pas une information supplémentaire obtenue hors ligne.

L'HMP exporté peut avoir perdu les instants des événements et ne permet pas
à lui seul de vérifier l'apprentissage HMP : demander au professeur comment
HMP a été ajusté et les détails du prétraitement de centered_activity.
Pas de nouvelle baseline ou de filtrage ajouté.

Critère principal : différence appariée HMP moins chaque référence, moyennée
sur toute la grille commune, test bilatéral par 5000 inversions de signes,
correction Holm sur 2 comparaisons. Les clusters temporels des différences sont
exploratoires, corrigés conjointement sur les temps et les 2 comparaisons.
L'hypothèse de symétrie des différences sous le nul est nécessaire. Les courbes
seules ne sont pas une preuve de supériorité. Aucun contrôle par réentraînement
sur étiquettes mélangées n'est inclus ; ces tests portent sur les différences
entre alignements, pas sur le décodage contre le hasard. Pas de sélection des
meilleurs pics sur les données test.

## Exécution

Local, premier sujet :
python compare_alignments.py --subjects 1

Tout :
python compare_alignments.py --workers 4

Dépendances : environnement food déjà utilisé (numpy, pandas, xarray, netCDF4,
scipy, matplotlib, sklearn 1.7.2, threadpoolctl). Voir le notebook pour les chemins.
Résultats mis en cache par sujet avec empreinte du code et métadonnées des fichiers.
Toute modification invalide le cache. Ne pas lancer deux processus dans le même
dossier de sortie. Les fichiers ne remplacent pas les résultats de food_prof.

## Jed

Placer ce dossier sous /scratch/bendaoud/food/ et le fichier natif complet sous
/scratch/bendaoud/food/estimation_files/epoch_data.nc. Le lien provenant du Mac
ne fonctionne pas sur Jed : transférer le fichier lui-même.
Créer logs/ avant sbatch run_jed.sbatch.
