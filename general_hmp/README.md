# HMP dans le modèle general : Healthy?

Le modèle principal est le motif général Yes − No, comme general_template dans
healthy_final.ipynb : moyenne à poids égaux des motifs des AUTRES participants.
Ce n'est pas la LDA pooled/corrigée par covariance de pooled_lda.ipynb et ce
n'est pas une moyenne des AUC own. On compare prompt, réponse, HMP3 dans ce
même modèle pour isoler l'alignement.

Même intersection d'essais que alignment_comparison : identifiants et étiquettes
vérifiés, données finies, fenêtre réponse disponible. Min 10 Yes et 10 No.
38 fenêtres de 5 points (~19,5 ms), mêmes 64 électrodes et mêmes fenêtres
relatives (−250 à environ +488 ms). 5 plis d'images globaux, 10 répétitions,
graines 0..9. Chaque participant est laissé hors apprentissage ; les images
test sont exclues de tous les participants sources.

IMPORTANT : le z-score du notebook final est calculé sur les essais de chaque
participant avant les plis. Ici la moyenne et l'écart-type par feature sont
appris seulement sur les images d'entraînement des AUTRES participants, et
appliqués aux sources et à la cible. Aucune calibration sur la cible. Cette
variante stricte évite cette utilisation des images test mais ne reproduit pas
numériquement les scores des notebooks finaux. Ils restent intacts.

Un seul mélange d'étiquettes par participant est réutilisé pour les 3
alignements comme contrôle descriptif. Ce n'est pas 5000 réentraînements sur
des étiquettes mélangées. Les tests et clusters appariés des courbes corrigent
les deux comparaisons HMP-prompt/HMP-réponse, et sont exploratoires : les
participants partagent des données d'entraînement et des images, leurs scores
ne sont donc pas indépendants au sens strict de l'inférence de groupe.
L'apprentissage HMP en amont et le prétraitement des exports sont à clarifier
avec le professeur. Aucune interprétation cognitive automatique de l'événement 3.

## Exécuter

Sur Jed, dans /scratch/bendaoud/food/general_hmp :
mkdir -p logs
sbatch run_jed.sbatch

Il faut aussi alignment_comparison/compare_alignments.py juste à côté.
Le fichier natif et l'export HMP sont déjà sur Jed après la comparaison own.
Les features sont mises en cache par participant. Relancer avec les mêmes
entrées et code réutilise ces features. Les scores complets sont également
mis en cache. L'ancienne courbe own n'est pas réutilisée comme score general.

Test local court :
python run_general.py --subjects 6 --repeats 1 --out results_smoke

## Sorties

results/real/alignment_comparison.png : trois courbes general réelles.
results/shuffled/alignment_comparison.png : trois courbes contrôle.
results/real/paired_tests.csv et paired_clusters.csv : comparaisons d'alignements.
results/real_vs_shuffled_summary.csv : AUC moyennes réelles et contrôle.
results/general_scores.npz : scores par participant et nombre de plis valides.
results/participants.csv : exclusions et effectifs de l'ensemble initial.
results/protocol.json : méthode, paramètres et limites.

Comparer les alignements dans ce protocole est l'objectif principal ; comparer
own LDA à general template mêle un changement de modèle et de population
 d'entraînement. Ne pas attribuer cette différence uniquement à HMP.
