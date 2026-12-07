# Décodage point par point — recommandations du professeur

35 sujets, LDA shrinkage, cinq plis fixes par image, pas de z-score par électrode.
Un modèle indépendant pour CHAQUE échantillon natif à 256 Hz (3,90625 ms).
Display : −100 à 1000 ms ; choice : −100 à 1500 ms. Le côté de réponse est
réaligné sur response_time, de −400 à +100 ms, sur les essais health.

Les six variantes sont : référence, lissage centré de 11 points, passe-haut
1/2/3 Hz séparément, rejet ±100 µV. Le classifieur utilise les 64 électrodes
au seul point considéré. Seul le lissage utilise ses 5 voisins avant et après.

Pour le rejet, chaque essai est contrôlé sur 500 ms centrées autour du point
décodé. Une fenêtre non entièrement disponible exclut l'essai pour ce point ;
les points sans deux classes dans chaque pli sont notés NaN, jamais zéro.
Le rejet change la composition des essais : un gain ne prouve pas à lui seul
une amélioration sur les mêmes données. Consulter n_subjects et mean_trials_kept.

Le passe-haut est appliqué aux epochs entières disponibles et reste exploratoire :
les effets de bord persistent, le continu serait préférable. Le lissage centré
et le filtrage aller-retour sont non causaux. Ne pas interpréter les courbes
comme des latences exactes. Aucun test de significativité ni contrôle par
étiquettes mélangées n'est inclus dans cette première comparaison.

Les caches par sujet permettent une reprise avec le même protocole. Le notebook
ne modifie pas les anciens résultats. L'unité volt est une hypothèse explicite
fondée sur la convention EEG et les amplitudes, sans attribut unité dans ce fichier.
