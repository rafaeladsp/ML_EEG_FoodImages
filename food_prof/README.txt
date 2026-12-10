Ouvrir ce dossier dans VS Code puis EEG_Food_choice.ipynb.
Installer requirements.txt dans le kernel choisi si besoin.

PREMIER TEST : événement 3
Donnée requise : event_wise_activity/epoch_data_3.nc (3,79 Go sur SharePoint).
Le téléchargement a été demandé mais sa présence doit être confirmée.
La copie locale utilise open_dataset : un sujet est chargé à la fois.
Les originaux exacts sont conservés dans originals/.
Le modèle original du professeur contient StandardScaler ; il est conservé pour référence.
Aucun entraînement n'a été lancé.

EXPORT DES SIX ÉVÉNEMENTS (optionnel)
plot_and_export_event_activity.ipynb nécessite aussi hmp et mne,
ainsi que estimation_files/models.pkl (pas encore récupéré).
Le gros epoch_data.nc existant est réutilisé via un lien.
L'export peut consommer beaucoup de mémoire : inutile si les .nc exportés sont téléchargés.

Ce dossier reproduit la structure utile pour démarrer ; ce n'est pas une copie intégrale du OneDrive.
Les dossiers data/ et code/ sont actuellement vides.
