HMP event 3 | Replication of the lab's within-participant analysis

Open EEG_Food_choice.ipynb to inspect the archived results without loading EEG.
The final 112-participant figure is plots/decoding_hmp_event3.png. The earlier
six-person pilot is superseded. The original lab notebooks are in originals/.

From the repository root, set FOODEEG_HMP3 to the lab's exported
event_wise_activity/epoch_data_3.nc and run

    python food_prof/resume_hmp.py --workers 2 --out runs/event3

The script keeps valid Healthy? Yes/No trials with complete finite HMP epochs.
It averages consecutive blocks of five samples, dropping the final incomplete
block, and fits standardised shrinkage LDA in five stratified image folds.
Participants need at least ten trials per answer. New caches are fingerprinted
in the output directory. The archived run used its original notebook caches.
Use alignment_comparison/ to compare landmarks on an identical trial set.

Optional export from the lab's fitted HMP model

The supplied event-3 file is sufficient for all decoding analyses. To regenerate
the event files with plot_and_export_event_activity.ipynb, use the lab's HMP
and MNE environment and place epoch_data.nc, models.pkl and info.fif in
food_prof/estimation_files/. This upstream step loads the native file in memory.
The notebook writes to food_prof/exported_events/. Set FOODEEG_HMP3 explicitly
to use a regenerated file. The fitted lab model is not distributed here.
