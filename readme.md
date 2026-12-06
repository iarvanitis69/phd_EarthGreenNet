# EarthGreenNet

Το EarthGreen-Net εκτιμά τη σεισμική βραδύτητα ανά voxel με PyTorch και
διαβάζει απευθείας το HDF5 του preprocessing. Ο κώδικας βρίσκεται στο
[`earthgreen/`](earthgreen/).

## Περιεχόμενα

- [Incremental Eikonal Inversion · εγκατάσταση και εκτέλεση](incremental_eikonal_inversion/README.md)

- [Ροή εκπαίδευσης FNN](#ροή-εκπαίδευσης-fnn)
- [Φυσικό μοντέλο και συναρτήσεις loss](#φυσικό-μοντέλο-και-συναρτήσεις-loss)
- [Δομή δεδομένων HDF5](#δομή-δεδομένων-hdf5)
- [Επιθεώρηση και μεμονωμένη εκπαίδευση](#επιθεώρηση-και-μεμονωμένη-εκπαίδευση)
- [Διαγνωστικά loss και gradients](#διαγνωστικά-loss-και-gradients)
- [Αναζήτηση Optuna από checkpoint](#αναζήτηση-optuna-από-checkpoint)

## Ροή εκπαίδευσης FNN

Η κανονική εκκίνηση ανοίγει γραφικό παράθυρο:

Στο PyCharm άνοιξε το `run_gui.py` στη ρίζα του project και πάτησε **Run**.
Χρησιμοποίησε τον interpreter του `phd_conda_env_p10`. Δεν απαιτείται ρύθμιση
Module name ή working directory.

```bash
conda activate phd_conda_env_p10
python -m earthgreen
```

Δεν απαιτείται Jupyter Notebook. Το GUI χρησιμοποιεί Tkinter του ίδιου environment.
Για διαφορετική βάση δεδομένων:

```bash
python -m earthgreen.gui --base-dir /path/to/Events
```

### Επιλογή preprocessing και Training Run

Πρώτα επιλέγεις preprocessing run από τη λίστα των καταλόγων ημερομηνίας/ώρας
στο `BASE_DIR` του `phd_configuration/config.yaml`. Γίνονται δεκτές ονομασίες
όπως `2026_11_25_17:54:43` και `2026-12-01_10-30-00`. Εμφανίζονται μόνο
κατάλογοι με έγκυρο `tensor_data.hd5` και συμβατό `config.yaml` γεωμετρίας.
Μετά επιλέγεις «Δημιουργία νέου Training Run» ή υπάρχον `NN_*`, `FCN_*` ή `EIKONAL_*` run
του συγκεκριμένου preprocessing. Τα κουμπιά **Create**, **Open**, **Delete**
δημιουργούν, ανοίγουν ή διαγράφουν το επιλεγμένο Training Run.
Η επιλογή φακέλου δεν ξεκινά εκπαίδευση.

Με την επιλογή preprocessing εμφανίζεται το `configuration.yaml` (ή το
`config.yaml`, όταν αυτή είναι η αποθηκευμένη ονομασία) σε ξεχωριστό πλαίσιο
μόνο για ανάγνωση. Με ένα κλικ σε υπάρχον Training Run εμφανίζεται το δικό του
`configuration.yaml` στο πλαίσιο επεξεργασίας (για παλιά JSON-only runs φορτώνεται το JSON).
Το πλαίσιο **Lambda results of selected Training Run** εμφανίζει τα εύρη
`lambda1`, `lambda2` μετά το Pilot και τις καλύτερες τιμές, trial, epoch και
validation cross μετά το Optuna. Ανανεώνεται κατά την επιλογή run και την
ολοκλήρωση βήματος. Ακυρωμένα αποτελέσματα επισημαίνονται ως `stale` και δεν
εμφανίζονται ως έγκυρες επιλογές.
Το πλαίσιο **Live Optuna progress** ανανεώνεται περίπου κάθε δευτερόλεπτο:
δείχνει τρέχον trial (το 0 είναι baseline), epoch/όριο, validation cross,
καλύτερο validation cross και epoch, καθώς και τον μετρητή patience.
Ο πίνακας κρατά την πρόοδο κάθε trial και δείχνει `Early stopping` όταν
ενεργοποιείται. Τα στοιχεία διαβάζονται μόνο από το υπάρχον SQLite study και τα
`history.jsonl`, χωρίς νέα αρχεία συχνοτήτων και χωρίς πρόσβαση στα test δεδομένα.
Λειτουργεί και όταν ανοίξεις το ίδιο run σε άλλο παράθυρο για παρακολούθηση
ενεργής εκτέλεσης. Η προβολή της προόδου δεν ξεκινά ή επανεκκινεί εκπαίδευση.
Η καρτέλα **Live execution** εμφανίζει ζωντανά την εξέλιξη όλων των σταδίων
και των συγκριτικών εκτελέσεων: epoch, ενεργό συχνοτικό υποστάδιο, active/full
training και validation cross-loss, συνολικό loss και πλήθος παρατηρήσεων.
Ανοίγει αυτόματα όταν ξεκινά ένα βήμα. Οι ίδιες καταγραφές συνεχίζουν να
τυπώνονται στην κονσόλα. Η προβολή κρατά τις τελευταίες 5.000 γραμμές, ενώ
τα αρχεία history κάθε εκπαίδευσης διατηρούν όλα τα epochs.

Το **Stop Optuna** ζητά ασφαλή διακοπή στο τέλος του τρέχοντος epoch, αφού
γραφτούν history, τελευταίο και καλύτερο checkpoint και οι καταστάσεις μοντέλου.
Δεν ξεκινά επόμενο trial. Το ημιτελές trial επισημαίνεται ως `Stopped by user`
στο GUI και παραμένει `RUNNING` στη SQLite, ώστε να συνεχιστεί με την ίδια
ταυτότητα. Τα ολοκληρωμένα trials και το `trials.csv` διατηρούνται.
Το run εμφανίζεται ως `stopped` και το τελικό Training παραμένει κλειδωμένο.
Το παράθυρο παραμένει ανοιχτό. Το αίτημα Stop συνδέεται με τη συγκεκριμένη
εκτέλεση, ώστε παλιό αίτημα να μην σταματήσει μελλοντική εκτέλεση. Το κουμπί
λειτουργεί και από παράθυρο παρακολούθησης του ίδιου run. Παλαιές ήδη ενεργές
διεργασίες δεν διαθέτουν τον νέο μηχανισμό: απαιτείται εκκίνηση από το
ενημερωμένο GUI για να ενεργοποιηθεί το Stop.
Το **Resume Optuna** συνεχίζει στο ίδιο Training Run, study και trial από το
επόμενο epoch του τελευταίου checkpoint. Τα ολοκληρωμένα trials παραλείπονται,
η ιστορία συνεχίζεται στο ίδιο αρχείο και δεν δημιουργείται νέο NN run ή αρχείο
αρχειοθέτησης. Επαναφέρονται μοντέλο, Adam, StepLR, καλύτερο validation epoch,
μετρητής patience και οι καταστάσεις των Python/NumPy/PyTorch/CUDA RNG.
Η κατάσταση του Optuna sampler φυλάσσεται στο `optuna/sampler.pkl`, ώστε η
συνέχεια να μην ξεκινά πάλι τον sampler από το αρχικό seed. Το ίδιο συνολικό
budget trials και το όριο epochs εξακολουθούν να ισχύουν.
Το Resume επιτρέπεται μόνο για συμβατό `stopped` run: ελέγχονται το Pilot,
τα δεδομένα, configuration, κώδικας και hashes των αποθηκευμένων αρχείων.
Checkpoints παλαιότερων εκδόσεων χωρίς τα απαραίτητα στοιχεία συνέχισης δεν
ενεργοποιούν το Resume. Επαναλαμβανόμενο Resume μετά από επιτυχή ολοκλήρωση
δεν ξανατρέχει trials, ενώ το lock αποτρέπει ταυτόχρονη συνέχεια από δύο παράθυρα.
Το **Run again** παραμένει νέα αναζήτηση με αρχειοθέτηση των προηγούμενων
αποτελεσμάτων. Δεν αποτελεί resume από το τελευταίο epoch ή trial.

```text
2026-12-01_10-30-00/
├── config.yaml                 # preprocessing
├── tensor_data.hd5             # κοινή είσοδος, δεν αντιγράφεται
└── output/
    └── NN_2026-12-01_14-00-00/
        ├── configuration.yaml  # ενεργές ρυθμίσεις αυτού του NN run
        ├── run.json            # κατάσταση και έλεγχοι εγκυρότητας
        ├── datasets.json
        ├── pilot_training/
        ├── optuna/             # SQLite, trials, επιλεγμένα λ και epoch
        ├── training/
        ├── validation/optuna/  # ιστορικό validation ανά Optuna trial
        ├── validation/final/   # ανεξάρτητη αξιολόγηση του τελικού μοντέλου
        └── test/
```

Η ώρα στον φάκελο εκτέλεσης είναι η τοπική ώρα δημιουργίας του run. Οι φάκελοι αποτελεσμάτων
δημιουργούνται όταν εκτελείται το αντίστοιχο βήμα. Το νέο run παίρνει αρχικές
ρυθμίσεις από το `configuration.yaml` του repository (`--template` δέχεται YAML ή JSON).
Έπειτα χρησιμοποιεί το αποθηκευμένο YAML του run. Με το Save configuration
αποθηκεύεται μόνο το YAML και αφαιρείται τυχόν παλιό JSON configuration. Η συνέχιση χρησιμοποιεί τον ίδιο φάκελο.
Σε παλιά runs χωρίς YAML διαβάζεται το υπάρχον JSON μέχρι την επόμενη αποθήκευση,
η οποία το αντικαθιστά με YAML.

Τα κουμπιά ακολουθούν τη σειρά Pilot Training → Optuna → Training → Validation → Test. Το validation γίνεται μέσα σε κάθε Optuna trial για επιλογή
υπερπαραμέτρων και epoch. Κάθε επόμενο κουμπί ενεργοποιείται μόνο με έγκυρα
αποτελέσματα όλων των προηγούμενων βημάτων. Ελέγχονται απαιτούμενα αρχεία,
πεπερασμένες παράμετροι, ολοκληρωμένα trials και SHA-256 εισόδου, configuration,
επιστημονικού κώδικα και αποτελεσμάτων. Αλλαγή configuration ακυρώνει την
εγκυρότητα προηγούμενων αποτελεσμάτων. Η επανεκτέλεση αρχειοθετεί το επιλεγμένο
βήμα και τα εξαρτώμενα αποτελέσματα στο `invalidated/<datetime>/` του ίδιου run.
Τα παλιά αποτελέσματα διατηρούνται για έλεγχο. Το τελικό Test παραμένει
κλειδωμένο μέχρι να ολοκληρωθούν η επιλογή υπερπαραμέτρων, το τελικό Training και το Validation.
Δύο παράθυρα δεν μπορούν να εκτελούν ταυτόχρονα βήματα στο ίδιο run.

### Create / Open / Delete Training Run

Διάλεξε πρώτα preprocessing και μετά το επιθυμητό radio button, πριν πατήσεις
**Create**. Το μοντέλο και οι ρυθμίσεις του πίνακα αποθηκεύονται στο νέο run
και ο φάκελος δημιουργείται αμέσως μέσα στο `<preprocessing>/output/`:

| Προεπιλεγμένη επιλογή | Όνομα φακέλου |
|---|---|
| Standard Training | `NN_YYYY-MM-DD_HH-MM-SS` |
| Frequency Continuation Training | `FCN_YYYY-MM-DD_HH-MM-SS` |
| FNN with Eikonal Solver | `EIKONAL_YYYY-MM-DD_HH-MM-SS` |

Το **Create** λειτουργεί και όταν έχεις ήδη ανοίξει άλλο run: χρησιμοποιεί
την τρέχουσα επιλογή και τις ρυθμίσεις του editor για ένα ξεχωριστό run, χωρίς
να χρειάζεται να αποθηκεύσεις τις αλλαγές πάνω στο προηγούμενο.
Το **Open** φορτώνει το αποθηκευμένο configuration του επιλεγμένου run.
Η λίστα περιέχει μόνο πραγματικούς φακέλους εκτελέσεων. Η δημιουργία γίνεται
αποκλειστικά με το κουμπί Create.

Το **Delete** ζητά επιβεβαίωση με την πλήρη διαδρομή και διαγράφει οριστικά
μόνο τον επιλεγμένο φάκελο Training Run μαζί με configurations, checkpoints
και αποτελέσματα. Δεν διαγράφει το `tensor_data.hd5`, το preprocessing config
ή γειτονικά runs. Η διαγραφή ενεργής εκτέλεσης απορρίπτεται και στον backend
με έλεγχο του run lock και της κατάστασης εκτέλεσης. Κατά την εκτέλεση βήματος
τα κουμπιά Create/Open/Delete απενεργοποιούνται στο ίδιο παράθυρο.

### Training Strategy — Frequency Continuation

Στην καρτέλα **Training Strategy** επιλέγεις **Standard Training** ή
**Frequency Continuation Training**. Στον πίνακα ρυθμίζεις τα πέντε εμφωλευμένα
εύρη συχνοτήτων και τα epochs ανά υποστάδιο, χωριστά για Pilot και Optuna/Training.
Πατάς **Apply strategy to configuration**, έπειτα **Save configuration**.
Η απλή επιλογή στρατηγικής ή run δεν ξεκινά εκπαίδευση.

Το Standard χρησιμοποιεί όλες τις αποδεκτές κοινές συχνότητες στο 0,5–30 Hz.
Το Continuation χρησιμοποιεί, αρχικά, 0,5–2 → 0,5–5 → 0,5–10 → 0,5–20 →
0,5–30 Hz, με 20 epochs ανά υποστάδιο Pilot (100 συνολικά) και 80 ανά υποστάδιο
Optuna (400 συνολικά). Το τελευταίο εύρος πρέπει να είναι 0,5–30 Hz.
Τα δύο budgets Standard παραμένουν στα `exploration.epochs`, `optuna.epochs`.
Στο Continuation τα αντίστοιχα budgets προκύπτουν από τα αθροίσματα του πίνακα.

Κάθε ανεξάρτητο fit/trial ξεκινά από την ίδια αρχικοποίηση. Στη μετάβαση
συχνοτήτων παραμένουν οι εκπαιδευμένες παράμετροι, ο Adam και ο StepLR.
Το cross-loss παραμένει ο ίδιος μέσος όρος των παρατηρήσεων του ενεργού εύρους.
Δεν γίνεται interpolation συχνοτήτων ή εισαγωγή πρόσθετων καθυστερήσεων.
Τα ζεύγη χωρίς παρατηρήσεις σε ένα εύρος παραλείπονται μόνο σε αυτό το εύρος.
Αν ολόκληρο το ενεργό training ή validation είναι κενό, η εκτέλεση απορρίπτεται.

Σε κάθε epoch καταγράφονται στο `history.jsonl`, μετά την ενημέρωση παραμέτρων:
`cross`, `full_cross`, `validation_active_cross`, `validation_cross` (πλήρες φάσμα),
`total`, `full_total`, `validation_total`, `validation_full_total`, οι όροι
regularization, `frequency_substage`, `substage_epoch`, `low_hz`, `high_hz`,
`observations`, `full_observations`, `validation_observations` και
`validation_full_observations`. Κάθε cross διαιρείται με το δικό του πλήθος
παρατηρήσεων. Οι αξιολογήσεις γίνονται χωρίς gradients/optimizer updates.
Οι καμπύλες αποθηκεύονται σε `loss_curves.png` και η ζωντανή πρόοδος Optuna
δείχνει επιπλέον υποστάδιο, ενεργό/full training cross και πλήθη παρατηρήσεων.

Το Optuna αξιολογεί το πλήρες validation φάσμα σε κάθε epoch. Για Continuation,
μόνο το πέμπτο υποστάδιο συμμετέχει στην επιλογή καλύτερου checkpoint και στο
patience του early stopping, ώστε κάθε trial να περνά και τα πέντε εύρη.
Το τελικό Training επαναλαμβάνει το ίδιο πρόγραμμα μέχρι το επιλεγμένο
`best_epoch`, άρα μόνο το τελευταίο υποστάδιο μπορεί να έχει λιγότερα epochs.
Το Pilot και το τελικό Training δεν έχουν early stopping. Η μέθοδος υπολογισμού
εύρους λ από το Pilot και επιλογής λ από το Optuna παραμένει ίδια.
Το Stop/Resume επαναφέρει και το συχνοτικό υποστάδιο· αλλαγή προγράμματος
δεν επιτρέπει συνέχεια ασύμβατου checkpoint.

Στις νέες εκτελέσεις, οι ενημερώσεις παραμέτρων του τελικού Training χρησιμοποιούν
αποκλειστικά το δημοσιευμένο training split. Το validation παραμένει ανεξάρτητο
και αξιολογείται κατά την εκπαίδευση και στο ξεχωριστό βήμα Validation.
Το Test διαβάζεται μετά τα προηγούμενα στάδια. Παλιές εκπαιδεύσεις που είχαν
ενώσει training και validation παραμένουν ως ιστορικά αποτελέσματα, χωρίς
μετατροπή τους σε ανεξάρτητη αξιολόγηση με τον νέο κώδικα.

Το **Controlled strategy comparison...** εκτελεί δύο απομονωμένα fits σε
`comparisons/<datetime>/standard/` και `frequency_continuation/`. Χρησιμοποιούν
το ίδιο training split, seed, αρχικοποίηση, Adam/StepLR και σταθερά λ που ορίζεις
στον διάλογο, με ίδιο συνολικό budget (άθροισμα των πέντε Optuna/Training epochs).
Το early stopping απενεργοποιείται και συγκρίνονται τα τελικά πλήρους φάσματος
cross στο `comparison.csv` και `comparison.json`. Το validation αξιολογείται
χωρίς ενημερώσεις. Η προαιρετική αξιολόγηση Test γίνεται μετά και τα δύο fits,
μόνο όταν το run έχει έγκυρα Optuna, Training και Validation και χρησιμοποιούνται
τα ήδη επιλεγμένα λ. Τα παραγωγικά αποτελέσματα και το run manifest δεν αλλάζουν.

### FNN with Eikonal Solver

Το τρίτο radio button **FNN with Eikonal Solver** επιλέγει ανεξάρτητη
αρχιτεκτονική (`architecture: eikonal`). Τα δύο προηγούμενα κουμπιά παραμένουν
στην αρχιτεκτονική προκαθορισμένων ακτίνων (`architecture: fnn`).
Η αρχιτεκτονική αποθηκεύεται στο configuration του run.

Με προεπιλεγμένο το τρίτο radio button, το **Create** δημιουργεί εξαρχής τον φάκελο:

```text
<preprocessing>/output/EIKONAL_YYYY-MM-DD_HH-MM-SS/
    configuration.yaml
    run.json
    datasets.json
    pilot_training/
    optuna/
    training/
    validation/optuna/
    validation/final/
    test/
```

Αν αλλάξει το μοντέλο μετά τη δημιουργία ενός ακόμη κενού run,
το πρόθεμα διορθώνεται στην πρώτη εκκίνηση Pilot. Αν υπάρχουν προηγούμενα αποτελέσματα NN, δημιουργείται
ξεχωριστός Eikonal φάκελος. Όταν ανοίγεις υπάρχον `EIKONAL_*`, η συνέχεια και
το Resume χρησιμοποιούν τον ίδιο φάκελο. Δεν αντιγράφονται HDF5 αρχεία.

Η ροή παραμένει **Pilot → Optuna → Training → Validation → Test**, με τα ίδια
δημοσιευμένα splits και τα ίδια ποσοστά του HDF5. Η διαδικασία εύρεσης λ,
η κανονικοποίηση με το πλήθος παρατηρήσεων, τα phase-only φάσματα και οι
`common_accepted_freqs_of_pair` επαναχρησιμοποιούνται. Το Eikonal διατηρεί το
πρόγραμμα συχνοτήτων που είναι αποθηκευμένο στο `training_strategy.name`:
`standard` ή `frequency_continuation`. Η αρχική επιλογή σε νέο run είναι
Standard· το YAML επιτρέπει και Frequency Continuation με Eikonal.

Το `a` έχει πραγματικό σχήμα `(4k, 4k, k)` και μία κοινή παράμετρο για κάθε
voxel, συμπεριλαμβανομένων όσων δεν βρίσκονταν στις αποθηκευμένες ακτίνες.
Το πρώτο layer δεν δέχεται εξωτερικά δεδομένα. Ο νόμος βραδύτητας είναι
`S = S_min + (S_max-S_min)*sigmoid(a)`, με αρχικό `a=logit((S_ref-S_min)/(S_max-S_min))`.
Τα όρια και το reference υπολογίζονται στο φυσικό βάθος κάθε κέντρου voxel.
Spatial και prior παραμένουν οι ίδιοι μέσοι όροι, τώρα πάνω στο πλήρες πλέγμα.
Τα checkpoints κρατούν το τρισδιάστατο `a`, ενώ τα NPZ διαθέτουν και το πλήρες
`a_grid` και επίπεδη αντιστοίχιση voxel IDs για διαγνωστικά εργαλεία.

**Αριθμητική μέθοδος.** Υλοποιείται ισότροπη Eikonal με πρώτης τάξης Godunov
upwind διαφορές και Fast Marching σε ορθογώνιο πλέγμα, σύμφωνα με τη
[μέθοδο FMM του Sethian](https://math.berkeley.edu/~sethian/2006/Explanations/fast_marching_explain.html).
Οι βραδύτητες των cells μεταφέρονται στους κόμβους/κορυφές με μέσο όρο γειτονικών
cells (αντιγραφή της οριακής τιμής όπου λείπει γειτονικό cell).
Η εστία εισάγεται ως εικονικό σημείο με χρόνο μηδέν. Οι οκτώ κορυφές του cell
που την περιέχει αρχικοποιούνται με τοπική ολοκλήρωση βραδύτητας κατά μήκος
του μικρού ευθύγραμμου τμήματος από την εστία· εκτός αυτού του cell λύνεται η
διακριτοποιημένη Eikonal. Οι χρόνοι σταθμών προκύπτουν με τριγραμμική παρεμβολή.
Αυτό είναι αριθμητική προσέγγιση πρώτης τάξης: το σφάλμα ελέγχεται με πύκνωση
πλέγματος, ειδικά κοντά στην εστία. Δεν ισχυριζόμαστε ακριβείς συνεχείς χρόνους
σε χονδρό πλέγμα ή εγγυημένη βελτίωση του cross-loss πριν από σύγκριση.

Το backward χρησιμοποιεί αναλυτικό διακριτό adjoint, σε αντίστροφη αιτιακή
σειρά. Για το ενεργό stencil ισχύει `sum((T-t_j)^2/h_j^2)=S^2`, άρα
`dT/dt_j=((T-t_j)/h_j^2)/sum((T-t_l)/h_l^2)` και
`dT/dS=S/sum((T-t_l)/h_l^2)`. Περιλαμβάνονται και οι παράγωγοι της αρχικοποίησης
εστίας, του averaging και της παρεμβολής. Δεν χρησιμοποιούνται fake/straight-through
παράγωγοι, ανεξάρτητα Δτ ανά συχνότητα ή ανακατασκευή ακτίνων.
Στα σημεία αλλαγής του ενεργού stencil η λύση είναι κατά τμήματα διαφορίσιμη·
δεν υποστηρίζονται δεύτερες παράγωγοι. Μία επίλυση εξυπηρετεί όλους τους σταθμούς
του ίδιου event σε κάθε αξιολόγηση του τρέχοντος S. Μετά από optimizer update
οι χρόνοι επανυπολογίζονται. Η Green παραμένει `exp(-i*2*pi*f*T)`.

Με `device: cpu`, ο solver χρησιμοποιεί Fast Marching και reverse-causal
adjoint στη CPU. Με `device: cuda` ή `device: gpu` χρησιμοποιεί πραγματικό CUDA
backend: παράλληλη μονοτονική χαλάρωση της ίδιας διακριτοποιημένης Godunov
Eikonal και implicit adjoint. Τα S, T, coefficients και gradients παραμένουν
στη GPU. Στη CPU υπολογίζονται μόνο οι σταθερές γεωμετρίας και ελέγχονται scalar
κριτήρια σύγκλισης. Δεν γίνεται μεταφορά του πεδίου στην CPU για επίλυση.
Η σύγκλιση απαιτείται τόσο στο forward όσο και στο backward· διαφορετικά
επιστρέφεται σφάλμα αντί για μη επαληθευμένες παραγώγους.
Τα δύο backends ελέγχονται για συμφωνία χρόνων και gradients. Η GPU διατηρεί
το ίδιο σφάλμα διακριτοποίησης πρώτης τάξης, δεν αλλάζει το φυσικό πρόβλημα.

Το **Live execution** εμφανίζει κατά την έναρξη `requested_device`, πραγματικό
`device` και `solver`. Για Eikonal/CUDA αναμένεται `device=cuda:0` και
`solver=cuda_godunov_discrete_adjoint`. Το `gpu` είναι αποδεκτό alias του `cuda`.
Το `auto` επιλέγει CUDA όταν διατίθεται, αλλιώς CPU· ρητό `cuda`/`gpu` χωρίς
διαθέσιμη GPU προκαλεί σφάλμα. Το configuration του ήδη επιλεγμένου run έχει
προτεραιότητα έναντι του κεντρικού προτύπου. Η αλλαγή του προτύπου δεν μεταφέρει
μια ήδη ενεργή εκτέλεση σε άλλη συσκευή. Για νέο backend χρειάζεται επανεκκίνηση
της εφαρμογής και νέα εκτέλεση με το σωστό αποθηκευμένο configuration.
Η χρήση GPU σε μικρά πλέγματα δεν εγγυάται μεγαλύτερη ταχύτητα ή συνεχή υψηλή
ένδειξη utilization λόγω κόστους εκκίνησης των kernels και μεταφοράς δεδομένων.
Η επιλογή του μοντέλου από το GUI δεν ξεκινά εκπαίδευση.

**Δεδομένα.** Ο ray-free reader χρησιμοποιεί τα ίδια αποδεκτά ζεύγη/φάσματα από
`tensor_data.hd5`, χωρίς να διαβάζει `Lk`, `voxel_id` ή `voxel_depth_km` ανά ακτίνα.
Τα όρια και οι διαστάσεις του πλήρους πλέγματος προκύπτουν από το αποθηκευμένο
preprocessing `config.yaml`. Υποστηρίζονται ενσωματωμένα HDF5 πεδία:

```text
/events/<event>/source_xyz_km                       # (3,), study-area XYZ km
/events/<event>/<station>/station_xyz_km            # (3,), ίδιο frame
/grid/shape                                       # προαιρετικό (3,)
/grid/origin_xyz_km                                # προαιρετικό (3,)
/grid/spacing_km                                   # προαιρετικό (3,)
```

Αν υπάρχει `/grid`, πρέπει να συμφωνεί με τη γεωμετρία του preprocessing config.
Τα παλιότερα compact αρχεία δεν έχουν XYZ εστιών/σταθμών. Σε αυτά διαβάζονται
αποκλειστικά τα `cart` από τα `event.json` και `<station>.json` του συνοδευτικού
`boundaries.hd5` (`collections/boundaries/events/included`). Η διαδρομή ορίζεται
στο `eikonal.geometry_archive`, σχετική με τον φάκελο preprocessing ή απόλυτη.
Με `null` απενεργοποιείται το fallback και απαιτούνται ενσωματωμένα XYZ.
Το επιπλέον HDF5 καταγράφεται/ελέγχεται με SHA-256 για συνέχιση και Resume.
Ελλιπείς συντεταγμένες ή σημεία εκτός πλέγματος προκαλούν σαφές σφάλμα· δεν
γίνεται σιωπηρό clipping ή υπόθεση για τη βραδύτητα έξω από τη μελέτη.
Κανένα υπάρχον αρχείο δεδομένων ή checkpoint δεν τροποποιείται.

**Έλεγχοι.** Το `tests/test_eikonal.py` ελέγχει ομογενές μέσο με αναλυτικούς
χρόνους, μείωση σφάλματος κατά την πύκνωση, διάθλαση δύο στρωμάτων με τον νόμο
Snell, residual της διακριτοποιημένης Eikonal, PyTorch gradcheck και παράγωγο
του cross-loss μέχρι το `a` με πεπερασμένες διαφορές. Ελέγχει επίσης ένα solve
ανά event, επανυπολογισμό μετά από αλλαγή S, ray-free HDF5, πλήρη πενταβάθμια
ροή, ξεχωριστούς φακέλους και ακριβή ισοδυναμία Stop/Resume σε συνέχεια συχνοτήτων.

### Προαιρετική βραδύτητα S(f) — κοινό β

Το κοινό checkbox **Enable frequency-dependent slowness (β)** εφαρμόζεται και
στις τρεις επιλογές μοντέλου και είναι εξ ορισμού αποεπιλεγμένο. Όταν παραμένει
κλειστό, κατασκευάζεται ακριβώς η προηγούμενη κλάση μοντέλου, χωρίς επιπλέον
παραμέτρους ή στάδια. Όταν ενεργοποιείται:

```yaml
frequency_dependent_slowness:
  enabled: true
  reference_frequency_hz: 4.0
  beta_min: 0.0
  beta_max: 0.1
  beta_step: 0.001
  sampler: grid
```

Ισχύουν `a0_k - beta*ln(f/f0)` και η υπάρχουσα bounded sigmoid. Το `a0` είναι
το φυσικό logit αναφοράς, με την ίδια αρχικοποίηση όπως πριν. Στην αρχική ray
FNN το αποθηκευμένο `a` είναι offset από το `reference_logit`, οπότε
`a0=a+reference_logit`. Στο Eikonal το `a` είναι ήδη το φυσικό logit. Δεν
επιβάλλεται μηδενική αρχικοποίηση. Τα NPZ αποθηκεύουν τόσο το συμβατό `a` όσο
και το φυσικό `a0`, το κοινό `beta` και τη συχνότητα αναφοράς.
Η διαφορά δύο sigmoid υλοποιεί την ίδια μαθηματική εξίσωση διατηρώντας την
ακριβή υπάρχουσα τιμή βραδύτητας στο β=0. Ακόμη και στο β=0 παραμένει η
παράγωγος ως προς β, ώστε να μπορεί να ξεκινήσει η κοινή εκπαίδευση.

Όπως επιλέχθηκε για αυτή τη λειτουργία, **Spatial και Prior υπολογίζονται στο
S(f0=4 Hz)**, όχι ως μέσοι όροι συχνοτήτων. Το ίδιο ισχύει σε grid search,
Pilot, Optuna και τελικό training. Έτσι η έννοια και οι παρονομαστές των δύο
regularizers διατηρούνται. Στην αρχική σάρωση, όπου το a0 είναι σταθερό,
οι δύο αυτοί όροι είναι ανεξάρτητοι του β.

Το Pilot με ενεργό β απαιτεί δημοσιευμένο `pilot_training_set` στο HDF5 και
έχει δύο διαδοχικά υποστάδια:

1. **Beta grid:** Optuna GridSampler αξιολογεί ακριβώς τα 101 β από 0 έως 0,1
   με βήμα 0,001, με παγωμένο το αρχικό a0. Δεν δημιουργείται optimizer και δεν
   γίνεται backward ή optimizer step. Χρησιμοποιούνται μόνο τα pilot events
   και οι κοινές αποδεκτές συχνότητές τους στο 0,5–30 Hz, με objective το
   observation-weighted mean cross-loss. Καταγράφονται και οι τρεις losses.
   Σε ισοπαλία επιλέγεται το μικρότερο β. Αποθηκεύονται στο
   `pilot_training/beta_search/` τα `study.sqlite3`, `trials.csv`, `history.jsonl`,
   `best.json` και `cross_vs_beta.png`. Το best.json περιλαμβάνει β_best, cross
   στο β=0, ποσοστιαία μείωση και τα pilot event IDs. Η ακέραιη κατασκευή του
   πλέγματος αποφεύγει την απώλεια του τελικού σημείου από floating point.
2. **Κανονικό Pilot:** νέο μοντέλο από την αρχική διαδικασία a0 και β_best.
   Ο Adam εκπαιδεύει από κοινού a0 και β. Μετά από κάθε step το β προβάλλεται
   στο `[0,+infinity)`, επιτρέποντας ακριβώς β=0 με ενεργή παράγωγο. Το 0,1
   περιορίζει μόνο την αρχική σάρωση, όχι τη μετέπειτα εκπαίδευση. Τα epochs,
   το πρόγραμμα συχνοτήτων και οι αρχικοί συντελεστές λ του Pilot παραμένουν
   όπως πριν. Τα `history.jsonl` και `loss_curves.png` περιλαμβάνουν και β.

Και τα δύο υποστάδια του ενεργού Pilot διαβάζουν αποκλειστικά pilot phases:
δεν χρησιμοποιούν ούτε για αξιολόγηση validation/test παρατηρήσεις.
Τα προφίλ και η σταθερή ταυτότητα του πλέγματος παραμένουν τα υπάρχοντα.
Τα cross/spatial/prior του κανονικού Pilot τροφοδοτούν την ίδια προηγούμενη
μέθοδο εκτίμησης των ευρών λ1/λ2. Κάθε ανεξάρτητο επόμενο Optuna trial και το
τελικό training ξεκινούν από το ίδιο αρχικό a0 και β_best της σάρωσης, ώστε η
σύγκριση λ να κρατά κοινή αρχικοποίηση. Το β παραμένει trainable και εκεί.
Τα checkpoints κρατούν β, optimizer state και dispersion settings· το Resume
επαναφέρει όλα αυτά. Validation/Test χρησιμοποιούν το εκπαιδευμένο β του
αποθηκευμένου τελικού μοντέλου.

Με ενεργό β το Eikonal λύνει **διαφορετικό πεδίο ανά event και ανά ενεργή
συχνότητα**, κοινό για τους αντίστοιχους σταθμούς. Δεν χρησιμοποιείται κοινός
ανεξάρτητος συχνότητας χρόνος ούτε εισάγονται ελεύθερα Δτ. Για 50 συχνότητες
μπορεί να απαιτούνται 50 solves ανά event και αξιολόγηση. Αυτό επιβαρύνει
σημαντικά ειδικά τη σάρωση 101 τιμών. Όλοι οι υπολογισμοί ακολουθούν τη συσκευή
του μοντέλου (CPU ή πραγματικό CUDA backend).

### Επιλογή CPU / GPU από το GUI

Οι κοινές επιλογές **Execution device: CPU / GPU** βρίσκονται στην καρτέλα
Model / Training Strategy. Η επιλογή εφαρμόζεται στον YAML editor και
αποθηκεύεται με **Save configuration**, ή απευθείας στο νέο run με **Create**.
Το GPU αποθηκεύει `device: cuda` και ελέγχει ότι υπάρχει διαθέσιμη CUDA GPU.
Τα κουμπιά κλειδώνουν όσο εκτελείται εκπαίδευση, καθώς και όταν το ίδιο run
εκτελείται σε άλλο παράθυρο. Η αλλαγή συσκευής εφαρμόζεται στην επόμενη
εκτέλεση, χωρίς μεταφορά μιας ενεργής εκπαίδευσης στη μέση. Όπως κάθε αλλαγή
configuration, ακυρώνει την εγκυρότητα προηγούμενων εξαρτώμενων αποτελεσμάτων.
Το Live execution εμφανίζει την πραγματική συσκευή και τον solver.

### Παλαιότερη ροή από terminal

Η ρητή εκκίνηση με αρχείο διατηρείται για συμβατότητα με παλαιότερα scripts:

```bash
python -m earthgreen.workflow /path/to/tensor_data.hd5 \
  --config configuration.yaml --stage exploration
```

Αυτή η ανεξάρτητη CLI ροή χρησιμοποιεί την παλαιότερη διάταξη
`outputs/<όνομα-config>/<UTC-datetime>/` και τα βήματα `exploration`, `optuna`,
`final`, `validation`, `test` με `--output` για συνέχεια. Για τη νέα οργάνωση `output/NN_*`,
την επιλογή φακέλων και τον έλεγχο εγκυρότητας χρησιμοποίησε το GUI.
Το `python -m earthgreen.workflow` χωρίς αρχείο ανοίγει επίσης το GUI.

### Κοινή προετοιμασία

Το `tensor_data.hd5` του preprocessing περιέχει τα
αποθηκευμένα IDs των σεισμικών γεγονότων για τα σύνολα training, validation και
test. Η ροή ελέγχει ότι κάθε σύνολο είναι μη κενό και ότι κάθε ID εμφανίζεται μόνο
μία φορά. Έτσι, οι παρατηρήσεις του ίδιου γεγονότος δεν μοιράζονται ανάμεσα στην
προσαρμογή, στην επιλογή υπερπαραμέτρων και στην τελική αξιολόγηση. Το
`datasets.json` καταγράφει τα IDs, το διερευνητικό δείγμα, τα IDs για την τελική
εκπαίδευση και το μοντέλο ταχύτητας. Οι ρυθμίσεις αντιγράφονται στο
`configuration.yaml` του φακέλου εκτέλεσης.

Κάθε ανεξάρτητη εκπαίδευση ξεκινά με `a_k = 0` για κάθε voxel, το οποίο
αντιστοιχεί ακριβώς στη βραδύτητα αναφοράς `S_ref,k`. Το `a_k` εκφράζει
μετατόπιση γύρω από την παράμετρο αναφοράς της σιγμοειδούς. Η βραδύτητα
παραμένει μέσα στα φυσικά όρια και η ταχύτητα υπολογίζεται ως `V_k = 1/S_k`.
Ο χρόνος διάδοσης προκύπτει από το άθροισμα μήκους διαδρομής επί βραδύτητα σε
κάθε voxel, ενώ το FNN τον μετατρέπει σε φάση για κάθε συχνότητα. Κάθε
εκπαίδευση δημιουργεί νέο Adam και νέο StepLR. Το seed (προεπιλογή `42`)
χρησιμοποιείται για τη δειγματοληψία γεγονότων, το Optuna και την αρχικοποίηση
των γεννητριών τυχαιότητας. Το PyTorch ζητά ντετερμινιστικούς αλγορίθμους και
εκδίδει προειδοποίηση όπου δεν υπάρχει αντίστοιχη υλοποίηση για τη συσκευή.

Οι τρεις όροι του loss υπολογίζονται ως μέσοι όροι μία φορά:

| Όρος | Τι μετρά και πώς κανονικοποιείται |
| --- | --- |
| `cross` | Την ασυμφωνία ανάμεσα στις παρατηρούμενες και προβλεπόμενες φάσεις ζευγών σταθμών του ίδιου γεγονότος. Ο παρονομαστής είναι ο συνολικός αριθμός έγκυρων παρατηρήσεων ζεύγους–συχνότητας. Μετράνε οι συχνότητες που εγκρίνει το αποθηκευμένο `common_accepted_freqs_of_pair`, με έγκυρες κανονικοποιημένες φάσεις στους δύο σταθμούς. |
| `spatial` | Τη μέση τετραγωνική διαφορά βραδύτητας ανά κατευθυνόμενη ακμή μεταξύ γειτονικών voxels που καλύπτονται από τις διαδρομές εκπαίδευσης. Περιορίζει τις απότομες τοπικές μεταβολές. |
| `prior` | Τη μέση τετραγωνική απόκλιση από τη βραδύτητα αναφοράς ανά voxel που καλύπτεται από τις διαδρομές εκπαίδευσης. Περιορίζει τις αποκλίσεις από το μοντέλο αναφοράς. |

### 1. Διερευνητική εκπαίδευση · `--stage exploration`

Επιλέγει με το seed ένα τυχαίο δείγμα χωρίς επανάθεση από το training set.
Η προεπιλογή είναι 10% (`exploration.fraction`), στρογγυλοποιημένο στον
πλησιέστερο ακέραιο αριθμό γεγονότων, με ελάχιστο ένα γεγονός. Εκπαιδεύει
για `exploration.epochs` epochs (προεπιλογή 100) με `λ₁ = λ₂ = 0`.
Οι ενημερώσεις προκύπτουν μόνο από το cross loss, ενώ τα `cross`, `spatial`
και `prior` καταγράφονται χωριστά πριν από κάθε ενημέρωση.

Το στάδιο εκτιμά την κλίμακα των δύο συντελεστών. Για κάθε regularizer
υπολογίζει τη διάμεσο των πεπερασμένων λόγων `cross / regularizer` στα epochs
όπου και οι δύο τιμές είναι θετικές. Ένας συντελεστής κοντά σε αυτή τη διάμεσο
φέρνει τυπικά τον σταθμισμένο regularizer στην ίδια τάξη μεγέθους με το cross
loss. Τα δύο `exploration.range_factors` (προεπιλογή 0.01 και 100)
πολλαπλασιάζουν τη διάμεσο για να ορίσουν το κάτω και το πάνω όριο. Όταν δεν
προκύπτει έγκυρο εύρος, χρησιμοποιείται το αντίστοιχο
`exploration.fallback_ranges`.

Στο GUI, το `pilot_training/search_ranges.json` αποθηκεύει τα όρια και την
προέλευση κάθε εύρους μέσα στο επιλεγμένο `output/NN_*/`. Το Pilot προτείνει
εύρη αναζήτησης για τα λ, όχι τελικές βέλτιστες τιμές. Η τελική επιλογή γράφεται
από το Optuna στο `optuna/best.json`, ενώ το `optuna/trials.csv` καταγράφει
όλες τις δοκιμές. Στην παλαιότερη CLI ροή το `search_ranges.json` είναι στη ρίζα
του run.
Το Optuna χρησιμοποιεί μόνο αυτά τα όρια από τη διερεύνηση. Οι εκπαιδευμένες
τιμές του `a_k` μένουν στα αρχεία του φακέλου `pilot_training/` (`exploration/`
στην παλαιότερη CLI ροή).

### 2. Αναζήτηση υπερπαραμέτρων · `--stage optuna`

Διαβάζει το `search_ranges.json` και εκτελεί σειριακά `optuna.trials`
δοκιμές (προεπιλογή 20), καθώς και ένα επιπλέον baseline με `λ₁ = λ₂ = 0`.
Ο sampler TPE δειγματοληπτεί τις θετικές τιμές σε λογαριθμική κλίμακα, ώστε να
εξερευνά διαφορετικές τάξεις μεγέθους μέσα στα διαθέσιμα εύρη. Το baseline
μετρά την απόδοση της εκπαίδευσης μόνο με cross loss υπό το ίδιο πρωτόκολλο.

Κάθε trial εκπαιδεύει νέο μοντέλο σε ολόκληρο το training set για
έως `optuna.epochs` epochs (προεπιλογή 400). Με
`optuna.early_stopping_patience: 50`, ένα trial σταματά μετά από 50 συνεχόμενα
epochs χωρίς αυστηρά μικρότερο validation cross. Κάθε νέα καλύτερη τιμή
μηδενίζει τον μετρητή. Η τιμή 0 απενεργοποιεί το early stopping. Η ρύθμιση
ισχύει μόνο στα trials με validation, συμπεριλαμβανομένου του baseline:
δεν διακόπτει το Pilot ή το τελικό Training. Διατηρείται το checkpoint με το
καλύτερο validation epoch και καταγράφεται ο πραγματικός αριθμός epochs που
εκτελέστηκαν. Ο στόχος εκπαίδευσης είναι
`total = cross + λ₁ × spatial + λ₂ × prior`. Οι καταγραφές training
χρησιμοποιούν πλέον τις τιμές μετά την ενημέρωση του epoch, ώστε active/full
training και validation να αντιστοιχούν στις ίδιες παραμέτρους.

#### Validation μέσα σε κάθε trial

Μετά την ενημέρωση κάθε epoch, το μοντέλο αξιολογείται σε λειτουργία
`eval`, χωρίς υπολογισμό gradients. Το validation cross loss είναι ο μέσος
όρος αποκλειστικά στις έγκυρες παρατηρήσεις των validation events. Τα
`validation_spatial` και `validation_prior` υπολογίζονται στις ενημερωμένες
παραμέτρους πάνω στη γεωμετρία εκπαίδευσης και καταγράφονται για διάγνωση.

Κάθε trial αποθηκεύει το checkpoint του epoch με το χαμηλότερο validation
cross loss. Η τιμή αυτού του epoch είναι το σκορ του trial στο Optuna. Η
χρήση ξεχωριστών γεγονότων επιτρέπει τη σύγκριση των λ με βάση την απόδοση σε
παρατηρήσεις που έμειναν εκτός των ενημερώσεων. Η επιλογή του καλύτερου epoch
δίνει επίσης τη διάρκεια που θα χρησιμοποιήσει η τελική εκπαίδευση.

Το `study.sqlite3` διατηρεί τη μελέτη και το `trials.csv` συνοψίζει τις
δοκιμές. Το `best.json` αποθηκεύει τις νικητήριες τιμές λ, το trial, το
καλύτερο epoch και το αντίστοιχο validation cross loss.

### 3. Τελική εκπαίδευση · `--stage final`

Διαβάζει από το `best.json` τα λ και τον αριθμό του καλύτερου epoch.
Ξεκινά νέο μοντέλο από τη βραδύτητα αναφοράς και εκπαιδεύει αποκλειστικά στο
training set με αυτές τις τιμές. Το validation παραμένει ανεξάρτητο. Για παράδειγμα, αν το καλύτερο epoch του νικητήριου
trial ήταν το 240, η τελική εκπαίδευση διαρκεί 240 epochs.

Ο φάκελος `final/` περιέχει το τελικό checkpoint και το
`final_state.npz` που χρησιμοποιεί το στάδιο test.
Το ίδιο αρχείο περιέχει τον τρισδιάστατο πίνακα `a_grid`. Η θέση
`a_grid[i, j, k]` αντιστοιχεί απευθείας στο voxel ID `"i,j,k"`.
Κάθε άξονας ξεκινά από το μηδέν και φτάνει έως τον μεγαλύτερο αποθηκευμένο
δείκτη του. Οι θέσεις χωρίς αποθηκευμένο voxel έχουν τιμή `NaN`.

```python
import numpy as np

with np.load("outputs/fnn_run/final/final_state.npz") as state:
    a = state["a_grid"]
    value = a[0, 0, 0]  # voxel "0,0,0", αν αποθηκεύτηκε
```

### 4. Τελικό Validation · `--stage validation`

Αξιολογεί το αποθηκευμένο τελικό μοντέλο στο validation set, στο πλήρες εύρος
0,5–30 Hz, χωρίς ενημερώσεις παραμέτρων. Αποθηκεύει τα αποτελέσματα στο
`validation/final/`. Απαιτείται πριν από το Test.

### 5. Ανεξάρτητη αξιολόγηση · `--stage test`

Φορτώνει το `final/final_state.npz` και διαβάζει τις διαδρομές μόνο του test
set. Για κάθε voxel που υπάρχει και στην τελική κατάσταση χρησιμοποιεί το
αποθηκευμένο `a_k`, αντιστοιχίζοντας με βάση το voxel ID. Τα voxels που
εμφανίζονται για πρώτη φορά στο test χρησιμοποιούν τη βραδύτητα αναφοράς.
Υπολογίζει μόνο το μέσο cross loss, με σταθερές παραμέτρους. Έτσι το test
μετρά την απόδοση σε γεγονότα που έμειναν εκτός τόσο της επιλογής λ και epoch
όσο και της τελικής εκπαίδευσης.

Το `test.json` περιέχει τα event IDs, το άθροισμα του cross loss, τον αριθμό
παρατηρήσεων και τον μέσο όρο `cross_mean`. Το `test_state.npz` αποθηκεύει
την κατάσταση που χρησιμοποιήθηκε για την αξιολόγηση.

### Αρχεία ανά εκπαίδευση

Κάθε φάκελος εκπαίδευσης αποθηκεύει `initial_state.npz` και
`final_state.npz` με τα voxel IDs, τις συντεταγμένες και τις τιμές
`a_k`, `S_k` και `V_k`. Τα `history.jsonl` και `loss_curves.png`
περιέχουν τους όρους του loss ανά epoch και τις καμπύλες τους. Το `checkpoint.pt` αποθηκεύει την κατάσταση στο τελευταίο epoch. Τα Optuna
trials αποθηκεύουν επιπλέον `best_checkpoint.pt` και `best_state.npz` για το
καλύτερο validation epoch. Δεν δημιουργούνται JSON συχνοτήτων σε Pilot,
Optuna, τελική εκπαίδευση ή Test, ούτε στη μεμονωμένη εκπαίδευση/αναζήτηση.
Οι συχνότητες διαβάζονται απευθείας από το `common_accepted_freqs_of_pair`
στο `tensor_data.hd5`. Τα ιστορικά JSON παλαιότερων runs διατηρούνται.
Το `datasets.json` αποτυπώνει τα event IDs και τη διάταξη των συνόλων του run,
μαζί με seed, device, διαδρομές και το μοντέλο ταχύτητας. Η συνέχιση το διαβάζει
για έλεγχο συμβατότητας και ανίχνευση αλλαγών. Δεν ορίζει νέο διαχωρισμό των
αποθηκευμένων training/validation/test sets.

## Φυσικό μοντέλο και συναρτήσεις loss

Η εκπαιδεύσιμη παράμετρος είναι μία τιμή ανά voxel. Για τη ροή
`earthgreen.workflow`, ο παρακάτω τύπος δίνει τη βραδύτητα σε s/km με
`b_k` το σταθερό logit αναφοράς. Για τη μεμονωμένη εκπαίδευση, το `b_k + a_k`
αντιστοιχεί απευθείας στην εκπαιδεύσιμη παράμετρο που αρχικοποιείται στο `b_k`.

```text
b_k = logit((S_ref,k - S_min,k) / (S_max,k - S_min,k))
S_k = S_min,k + (S_max,k - S_min,k) * sigmoid(b_k + a_k)
T   = sum_k L_k * S_k
G   = exp(-i * 2π * f * T)
```

Στη θέση αναφοράς `a_k = 0`, η υλοποίηση υπολογίζει το `S_k` ακριβώς ίσο με
το `S_ref,k`. Τα μήκη διαδρομής `L_k` είναι σε km, ο χρόνος `T` σε
δευτερόλεπτα και η συχνότητα `f` σε Hz.

Η ροή διαβάζει το `config.yaml` δίπλα στο HDF5. Το `velocity_config` του
JSON μπορεί να δείξει σε άλλο αρχείο YAML. Οι σχετικές διαδρομές
ερμηνεύονται ως προς τον φάκελο του JSON.

Το μοντέλο αναφοράς χρησιμοποιεί την κατά στρώματα ταχύτητα **Vp** σε km/s
από το ενεργό `velocity_model` του preprocessing:

```
S_ref = 1 / Vp(depth)
S_min = 0.8 * S_ref
S_max = 1.2 * S_ref
```

The bounds are ±20% on **slowness**. The study-area
corner mapping converts local z to depth before selecting a velocity layer.
At a layer boundary the deeper layer is used, consistent with preprocessing.
The selected velocity table, coordinate mapping and bound fraction are stored
in the run metadata.

```
N_obs = sum_events sum_station_pairs number_of_used_frequencies
cross = sum_events sum_station_pairs sum_used_frequencies |D1*G2-D2*G1|^2 / N_obs
spatial = sum_directed_neighbor_edges (S[k]-S[j])^2 / N_edges
prior = sum_k (S[k]-S_ref[k])^2 / N_voxels
total = cross + lambda_spatial*spatial + lambda_prior*prior
```

Each unordered station pair occurs once. Spatial edges use the directed six-neighbor
grid stencil, so each adjacent voxel pair contributes twice. Only voxels present
in the loaded rays are represented; this file does not provide a complete study
area grid. Missing voxels are not bridged by the spatial term. Cross weights
default to one; `cross_loss` also accepts explicit nonnegative weights.

## Δομή δεδομένων HDF5

Το κύριο input είναι το `tensor_data.hd5` με format
`earthgreen_phase_only_inputs_v1`. Ο reader ανοίγει το αρχείο μόνο για ανάγνωση.

```text
/events/<event>/<station>/
    voxel_id                       # ακέραιοι δείκτες [i,j,k]
    voxel_depth_km                 # αποθηκευμένο φυσικό βάθος
    Lk                             # μήκος διαδρομής ανά voxel, km
/events/<event>/station_pairs/<station1>__<station2>/
    common_accepted_freqs_of_pair   # εγκεκριμένες συχνότητες, Hz
    D_phase1
    D_phase2
/training_set
/validation_set
/test_set
/pilot_training_set
```

Οι φάσεις διαβάζονται ανά αποθηκευμένο ζεύγος, ακριβώς στην αντίστοιχη
`common_accepted_freqs_of_pair`. Δεν γίνεται νέα τομή συχνοτήτων, παρεμβολή ή
σχηματισμός επιπλέον ζευγών. Ένας σταθμός μπορεί να έχει διαφορετικά frequency
arrays σε διαφορετικά ζεύγη. Γι’ αυτό κάθε εγγραφή `Ray` είναι παρατήρηση
σταθμού μέσα σε συγκεκριμένο ζεύγος· δεν ισοδυναμεί με μοναδικό σταθμό.

Η `earthgreen.compact.load_tensor_data()` επιστρέφει rays, ακέραιους δείκτες,
αποθηκευμένα βάθη, σταθερά voxel IDs, ακμές γειτονίας και έτοιμα splits.
Προεπιλογή είναι το training set. Επιτρέπονται `set_name='validation'`, `'test'`,
`'pilot'`, `'all'` ή συγκεκριμένα `event_ids`. Τα splits πρέπει να είναι ξένα,
να καλύπτουν όλα τα events και το pilot να είναι υποσύνολο του training.

Η αντιστοίχιση voxel → παράμετρος παραμένει σταθερή μεταξύ sets. Διαβάζεται
η γεωμετρία όλων των events, αλλά φάσεις μόνο των επιλεγμένων events. Η παλαιότερη
`load_rays()` διατηρεί συμβατότητα με τα υπάρχοντα εργαλεία: ανακατασκευάζει φυσικά
XYZ από το `k` και τις γωνίες study area του διπλανού `config.yaml` (ή από το
`geometry_config` override), και ελέγχει ότι τα βάθη συμφωνούν με τα αποθηκευμένα.
Οι ακέραιοι δείκτες δεν αντιμετωπίζονται ως συντεταγμένες σε km.

Το compact αρχείο παρέχει έτοιμες, διορθωμένες φάσεις αλλά δεν περιέχει τα αρχικά
UTC timestamps κάθε pair. Ο reader δεν κατασκευάζει πλασματικά timestamps ούτε
εφαρμόζει δεύτερη διόρθωση χρονικής αναφοράς. Η παραγωγή των φάσεων είναι ευθύνη
του preprocessing.

Η απλή εντολή εκπαίδευσης επιλέγει training από προεπιλογή και επιτρέπει pilot.
Τα validation/test sets επιθεωρούνται με `--inspect`, όχι για fitting μέσω της
απλής εντολής. Το Optuna χρησιμοποιεί τα έτοιμα training/validation και δεν
φορτώνει test phases. Η ροή `earthgreen.workflow` χρησιμοποιεί το δημοσιευμένο
pilot για exploration όταν υπάρχει, διατηρώντας την πολιτική final/test της ροής.
Η παλιά δομή `/files` υποστηρίζεται για ιστορικά αρχεία.

Επιθεώρηση χωρίς εκπαίδευση ή εξωτερικό grid config:

```bash
python -m earthgreen /path/to/tensor_data.hd5 --inspect
python -m earthgreen /path/to/tensor_data.hd5 --inspect --set validation
python -m earthgreen /path/to/tensor_data.hd5 --inspect --set test
python -m earthgreen /path/to/tensor_data.hd5 --inspect --set pilot
```

## Επιθεώρηση και μεμονωμένη εκπαίδευση

Η εντολή `python -m earthgreen` είναι το εργαλείο επιθεώρησης και μεμονωμένης
εκπαίδευσης. Ο tuner αυτής της ενότητας χρησιμοποιεί checkpoint αυτής της
εκπαίδευσης. Η πολυσταδιακή ροή παραπάνω χρησιμοποιεί το
`python -m earthgreen.workflow` και το JSON της.

The standalone trainer and checkpoint-based tuner read `outputs/configuration.yaml` beside the input HDF5 by
default. `--config PATH` selects another training YAML. This editable file contains
`lambda1`, `lambda2`, `device` and the `optuna` block. Shared preprocessing and
velocity settings remain in their preprocessing YAML. Historical per-run
`configuration.yaml` files describe executed runs and are not editable defaults.


Without `--output`, the standalone tools write under `outputs/` next to the input HDF5,
independently of the current working directory.
Training uses an `earthgreen` subfolder, tuning uses `optuna_lambdas_TRIALSxEPOCHS`,
and diagnostics use `gradient_analysis_RUN_NAME`. Explicit `--output` overrides
the destination. Named experiment folders preserve separate comparisons.

Use a Python environment with these dependencies:

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen /path/to/tensor_data.hd5 --inspect
```

Use this single environment for training, tests and gradient diagnostics. The
requirements include Matplotlib for diagnostic plots; no paths from another
environment need to be added to `sys.path` or `PYTHONPATH`. The root
`requirements.txt` is a historical dependency list for the removed GDP example;
use `requirements-earthgreen.txt` for this package.

```bash
python -m earthgreen /path/to/tensor_data.hd5 \
  --epochs 100
```

Use `--velocity-config /path/to/config.yaml` to select a different preprocessing
configuration explicitly. To override the velocity-derived bounds with constants:

```bash
python -m earthgreen /path/to/tensor_data.hd5 \
  --s-min "$S_MIN" --s-max "$S_MAX" --s-ref "$S_REF" \
  --lambda-spatial "$LAMBDA_SPATIAL" --lambda-prior "$LAMBDA_PRIOR" \
  --epochs 100
```

Alternatively supply `--profile profile.json`. The JSON must have four numeric
arrays: `z_km`, `s_min`, `s_max`, `s_ref`. The z coordinates must increase and cover
all loaded voxel centers. Values are linearly interpolated in z; extrapolation
is rejected. At every voxel require `0 < S_min < S_ref < S_max`.

`--max-events N` limits the dataset for an explicit smoke test. It also limits the
voxel set; its output is not a full dataset solution.

Set `device` in the input directory’s `outputs/configuration.yaml` to `cpu` (default), `cuda` for an
NVIDIA GPU (`gpu` is an alias), `cuda:1` for a specific GPU, or `auto` to use CUDA when available and
otherwise CPU. `--device` overrides the config, for example `--device cuda`.
Explicit CUDA selection fails early if unavailable. Model buffers, observations
and pair indices use the selected device; NumPy outputs are exported on CPU.
The requested and resolved devices are saved in `configuration.yaml`.
Both CPU and CUDA use float64/complex128; CPU execution is deterministic.
CUDA requires a compatible CUDA-enabled PyTorch installation and NVIDIA driver.
GPU speed depends on the workload; small per-event computations may have substantial
launch overhead.

Each epoch accumulates gradients across all
events, adds regularization once, and makes one Adam update. Loss history records
the objective **before** that epoch's update; saved slowness is after the final
update. Outputs are `checkpoint.pt` (model, optimizer, voxel mapping and run
configuration), `slowness.npz`, `history.json`, and `configuration.yaml`.

Tests:

```bash
python -m unittest discover -s tests -v
```

## Διαγνωστικά loss και gradients

Για συμπληρωματική ανάλυση ανά συχνότητα μετά τη σάρωση ΔT:

```bash
python -m earthgreen.frequency_check /path/to/diagnostics/delay_scan_datetime \
  --output /path/to/new_frequency_diagnostic_folder
```

Επαναχρησιμοποιεί τα πιστοποιημένα ελάχιστα ΔT και πολικότητας και δεν
ξανατρέχει νευρωνική εκπαίδευση. Υπολογίζει loss ανά 0,5-Hz bin κρατώντας ένα
κοινό broadband ΔT και ένα κοινό πρόσημο ανά ζεύγος σε όλο το φάσμα.
Εκτελεί επίσης ανεξάρτητες σαρώσεις στις ξένες μεταξύ τους ζώνες
0,5–2, 2–5, 5–10, 10–20 και 20–30 Hz. Η δεύτερη μέτρηση επιτρέπει διαφορετικό
ΔT/πρόσημο ανά ζώνη και αποτελεί επιπλέον χαλάρωση, όχι ταυτόχρονα εφικτή
broadband λύση. Καταγράφονται και τα πλήθη bins ανά ζεύγος: με ελεύθερο
ΔT σε μία μόνο συχνότητα το loss μηδενίζεται τετριμμένα. Άρα μηδενικά minima
σε αυτό το υποκαθορισμένο πείραμα δεν αποδεικνύουν φασματική συνοχή.
Τα θετικά κάτω φράγματα της προηγούμενης σάρωσης ισχύουν για την παραδοχή
μίας χρονικής καθυστέρησης και ενός προσήμου ανά ζεύγος, όχι για κάθε πιθανό
μοντέλο διάδοσης ή για ελεύθερες φάσεις ανά συχνότητα.
Παράγονται frequency_bins.csv, pair_band_results.csv, band_summary.csv,
frequency_losses.npz και διαγράμματα, με observation-weighted σύνολα όπως
στο production cross-loss και χωρίς χρήση test φασμάτων.
Το `cross_loss_by_exact_frequency.csv` δίνει επιπλέον τα losses στις ίδιες
τις αποθηκευμένες FFT συχνότητες, ομαδοποιημένες στο 12ο δεκαδικό για την
πινακοποίηση, με πλήθος παρατηρήσεων ανά συχνότητα και ξεχωριστά σύνολα
training/validation/combined. Δεν γίνεται παρεμβολή ή αλλαγή φάσεων.

Για ανεξάρτητη σάρωση μιας μόνο διαφοράς χρόνων ανά ζεύγος, χωρίς εκπαίδευση:

```bash
python -m earthgreen.delay_scan /path/to/preprocessing_run \
  --output /path/to/new_delay_diagnostic_folder
```

Διαβάζει μόνο training και validation φάσματα L από τα κοινά αποδεκτά bins.
Η αποθηκευμένη γεωμετρία χρησιμοποιείται αποκλειστικά για σταθερούς χρόνους
αναφοράς `T_ref = sum(Lk / Vp(depth))`. Δεν βελτιστοποιούνται voxels, sigmoid
ή νευρωνικό και δεν χρησιμοποιείται Optuna. Η μεταβλητή είναι
`Delta T = T1 - T2` και το residual είναι
`D1 - p * D2 * exp(-i*2*pi*f*Delta T)` με `p=+1` ή `p=-1`.
Εξετάζονται ανεξάρτητα οι ζώνες 0,5–2, 0,5–5, 0,5–10 και 0,5–30 Hz.
Το φυσικό εύρος είναι `Delta T_ref +/- 0.2*(Tref1+Tref2)` και το ευρύ εύρος
`Delta T_ref +/- max(20 s, 10*physical_half_width)`.
Το FFT lattice χρησιμοποιείται για πυκνή σάρωση, ακολουθεί τοπική βελτίωση
και διάσπαση διαστημάτων με φράγμα δεύτερης παραγώγου για αριθμητικό
πιστοποιητικό του ελαχίστου (προεπιλογή 1e-8, συν το καταγεγραμμένο σφάλμα
της αναπαράστασης του FFT lattice). Δεν θεωρείται επαρκής μια μόνο τοπική αναζήτηση.
Η περιοδικότητα δημιουργεί ισοδύναμα aliases χρόνου· αποθηκεύονται η περίοδος
και το πλήθος τους αντί να θεωρείται μοναδικό το αναφερόμενο Delta T.
Το `pair_results.csv` περιέχει όλα τα ζεύγη/ζώνες/εύρη. Παράγονται επίσης
παρατηρούμενες φάσεις, ιστογράμματα, αντιπροσωπευτικές καμπύλες PNG/PDF και
συνολικά observation-weighted ελάχιστα με πιστοποιημένα κάτω φράγματα.
Το physical/same-polarity φράγμα ισχύει για το αρχικό loss του νευρωνικού.
Το either-polarity χαλαρώνει επιπλέον τα πρόσημα ανά ζεύγος. Το opposite-only
είναι διαγνωστικό διαφορετικής πολικότητας και δεν αποτελεί αυτομάτως κάτω
φράγμα για το αμετάβλητο same-polarity μοντέλο. Η ανεξάρτητη επιλογή Delta T
ανά ζεύγος χαλαρώνει τη συνέπεια κύκλων και την κοινή δομή του μέσου· άρα τα
ελάχιστα αυτά δεν είναι κατ' ανάγκη ταυτόχρονα εφικτά από ένα φυσικό μοντέλο.

Για ελεγχόμενη σύγκριση αριθμού events και εύρους συχνοτήτων:

```bash
python -m earthgreen.phase_experiments /path/to/output/NN_YYYY-MM-DD_HH-MM-SS \
  --epochs 400 --output /path/to/new_experiment_folder
```

Εκτελεί έξι ανεξάρτητες εκπαιδεύσεις με λ₁=λ₂=0, ίδιο αποθηκευμένο αρχικό
`a_k`, bounds, Adam και StepLR, χωρίς early stopping: ένα event σε μία κοινή
χαμηλή συχνότητα, το ίδιο event στα 0,5–2 και 0,5–30 Hz, δέκα events στα
0,5–2 Hz και όλο το training στα δύο εύρη. Η επιλογή events είναι αναπαραγώγιμη
με το seed του run και το ένα event ανήκει στο επιλεγμένο σύνολο των δέκα.
Επιλέγονται μόνο συχνότητες που υπάρχουν ήδη στα αποδεκτά ζεύγη του HDF5.
Η υλοποίηση υπολογίζει τον ίδιο kernel και την ίδια production cross loss
σε διανυσματοποιημένη μορφή, αφού ελέγξει ισοδυναμία loss και gradients με
τον event-wise υπολογισμό στην αρχικοποίηση και σε δεύτερη ελεγχόμενη κατάσταση.
Τα τελικά αποτελέσματα καταγράφονται μετά την ενημέρωση του τελευταίου epoch.
Κάθε μοντέλο αξιολογείται και στα ίδια δύο validation bands, ώστε να υπάρχει
κοινή βάση σύγκρισης. Αν η ακριβής μεμονωμένη συχνότητα δεν υπάρχει στο
validation, η αντίστοιχη μέτρηση μένει μη διαθέσιμη. Τα αρχικά αρχεία του run
δεν τροποποιούνται. Παράγονται report, CSV, learning curves και ανεξάρτητα
checkpoints/ιστορικά ανά πείραμα στον νέο φάκελο αποτελεσμάτων.

Για το managed `output/NN_*` run, ο έλεγχος σήματος gradient και κορεσμού sigmoid
εκτελείται ανεξάρτητα, χωρίς εκπαίδευση:

```bash
python -m earthgreen.diagnose_signal /path/to/output/NN_YYYY-MM-DD_HH-MM-SS
```

Αξιολογεί την αποθηκευμένη αρχικοποίηση, το τελικό Pilot και το καλύτερο
validation checkpoint του Optuna στα ίδια training/validation δεδομένα.
Υπολογίζει autograd gradients, πεπερασμένες διαφορές, επαναληψιμότητα,
διαφορές μεταξύ ομάδων events και bootstrap ολόκληρων events. Ο κορεσμός
ελέγχεται στο `a_k + reference_logit` και στις φυσικές αποστάσεις από τα όρια.
Αποθηκεύει `report.md`, `results.json`, `gradient_vectors.npz` και
`gradient_signal.png` στο `diagnostics/gradient_signal_<datetime>/` του run.
Δεν αλλάζει checkpoints, configurations, datasets ή τον φυσικό kernel και
δεν διαβάζει test phases. Το bootstrap περιγράφει μεταβλητότητα μεταξύ events,
χωρίς να αποδεικνύει μόνο του ότι οι παρατηρήσεις είναι καθαρός θόρυβος.

```bash
MPLCONFIGDIR=/tmp/earthgreen-mpl python -m earthgreen.diagnose_gradients \
  /path/to/standalone_run
```

This independent diagnostic reconstructs the initial logits from the saved bounds
and reference, then evaluates the saved final logits on the same input file.
It uses the existing physical kernel and loss functions, with `torch.autograd.grad`
for each raw term, weighted term and total, all with respect to `a_k`. It performs
no optimizer updates and verifies model-state and original-run-file preservation.
It checks voxel ordering, coordinates, edges, initial loss against history, and
final slowness against the saved NumPy output. Historical file identity cannot be
proven because the original training did not record input/source hashes.

Production terms use MEAN. Diagnostics also report raw SUM values. MEAN divides cross by paired frequency
samples, spatial by directed neighbor edges (each unordered pair counted twice),
and prior by represented voxels, retaining the saved lambda values. No training
behavior changes. Outputs include `report.md` with comparative tables,
`results.json` with counts, norms, ratios, gradient cosines and provenance hashes,
`comparison.csv`, `gradients.npz` containing all per-voxel gradient vectors, and
PNG/PDF figures with logarithmic axes. Zero gradients are marked explicitly.
The saved final checkpoint is after the last optimizer update; the last history
entry is before that update, so their losses need not be equal.

Tests cover analytical travel times and kernels, source cancellation, HDF5 loading,
phase masks, gradients, bounded slowness, velocity profile and depth conversion,
and recovery of a small synthetic model. They do not
establish recovery quality on real observations. Phase wrapping and the geometry
can yield nonunique solutions; physical bounds, regularization, and subsequent
validation on held-out events need to be chosen for the study.

## Αναζήτηση Optuna από checkpoint

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
MPLCONFIGDIR=/tmp/earthgreen-mpl python -m earthgreen.tune \
  /path/to/standalone_run \
  --trials 10 --epochs 200
```

The `optuna` block in the input directory’s `outputs/configuration.yaml` sets the budget, seed,
validation fraction, evaluation interval and logarithmic search ranges. The
reference run supplies saved physical profiles and the input path; its trained
logits are not reused. Every trial starts from the original reference logits and
a fresh Adam optimizer with the saved learning rate. All physical bounds and
the MEAN training objective are used.

Whole paired events are deterministically split 80/20 into training/validation
with seed 42. Validation phase observations never contribute gradients. Geometry
and profiles for all represented voxels are retained. The objective is the
post-update validation cross SUM divided by its frequency-sample count after
the fixed epoch budget, allowing comparison across different lambda values.
This is validation for hyperparameter selection, not an independent test set.

The first two trials evaluate 0.01/0.001 and the current configured lambda1/lambda2 when within the configured
ranges. A seeded TPE sampler uses four startup trials in total. Trials run
sequentially without pruning, so all completed trials receive the same budget.
SQLite preserves the study; repeat the command to reach the requested **total**
trial count. Changed data, code or settings require a new output directory.
To increase the total trial count in an existing study, pass its existing
directory with `--output`; otherwise the default folder name follows the new budget.
Resuming preserves results but can change future TPE suggestions relative to an
uninterrupted run. Outputs include `best_params.yaml`, `best.json`, `trials.csv`,
`report.md`, split/provenance metadata, per-trial checkpoints and PNG/PDF figures.
The active training coefficients are not overwritten automatically. A winner
at 200 epochs needs confirmation at the intended 1000-epoch training budget.

The cross denominator counts all approved pair/frequency observations globally;
it is not an equal-weight average of event or pair means. Spatial means use the
directed edge count; the spatial contribution is zero when there are no edges.
Weights W default to one; weighted cross residuals are divided by N_obs, not
by the sum of weights. Training records loss_reduction and all denominators in
configuration.yaml. Optuna records the reduction in study_config.json.
Historical SUM checkpoints and studies are preserved; their lambda rankings do
not directly apply to MEAN training. Use a new study folder for the new objective.

Τα παλαιότερα GDP notebooks και τα CSV τους έχουν αφαιρεθεί.

## Independent Eikonal arrival-difference inversion

Run `eikonal_inversion/eikonal_inversion.py` from PyCharm to select a preprocessing run and audit
`boundaries.hd5` P picks and `voxel_info.hd5` geometry. This separate application
uses the saved Valianatos P reference model, SciPy L-BFGS-B and a verified
discrete adjoint, without importing or modifying the FNN implementation.
Its controls are in `eikonal_inversion/eikonal_inversion.yaml`, separate from the shared preprocessing configuration;
`device: cpu` or `device: gpu` selects the numerical Eikonal/adjoint backend.
Every added setting is annotated as belonging to this implementation.

Numerical verification, pilot, persistent Optuna, final training and frozen test
are gated stages. PyCharm Run defaults to an input audit; real-data optimization
requires an explicit stage. See [the full guide](eikonal_inversion/README.md)
for commands, input schemas, checkpoint semantics, diagnostics and the
first-order solver's accuracy limits.

## Coordinate FNN with Eikonal arrival inversion

Run `eikonal_fnn/eikonal_fnn.py` for an FNN mapping normalized voxel
coordinates to a shared 3-D parameter field. Configure CPU/GPU, hidden layers,
learning rate and optional secondary Optuna in `eikonal_fnn/eikonal_fnn.yaml`. The default
3-128-128-128-1 Tanh network starts exactly at the Valianatos reference model.
Only its weights/biases are optimized; custom backward reuses the direct
inversion's verified discrete adjoint and exactly the same three losses.

Use `--baseline-run /path/to/EIKONAL_INVERSION_run` to inherit that run's physical
configuration, exact event splits and regularization coefficients for a paired
comparison. FNN outputs use a separate `EIKONAL_FNN_...` directory, preserving
all direct-method results. See [the FNN guide](eikonal_fnn/README.md) for staged
verification/training/test commands and the primary/secondary comparison rules.

The two standalone methods keep their launchers, YAML and implementation
modules inside their own `eikonal_inversion/` and `eikonal_fnn/` folders.
Run either launcher directly in PyCharm; both default to an input audit.
Continue the selected run with `--run-dir /path/to/run --stage all` to perform
the mandatory verification and subsequent optimization stages. The FNN imports
the shared numerical functions from `eikonal_inversion/` without duplicating them.

Both standalone folder pickers also accept the parent `Events` directory and
then display its valid preprocessing runs for selection. All three required
files (`config.yaml`, `boundaries.hd5`, `voxel_info.hd5`) are checked before
creating output directories, so selecting the parent cannot create a partial run.

Standalone Eikonal applications print startup, requested device, voxel-grid
loading, P-pick loading progress, input fingerprint checks and source counts
during long forward/adjoint passes. CPU/GPU is selected by `device` in the
corresponding YAML before starting a new run; existing runs retain their saved
configuration. SciPy L-BFGS-B remains on CPU while the GPU backend executes
the numerical Eikonal and discrete adjoint on CUDA.

CUDA Eikonal evaluations now batch independent sources and reuse forward tapes
for the event-mode adjoint. Configure `solver.gpu_batch_size` (default 32) in
`eikonal_inversion/eikonal_inversion.yaml`; the memory budget and free VRAM cap
the actual batch. The same backend accelerates the coordinate FNN. The
float64 discretization and loss definitions are preserved. See
`diagnostics/eikonal_gpu_batching.json` for a fixed-model benchmark on 64 real
training events (9.02 s sequential versus 0.246 s with batch 32).
