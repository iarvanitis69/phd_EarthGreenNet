# Κοινή αντιστροφή βραδυτήτων και χωροχρόνου με Eikonal

Ανεξάρτητη υλοποίηση στο `new_idea_eikonal`. Δεν τροποποιεί τον παλαιότερο
αλγόριθμο, τα HDF5 εισόδου ή τα checkpoints άλλων runs. Δεν χρησιμοποιεί
νευρωνικά δίκτυα, φάσματα, FFT ή Green functions.

## Εκτέλεση

Από τη ρίζα του repository, με τον ίδιο αλγόριθμο και το ίδιο config σε κάθε στάδιο:

```bash
python new_idea_eikonal/run_lsqr.py --stage verify
python new_idea_eikonal/run_lsqr.py --stage pilot
```

Για L-BFGS-B, χρησιμοποίησε το `new_idea_eikonal/run_lbfgsb.py` και στις δύο εντολές.
Η πρώτη εκτέλεση γράφει το timestamp `YYYY_MM_DD_HH_MM_SS` στο
`<output_root>/session_info.txt`. Όλα τα στάδια γράφουν στον ίδιο φάκελο
`<output_root>/<timestamp>`. Το αρχείο διατηρείται μεταξύ σταδίων και μετά
από σφάλμα ή διακοπή. Αν αλλάξει το config ή ο αλγόριθμος, το επόμενο `verify` ανοίγει νέο
φάκελο και διατηρεί τα αποτελέσματα του προηγούμενου run.

Μετά το pilot, το `--stage train` τρέχει την πλήρη εκπαίδευση και το
`--stage test` εκτελεί την τελική αξιολόγηση. Ένα επιτυχημένο `test`
διαγράφει το `session_info.txt`. Για session που ολοκληρώνεται στο pilot,
τρέξε το τελευταίο στάδιο με `--finish-session`. Τα αποτελέσματα παραμένουν
στον φάκελό τους και η επόμενη αυτόματη εκτέλεση ανοίγει νέο φάκελο.
Το `--run-dir` ανοίγει συγκεκριμένο φάκελο ανεξάρτητα από το session.

## Configuration και CPU/GPU

Όλες οι παράμετροι βρίσκονται στο `config/inversion.yaml`.

```yaml
device: cpu  # ή gpu
```

Στη GPU εκτελούνται η Eikonal, το discrete adjoint και το tangent/JVP.
Οι SciPy optimizers, το Optuna, οι sparse πράξεις και το diagnostic ray tracing
χρησιμοποιούν CPU. Δεν υπάρχει σιωπηρή μετάβαση από GPU σε CPU αν λείπει CUDA.
Το PyTorch, όταν επιλεγεί GPU, χρησιμοποιείται μόνο για CUDA arrays· δεν
κατασκευάζεται νευρωνικό και δεν χρησιμοποιείται autograd.
Τα CPU tests δεν αποτελούν απόδειξη ελεγμένης CUDA λειτουργίας: για GPU
χρειάζεται νέο `--stage verify` με `device: gpu` και ξεχωριστός φάκελος.

Οι εξαρτήσεις είναι ήδη μέρος του έργου: NumPy, SciPy, h5py, PyYAML, Optuna,
και προαιρετικά CUDA-enabled PyTorch. Δεν προστέθηκε απαραίτητη εξάρτηση.

## Ακριβείς είσοδοι

Το YAML ορίζει `BASE_DIR` και `preprocessing_datetime` για τον φάκελο
`<BASE_DIR>/Events/<preprocessing_datetime>`.

* Αρχική θέση: `boundaries.hd5`,
  `collections/boundaries/events/<status>/<event>/event.json`,
  `data.<status>.cart`.
* Αρχικός χρόνος γένεσης: στο ίδιο event record, `data.<status>.time` σε UTC.
* Pairs: `verification.hd5`, πίνακας `arrival_compatibility/included`.
* Για τους σταθμούς των included pairs, το `boundaries.hd5` δίνει
  `data.included.cart` και `data.included.station_p_arrival.time`.
* Πλέγμα: υπάρχον `voxel_info.hd5`, γεωμετρία και Valianatos από το αποθηκευμένο
  preprocessing `config.yaml`.
* Memberships: τα `dataset_split/{pilot_training,training,verification,test}` του
  `verification.hd5`, που δημοσιεύονται από το στάδιο `create_input_tensor_files`.
  Το `verification` χρησιμοποιείται για validation. Υποστηρίζονται επίσης τα ήδη
  αποθηκευμένα splits σε `tensor_data.hd5` και `datasets.json` μέσω του YAML.

Δεν γίνεται λήψη δεδομένων EMSC, εκτέλεση HypoInverse ή εξωτερική αναζήτηση
σεισμολογικών δεδομένων. Το filename `spacetime/hypoinverse.py` ακολουθεί την
αρχική προτεινόμενη δομή· περιέχει μόνο τον κοινό τύπο χωροχρόνου και UTC parsing.
Το `cart` της εγγραφής σταθμού είναι **θέση σταθμού**, όχι επανάληψη του υποκέντρου.
Ρητές επαναλήψεις αρχικής θέσης/χρόνου ελέγχονται και οι διαφωνίες προκαλούν
σφάλμα, χωρίς μέσο όρο. Το redundant `travel_time` ελέγχεται διαγνωστικά αλλά
δεν αποτελεί είσοδο αντί των πραγματικών P picks ή του αποθηκευμένου t0.

Άξονες: **X Ανατολή, Y Βορράς, Z επάνω**. Αποστάσεις km, χρόνοι s,
ταχύτητες km/s, βραδύτητες s/km. Χρησιμοποιείται κοινό UTC anchor ανά event
για αριθμητικά ακριβείς διαφορές, διατηρώντας τον απόλυτο χρόνο γένεσης.
Δεν χρησιμοποιούνται τοπικοί χρόνοι παραθύρων.

Η επιλογή pairs γίνεται στο preprocessing. Η αντιστροφή χρησιμοποιεί μία
παρατήρηση ανά μοναδικό σταθμό των included pairs. Κάθε event παραμένει στο
αρχικό split του. Events χωρίς included pairs καταγράφονται στο `input_audit.json`.
Απουσία αβεβαιοτήτων χρησιμοποιούνται ίσα βάρη· προαιρετικό πλήρες αρχείο
`event_id,station,sigma_seconds` επιτρέπει βάρη αντίστροφης διασποράς.

## Κοινός αλγόριθμος

Για κάθε event, το Optuna προτείνει **μία κοινή τετράδα X,Y,Z,t0** για όλους
τους σταθμούς. Το αρχικό κοινό πεδίο είναι a=0. Κάθε trial ξεκινά από νέο
αντίγραφο της ίδιας παγωμένης βάσης του event. Μόνο το επιλεγμένο τελικό
πεδίο περνά στο επόμενο event. Στα επόμενα epochs συνεχίζεται το πεδίο
του προηγούμενου epoch. Δεν υπάρχει averaging διαφορετικών χωροχρόνων.

Η αναζήτηση ανά event χρησιμοποιεί σταθερά όρια γύρω από την αποθηκευμένη
αρχική εκτίμηση. Το `search.radius_km` δίνει τη μέγιστη τρισδιάστατη απόσταση
από το υπόκεντρο και το `search.time_offsets_seconds` δίνει τα δύο άκρα του
χρονικού παραθύρου ως μετατοπίσεις από το αρχικό t0. Χωρίς ρητά όρια, η ακτίνα
είναι `spatial_fraction` (30%) επί την τρισδιάστατη απόσταση από τον εγγύτερο
εγκεκριμένο σταθμό. Το μισό χρονικό παράθυρο είναι `time_fraction` (20%) επί
το απόλυτο χρονικό διάστημα από την αναγραφόμενη έναρξη μέχρι την πρώτη
εγκεκριμένη άφιξη. Το `t0 = 0` είναι η αναγραφόμενη ώρα έναρξης του event.

Η σφαίρα περιορίζεται στο domain και στα επιτρεπτά φυσικά βάθη. Μετά τα
αρχικά trials, ο TPE προτείνει νέους χωροχρόνους με βάση τα προηγούμενα loss.
Η αναζήτηση σταματά στο `search.target_loss`, αν έχει οριστεί και επιτευχθεί,
ή στο όριο `search.trials`. Ανά event γράφεται μία επιλεγμένη τετράδα στο
`selected.json`, από τη δοκιμή με το χαμηλότερο συνολικό loss.

Το κοινό κριτήριο και των δύο kernels είναι:

```text
weighted_station_MSE(current_event)
+ previous_events_weight * mean(weighted_station_MSE(previous_selected_training_events))
+ lambda_spatial * spatial
+ lambda_prior * prior
```

Ο ίδιος στόχος χρησιμοποιείται για inner optimization **και** επιλογή trial.
Όλοι οι προηγουμένως επιλεγμένοι training σεισμοί επανυπολογίζονται στο
υποψήφιο νέο S, με τους επιλεγμένους κοινoύς χωροχρόνους τους. Δεν χρησιμοποιείται
validation ή test για ενημέρωση S. Στο τέλος κάθε epoch αξιολογούνται εκ νέου
όλα τα training και validation events στο ίδιο τελικό κοινό S.
Τα validation/test υπόκεντρα και t0 παραμένουν στις αποθηκευμένες αρχικές τιμές.
Το validation επιλέγει checkpoint. Το test επιτρέπεται μόνο στο τέλος.

Το spatial είναι ο μέσος όρος των μοναδικών face-neighbor
`((a_neighbor-a_cell)/distance_km)^2`. Ο prior είναι
`mean(((S-S_ref)/S_ref)^2)`. Οι συντελεστές εξαρτώνται από αυτές τις μονάδες
και δεν αντιγράφονται ερμηνευτικά από διαφορετικούς ορισμούς regularization.

## Αρχικοποίηση και όρια

Τα όρια αφορούν **ταχύτητες**, 0.8–1.2 Vref:
Smin=Sref/1.2, Smax=Sref/0.8. Επομένως a=0 δίνει
Sinitial=(25/24) Sref και Vinitial=0.96 Vref, όχι ακριβώς το μοντέλο αναφοράς.
Αυτό αποθηκεύεται ρητά, δεν διορθώνεται σιωπηρά.

## Οι δύο πυρήνες και ο περιορισμός των ακτίνων

* **L-BFGS-B:** gradient από το συμβατό discrete adjoint.
* **Iterative LSQR:** επαναλαμβανόμενη γραμμικοποίηση, matrix-free LSQR,
  bounded line search και επανεπίλυση Eikonal. Η default `lsqr.sensitivity:
  discrete` εφαρμόζει ακριβές JVP/VJP των ίδιων διακριτών εξισώσεων.

Και οι δύο διατηρούν το ίδιο S(a), δεδομένα, forward, loss, όρια και stopping
budgets. Οι καμπύλες ακτίνες κατασκευάζονται με downhill tracing του T και τα
μήκη ανά voxel υπολογίζονται από τις ακριβείς τομές κάθε polyline segment.
Στον LSQR επανακατασκευάζονται ανά nonlinear iteration. Οι επιλεγμένες ακτίνες
μπορούν να εξαχθούν και στους δύο kernels.

Η προαιρετική `sensitivity: ray` χρησιμοποιεί τα sparse γεωμετρικά μήκη ως
προσέγγιση του Jacobian. **Δεν είναι ο ακριβής Jacobian του διακριτού FMM**.
Οι τρέχοντες έλεγχοι στο χονδρό συνθετικό πλέγμα δείχνουν ανεπαρκή συμφωνία
της προσέγγισης αυτής με finite differences. Η πραγματική εκτέλεση σε ray mode
μπλοκάρεται αν αποτύχει η επαλήθευση. Δεν παρουσιάζεται ως ελεγμένη υλοποίηση.
Η verified-discrete επιλογή LSQR είναι ρητή εναλλακτική της προσέγγισης L,
όχι σιωπηρή αντικατάσταση ή ευθύγραμμη προσέγγιση της Eikonal.

Ο επαναχρησιμοποιούμενος solver είναι first-order Godunov FMM με off-grid
source seeds και trilinear receiver interpolation. Δεν είναι μεταφορά του
second-order Julia solver. Η ακρίβεια του forward ελέγχεται χωριστά από
την ορθότητα των gradients· ακριβές discrete adjoint δεν συνεπάγεται ακριβή
φυσική λύση σε χονδρό πλέγμα.

## Επαλήθευση, αποτελέσματα και συνέχεια

Το `settings.py` διαβάζει/ελέγχει YAML και παράγει config ID.
Το `verification.py` εκτελεί numerical checks και συνθετική αντιστροφή
για ένα event στο πλέγμα του `voxel_info.hd5` του preprocessing.
Tests: ανεξαρτησία και μηδενική αρχικοποίηση trials, μεταφορά μεταξύ events,
κοινός χωροχρόνος, station aggregation, replay, sphere bounds, cache,
homogeneous convergence, curved-ray tracing, JVP/adjoint FD και checkpoints.

```bash
python -m unittest new_idea_eikonal.tests.test_core -v
```

Κάθε run αποθηκεύει YAML, config/code/input IDs, input audit, memberships, SQLite
Optuna ανά event/epoch, αρχικό πεδίο βάσης, trial fields/scores/histories,
επιλεγμένους χωροχρόνους, checkpoint, 3-D a/S/V/depth/geometry, αρχικές τιμές,
RMSE/MAE, weighted loss terms, χρόνο, solve counts, peak RSS/GPU memory και
data-only sensitivity εκτός regularization. Το τελευταίο είναι stochastic
Hutchinson estimate του diagonal J_data.T J_data και όχι ακριβής κάλυψη.

Η συνέχεια διατηρεί όλα τα ολοκληρωμένα trials και τα επιλεγμένα events.
Αν διακοπεί **μέσα** σε trial, η ατελής inner βελτιστοποίηση επανεκκινείται
από την **ίδια παγωμένη βάση του event**, με την ίδια τετράδα. Δεν συνεχίζει
από άλλη δοκιμή, δεν μηδενίζει το ήδη επιλεγμένο κοινό πεδίο και δεν ξανατρέχει
ολοκληρωμένα trials. Το SciPy inverse-Hessian history δεν σειριοποιείται·
δεν υποσχόμαστε bitwise συνέχεια από ενδιάμεσο L-BFGS iteration.
Τα sampler pickles φορτώνονται μόνο από τον έμπιστο τοπικό φάκελο του run.

Το synthetic report δηλώνει ρητά το same-grid inverse crime του ελέγχου
αλγοριθμικής συνέπειας και περιλαμβάνει επιπλέον αξιολόγηση με λεπτότερο
generation grid και θόρυβο. Μικρό residual δεν αποδεικνύει μοναδική ανάκτηση
υποκέντρου/t0/ταχυτήτων. Με λίγα events/stations η μη μοναδικότητα παραμένει.
Η αριθμητική συνέπεια και τα όρια σφάλματος του μικρού πειράματος ελέγχονται
χωριστά από τη βελτίωση του πραγματικού πεδίου βραδυτήτων. Αν το synthetic
loss μειώνεται αλλά το σφάλμα S έναντι της αλήθειας δεν βελτιώνεται, μπορεί
να εκτελεστεί μόνο το μικρό διαγνωστικό pilot· το μεγάλο `train` μπλοκάρεται.
Αυτό είναι περιορισμός της παρούσας ερευνητικής μεθόδου και δεν επιτρέπεται
να παρουσιαστεί ως επιτυχής φυσική ανάκτηση.

Για ελεγχόμενη σύγκριση χρησιμοποιείται το `evaluation/comparison.py`, που
απαιτεί ίδια δεδομένα και κοινό protocol. Ίδια TPE seed δεν σημαίνει ίδιες
adaptive προτάσεις όταν αλλάζουν τα scores. Το `fixed_candidates_json`
δέχεται ανά event λίστα κοινών τετράδων για ίδιο proposal schedule.
Το TPE budget και τα iteration/solve budgets παραμένουν κοινά· το wall time
αναφέρεται, δεν θεωρείται ίσο.

## Παραδομένα αποτελέσματα CPU

Η [αναφορά HTML](reports/implementation_report.html) και το αντίστοιχο
[JSON](reports/implementation_report.json) περιέχουν numerical checks,
synthetic truth comparisons, source consistency και computational effort.
Πέρασαν 16 automated tests και για τους δύο φακέλους `outputs/LSQR_CPU`
και `outputs/LBFGSB_CPU`. Δεν εκτελέστηκε GPU verification ή πλήρες training/test.

Το πραγματικό pilot είχε 2 training και 2 validation events, 3 trials ανά event,
έως 3 inner iterations και κοινό όριο 300 Eikonal solves ανά trial:

| Μέθοδος | Training RMSE s | Validation RMSE s | Trial solves |
|---|---:|---:|---:|
| Αρχικό S(a=0), αρχικοί χωροχρόνοι | 0.7955 | 0.8213 | — |
| LSQR με discrete J | 0.6749 | 0.7435 | 303 |
| L-BFGS-B | 0.5522 | 0.6035 | 53 |

Το μικρό δείγμα δεν επιτρέπει γενικό συμπέρασμα υπεροχής. Οι χρόνοι optimizer
εξαιρούν τη φόρτωση δεδομένων και τους ελέγχους εκείνου του pilot. Οι ακριβείς
μετρήσεις βρίσκονται στο JSON.

Στις πραγματικές γεωμετρίες του pilot, το ομογενές μέσο έδειξε relative RMSE
χρόνων περίπου 21–26% στο αρχικό χονδρό solver grid και 11–13% με refinement=4.
Άρα η αριθμητική ακρίβεια των forward χρόνων χρειάζεται ουσιαστική βελτίωση
πριν από ερμηνεία ταχυτήτων. Το discrete Jacobian επαληθεύτηκε, αλλά η γεωμετρική
ray-length προσέγγιση απέτυχε τους FD ελέγχους. Στο synthetic μειώθηκε το loss,
χωρίς βελτίωση του γνωστού S: **το μεγάλο run παραμένει μπλοκαρισμένο**.

## Αναφορές

Zunino, Keating & Fichtner (2025),
[DOI 10.1093/gji/ggaf283](https://doi.org/10.1093/gji/ggaf283),
[preprint](https://arxiv.org/abs/2501.13532).
Η αρχή του matched discrete adjoint χρησιμοποιείται ως αλγοριθμικό σημείο
αναφοράς. Η [επίσημη τεκμηρίωση EikonalSolvers.jl](https://ginvlab.github.io/EikonalSolvers.jl/stable/)
περιγράφει second-order FMM/source refinement· δεν ισχυριζόμαστε ταυτόσημη
διακριτοποίηση ή υλοποίηση σε Python.
