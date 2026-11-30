# EarthGreenNet

Το EarthGreen-Net εκτιμά τη σεισμική βραδύτητα ανά voxel με PyTorch και
διαβάζει απευθείας το HDF5 του preprocessing. Ο κώδικας βρίσκεται στο
[`earthgreen/`](earthgreen/).

## Περιεχόμενα

- [Ροή εκπαίδευσης FNN](#ροή-εκπαίδευσης-fnn)
- [Φυσικό μοντέλο και συναρτήσεις loss](#φυσικό-μοντέλο-και-συναρτήσεις-loss)
- [Δομή δεδομένων HDF5](#δομή-δεδομένων-hdf5)
- [Επιθεώρηση και μεμονωμένη εκπαίδευση](#επιθεώρηση-και-μεμονωμένη-εκπαίδευση)
- [Διαγνωστικά loss και gradients](#διαγνωστικά-loss-και-gradients)
- [Αναζήτηση Optuna από checkpoint](#αναζήτηση-optuna-από-checkpoint)

## Ροή εκπαίδευσης FNN

```bash
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen.workflow /path/to/create_input_tensor_files.hd5 \
  --config configuration.json --stage exploration
```

Use `--stage exploration`, `--stage optuna`, `--stage final` or `--stage test`
to run one stage at a time, in that order. Start with a new output directory for
exploration and reuse the same input, configuration and output directory for the
following stages. The default, `--stage all`, runs the full workflow.

### Οργάνωση των runs

Χωρίς `--output`, τα `exploration` και `all` δημιουργούν νέο φάκελο
`outputs/<όνομα-config-χωρίς-.json>/<ημερομηνία_ώρα-UTC>/` δίπλα στο HDF5.
Η ώρα περιλαμβάνει μικροδευτερόλεπτα για διαδοχικές εκτελέσεις. Για παράδειγμα,
με `--config configs/experiment_a.json` ένα ολοκληρωμένο run έχει δομή όπως:

```text
outputs/
└── experiment_a/
    └── 2026-11-30_12-30-00_123456Z/
        ├── configuration.json
        ├── datasets.json
        ├── exploration/
        ├── search_ranges.json
        ├── trial_000/
        ├── study.sqlite3
        ├── trials.csv
        ├── best.json
        ├── final/
        └── test.json
```

Η πρώτη γραμμή της εκτέλεσης αναφέρει την πλήρη διαδρομή στο πεδίο `output`.
Για να συνεχίσεις με `optuna`, `final` ή `test`, δώσε αυτή τη διαδρομή
στο `--output` και χρησιμοποίησε το ίδιο HDF5 και configuration. Αν θέλεις
να ορίσεις εσύ τη διαδρομή ενός νέου run, δώσε `--output` με φάκελο που
δεν υπάρχει ακόμη.

```bash
python -m earthgreen.workflow /path/to/create_input_tensor_files.hd5 \
  --config configs/experiment_a.json --stage optuna \
  --output /path/to/outputs/experiment_a/2026-11-30_12-30-00_123456Z
```

### Κοινή προετοιμασία

Το `create_input_tensor_files.hd5` του preprocessing πρέπει να περιέχει τα
αποθηκευμένα IDs των σεισμικών γεγονότων για τα σύνολα training, validation και
test. Η ροή ελέγχει ότι κάθε σύνολο είναι μη κενό και ότι κάθε ID εμφανίζεται μόνο
μία φορά. Έτσι, οι παρατηρήσεις του ίδιου γεγονότος δεν μοιράζονται ανάμεσα στην
προσαρμογή, στην επιλογή υπερπαραμέτρων και στην τελική αξιολόγηση. Το
`datasets.json` καταγράφει τα IDs, το διερευνητικό δείγμα, τα IDs για την τελική
εκπαίδευση και το μοντέλο ταχύτητας. Οι ρυθμίσεις αντιγράφονται στο
`configuration.json` του φακέλου εκτέλεσης.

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
| `cross` | Την ασυμφωνία ανάμεσα στις παρατηρούμενες και προβλεπόμενες φάσεις ζευγών σταθμών του ίδιου γεγονότος. Ο παρονομαστής είναι ο συνολικός αριθμός έγκυρων παρατηρήσεων ζεύγους–συχνότητας. Μετράνε οι συχνότητες που εγκρίνει το αποθηκευμένο `common_freqs[valid_frequency_mask]` και έχουν έγκυρη φάση στους δύο σταθμούς. |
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

Το `search_ranges.json` αποθηκεύει τα όρια και την προέλευση κάθε εύρους.
Το Optuna χρησιμοποιεί μόνο αυτά τα όρια από τη διερεύνηση. Οι εκπαιδευμένες
τιμές του `a_k` μένουν στα αρχεία του φακέλου `exploration/`.

### 2. Αναζήτηση υπερπαραμέτρων · `--stage optuna`

Διαβάζει το `search_ranges.json` και εκτελεί σειριακά `optuna.trials`
δοκιμές (προεπιλογή 20), καθώς και ένα επιπλέον baseline με `λ₁ = λ₂ = 0`.
Ο sampler TPE δειγματοληπτεί τις θετικές τιμές σε λογαριθμική κλίμακα, ώστε να
εξερευνά διαφορετικές τάξεις μεγέθους μέσα στα διαθέσιμα εύρη. Το baseline
μετρά την απόδοση της εκπαίδευσης μόνο με cross loss υπό το ίδιο πρωτόκολλο.

Κάθε trial εκπαιδεύει νέο μοντέλο σε ολόκληρο το training set για
`optuna.epochs` epochs (προεπιλογή 1000). Ο στόχος εκπαίδευσης είναι
`total = cross + λ₁ × spatial + λ₂ × prior`. Οι καταγραφές training
χρησιμοποιούν τις τιμές πριν από την ενημέρωση του epoch.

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
Ξεκινά νέο μοντέλο από τη βραδύτητα αναφοράς και εκπαιδεύει στο ενιαίο
training + validation set με αυτές τις τιμές. Η συνένωση αξιοποιεί τα
validation events ως πρόσθετες παρατηρήσεις αφού έχουν ήδη καθοριστεί τα λ και
η διάρκεια εκπαίδευσης. Για παράδειγμα, αν το καλύτερο epoch του νικητήριου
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

### 4. Ανεξάρτητη αξιολόγηση · `--stage test`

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
καλύτερο validation epoch. Οι ακριβείς συχνότητες καταγράφονται στα
`exploration_frequencies.json` για μεμονωμένη διερεύνηση,
`fit_frequencies.json` για την πλήρη ροή ή τα στάδια Optuna και τελικής
εκπαίδευσης, και `test_frequencies.json` για το test.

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

The reader opens it read-only and reads native arrays under
`/files/<run>/<event>/<station>/<station>_FNN.npz/`. It selects stations in
`/collections/create_input_tensor_files/events/included` with complete tensors.
Voxel identity comes from `voxel_id`, coordinates from `tensor`, ray lengths from
`Lk`, and spectral observations from `D_phase`. Spatial coordinates are already
`study_area_cartesian` in km and are not reprojected. Depth profiles use the stored
`z` coordinate for custom profiles. For the velocity model, local z is converted
to geographic depth using the study-area top and bottom corners in the YAML.
Rays marked `phase_available=False` are excluded with a reported count, since
they cannot contribute phase observations.

**The model consumes normalized complex station phases.**
The implemented cross loss uses `D_phase = D/abs(D)`, even when pair records also
contain amplitude-bearing `D1`/`D2` arrays. It is a
phase-only version of the diagram's data term. It assumes station responses and
phase timing have been corrected consistently during preprocessing.

Both `phase_defined_mask` and `fnn_frequency_mask` must pass. DC is excluded.
Station pairs must have the same event, phase component and common UTC reference.
The approved frequency set comes exclusively from each stored
`/files/<run>/<event>/station_pairs/*_FNN_phase.npz` group:
`freqs = common_freqs[valid_frequency_mask]`. The stored `freqs` must equal this
selection exactly. Frequencies are mapped exactly onto both station phase axes;
missing bins or inconsistent pair UTC references raise an error. No
interpolation or nearest-bin substitution is performed. Pairs without a stored
approval record are excluded. Defined/approved station phase masks and positive
frequency checks can further remove samples, but never add frequencies outside
the stored selection. The standalone trainer and checkpoint-based tuner export frequencies, station
indices and source HDF5 groups in `frequency_selection.json`.
Directly constructed synthetic rays retain intersection matching for unit tests.
Incompatible components
are skipped, and incompatible UTC references raise an error.

## Επιθεώρηση και μεμονωμένη εκπαίδευση

Η εντολή `python -m earthgreen` είναι το εργαλείο επιθεώρησης και μεμονωμένης
εκπαίδευσης. Ο tuner αυτής της ενότητας χρησιμοποιεί checkpoint αυτής της
εκπαίδευσης. Η πολυσταδιακή ροή παραπάνω χρησιμοποιεί το
`python -m earthgreen.workflow` και το JSON της.

The standalone trainer and checkpoint-based tuner read `outputs/configuration.yaml` beside the input HDF5 by
default. `--config PATH` selects another training YAML. This editable file contains
`lambda1`, `lambda2`, `device` and the `optuna` block. Shared preprocessing and
velocity settings remain in their preprocessing YAML. Historical per-run
`configuration.json` files describe executed runs and are not editable defaults.


Without `--output`, the standalone tools write under `outputs/` next to the input HDF5,
independently of the current working directory.
Training uses an `earthgreen` subfolder, tuning uses `optuna_lambdas_TRIALSxEPOCHS`,
and diagnostics use `gradient_analysis_RUN_NAME`. Explicit `--output` overrides
the destination. Named experiment folders preserve separate comparisons.

Use a Python environment with these dependencies:

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen /path/to/create_input_tensor_files.hd5 --inspect
```

Use this single environment for training, tests and gradient diagnostics. The
requirements include Matplotlib for diagnostic plots; no paths from another
environment need to be added to `sys.path` or `PYTHONPATH`. The root
`requirements.txt` is a historical dependency list for the removed GDP example;
use `requirements-earthgreen.txt` for this package.

```bash
python -m earthgreen /path/to/create_input_tensor_files.hd5 \
  --epochs 100
```

Use `--velocity-config /path/to/config.yaml` to select a different preprocessing
configuration explicitly. To override the velocity-derived bounds with constants:

```bash
python -m earthgreen /path/to/create_input_tensor_files.hd5 \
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
NVIDIA GPU, `cuda:1` for a specific GPU, or `auto` to use CUDA when available and
otherwise CPU. `--device` overrides the config, for example `--device cuda`.
Explicit CUDA selection fails early if unavailable. Model buffers, observations
and pair indices use the selected device; NumPy outputs are exported on CPU.
The requested and resolved devices are saved in `configuration.json`.
Both CPU and CUDA use float64/complex128; CPU execution is deterministic.
CUDA requires a compatible CUDA-enabled PyTorch installation and NVIDIA driver.
GPU speed depends on the workload; small per-event computations may have substantial
launch overhead.

Each epoch accumulates gradients across all
events, adds regularization once, and makes one Adam update. Loss history records
the objective **before** that epoch's update; saved slowness is after the final
update. Outputs are `checkpoint.pt` (model, optimizer, voxel mapping and run
configuration), `slowness.npz`, `history.json`, and `configuration.json`.

Tests:

```bash
python -m unittest discover -s tests -v
```

## Διαγνωστικά loss και gradients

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
configuration.json. Optuna records the reduction in study_config.json.
Historical SUM checkpoints and studies are preserved; their lambda rankings do
not directly apply to MEAN training. Use a new study folder for the new objective.

Τα παλαιότερα GDP notebooks και τα CSV τους έχουν αφαιρεθεί.
