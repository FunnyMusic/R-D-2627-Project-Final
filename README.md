# R-D-2627-Project-Final

## State-aware speaker diarization

Speaker diarization determines who spoke and when in an audio recording. This project investigates a state-aware diarization system for natural multi-party conversations in the EAR-1 dataset. The main idea is to process predicted single-speaker and overlapping speech separately to reduce speaker contamination during embedding extraction.

The final pipeline combines audio pre-processing, pretrained Pyannote segmentation, hybrid windowing, TitaNet-Large speaker embeddings, normalized maximum eigengap spectral clustering (NME-SC), short-region assignment and temporal neighbour-based overlap attribution.

## System architecture

```mermaid
flowchart TD
    A[Input WAV] --> PRE[Pre-processing]
    PRE --> B[Pretrained Pyannote segmentation]
    V[Oracle VAD] --> C[Speech-state classification]
    B --> C
    C --> S0[State 0: Non-speech]
    C --> S1[State 1: Single-speaker speech]
    C --> S2[State 2: Overlapping speech]
    S0 --> X[Excluded]
    S1 --> W[Hybrid windowing: maximum 2 s]
    W --> E[Windows at least 0.5 s]
    W --> H[Short windows below 0.5 s]
    E --> T[TitaNet-Large: 192-D embeddings]
    PRE --> T
    T --> N[NME-SC speaker-count estimation and clustering]
    N --> R[Short-region assignment]
    H --> R
    S2 --> P[Preserve original boundaries]
    R --> O[Temporal neighbour-based overlap assignment]
    P --> O
    O --> Y[Predicted RTTM]
    Y --> D[DER evaluation: development only]
    Z[Reference RTTM] --> D
```

The reference RTTM is used for scoring, not for providing speaker identities or speaker counts to the final inference pipeline. The VAD is annotation-derived, so this system is evaluated under an **oracle VAD condition** rather than a fully automatic speech detection condition.

## Pipeline stages

### 0. Audio pre-processing

The pipeline caches pre-processed 16 kHz, 32-bit PCM WAV files, including resampling and dereverberation.

### 1. Speech-state classification

The pretrained `pyannote/segmentation-3.0` model is used with oracle VAD to classify audio into three speech states:

| State | Meaning | Processing |
| --- | --- | --- |
| 0 | Non-speech | Excluded from speaker processing |
| 1 | Predicted single-speaker speech | Hybrid windowing, embedding extraction and clustering |
| 2 | Predicted overlapping speech | Boundaries preserved for later speaker attribution |

The original pretrained model weights are retained. Earlier experiments used an overlap decision threshold of 0.01; confirm the effective value in the final run configuration. Fine-tuning and alternative overlap detectors were investigated separately. The speech-state output uses a 10 ms temporal grid. Adjacent frames with the same state are grouped into regions.

### 2. Hybrid windowing

Each predicted state-1 region is split into consecutive, non-overlapping windows of at most 2 s, without crossing its original boundaries. Windows of at least 0.5 s are eligible for embedding extraction; shorter windows are retained for subsequent assignment.

For example, a 4.3 s single-speaker region produces windows of 2.0 s, 2.0 s and 0.3 s. Only the first two are sent to TitaNet. State-2 regions are not split by this stage.

### 3. Speaker embedding extraction

Eligible audio windows are supplied at 16 kHz. The pretrained NeMo `titanet_large` model produces a 192-dimensional speaker embedding per window. Embeddings and their original timestamps are cached for reuse in clustering experiments.

### 4. Speaker clustering

NME-SC estimates the number of speakers from a cosine-affinity matrix using normalized eigengap analysis and graph sparsification. The documented cached-embedding implementation uses NeMo NMESC for speaker-count and graph estimation, followed by scikit-learn spectral clustering to assign speaker labels. It does not require the reference speaker count.

A single-speaker estimate (K = 1) can be handled by assigning every eligible embedding to cluster label 0. This correction was proposed for the original wrapper; verify support in the branch being executed.

### 5. Short-region assignment

A state-1 window shorter than 0.5 s inherits a speaker identity only from a directly adjacent embedded window within the same original state-1 region. If two eligible anchors exist, the longer anchor is preferred, followed by the earlier one in case of a tie. Isolated short regions without an eligible anchor remain unassigned. Contiguous windows with the same speaker label are merged.

### 6. Overlapping speech attribution

The final method uses temporal neighbours rather than extracting embeddings from the overlapping audio itself. For every state-2 region, the algorithm searches for the nearest already-labelled speech segment on each side, within a maximum gap of 3 s from the corresponding overlap boundary.

| Left neighbour | Right neighbour | Assigned speakers |
| --- | --- | --- |
| SPK01 | SPK02 | SPK01 and SPK02 |
| SPK01 | SPK01 | SPK01 |
| SPK01 | None | SPK01 |
| None | SPK02 | SPK02 |
| None | None | Unassigned |

When two distinct speakers are selected, both are assigned to the entire overlap interval. Newly assigned overlap regions are not reused as anchors for subsequent assignments. This method requires no additional trained attribution network.

### 7. RTTM generation

The labelled single-speaker and overlapping speech segments are combined into a predicted Rich Transcription Time Marked (RTTM) file. Two speakers assigned to the same overlap interval are represented by two RTTM entries with the same start time and duration but different speaker identifiers.

For example, an overlap from 10 s to 12 s assigned to SPK01 and SPK02 produces:

```text
SPEAKER SESSION 1 10.000 2.000 <NA> <NA> SPK01 <NA> <NA>
SPEAKER SESSION 1 10.000 2.000 <NA> <NA> SPK02 <NA> <NA>
```

## Linux setup

Run `./linux_setup.sh` from the project directory to create `.venv-pyannote` and
`.venv-titanet-nmesc`, install their pinned dependencies, run basic checks, and
prepare RTTM/VAD files. The default dataset is `Train&Dev_v4-small`.

To use another `Train&Dev` directory, set `DATA_DIR` when running setup, for
example:

```bash
DATA_DIR='Train&Dev-small' ./linux_setup.sh
```

The pipeline uses the same default and accepts the same `DATA_DIR` override.
It uses CUDA automatically when PyTorch detects a usable NVIDIA GPU in the
relevant environment; otherwise it runs on CPU. Set `DEVICE=cpu` to force CPU,
or `DEVICE=cuda` to require CUDA. When CUDA is active, parallel recording jobs
are limited to one to avoid loading multiple GPU models at once.

## Native Windows setup (PowerShell 5.1 or later)

No WSL or Git Bash is required. Install 64-bit Python 3.11 and 3.13 with the Windows Python launcher (`py -0p`). The Windows setup uses separate CPU-only PyTorch builds and the Windows-specific dependency snapshots. Linux requirements are unchanged.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$env:DATA_DIR = 'C:\path\to\Train&Dev'
.\windows_setup.ps1
```

The dataset can also reside at `Train&Dev_v4-small` inside the repository. External paths are supported by the E7C metadata path fix. Keep the same dataset path in subsequent shells. The setup creates `.venv-pyannote` (Python 3.11) and `.venv-titanet-nmesc` (Python 3.13), installs pinned CPU PyTorch from its official CPU index, checks dependencies, runs focused tests and prepares RTTM/VAD. Clear `PY_OVERLAP` and `PY_NEMO` overrides before testing a fresh installation. The setup expects the repository's `tests` folder.

## Run the pipeline

Linux:

```bash
bash linux_setup.sh
bash linux_run_pipeline.sh --session 20260908-1 --channel D1 --jobs 1 --algo nmesc
bash linux_run_pipeline.sh --prepare --all --channel both --jobs 1
bash linux_run_pipeline.sh --freeze --all --channel both --jobs 4 --algo nmesc
bash linux_run_pipeline.sh --compare
```

Windows (use a session that exists in your dataset):

```powershell
.\windows_run_pipeline.ps1 -Session '20260908-1' -Channel D1 -Jobs 1 -Algo nmesc
.\windows_run_pipeline.ps1 -Session '20260908-1' -Channel R1 -Jobs 1 -Algo nmesc
.\windows_run_pipeline.ps1 -Prepare -All -Channel both -Jobs 1
.\windows_run_pipeline.ps1 -Freeze -All -Channel both -Jobs 4 -Algo nmesc
.\windows_run_pipeline.ps1 -Compare
```

Use `-Device cpu` to force CPU, or `-Device cuda` to require CUDA (requires a CUDA-capable environment; the supplied Windows setup installs CPU-only PyTorch).
For additional clustering arguments, pass a PowerShell string array:

```powershell
.\windows_run_pipeline.ps1 -Freeze -All -Channel D1 -Algo nmesc -ClusterArgs @('--max-speakers','12','--seed','42') -RunName nmesc_custom
```

Other Windows options: `-SplitFile`, `-ClusterScript`, `-Force`, `-DataDir`,
`-RunName`, `-Jobs`. Environment overrides: `ROOT`, `DATA_DIR`, `PY_OVERLAP`,
`PY_NEMO`, `DEVICE`, `MODEL`, `MAX_SECONDS`, `MIN_EMBED_SECONDS`, `MAX_SPEAKERS`,
`SEED`, `MAX_GAP`, `THREADS`. The Windows default root is the script directory.
The original Linux root defaults to the current working directory.

`-Prepare` builds the shared cache; `-Freeze` reuses it. Use a new run name
or `-Force` when changing clustering parameters so old outputs are not reused.
Do not launch multiple pipeline invocations against the same output folders at once.
Evaluation requires reference RTTMs, as in the original Linux pipeline.
The reported averages are arithmetic means of per-recording DER, not pooled DER.

### Windows verification status

The previous Windows wrapper passed CPU execution on PowerShell 5.1 using existing Python environments: 20260908-1 D1 DER 35.221%, R1 DER 34.801%. Frozen sequential and two-job runs reproduced both values. Fresh installation and the revised external-path handling still require validation. These are development results with annotation-derived oracle proxy VAD, not blind inference results.

The supplied `split_tr55_dev7.lst` contains 59 training and 4 development IDs, despite its filename. Confirm the intended 55/7 assignments with the team before reporting development-set results. Windows `-All` uses the listed active IDs; `-SplitFile` optionally restricts them to exact IDs. Do not mix scores from different audio, model or VAD versions in a cache. Use clean output directories when validating changed inputs. The comparison utility reports recording means and the common recording subset, not pooled DER.

The model directory has inconsistent Git LFS attributes for two committed binary files; coordinate a repository-wide correction with the team. Do not stage model files or datasets as part of Windows support.

## Test Set

Use the dedicated test-set runner to format the supplied audio/VAD data and run
the inference pipeline without reference RTTMs or DER evaluation:

```bash
./linux_run_testset.sh
```

This creates `Train&Dev_test_formatted/<session>/D1.wav` and `R1.wav`, plus
`Train&Dev_test_formatted/sessions.lst` and VAD files under
`outputs/0.setup/vad/`. The final RTTM files are written under
`outputs/7.overlap_speaker_attribution/runs/testset_nmesc/`.

```bash
./linux_run_testset.sh prepare
./linux_run_testset.sh run
./linux_run_testset.sh clean
./linux_run_testset.sh clean --dry-run
./linux_run_testset.sh rerun
```

`prepare` builds the model cache only. `run` executes the complete test run.
`clean` removes only per-recording test caches and the dedicated
`testset_nmesc` run directories; it keeps the formatted audio and VAD inputs.
Use `rerun` to clean those results and immediately run the test set again.
Check `clean --dry-run` to see which existing output files would be removed.

## Output structure

Generated files are grouped by the stage that creates them:

```text
outputs/
<<<<<<< Updated upstream
	1.pre-processing/           # 16 kHz 32-bit PCM resampled/dereverberated WAV caches
	0.setup/rttm_correct/       # reference RTTM exports and conversion reports
	0.setup/vad/                # merged speech regions and validation report
	2.pyannote/speech_states/   # E7C states, scores, and region CSVs
	2.pyannote/logs/            # pyannote preparation logs and timings
	3.hybrid_windows/           # hybrid-window CSVs
	4.titanet_embedding/        # TitaNet embedding caches
	5.clustering/runs/<run>/    # cluster labels and clustering metadata
	6.short_speech_assignment/runs/<run>/ # assigned short speech-window RTTMs and diagnostics
	7.overlap_speaker_attribution/runs/<run>/ # overlap-attributed RTTMs and diagnostics
	8.evaluation/runs/<run>/    # DER results, timings, configuration, and logs
```
=======
    0.setup/rttm_correct/       # reference RTTM exports and conversion reports
    0.setup/vad/                # merged speech regions and validation report
    1.pre-processing/           # 16 kHz 32-bit PCM resampled/dereverberated WAV caches
    2.pyannote/speech_states/   # E7C states, scores, and region CSVs
    2.pyannote/logs/            # pyannote preparation logs and timings
    3.hybrid_windows/           # hybrid-window CSVs
    4.titanet_embedding/        # TitaNet embedding caches
    5.clustering/runs/<run>/    # cluster labels and clustering metadata
    6.short_speech_assignment/runs/<run>/ # assigned short speech-window RTTMs and diagnostics
    7.overlap_speaker_attribution/runs/<run>/ # overlap-attributed RTTMs and diagnostics
    8.evaluation/runs/<run>/    # DER results, timings, configuration, and logs
```

## Evaluation protocol

Diarization error rate (DER) is calculated as `100 × (FA + MISS + CONF) / REF`, where the quantities are false-alarm, missed, confused and reference speaker-time. The documented development scoring protocol uses the full recording, zero collar and includes overlapping speech. Reference speaker identities are not inference inputs. Test inference does not require reference RTTMs.

A pooled DER uses sums of error components and reference speaker-time before division. This differs from the arithmetic mean reported by the pipeline comparison utility. Report the aggregation method, dataset version, split and run configuration with every result.

## Experimental investigations

### Segmentation, windowing and clustering

The project investigated pretrained and fine-tuned Pyannote configurations, a custom overlap detector, fixed sliding windows, exact speech-state windows, hybrid windows, AHC, spectral clustering and speaker-count diagnostics. The final architecture retains pretrained Pyannote, hybrid windowing and NME-SC.

### Overlap attribution

| Method | Description |
| --- | --- |
| Temporal neighbours (final) | Select the nearest identified speaker on either side of the overlap. |
| Embedding similarity | Compare overlap embeddings with clustered speaker profiles using cosine similarity. |
| Sliding windows | Analyse overlapping speech in smaller windows to capture changes in speaker activity. |
| Speaker-conditioned TCN | Combine Log-Mel acoustic features with TitaNet speaker profiles to predict speaker activity. Synthetic overlap training and real-overlap adaptation were investigated. |
| Combined temporal and acoustic assignment | Use temporal information to determine the number of assigned speakers and acoustic activity scores to choose their identities (matched-count). |

The acoustic and neural alternatives did not consistently outperform the temporal method in the investigated experiments. Temporal neighbour-based assignment was retained for its performance and lower implementation complexity under these conditions.

## Limitations

- Speech-state classification errors can contaminate the state-1 speaker embeddings.
- Incorrect speaker-count estimation can merge different speakers or split one speaker into multiple clusters.
- Short state-1 regions without an eligible adjacent anchor may remain unassigned.
- Temporal overlap attribution supports at most two distinct speakers per overlap and assumes nearby speakers participate throughout the region.
- Speakers who occur only within overlapping speech may not be recovered by the temporal method.
- Oracle VAD evaluation does not measure errors introduced by automatic voice activity detection.

Future work includes more reliable segmentation, speaker representations, speaker-count estimation, variable-count overlap attribution and fully automatic VAD.

## References and acknowledgements

This project was developed as part of the 2026–2027 academic work at KU Leuven, Group T Leuven Campus.

- [EAR-1 Challenge](https://earchallenge.github.io/ear1/) and [EAR-1 baseline repository](https://github.com/earchallenge/ear1-baselines).
- A. Plaquet and H. Bredin, *Powerset multi-class cross entropy loss for neural speaker diarization*, Interspeech 2023. [Pyannote segmentation model](https://huggingface.co/pyannote/segmentation-3.0).
- N. R. Koluguri, T. Park and B. Ginsburg, *TitaNet: Neural Model for Speaker Representation with 1D Depth-wise Separable Convolutions and Global Context*, ICASSP 2022. [NVIDIA NeMo](https://github.com/NVIDIA/NeMo).
- T. J. Park et al., *Auto-tuning Spectral Clustering for Speaker Diarization Using Normalized Maximum Eigengap*, IEEE Signal Processing Letters, 2020.
- H. Bredin, *pyannote.metrics: A Toolkit for Reproducible Evaluation, Diagnostic, and Error Analysis of Speaker Diarization Systems*, Interspeech 2017. [pyannote.metrics](https://github.com/pyannote/pyannote-metrics).
- I. Medennikov et al., *Target-Speaker Voice Activity Detection: A Novel Approach for Multi-Speaker Diarization in a Dinner Party Scenario*, Interspeech 2020.
>>>>>>> Stashed changes
