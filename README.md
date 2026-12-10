# R-D-2627-Project-Final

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

Use `-Device cpu` to force CPU, or `-Device cuda` to require CUDA.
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