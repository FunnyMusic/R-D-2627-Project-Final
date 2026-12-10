# R-D-2627-Project-Final

## Setup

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