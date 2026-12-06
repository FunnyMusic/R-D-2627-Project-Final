# R-D-2627-Project-Final

## Setup

Run `./setup.sh` from the project directory to create `.venv-pyannote` and
`.venv-titanet-nmesc`, install their pinned dependencies, run basic checks, and
prepare RTTM/VAD files. The default dataset is `Train&Dev_v4-small`.

To use another `Train&Dev` directory, set `DATA_DIR` when running setup, for
example:

```bash
DATA_DIR='Train&Dev-small' ./setup.sh
```

The pipeline uses the same default and accepts the same `DATA_DIR` override.
It uses CUDA automatically when PyTorch detects a usable NVIDIA GPU in the
relevant environment; otherwise it runs on CPU. Set `DEVICE=cpu` to force CPU,
or `DEVICE=cuda` to require CUDA. When CUDA is active, parallel recording jobs
are limited to one to avoid loading multiple GPU models at once.

Generated files are grouped by the stage that creates them:

```text
outputs/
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