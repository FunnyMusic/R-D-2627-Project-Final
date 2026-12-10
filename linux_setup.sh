#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-Train&Dev_v4-small}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON" >&2
  exit 1
fi

if [[ "$DATA_DIR" = /* ]]; then
  DATA_PATH="$DATA_DIR"
else
  DATA_PATH="$ROOT/$DATA_DIR"
fi
if [[ ! -d "$DATA_PATH" ]]; then
  echo "Dataset directory not found: $DATA_PATH" >&2
  echo "Set DATA_DIR to another Train&Dev directory, for example: DATA_DIR=Train&Dev-small ./setup.sh" >&2
  exit 1
fi

cd "$ROOT"

create_environment() {
  local env_dir="$1" requirements="$2"
  if [[ ! -x "$env_dir/bin/python" ]]; then
    echo "Creating $env_dir"
    "$PYTHON" -m venv "$env_dir"
  fi
  echo "Installing $requirements into $env_dir"
  "$env_dir/bin/python" -m pip install -r "$requirements"
}

create_environment "$ROOT/.venv-pyannote" "$ROOT/requirements-pyannote.txt"
create_environment "$ROOT/.venv-titanet-nmesc" "$ROOT/requirements-titanet-nmesc.txt"

PY_PYANNOTE="$ROOT/.venv-pyannote/bin/python"
PY_TITANET="$ROOT/.venv-titanet-nmesc/bin/python"

echo "Checking installed libraries"
"$PY_PYANNOTE" -c 'import numpy, torch, pyannote.audio'
"$PY_TITANET" -c 'import numpy, torch; from nemo.collections.asr.models import EncDecSpeakerLabelModel'

echo "Checking Python syntax and command-line entry points"
"$PY_PYANNOTE" -m compileall -q "$ROOT/scripts"
"$PY_PYANNOTE" scripts/0.setup/prepare_diarization_data.py --help >/dev/null
"$PY_PYANNOTE" scripts/0.setup/prepare_oracle_vad.py --help >/dev/null
"$PY_PYANNOTE" scripts/0.setup/prepare_test_dataset.py --help >/dev/null
"$PY_PYANNOTE" scripts/1.pre-processing/ear1_preprocess.py --help >/dev/null
"$PY_PYANNOTE" scripts/2.pyannote/ear1_e7c_batch_state_export.py --help >/dev/null
"$PY_PYANNOTE" scripts/3.hybrid_windows/prepare_hybrid_windows.py --help >/dev/null
"$PY_TITANET" scripts/4.titanet_embedding/extract_window_embeddings.py --help >/dev/null
"$PY_TITANET" scripts/5.clustering/run_nmesc_cached.py --help >/dev/null
"$PY_TITANET" scripts/6.short_speech_assignment/assign_short_speech_windows.py --help >/dev/null
"$PY_TITANET" scripts/7.overlap_speaker_attribution/attribute_overlap_speakers.py --help >/dev/null
"$PY_PYANNOTE" scripts/8.evaluation/evaluate_diarization_official_uem.py --help >/dev/null

echo "Running focused unit tests"
PYTHONPATH="$ROOT/scripts/3.hybrid_windows:$ROOT/scripts/4.titanet_embedding${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY_TITANET" -m unittest discover -s "$ROOT/tests" -p 'test_prepare_*.py'
PYTHONPATH="$ROOT/scripts/4.titanet_embedding${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY_TITANET" -m unittest discover -s "$ROOT/tests" -p 'test_extract_window_embeddings.py'
PYTHONPATH="$ROOT/scripts/6.short_speech_assignment:$ROOT/scripts/7.overlap_speaker_attribution${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY_TITANET" -m unittest discover -s "$ROOT/tests" -p 'test_assign_*.py'
"$PY_PYANNOTE" scripts/0.setup/prepare_oracle_vad.py --self-test
"$PY_PYANNOTE" scripts/0.setup/prepare_test_dataset.py --self-test

echo "Preparing RTTM annotations from $DATA_PATH"
"$PY_PYANNOTE" scripts/0.setup/prepare_diarization_data.py "$DATA_PATH" --source R1
"$PY_PYANNOTE" scripts/0.setup/prepare_diarization_data.py "$DATA_PATH" --source D1
"$PY_PYANNOTE" scripts/0.setup/prepare_oracle_vad.py \
  --input-dir outputs/0.setup/rttm_correct --output-dir outputs/0.setup/vad --source both

echo "Setup and basic checks completed successfully."