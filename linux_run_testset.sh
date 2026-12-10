#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="${TEST_SOURCE_DIR:-$ROOT/Train&Dev_test}"
DATA_DIR="${TEST_DATA_DIR:-$ROOT/Train&Dev_test_formatted}"
VAD_DIR="$ROOT/outputs/0.setup/vad"
OUT="$ROOT/outputs"
RUN_NAME="${TEST_RUN_NAME:-testset_nmesc}"
JOBS="${JOBS:-1}"
PYTHON="${PYTHON:-$ROOT/.venv-pyannote/bin/python}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./linux_run_testset.sh [prepare|run|clean|rerun] [--dry-run]

  prepare   format the test set and build pipeline caches (steps 2-4)
  run       format the test set and run inference/clustering (steps 2-7)
  clean     remove only this test set's caches and dedicated run outputs
  rerun     clean, reformat, and run the test set from scratch

Environment: TEST_SOURCE_DIR, TEST_DATA_DIR, TEST_RUN_NAME, JOBS, DEVICE
EOF
}

ACTION="${1:-run}"
if [[ $# -gt 0 ]]; then shift; fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$ACTION" in
  prepare|run|clean|rerun) ;;
  -h|--help) usage; exit 0 ;;
  *) echo "Unknown action: $ACTION" >&2; usage >&2; exit 2 ;;
esac

[[ "$RUN_NAME" =~ ^testset_[A-Za-z0-9_.-]+$ ]] || {
  echo "TEST_RUN_NAME must start with 'testset_' to protect shared experiment outputs" >&2
  exit 2
}
[[ "$JOBS" =~ ^[0-9]+$ && "$JOBS" -ge 1 ]] || { echo "JOBS must be an integer >= 1" >&2; exit 2; }
[[ -d "$SOURCE_DIR" ]] || { echo "Test source directory not found: $SOURCE_DIR" >&2; exit 1; }
cd "$ROOT"

if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3 || true)"
fi
[[ -n "$PYTHON" && -x "$PYTHON" ]] || { echo "Python executable not found" >&2; exit 1; }

test_sessions() {
  local path session
  shopt -s nullglob
  local files=("$SOURCE_DIR/EAR1_Test_D1_audio/"*.wav)
  shopt -u nullglob
  [[ ${#files[@]} -gt 0 ]] || { echo "No D1 test WAVs found under $SOURCE_DIR" >&2; return 1; }
  for path in "${files[@]}"; do
    session="$(basename "$path" .wav)"
    [[ "$session" =~ ^[0-9]{8}-[0-9]+$ ]] || { echo "Unexpected test session ID: $session" >&2; return 1; }
    [[ -f "$SOURCE_DIR/EAR1_Test_R1_audio/$session.wav" ]] || {
      echo "Missing R1 audio for test session $session" >&2
      return 1
    }
    printf '%s\n' "$session"
  done
}

remove_file() {
  [[ -e "$1" ]] || return 0
  if [[ $DRY_RUN -eq 1 ]]; then
    printf 'Would remove file: %s\n' "$1"
  else
    rm -f -- "$1"
    printf 'Removed file: %s\n' "$1"
  fi
}

remove_dir() {
  [[ -e "$1" ]] || return 0
  if [[ $DRY_RUN -eq 1 ]]; then
    printf 'Would remove directory: %s\n' "$1"
  else
    rm -rf -- "$1"
    printf 'Removed directory: %s\n' "$1"
  fi
}

clean_test_outputs() {
  local session channel tag
  while IFS= read -r session; do
    for channel in D1 R1; do
      tag="${session}_${channel}"
      remove_file "$OUT/1.pre-processing/$session/$channel.wav"
      remove_file "$OUT/1.pre-processing/logs/${tag}.log"
      remove_file "$OUT/2.pyannote/speech_states/E7C/recordings/${tag}_states.npz"
      remove_file "$OUT/2.pyannote/speech_states/E7C/recordings/${tag}_regions.csv"
      remove_file "$OUT/2.pyannote/speech_states/E7C/recordings/${tag}_metadata.json"
      remove_file "$OUT/2.pyannote/speech_states/E7C/scores/${tag}_pretrained_overlap_scores.npz"
      remove_file "$OUT/2.pyannote/logs/prepare/${tag}.log"
      remove_file "$OUT/3.hybrid_windows/${tag}_hybrid_windows.csv"
      remove_dir "$OUT/4.titanet_embedding/embeddings/${tag}_hybrid"
      remove_file "$OUT/5.clustering/runs/nmesc/${tag}_nmesc_labels.csv"
      remove_file "$OUT/5.clustering/runs/nmesc/${tag}_nmesc_labels.csv.npy"
      remove_file "$OUT/6.short_speech_assignment/runs/nmesc/${tag}_short_speech_assigned.rttm"
      remove_file "$OUT/6.short_speech_assignment/runs/nmesc/${tag}_short_speech_assignment.csv"
      remove_file "$OUT/7.overlap_speaker_attribution/runs/nmesc/${tag}_overlap_attributed.rttm"
    done
  done < <(test_sessions)

  remove_dir "$OUT/5.clustering/runs/$RUN_NAME"
  remove_dir "$OUT/6.short_speech_assignment/runs/$RUN_NAME"
  remove_dir "$OUT/7.overlap_speaker_attribution/runs/$RUN_NAME"
  remove_dir "$OUT/8.evaluation/runs/$RUN_NAME"
  if [[ $DRY_RUN -eq 0 ]]; then
    echo "Test outputs cleaned. Formatted audio and oracle VAD files were kept."
  fi
}

format_test_set() {
  "$PYTHON" "$ROOT/scripts/0.setup/prepare_test_dataset.py" \
    --source "$SOURCE_DIR" --output "$DATA_DIR" --vad-output "$VAD_DIR"
}

run_pipeline() {
  local mode="$1"
  local args=(--all --channel both --split-file "$DATA_DIR/sessions.lst"
              --jobs "$JOBS" --algo nmesc --run-name "$RUN_NAME" --skip-evaluation)
  if [[ "$mode" == prepare ]]; then
    args+=(--prepare)
  fi
  ROOT="$ROOT" DATA_DIR="$DATA_DIR" "$ROOT/linux_run_pipeline.sh" "${args[@]}"
}

case "$ACTION" in
  clean)
    clean_test_outputs
    ;;
  prepare)
    format_test_set
    run_pipeline prepare
    ;;
  run)
    format_test_set
    run_pipeline run
    ;;
  rerun)
    clean_test_outputs
    format_test_set
    run_pipeline run
    ;;
esac