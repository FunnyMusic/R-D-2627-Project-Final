#!/usr/bin/env bash
# =============================================================================
# EAR1 pipeline (Linux)
#
#   FROZEN STAGE (run once, shared by all clustering experiments)
#     1) EAR-1 preprocessing         [.venv-pyannote]
#     2) E7C state export            [.venv-pyannote]
#     3) hybrid windows              [.venv-pyannote]
#     4) TitaNet window embeddings   [.venv-titanet-nmesc]
#
#   EXPERIMENT STAGE (per clustering algorithm / run)
#     5) clustering                  [.venv-titanet-nmesc]
#     6) short speech-window assignment [.venv-titanet-nmesc]
#     7) overlap speaker attribution  [.venv-titanet-nmesc]
#     8) DER evaluation               [.venv-pyannote]
#
# Typical workflow:
#   ./linux_run_pipeline.sh --prepare --all --channel D1 --jobs 2      # build the frozen cache once
#   ./linux_run_pipeline.sh --freeze --all --channel D1 --jobs 8 --algo nmesc
#   ./linux_run_pipeline.sh --freeze --all --channel D1 --jobs 8 --algo pcadbscan --run-name pcadbscan_auto
#   ./linux_run_pipeline.sh --freeze --all --channel D1 --jobs 8 --algo pcadbscan --cluster-args "--eps 0.3" --run-name pcadbscan_eps0.3
#   ./linux_run_pipeline.sh --compare                                 # compare average DER of all runs
#
# Modes:
#   --prepare            run only steps 1-4 (build the frozen cache), no clustering
#   --freeze             never run steps 1-4; run steps 5-8 on the cached results.
#                        Recordings without a complete cache are skipped.
#   --skip-evaluation    run steps 2-7 without reference RTTMs or DER evaluation (test sets)
#   (neither)            run all steps; steps 1-4 are skipped if their output exists
#   --compare            print the average DER of every run in outputs/8.evaluation/runs/ and exit
#
# Selection:
#   --session <name>     single session (folder in DATA_DIR, e.g. 20260908-1)
#   --all                all sessions in DATA_DIR
#   --channel D1|R1|both channel to process (default: D1)
#   --split-file <lst>   optional; with --all, only sessions listed in this file
#
# Speed:
#   --jobs <N>           process N recordings in parallel (default: 1).
#                        Rule of thumb: --prepare on a GPU: 1-3, CPU-only steps (--freeze): up to
#                        the number of physical cores. Threads per job are limited automatically
#                        CUDA runs automatically reduce this to 1 to avoid concurrent model loads.
#                        (override with THREADS=<n>) so parallel jobs do not fight over the CPU.
#   Step 2 (pyannote) is run ONCE for all selected sessions, so the model is loaded only once.
#   A timing table per step is printed at the end, so you can see where the time goes.
#
# Clustering experiment:
#   --algo <name>        clustering algorithm (default: nmesc). Uses scripts/5.clustering/run_<name>_cached.py
#   --cluster-script <p> use this script instead of scripts/5.clustering/run_<algo>_cached.py
#   --cluster-args "<>"  extra arguments passed to the clustering script
#                        (default for nmesc: "--max-speakers 12 --seed 42")
#                        pcadbscan defaults to per-recording automatic eps; use --eps <value> to fix it
#   --run-name <name>    shared run name under outputs/5.clustering through outputs/8.evaluation (default: <algo>)
#
# Other:
#   --force              re-run steps even if their output already exists
#                        (with --freeze this only affects steps 5-8)
#   -h, --help           show this help
#
# Clustering script contract (same CLI as scripts/5.clustering/run_nmesc_cached.py):
#   <script> --embedding-dir <dir> --output-labels <path.csv> [extra args]
#   and it must write <path.csv>.npy in the same format as run_nmesc_cached.py.
#
# Environment variable overrides (optional):
#   ROOT, DATA_DIR, PY_OVERLAP, PY_NEMO, DEVICE, MODEL, MAX_SECONDS, MIN_EMBED_SECONDS,
#   DEVICE=auto (default), cpu, or cuda; auto falls back to CPU if CUDA is unavailable.
#   MAX_SPEAKERS, SEED, MAX_GAP, THREADS
# =============================================================================
set -uo pipefail

ROOT="${ROOT:-$(pwd)}"
PY_OVERLAP="${PY_OVERLAP:-$ROOT/.venv-pyannote/bin/python}"   # steps 2-3, 8
PY_NEMO="${PY_NEMO:-$ROOT/.venv-titanet-nmesc/bin/python}"    # steps 4-7
MODEL="${MODEL:-models/pyannote-segmentation-3.0/pytorch_model.bin}"
MAX_SECONDS="${MAX_SECONDS:-2.0}"
MIN_EMBED_SECONDS="${MIN_EMBED_SECONDS:-0.5}"
MAX_SPEAKERS="${MAX_SPEAKERS:-12}"
SEED="${SEED:-42}"
MAX_GAP="${MAX_GAP:-}"            # empty = use the script's default
THREADS="${THREADS:-}"            # threads per job (empty = automatic)
DEVICE="${DEVICE:-auto}"          # auto = CUDA when available, otherwise CPU

DATA_DIR="${DATA_DIR:-$ROOT/Train&Dev_v4-small}"
OUT="$ROOT/outputs"
PREPROCESSED_DATA_DIR="$OUT/1.pre-processing"

SESSION=""; ALL=0; CHANNEL=""; SPLIT_FILE=""; FORCE=0
PREPARE_ONLY=0; FREEZE=0; COMPARE=0; JOBS=1; SKIP_EVALUATION=0
ALGO="nmesc"; RUN_NAME=""; CLUSTER_SCRIPT=""; CLUSTER_ARGS=""; CLUSTER_ARGS_SET=0
E7C_BATCH_DONE=0

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session)        SESSION="$2"; shift 2 ;;
    --all)            ALL=1; shift ;;
    --channel)        CHANNEL="$2"; shift 2 ;;
    --split-file)     SPLIT_FILE="$2"; shift 2 ;;
    --force)          FORCE=1; shift ;;
    --prepare)        PREPARE_ONLY=1; shift ;;
    --freeze)         FREEZE=1; shift ;;
    --skip-evaluation) SKIP_EVALUATION=1; shift ;;
    --compare)        COMPARE=1; shift ;;
    --jobs)           JOBS="$2"; shift 2 ;;
    --algo)           ALGO="$2"; shift 2 ;;
    --cluster-script) CLUSTER_SCRIPT="$2"; shift 2 ;;
    --cluster-args)   CLUSTER_ARGS="$2"; CLUSTER_ARGS_SET=1; shift 2 ;;
    --run-name)       RUN_NAME="$2"; shift 2 ;;
    -h|--help)        usage ;;
    *) echo "Unknown option: $1"; usage ;;
  esac
done

if [[ $PREPARE_ONLY -eq 1 && $FREEZE -eq 1 ]]; then
  echo "--prepare and --freeze cannot be combined"; exit 1
fi
if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || [[ "$JOBS" -lt 1 ]]; then
  echo "--jobs must be an integer >= 1"; exit 1
fi
if [[ "$DEVICE" != auto && "$DEVICE" != cpu && "$DEVICE" != cuda ]]; then
  echo "DEVICE must be auto, cpu, or cuda"; exit 1
fi

cd "$ROOT" || { echo "ROOT $ROOT does not exist"; exit 1; }

RUN_NAME="${RUN_NAME:-$ALGO}"
CLUSTER_RUN_DIR="$OUT/5.clustering/runs/$RUN_NAME"
SHORT_ASSIGN_RUN_DIR="$OUT/6.short_speech_assignment/runs/$RUN_NAME"
OVERLAP_ATTRIBUTION_RUN_DIR="$OUT/7.overlap_speaker_attribution/runs/$RUN_NAME"
EVAL_RUN_DIR="$OUT/8.evaluation/runs/$RUN_NAME"
RESULTS_CSV="$EVAL_RUN_DIR/der_results.csv"
PREP_LOG_DIR="$OUT/2.pyannote/logs/prepare"
PREP_TIMINGS="$PREP_LOG_DIR/timings.csv"
RUN_TIMINGS="$EVAL_RUN_DIR/timings.csv"

# --------------------------------------------------------------- compare ----
compare_runs() {
  [[ -x "$PY_NEMO" ]] || { echo "Python interpreter not found: $PY_NEMO"; exit 1; }
  "$PY_NEMO" "$ROOT/scripts/8.evaluation/compare_diarization_runs.py" "$OUT/8.evaluation/runs"
}

if [[ $COMPARE -eq 1 ]]; then compare_runs; exit 0; fi

# --------------------------------------------------------- pre-flight checks -
[[ $FREEZE -eq 0 ]] && { [[ -x "$PY_OVERLAP" ]] || { echo "Python interpreter not found: $PY_OVERLAP"; exit 1; }; }
[[ -x "$PY_NEMO" ]] || { echo "Python interpreter not found: $PY_NEMO"; exit 1; }

GPU_AVAILABLE=0
if [[ "$DEVICE" != cpu ]]; then
  for python in "$PY_OVERLAP" "$PY_NEMO"; do
    [[ -x "$python" ]] || continue
    if "$python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
      GPU_AVAILABLE=1
    fi
  done
fi
if [[ $GPU_AVAILABLE -eq 1 && $JOBS -gt 1 ]]; then
  echo "CUDA is available; limiting parallel recordings from $JOBS to 1 to avoid concurrent GPU model loads. Set DEVICE=cpu to retain CPU parallelism."
  JOBS=1
fi
echo "Device preference: $DEVICE (CUDA detected: $([[ $GPU_AVAILABLE -eq 1 ]] && echo yes || echo no))"

if [[ $PREPARE_ONLY -eq 0 ]]; then
  if [[ -z "$CLUSTER_SCRIPT" ]]; then
    CLUSTER_SCRIPT="scripts/5.clustering/run_${ALGO}_cached.py"
  fi
  [[ -f "$CLUSTER_SCRIPT" ]] || {
    echo "Clustering script not found: $CLUSTER_SCRIPT"
    echo "Create it (same CLI as scripts/5.clustering/run_nmesc_cached.py) or pass --cluster-script <path>."
    exit 1
  }
  if [[ $CLUSTER_ARGS_SET -eq 0 && "$ALGO" == "nmesc" ]]; then
    CLUSTER_ARGS="--max-speakers $MAX_SPEAKERS --seed $SEED"
  fi
fi

# Limit BLAS/OpenMP threads per job when running in parallel (avoids CPU oversubscription)
if [[ $JOBS -gt 1 && -z "$THREADS" ]]; then
  THREADS=$(( $(nproc) / JOBS ))
  [[ $THREADS -lt 1 ]] && THREADS=1
fi
if [[ -n "$THREADS" ]]; then
  export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
         OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
fi

# ---------------------------------------------------------------- helpers ---
list_sessions() {
  local d s
  for d in "$DATA_DIR"/*/; do
    s="$(basename "$d")"
    if [[ -n "$SPLIT_FILE" ]] && ! grep -qF "$s" "$SPLIT_FILE"; then continue; fi
    echo "$s"
  done
}

# Prefer the preprocessed WAV; fall back to source audio for setup/frozen-cache compatibility.
find_audio() {  # $1=session $2=channel
  local f
  for f in "$PREPROCESSED_DATA_DIR/$1/$2.wav" "$DATA_DIR/$1/$2.WAV" "$DATA_DIR/$1/$2.wav"; do
    [[ -f "$f" ]] && { echo "$f"; return 0; }
  done
  return 1
}

record_time() {  # $1=recording $2=step label $3=seconds
  echo "$1,$2,$3" >> "$TIMING_FILE"
}

# run_step <label> <expected-output> <command...>
run_step() {
  local label="$1" expected="$2"; shift 2
  if [[ $FORCE -eq 0 && -e "$expected" ]]; then
    echo "   [skip] $label (output already exists)"
    return 0
  fi
  echo "   [run ] $label"
  local t0=$SECONDS
  "$@" >>"$LOGFILE" 2>&1
  local rc=$?
  record_time "$CUR_NAME" "$label" $((SECONDS - t0))
  if [[ $rc -ne 0 ]]; then
    echo "   [FAIL] $label (exit $rc) - see $LOGFILE"
    return $rc
  fi
  if [[ ! -e "$expected" ]]; then
    echo "   [FAIL] $label: expected output is missing: $expected"
    return 1
  fi
}

print_timings() {  # $1=file $2=title
  [[ -s "$1" ]] || return 0
  echo
  echo "--- timings: $2 (summed over all jobs, not wall-clock) ---"
  printf "%-34s %5s %10s %9s %8s\n" "step" "n" "total(s)" "mean(s)" "max(s)"
  awk -F, '{ n[$2]++; t[$2]+=$3; if ($3>m[$2]) m[$2]=$3 }
           END { for (k in n) printf "%-34s %5d %10d %9.1f %8d\n", k, n[k], t[k], t[k]/n[k], m[k] }' "$1" | sort
}

# Preprocess selected recordings before the batch pyannote step.
batch_preprocessing() {
  local s c source output name log t0 rc
  mkdir -p "$PREPROCESSED_DATA_DIR" "$OUT/1.pre-processing/logs"
  for s in "${SESSIONS[@]}"; do
    for c in "${CHANNELS[@]}"; do
      source=""
      [[ -f "$DATA_DIR/$s/$c.WAV" ]] && source="$DATA_DIR/$s/$c.WAV"
      [[ -f "$DATA_DIR/$s/$c.wav" ]] && source="$DATA_DIR/$s/$c.wav"
      [[ -n "$source" ]] || continue
      output="$PREPROCESSED_DATA_DIR/$s/$c.wav"
      name="${s}_${c}"
      log="$OUT/1.pre-processing/logs/${name}.log"
      if [[ $FORCE -eq 0 && -f "$output" ]]; then
        continue
      fi
      echo "   [run ] 1 preprocessing $name"
      mkdir -p "$(dirname "$output")"
      t0=$SECONDS
      "$PY_OVERLAP" "$ROOT/scripts/1.pre-processing/ear1_preprocess.py" "$source" "$output" >"$log" 2>&1
      rc=$?
      TIMING_FILE="$PREP_TIMINGS"
      record_time "$name" "1 preprocessing" $((SECONDS - t0))
      if [[ $rc -ne 0 || ! -f "$output" ]]; then
        echo "   [FAIL] 1 preprocessing $name (exit $rc) - see $log"
        exit 1
      fi
    done
  done
}

# Run step 2 (pyannote) once for all selected sessions: the model is loaded only once.
batch_e7c() {
  local s c need=() seen=" " reg
  for s in "${SESSIONS[@]}"; do
    for c in "${CHANNELS[@]}"; do
      find_audio "$s" "$c" >/dev/null || continue
      [[ $PREPARE_ONLY -eq 0 && ! -f "$OUT/0.setup/rttm_correct/${s}_${c}.rttm" ]] && continue
      reg="$OUT/2.pyannote/speech_states/E7C/recordings/${s}_${c}_regions.csv"
      if [[ $FORCE -eq 1 || ! -f "$reg" ]]; then
        [[ "$seen" == *" $s "* ]] || { need+=("$s"); seen+="$s "; }
      fi
    done
  done
  [[ ${#need[@]} -gt 0 ]] || return 0

  mkdir -p "$PREP_LOG_DIR" "$OUT/2.pyannote/speech_states/E7C"
  local log="$PREP_LOG_DIR/e7c_batch.log" extra=()
  [[ $FORCE -eq 1 ]] && extra=(--overwrite)
  echo "=== Step 2 batch: E7C for ${#need[@]} session(s), channel(s): ${CHANNELS[*]} ==="
  local t0=$SECONDS
    "$PY_OVERLAP" "$ROOT/scripts/2.pyannote/ear1_e7c_batch_state_export.py" \
      --root "$ROOT" --data-dir "$PREPROCESSED_DATA_DIR" --split-file "${SPLIT_FILE:-$ROOT/split_tr55_dev7.lst}" \
      --sessions "${need[@]}" --channels "${CHANNELS[@]}" \
      --model "$MODEL" --device "$DEVICE" --output-dir "$OUT/2.pyannote/speech_states/E7C" "${extra[@]}" >"$log" 2>&1
  local rc=$?
  TIMING_FILE="$PREP_TIMINGS"
  record_time "ALL" "1 E7C batch (all sessions)" $((SECONDS - t0))
  if [[ $rc -ne 0 ]]; then
    echo "   [WARN] E7C batch exited with $rc (see $log); missing recordings will be retried one by one"
  else
    E7C_BATCH_DONE=1
  fi
}

# ------------------------------------------------- process one recording ---
# Return codes: 0 = ok, 2 = skipped (missing input), other = failed
process_recording() {
  local session="$1" ch="$2"
  local name="${session}_${ch}"
  CUR_NAME="$name"

  echo "=== $name ==="

  local audio ref
  if ! audio="$(find_audio "$session" "$ch")"; then
    echo "   [skip] no $ch audio in $DATA_DIR/$session"
    return 2
  fi
  ref="$OUT/0.setup/rttm_correct/${name}.rttm"
  if [[ $PREPARE_ONLY -eq 0 && $SKIP_EVALUATION -eq 0 && ! -f "$ref" ]]; then
    echo "   [skip] no reference RTTM: $ref"
    return 2
  fi

  # Frozen-stage paths (shared by all runs)
  local regions="$OUT/2.pyannote/speech_states/E7C/recordings/${name}_regions.csv"
  local windows="$OUT/3.hybrid_windows/${name}_hybrid_windows.csv"
  local embdir="$OUT/4.titanet_embedding/embeddings/${name}_hybrid"

  # Run-specific paths (one folder per clustering experiment)
  local labels="$CLUSTER_RUN_DIR/${name}_${ALGO}_labels.csv"
  local short_rttm="$SHORT_ASSIGN_RUN_DIR/${name}_short_speech_assigned.rttm"
  local short_diag="$SHORT_ASSIGN_RUN_DIR/${name}_short_speech_assignment.csv"
  local final_rttm="$OVERLAP_ATTRIBUTION_RUN_DIR/${name}_overlap_attributed.rttm"

  # ---------------- frozen stage: steps 1-4 ----------------
  if [[ $FREEZE -eq 1 ]]; then
    local preprocessed="$PREPROCESSED_DATA_DIR/$session/$ch.wav"
    if [[ ! -f "$preprocessed" || ! -f "$regions" || ! -f "$windows" || ! -f "$embdir/embeddings.npy" ]]; then
      echo "   [skip] frozen cache incomplete (run --prepare first):"
      [[ -f "$preprocessed" ]]          || echo "          missing $preprocessed"
      [[ -f "$regions" ]]               || echo "          missing $regions"
      [[ -f "$windows" ]]               || echo "          missing $windows"
      [[ -f "$embdir/embeddings.npy" ]] || echo "          missing $embdir/embeddings.npy"
      return 2
    fi
    echo "   [frozen] steps 1-4 (using cached results)"
  else
    mkdir -p "$PREP_LOG_DIR" "$OUT/3.hybrid_windows" "$OUT/2.pyannote/speech_states/E7C"
    LOGFILE="$PREP_LOG_DIR/${name}.log"; : > "$LOGFILE"
    TIMING_FILE="$PREP_TIMINGS"

    # 1) EAR-1 preprocessing  [.venv-pyannote]
    local preprocessed="$PREPROCESSED_DATA_DIR/$session/$ch.wav"
    run_step "1 preprocessing" "$preprocessed" \
      "$PY_OVERLAP" "$ROOT/scripts/1.pre-processing/ear1_preprocess.py" "$audio" "$preprocessed" || return 1

    # 2) E7C: pyannote 0/1/2 state export  [.venv-pyannote]
    if [[ $E7C_BATCH_DONE -eq 1 && -f "$regions" ]]; then
      echo "   [done ] 2 E7C state export (batch)"
    else
      local e7c_extra=()
      [[ $FORCE -eq 1 ]] && e7c_extra=(--overwrite)
      run_step "2 E7C state export" "$regions" \
        "$PY_OVERLAP" "$ROOT/scripts/2.pyannote/ear1_e7c_batch_state_export.py" \
          --root "$ROOT" --data-dir "$PREPROCESSED_DATA_DIR" --split-file "${SPLIT_FILE:-$ROOT/split_tr55_dev7.lst}" \
          --sessions "$session" --channels "$ch" \
          --model "$MODEL" --device "$DEVICE" --output-dir "$OUT/2.pyannote/speech_states/E7C" "${e7c_extra[@]}" || return 1
    fi

    # 3) Hybrid windows  [.venv-pyannote]
    run_step "3 hybrid windows" "$windows" \
      "$PY_OVERLAP" scripts/3.hybrid_windows/prepare_hybrid_windows.py "$regions" \
        --output "$windows" \
        --max-seconds "$MAX_SECONDS" --min-embed-seconds "$MIN_EMBED_SECONDS" || return 1

    # 4) TitaNet embeddings  [.venv-titanet-nmesc]
    run_step "4 TitaNet embeddings" "$embdir/embeddings.npy" \
      "$PY_NEMO" scripts/4.titanet_embedding/extract_window_embeddings.py \
        --windows "$windows" --root "$ROOT" --data-dir "$PREPROCESSED_DATA_DIR" \
        --output-dir "$embdir" --min-seconds "$MIN_EMBED_SECONDS" --device "$DEVICE" || return 1
  fi

  [[ $PREPARE_ONLY -eq 1 ]] && return 0

  # ---------------- experiment stage: steps 5-8 ----------------
  mkdir -p "$CLUSTER_RUN_DIR" "$SHORT_ASSIGN_RUN_DIR" "$OVERLAP_ATTRIBUTION_RUN_DIR" "$EVAL_RUN_DIR/logs"
  LOGFILE="$EVAL_RUN_DIR/logs/${name}.log"; : > "$LOGFILE"
  TIMING_FILE="$RUN_TIMINGS"

  # 5) Clustering  [.venv-titanet-nmesc]
  local labels_npy="${labels}.npy"
  if [[ $FORCE -eq 1 || ! -f "$labels_npy" ]]; then
    echo "   [run ] 5 clustering ($ALGO)"
    local cargs=() t0=$SECONDS
    [[ -n "$CLUSTER_ARGS" ]] && read -ra cargs <<< "$CLUSTER_ARGS"
    rm -f "$labels_npy"
    "$PY_NEMO" "$CLUSTER_SCRIPT" \
      --embedding-dir "$embdir" --output-labels "$labels" \
      --device "$DEVICE" "${cargs[@]}" >>"$LOGFILE" 2>&1
    local crc=$?
    record_time "$name" "5 clustering ($ALGO)" $((SECONDS - t0))
    [[ $crc -eq 0 ]] || { echo "   [FAIL] 5 clustering - see $LOGFILE"; return 1; }

    # Some scripts write the labels under <embedding-dir>/outputs/clustering/.
    # Only look there right after running, and copy into this run's folder,
    # so labels from another run are never picked up by accident.
    if [[ ! -f "$labels_npy" ]]; then
      local alt="$embdir/outputs/clustering/$(basename "$labels").npy"
      [[ -f "$alt" ]] && cp "$alt" "$labels_npy"
    fi
    [[ -f "$labels_npy" ]] || { echo "   [FAIL] 5 clustering: labels .npy not found ($labels_npy)"; return 1; }
  else
    echo "   [skip] 5 clustering (output already exists)"
  fi

  # 6) Assign short speech windows  [.venv-titanet-nmesc]
  run_step "6 short speech-window assignment" "$short_rttm" \
    "$PY_NEMO" scripts/6.short_speech_assignment/assign_short_speech_windows.py \
      --hybrid-windows "$windows" --embedding-dir "$embdir" \
      --labels "$labels_npy" --output "$short_rttm" \
      --diagnostics "$short_diag" || return 1

  # 7) Attribute speakers in overlap regions using nearby speech  [.venv-titanet-nmesc]
  local extra=()
  [[ -n "$MAX_GAP" ]] && extra=(--max-gap "$MAX_GAP")
  run_step "7 overlap speaker attribution" "$final_rttm" \
    "$PY_NEMO" scripts/7.overlap_speaker_attribution/attribute_overlap_speakers.py \
      --base-rttm "$short_rttm" --regions "$regions" \
      --output "$final_rttm" "${extra[@]}" || return 1

  [[ $SKIP_EVALUATION -eq 1 ]] && return 0

  # 8) DER evaluation  [.venv-pyannote] (always re-run, it is cheap)
  local evallog="$EVAL_RUN_DIR/logs/${name}_eval.log"
  echo "   [run ] 8 evaluate"
  local t1=$SECONDS
    "$PY_OVERLAP" scripts/8.evaluation/evaluate_diarization_official_uem.py \
      --reference "$ref" --hypothesis "$final_rttm" --audio "$audio" \
      >"$evallog" 2>&1
  local rc=$?
  record_time "$name" "8 evaluate" $((SECONDS - t1))
  cat "$evallog" >>"$LOGFILE"
  if [[ $rc -ne 0 ]]; then
    echo "   [FAIL] 8 evaluate - see $evallog"
    return 1
  fi

  # Parse DER: last line containing "DER" followed by a number
  local der
  der="$(sed -nE 's/.*DER[^0-9-]*(-?[0-9]+(\.[0-9]+)?).*/\1/Ip' "$evallog" | tail -1)"
  if [[ -z "$der" ]]; then
    echo "   [WARN] could not parse DER from $evallog (adjust the parser in this script)"
    return 3
  fi
  echo "   DER = $der"
  echo "${name},${der}" >> "$RESULTS_CSV"
  return 0
}

# ------------------------------------------------------------------- main ---
trap 'echo; echo "Interrupted, stopping all jobs..."; kill 0' INT TERM

# Interactive menu when no selection was given
if [[ -z "$SESSION" && $ALL -eq 0 ]]; then
  echo "What do you want to run?"
  echo "  1) a single recording (session + channel)"
  echo "  2) all recordings"
  read -rp "Choice [1/2]: " choice
  if [[ "$choice" == "2" ]]; then
    ALL=1
  else
    echo "Available sessions:"
    list_sessions | column -c 120
    read -rp "Session (e.g. 20260908-1): " SESSION
  fi
fi
if [[ -z "$CHANNEL" ]]; then
  read -rp "Channel [D1/R1/both] (default D1): " CHANNEL
  CHANNEL="${CHANNEL:-D1}"
fi

case "$CHANNEL" in
  D1|R1) CHANNELS=("$CHANNEL") ;;
  both)  CHANNELS=(D1 R1) ;;
  *) echo "Invalid channel: $CHANNEL (use D1, R1 or both)"; exit 1 ;;
esac

if [[ $ALL -eq 1 ]]; then
  mapfile -t SESSIONS < <(list_sessions)
else
  [[ -d "$DATA_DIR/$SESSION" ]] || { echo "Session not found: $DATA_DIR/$SESSION"; exit 1; }
  SESSIONS=("$SESSION")
fi

# Fresh results / timing files for this invocation
mkdir -p "$PREP_LOG_DIR"
[[ $FREEZE -eq 0 ]] && : > "$PREP_TIMINGS"
if [[ $PREPARE_ONLY -eq 0 ]]; then
  mkdir -p "$EVAL_RUN_DIR"
  echo "recording,DER" > "$RESULTS_CSV"
  : > "$RUN_TIMINGS"
  {
    echo "date:           $(date -Is)"
    echo "run_name:       $RUN_NAME"
    echo "algo:           $ALGO"
    echo "cluster_script: $CLUSTER_SCRIPT"
    echo "cluster_args:   $CLUSTER_ARGS"
    echo "max_gap:        ${MAX_GAP:-default}"
    echo "frozen:         $FREEZE"
    echo "channel:        $CHANNEL"
    echo "jobs:           $JOBS (threads/job: ${THREADS:-auto})"
    echo "device:         $DEVICE"
    echo "skip_evaluation: $SKIP_EVALUATION"
  } > "$EVAL_RUN_DIR/run_config.txt"
  echo "Run: $RUN_NAME  (algo: $ALGO, frozen steps 1-4: $([[ $FREEZE -eq 1 ]] && echo yes || echo no), jobs: $JOBS)"
else
  echo "Preparing frozen cache (steps 1-4 only, jobs: $JOBS)"
fi

# Frozen preprocessing and Step 2 once for everything (models reused where possible)
[[ $FREEZE -eq 0 ]] && batch_preprocessing
[[ $FREEZE -eq 0 ]] && batch_e7c

JOB_LIST=()
for s in "${SESSIONS[@]}"; do
  for c in "${CHANNELS[@]}"; do JOB_LIST+=("$s|$c"); done
done
total=${#JOB_LIST[@]}

n_ok=0; n_fail=0; n_skip=0
tally() {
  case "$1" in
    0) n_ok=$((n_ok+1)) ;;
    2) n_skip=$((n_skip+1)) ;;
    *) n_fail=$((n_fail+1)) ;;
  esac
}

if [[ $JOBS -le 1 ]]; then
  for item in "${JOB_LIST[@]}"; do
    process_recording "${item%%|*}" "${item##*|}"
    tally $?
  done
else
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  LOCK="$TMP/lock"
  for item in "${JOB_LIST[@]}"; do
    s="${item%%|*}"; c="${item##*|}"; n="${s}_${c}"
    while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
    (
      process_recording "$s" "$c" >"$TMP/$n.out" 2>&1
      echo $? >"$TMP/$n.rc"
      done_n=$(ls "$TMP"/*.rc 2>/dev/null | wc -l)
      flock "$LOCK" bash -c 'cat "$1"; echo "   -> finished $2/$3"' _ "$TMP/$n.out" "$done_n" "$total"
    ) &
  done
  wait
  for item in "${JOB_LIST[@]}"; do
    n="${item%%|*}_${item##*|}"
    if [[ -f "$TMP/$n.rc" ]]; then tally "$(cat "$TMP/$n.rc")"; else tally 1; fi
  done
fi

echo
echo "================ SUMMARY ================"
echo "OK: $n_ok | Failed: $n_fail | Skipped: $n_skip | Wall-clock: ${SECONDS}s"
if [[ $PREPARE_ONLY -eq 1 ]]; then
  echo "Frozen cache ready. Next: ./linux_run_pipeline.sh --freeze --all --algo <name> --jobs <N>"
elif [[ $n_ok -gt 0 ]]; then
  column -s, -t "$RESULTS_CSV"
  echo
  awk -F, 'NR>1 && $2!="" { k=split($1,a,"_"); ch=a[k]; s[ch]+=$2; n[ch]++; S+=$2; N++ }
           END { for (c in n) printf "Average DER %s: %.4f (%d recordings)\n", c, s[c]/n[c], n[c];
                 if (length(n) > 1) printf "Average DER all: %.4f (%d recordings)\n", S/N, N }' "$RESULTS_CSV" | sort
  echo "Per-recording results: $RESULTS_CSV"
  echo "Compare runs with:     ./linux_run_pipeline.sh --compare"
else
  echo "No DER values available."
fi

[[ $FREEZE -eq 0 ]] && print_timings "$PREP_TIMINGS" "steps 2-4"
[[ $PREPARE_ONLY -eq 0 ]] && print_timings "$RUN_TIMINGS" "steps 5-8, run '$RUN_NAME'"

[[ $n_fail -eq 0 ]]
