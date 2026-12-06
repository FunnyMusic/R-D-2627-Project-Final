"""Export EAR1 speaker TextGrids to RTTM with batch and overlap validation.

Run from the project root:
  python scripts/prepare_diarization_data.py "Train&Dev_v4/20260924-5"
  python scripts/prepare_diarization_data.py "Train&Dev_v4"
  python scripts/prepare_diarization_data.py "Train&Dev_v4" --source R1

This exports *reference annotations*, NEVER inference-time model inputs.
All nonempty TextGrid labels are provisionally considered speech; confirm the
organizers' annotation conventions before using outputs for official scoring.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from textgrid_utils import read_textgrid

TOLERANCE_SEC = 2e-5  # RTTM serialization uses six decimal places.
REPORT_FIELDS = ["session", "source", "status", "speaker_count", "interval_count",
                 "distinct_labels", "invalid_intervals", "speaker_time_sec",
                 "overlap_textgrid_sec", "overlap_rttm_sec", "round_trip", "overlap_check",
                 "output", "error"]


def discover_sessions(path: Path, source: str) -> list[Path]:
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")
    if (path / f"{source}.TextGrid").is_file():
        return [path]
    folders = sorted(p for p in path.iterdir() if p.is_dir())
    if not folders:
        raise ValueError(f"No session directories under: {path}")
    return folders  # Report missing annotations as failures, never silently skip.


def overlap_from_intervals(segments: list[tuple[float, float, str]]) -> float:
    """Integrate periods containing two or more simultaneously active speakers."""
    events: list[tuple[float, int]] = []
    for start, end, _ in segments:
        events.extend([(start, 1), (end, -1)])
    events.sort()
    active = 0
    previous = None
    overlap = 0.0
    index = 0
    while index < len(events):
        t = events[index][0]
        if previous is not None and active >= 2:
            overlap += t - previous
        while index < len(events) and events[index][0] == t:
            active += events[index][1]
            index += 1
        if active < 0:
            raise ValueError("Negative speaker activity count")
        previous = t
    if active != 0:
        raise ValueError("Unbalanced speaker intervals")
    return overlap


def overlap_from_rttm(decoded: list[tuple[float, float, str]]) -> float:
    """Independent overlap check tracking active speaker identities at RTTM edges."""
    boundaries: dict[float, list[tuple[str, int]]] = {}
    for start, end, speaker in decoded:
        boundaries.setdefault(start, []).append((speaker, 1))
        boundaries.setdefault(end, []).append((speaker, -1))
    active: dict[str, int] = {}
    previous = None
    overlap = 0.0
    for t, changes in sorted(boundaries.items()):
        if previous is not None and len(active) >= 2:
            overlap += t - previous
        for speaker, delta in changes:
            active[speaker] = active.get(speaker, 0) + delta
            if active[speaker] < 0:
                raise ValueError(f"Negative active count for {speaker}")
            if active[speaker] == 0:
                del active[speaker]
        previous = t
    if active:
        raise ValueError("Unclosed RTTM speaker activity")
    return overlap


def convert(session_dir: Path, output_dir: Path, source: str) -> dict:
    source_file = session_dir / f"{source}.TextGrid"
    if not source_file.is_file():
        raise FileNotFoundError(f"Missing annotation: {source_file}")
    doc = read_textgrid(source_file)
    if not doc.tiers:
        raise ValueError("No speaker tiers found")

    labels = Counter()
    segments: list[tuple[float, float, str]] = []
    for speaker, intervals in sorted(doc.tiers.items()):
        if not speaker or any(ch.isspace() for ch in speaker):
            raise ValueError(f"Invalid speaker ID: {speaker!r}")
        for interval in intervals:
            label = interval.label.strip()
            if not label:
                continue
            labels[label] += 1
            start, end = interval.start, interval.end
            if not all(math.isfinite(t) for t in (start, end)) or not (0 <= start < end):
                raise ValueError(f"Invalid speech interval: {speaker} {start} {end}")
            segments.append((start, end, speaker))
    if not segments:
        raise ValueError("No nonempty labeled speech intervals found")
    segments.sort(key=lambda s: (s[0], s[1], s[2]))

    # Formatted lines are also parsed back before the file is committed.
    lines = [f"SPEAKER {session_dir.name} 1 {start:.6f} {end-start:.6f} "
             f"<NA> <NA> {speaker} <NA> <NA>" for start, end, speaker in segments]
    decoded: list[tuple[float, float, str]] = []
    for line in lines:
        fields = line.split()
        if len(fields) != 10 or fields[0] != "SPEAKER" or fields[1] != session_dir.name:
            raise ValueError(f"Malformed RTTM row: {line}")
        start = float(fields[3]); duration = float(fields[4])
        if duration <= 0:
            raise ValueError(f"Rounded RTTM duration is nonpositive: {line}")
        decoded.append((start, start + duration, fields[7]))

    round_trip_ok = len(segments) == len(decoded) and all(
        abs(a - x) <= TOLERANCE_SEC and abs(b - y) <= TOLERANCE_SEC and sp == name
        for (a, b, sp), (x, y, name) in zip(segments, decoded)
    )
    if not round_trip_ok:
        raise ValueError("RTTM round-trip validation failed")

    original_overlap = overlap_from_intervals(segments)
    exported_overlap = overlap_from_rttm(decoded)
    if not math.isclose(original_overlap, exported_overlap, rel_tol=0, abs_tol=TOLERANCE_SEC):
        raise ValueError(f"Overlap mismatch: TextGrid {original_overlap:.6f}s, "
                         f"RTTM {exported_overlap:.6f}s")

    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"{session_dir.name}_{source}.rttm"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    report = dict(session=session_dir.name, source=source, status="PASS",
                  speaker_count=len(doc.tiers), interval_count=len(segments),
                  distinct_labels=len(labels), invalid_intervals=len(doc.issues),
                  speaker_time_sec=f"{sum(b-a for a,b,_ in segments):.6f}",
                  overlap_textgrid_sec=f"{original_overlap:.6f}",
                  overlap_rttm_sec=f"{exported_overlap:.6f}", round_trip="PASS",
                  overlap_check="PASS", output=str(dest), error="")
    print(f"{report['session']} [{source}]: {len(doc.tiers)} speakers | {len(segments)} intervals | "
          f"{len(labels)} distinct labels | {report['speaker_time_sec']}s speaker-time | "
          f"{original_overlap:.3f}s overlap | {len(doc.issues)} invalid | PASS"
          f"doc.issues: {doc.issues}" if doc.issues else "")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Session folder or Train&Dev root")
    parser.add_argument("--source", choices=("D1", "R1"), default="D1")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/0.setup/rttm_correct"))
    args = parser.parse_args()
    try:
        sessions = discover_sessions(args.path, args.source)
    except ValueError as exc:
        parser.error(str(exc))
    reports = []
    for session in sessions:
        try:
            reports.append(convert(session, args.output_dir, args.source))
        except (OSError, ValueError) as exc:
            print(f"FAILED {session.name} [{args.source}]: {exc}")
            reports.append({"session": session.name, "source": args.source, "status": "FAIL",
                            "error": str(exc)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"{args.source}_conversion_report.csv"
    with report_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(reports)
    passed = sum(r["status"] == "PASS" for r in reports)
    print(f"\nCompleted: {passed}/{len(reports)} passed. CSV report: {report_path}")
    print("NOTE: nonempty labels treated as speech provisionally; annotation policy still requires confirmation.")
    if passed != len(reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()