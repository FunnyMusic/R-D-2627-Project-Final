"""Format EAR1 test audio and oracle VAD for the session-based pipeline.

Creates <output>/<session>/D1.wav and R1.wav, a sessions.lst split file, and
outputs/<vad-output>/<session>_<channel>.dav from the supplied TSV files.
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


CHANNELS = ("D1", "R1")


def read_oracle_vad(path: Path) -> dict[str, list[tuple[float, float]]]:
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"session_id", "start_s", "end_s"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected TSV columns {sorted(required)}")
        for line, row in enumerate(reader, 2):
            session = (row["session_id"] or "").strip()
            try:
                start, end = float(row["start_s"]), float(row["end_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid timestamp") from exc
            if not session or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f"{path}:{line}: invalid session or interval")
            intervals[session].append((start, end))
    if not intervals:
        raise ValueError(f"{path}: no VAD intervals found")
    return dict(intervals)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def prepare(source: Path, output: Path, vad_output: Path) -> list[str]:
    audio = {
        channel: {path.stem: path for path in (source / f"EAR1_Test_{channel}_audio").glob("*.wav")}
        for channel in CHANNELS
    }
    if not audio["D1"] or set(audio["D1"]) != set(audio["R1"]):
        raise ValueError("D1 and R1 audio must contain the same nonempty set of session WAVs")
    sessions = sorted(audio["D1"])

    oracle = {
        channel: read_oracle_vad(source / "EAR1_Test_oracle_vad" / channel / "oracle_vad.tsv")
        for channel in CHANNELS
    }
    for channel in CHANNELS:
        unexpected = sorted(set(oracle[channel]) - set(sessions))
        missing = sorted(set(sessions) - set(oracle[channel]))
        if unexpected or missing:
            raise ValueError(f"{channel} VAD/session mismatch; missing={missing}, unexpected={unexpected}")

    output.mkdir(parents=True, exist_ok=True)
    vad_output.mkdir(parents=True, exist_ok=True)
    for session in sessions:
        session_dir = output / session
        session_dir.mkdir(parents=True, exist_ok=True)
        for channel in CHANNELS:
            shutil.copy2(audio[channel][session], session_dir / f"{channel}.wav")
            intervals = merge_intervals(oracle[channel][session])
            destination = vad_output / f"{session}_{channel}.vad"
            destination.write_text(
                "".join(f"{start:.6f} {end:.6f}\n" for start, end in intervals),
                encoding="utf-8",
                newline="\n",
            )

    split = output / "sessions.lst"
    split.write_text("Test Set\n" + "\n".join(sessions) + "\n", encoding="utf-8", newline="\n")
    print(f"Prepared {len(sessions)} sessions in {output}")
    print(f"Oracle VAD written to {vad_output}")
    print(f"Pipeline session list: {split}")
    return sessions


def self_test() -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        for channel in CHANNELS:
            audio_dir = source / f"EAR1_Test_{channel}_audio"
            audio_dir.mkdir(parents=True)
            (audio_dir / "20261120-1.wav").write_bytes(b"audio")
            vad_dir = source / "EAR1_Test_oracle_vad" / channel
            vad_dir.mkdir(parents=True)
            (vad_dir / "oracle_vad.tsv").write_text(
                "session_id\tstart_s\tend_s\n20261120-1\t1\t2\n20261120-1\t1.5\t3\n",
                encoding="utf-8",
            )
        output, vad_output = root / "formatted", root / "vad"
        assert prepare(source, output, vad_output) == ["20261120-1"]
        assert (output / "20261120-1" / "D1.wav").read_bytes() == b"audio"
        assert (output / "20261120-1" / "R1.wav").is_file()
        assert (vad_output / "20261120-1_D1.dav").read_text() == "1.000000 3.000000\n"
        assert (output / "sessions.lst").read_text().splitlines() == ["Test Set", "20261120-1"]
    print("Test dataset preparation self-test passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Train&Dev_test"))
    parser.add_argument("--output", type=Path, default=Path("Train&Dev_test_formatted"))
    parser.add_argument("--vad-output", type=Path, default=Path("outputs/0.setup/vad"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    prepare(args.source, args.output, args.vad_output)


if __name__ == "__main__":
    main()