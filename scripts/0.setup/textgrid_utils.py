
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


class TextGridParseError(ValueError):
    pass


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    label: str


@dataclass(frozen=True)
class Issue:
    file: str
    tier: str
    interval_number: int
    issue_type: str
    start: float | None
    end: float | None
    details: str


@dataclass
class ParsedTextGrid:
    path: Path
    tiers: dict[str, list[Interval]]
    issues: list[Issue]
    tier_bounds: dict[str, tuple[float, float]]


_ITEM = re.compile(r"(?m)^\s*item\s*\[(\d+)\]\s*:")
_INTERVAL = re.compile(r"(?m)^\s*intervals\s*\[(\d+)\]\s*:")
_FIELD = lambda key: re.compile(rf'(?m)^\s*{re.escape(key)}\s*=\s*(.+?)\s*$')
_TEXT = re.compile(r'(?ms)^\s*text\s*=\s*"((?:[^"]|"")*)"\s*(?=\n|\Z)')
_NAME = re.compile(r'(?m)^\s*name\s*=\s*"((?:[^"]|"")*)"\s*$')
_CLASS = re.compile(r'(?m)^\s*class\s*=\s*"([^"]+)"\s*$')


def _float_field(chunk: str, name: str, context: str) -> float:
    match = _FIELD(name).search(chunk)
    if match is None:
        raise TextGridParseError(f"{context}: missing {name}")
    try:
        return float(match.group(1))
    except ValueError as exc:
        raise TextGridParseError(f"{context}: invalid {name}") from exc


def read_textgrid(path: str | Path) -> ParsedTextGrid:
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig")
    if 'Object class = "TextGrid"' not in raw:
        raise TextGridParseError("Expected a Praat long-format TextGrid")
    item_matches = list(_ITEM.finditer(raw))
    if not item_matches:
        raise TextGridParseError("No long-format item[n] blocks found")

    tiers: dict[str, list[Interval]] = {}
    bounds: dict[str, tuple[float, float]] = {}
    issues: list[Issue] = []
    for idx, item_match in enumerate(item_matches):
        chunk = raw[item_match.end(): item_matches[idx + 1].start() if idx + 1 < len(item_matches) else len(raw)]
        first_interval = _INTERVAL.search(chunk)
        header = chunk[:first_interval.start()] if first_interval else chunk
        name_match = _NAME.search(header)
        class_match = _CLASS.search(header)
        if not name_match or not class_match:
            raise TextGridParseError(f"Item {item_match.group(1)}: missing name/class")
        name = name_match.group(1).replace('""', '"')
        if class_match.group(1) != 'IntervalTier':
            raise TextGridParseError(f"Tier {name}: unsupported tier class {class_match.group(1)}")
        if name in tiers:
            raise TextGridParseError(f"Duplicate tier name: {name}")
        lo = _float_field(header, 'xmin', f"Tier {name}")
        hi = _float_field(header, 'xmax', f"Tier {name}")
        if hi < lo:
            raise TextGridParseError(f"Tier {name}: inverted tier bounds")
        bounds[name] = (lo, hi)
        intervals: list[Interval] = []
        matches = list(_INTERVAL.finditer(chunk))
        if not matches:
            raise TextGridParseError(f"Tier {name}: no interval blocks")
        previous_end: float | None = None
        for j, match in enumerate(matches):
            fragment = chunk[match.end(): matches[j + 1].start() if j + 1 < len(matches) else len(chunk)]
            context = f"Tier {name}, interval {match.group(1)}"
            start = _float_field(fragment, 'xmin', context)
            end = _float_field(fragment, 'xmax', context)
            label_match = _TEXT.search(fragment)
            if label_match is None:
                raise TextGridParseError(f"{context}: missing or unsupported text field")
            label = label_match.group(1).replace('""', '"')
            number = int(match.group(1))
            issue_type = None
            if start == end:
                issue_type = 'zero_duration'
            elif end < start:
                issue_type = 'negative_duration'
            elif start < lo - 1e-6 or end > hi + 1e-6:
                issue_type = 'outside_tier_bounds'
            elif previous_end is not None and start < previous_end - 1e-6:
                issue_type = 'overlapping_or_unsorted_intervals'
            if issue_type:
                issues.append(Issue(str(path), name, number, issue_type, start, end, 'Excluded from analysis'))
                # Don't update previous_end for excluded entries.
                continue
            intervals.append(Interval(start, end, label))
            previous_end = end
        tiers[name] = intervals
    return ParsedTextGrid(path, tiers, issues, bounds)
