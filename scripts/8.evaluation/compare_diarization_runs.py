import csv
import glob
import math
import os
import sys


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def boxplot_stats(values):
    ordered = sorted(values)
    q1 = percentile(ordered, 0.25)
    median = percentile(ordered, 0.50)
    q3 = percentile(ordered, 0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    whisker_low = next((value for value in ordered if value >= lower_fence), ordered[0])
    whisker_high = next((value for value in reversed(ordered) if value <= upper_fence), ordered[-1])
    outliers = sum(value < lower_fence or value > upper_fence for value in ordered)
    return q1, median, q3, iqr, whisker_low, whisker_high, ordered[0], ordered[-1], outliers


def read_timestamp(run_directory):
    config_path = os.path.join(run_directory, "run_config.txt")
    try:
        with open(config_path, encoding="utf-8") as config_file:
            for line in config_file:
                if line.startswith("date:"):
                    return line.split(":", 1)[1].strip() or "unknown"
    except OSError:
        pass
    return "unknown"


def main():
    root = sys.argv[1]
    runs = {}
    run_timestamps = {}
    for result_path in sorted(glob.glob(os.path.join(root, "*", "der_results.csv"))):
        run_directory = os.path.dirname(result_path)
        name = os.path.basename(run_directory)
        per_channel = {}
        with open(result_path, newline="", encoding="utf-8") as result_file:
            for row in csv.DictReader(result_file):
                try:
                    recording = row["recording"]
                    der = float(row["DER"])
                except (KeyError, ValueError):
                    continue
                channel = recording.rsplit("_", 1)[-1]
                per_channel.setdefault(channel, {})[recording] = der
        if per_channel:
            runs[name] = per_channel
            run_timestamps[name] = read_timestamp(run_directory)

    if not runs:
        print("No runs with results found in", root)
        return

    channels = sorted({channel for per_channel in runs.values() for channel in per_channel})
    for channel in channels:
        subset = {name: per_channel[channel] for name, per_channel in runs.items() if channel in per_channel}
        common = set.intersection(*(set(values) for values in subset.values()))
        rows = []
        for name, values in subset.items():
            own_mean = sum(values.values()) / len(values)
            common_mean = sum(values[key] for key in common) / len(common) if common else float("nan")
            rows.append((name, run_timestamps[name], len(values), own_mean, common_mean))
        rows.sort(key=lambda row: (row[4] != row[4], row[4]))

        print(f"\n==================== {channel} ====================")
        print(f"{'run':<36}{'timestamp':<26}{'n_rec':>6}{'mean DER (own)':>17}{'mean DER (common)':>20}")
        for name, timestamp, count, own_mean, common_mean in rows:
            print(f"{name:<36}{timestamp:<26}{count:>6}{own_mean:>17.4f}{common_mean:>20.4f}")
        print(f"'common' = mean over the {len(common)} {channel} recordings that every run in this section has results for")
        if common:
            print(f"\n{channel} boxplot statistics (DER %, all available recordings per run)")
            print(f"{'run':<36}{'timestamp':<26}{'n':>5}{'Q1':>9}{'median':>10}{'Q3':>9}{'IQR':>9}"
                  f"{'whisker low':>13}{'whisker high':>14}{'min':>9}{'max':>9}{'outliers':>11}")
            for name, values in sorted(subset.items()):
                stats = boxplot_stats(list(values.values()))
                q1, median, q3, iqr, low, high, minimum, maximum, outliers = stats
                print(f"{name:<36}{run_timestamps[name]:<26}{len(values):>5}{q1:>9.3f}{median:>10.3f}"
                      f"{q3:>9.3f}{iqr:>9.3f}{low:>13.3f}{high:>14.3f}{minimum:>9.3f}"
                      f"{maximum:>9.3f}{outliers:>11}")
            print("Whiskers are the most extreme observations within 1.5 x IQR; points beyond them are outliers.")
    print("\nUse the 'common' column for a fair comparison between runs.")


if __name__ == "__main__":
    main()
