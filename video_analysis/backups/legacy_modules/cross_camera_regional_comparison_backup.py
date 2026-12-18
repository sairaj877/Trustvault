
import csv
import math
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt


# ============================================================
# TRUSTVAULT - CROSS CAMERA REGIONAL COMPARISON
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASETS = {
    "ABC_1": "regional_sequence_results_20261216_185850_100439",
    "ABC_2": "regional_sequence_results_20261216_190122_680062",
    "XYZ_1": "regional_sequence_results_20261216_190205_969894",
    "XYZ_2": "regional_sequence_results_20261216_190346_639932",
}

CAMERA_PAIRS = [
    ("ABC_1", "ABC_2"),
    ("XYZ_1", "XYZ_2"),
]

EXPECTED_ROWS = 180
EXPECTED_REGIONS = 9
EXPECTED_TRANSITIONS = 20

OFFSET_LIMIT_SECONDS = 30
OFFSET_STEP_SECONDS = 2
MINIMUM_OVERLAPPING_INTERVALS = 6
MINIMUM_RELIABLE_REGIONS = 6

# These are heuristic quality weights, not probabilities.
RELIABILITY_WEIGHTS = {
    "HIGH": 1.0,
    "MODERATE": 0.5,
    "LOW": 0.0,
}

REQUIRED_COLUMNS = [
    "Transition",
    "Start Time Seconds",
    "End Time Seconds",
    "Region",
    "Track Observations",
    "Unique Tracks",
    "Inlier Observations",
    "Elevated Residual Observations",
    "Repeated Elevated Tracks",
    "RANSAC Inlier Ratio",
    "Average Residual Pixels",
    "Absolute Brightness Difference",
    "Signed Brightness Difference",
    "Tracking Reliability",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_float(value, column_name):
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid numeric value in column '{column_name}': {value}"
        )


def pearson_correlation(values_a, values_b):
    if len(values_a) != len(values_b):
        return None

    if len(values_a) < MINIMUM_OVERLAPPING_INTERVALS:
        return None

    mean_a = sum(values_a) / len(values_a)
    mean_b = sum(values_b) / len(values_b)

    differences_a = [value - mean_a for value in values_a]
    differences_b = [value - mean_b for value in values_b]

    variance_a = sum(value ** 2 for value in differences_a)
    variance_b = sum(value ** 2 for value in differences_b)

    if variance_a == 0 or variance_b == 0:
        return None

    covariance = sum(
        a * b for a, b in zip(differences_a, differences_b)
    )

    return covariance / math.sqrt(variance_a * variance_b)


def z_score(values):
    if not values:
        return []

    mean_value = sum(values) / len(values)

    variance = sum(
        (value - mean_value) ** 2 for value in values
    ) / len(values)

    standard_deviation = math.sqrt(variance)

    if standard_deviation == 0:
        return [0.0 for _ in values]

    return [
        (value - mean_value) / standard_deviation
        for value in values
    ]


# ============================================================
# LOAD AND VALIDATE SOURCE CSV
# ============================================================

def load_dataset(camera_name, folder_name):

    csv_path = BASE_DIR / folder_name / "regional_time_series.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found for {camera_name}:\n{csv_path}"
        )

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        missing_columns = [
            column for column in REQUIRED_COLUMNS
            if column not in reader.fieldnames
        ]

        if missing_columns:
            raise ValueError(
                f"{camera_name} is missing columns: {missing_columns}"
            )

        rows = list(reader)

    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"{camera_name}: expected {EXPECTED_ROWS} rows, "
            f"but found {len(rows)}."
        )

    regions = {row["Region"] for row in rows}
    transitions = {row["Transition"] for row in rows}

    if len(regions) != EXPECTED_REGIONS:
        raise ValueError(
            f"{camera_name}: expected 9 regions, found {len(regions)}."
        )

    if len(transitions) != EXPECTED_TRANSITIONS:
        raise ValueError(
            f"{camera_name}: expected 20 transitions, "
            f"found {len(transitions)}."
        )

    print(
        f"{camera_name}: CSV validated "
        f"({len(rows)} rows, {len(regions)} regions, "
        f"{len(transitions)} transitions)"
    )

    return rows


# ============================================================
# AGGREGATE NINE REGIONS INTO ONE FRAME-LEVEL TIME SERIES
# ============================================================

def aggregate_dataset(camera_name, rows):

    grouped = {}

    for row in rows:

        transition = int(row["Transition"])

        if transition not in grouped:
            grouped[transition] = []

        grouped[transition].append(row)

    aggregated = []

    for transition in sorted(grouped):

        transition_rows = grouped[transition]

        if len(transition_rows) != EXPECTED_REGIONS:
            raise ValueError(
                f"{camera_name}, transition {transition}: "
                f"expected 9 region rows, found {len(transition_rows)}."
            )

        raw_elevated_total = 0
        qualified_elevated_total = 0
        weighted_elevated_total = 0.0

        qualified_brightness_abs = []
        qualified_brightness_signed = []
        qualified_residuals = []
        qualified_inlier_ratios = []

        high_regions = 0
        moderate_regions = 0
        low_regions = 0

        start_times = []
        end_times = []

        for row in transition_rows:

            reliability = row["Tracking Reliability"].strip().upper()

            if reliability not in RELIABILITY_WEIGHTS:
                raise ValueError(
                    f"{camera_name}, transition {transition}, "
                    f"unknown reliability value: {reliability}"
                )

            elevated = safe_float(
                row["Elevated Residual Observations"],
                "Elevated Residual Observations"
            )

            raw_elevated_total += elevated

            start_times.append(
                safe_float(row["Start Time Seconds"], "Start Time Seconds")
            )

            end_times.append(
                safe_float(row["End Time Seconds"], "End Time Seconds")
            )

            if reliability == "HIGH":
                high_regions += 1
            elif reliability == "MODERATE":
                moderate_regions += 1
            else:
                low_regions += 1

            weight = RELIABILITY_WEIGHTS[reliability]

            if weight > 0:

                qualified_elevated_total += elevated
                weighted_elevated_total += elevated * weight

                qualified_brightness_abs.append(
                    safe_float(
                        row["Absolute Brightness Difference"],
                        "Absolute Brightness Difference"
                    )
                )

                qualified_brightness_signed.append(
                    safe_float(
                        row["Signed Brightness Difference"],
                        "Signed Brightness Difference"
                    )
                )

                qualified_residuals.append(
                    safe_float(
                        row["Average Residual Pixels"],
                        "Average Residual Pixels"
                    )
                )

                qualified_inlier_ratios.append(
                    safe_float(
                        row["RANSAC Inlier Ratio"],
                        "RANSAC Inlier Ratio"
                    )
                )

        reliable_regions = high_regions + moderate_regions

        if len(set(round(value, 3) for value in start_times)) != 1:
            raise ValueError(
                f"{camera_name}, transition {transition}: "
                "inconsistent start times across regions."
            )

        if len(set(round(value, 3) for value in end_times)) != 1:
            raise ValueError(
                f"{camera_name}, transition {transition}: "
                "inconsistent end times across regions."
            )

        if reliable_regions > 0:

            average_brightness_abs = (
                sum(qualified_brightness_abs)
                / len(qualified_brightness_abs)
            )

            average_brightness_signed = (
                sum(qualified_brightness_signed)
                / len(qualified_brightness_signed)
            )

            average_residual = (
                sum(qualified_residuals)
                / len(qualified_residuals)
            )

            average_inlier_ratio = (
                sum(qualified_inlier_ratios)
                / len(qualified_inlier_ratios)
            )

        else:
            average_brightness_abs = None
            average_brightness_signed = None
            average_residual = None
            average_inlier_ratio = None

        aggregated.append({
            "Camera": camera_name,
            "Transition": transition,
            "Start Time Seconds": start_times[0],
            "End Time Seconds": end_times[0],
            "Raw Elevated Observations": raw_elevated_total,
            "Qualified Elevated Observations": qualified_elevated_total,
            "Reliability Weighted Elevated Observations":
                weighted_elevated_total,
            "Average Absolute Brightness Difference":
                average_brightness_abs,
            "Average Signed Brightness Difference":
                average_brightness_signed,
            "Average Residual Pixels": average_residual,
            "Average RANSAC Inlier Ratio": average_inlier_ratio,
            "HIGH Regions": high_regions,
            "MODERATE Regions": moderate_regions,
            "LOW Regions": low_regions,
            "Reliable Regions": reliable_regions,
            "Tracking Support Ratio":
                reliable_regions / EXPECTED_REGIONS,
        })

    return aggregated


# ============================================================
# SAVE AGGREGATED TIME SERIES
# ============================================================

def save_time_series(output_folder, camera_name, data):

    output_path = output_folder / f"{camera_name}_aggregated.csv"

    columns = list(data[0].keys())

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for row in data:
            writer.writerow(row)

    print(f"Saved: {output_path.name}")


# ============================================================
# OFFSET-BASED TEMPORAL COMPARISON
# ============================================================

METRICS = [
    "Reliability Weighted Elevated Observations",
    "Average Absolute Brightness Difference",
    "Average Signed Brightness Difference",
    "Average Residual Pixels",
    "Average RANSAC Inlier Ratio",
]


def compare_metric_at_offsets(data_a, data_b, metric_name):

    lookup_b = {
        round(row["Start Time Seconds"], 3): row
        for row in data_b
    }

    results = []

    offset = -OFFSET_LIMIT_SECONDS

    while offset <= OFFSET_LIMIT_SECONDS:

        values_a = []
        values_b = []

        for row_a in data_a:

            if row_a["Reliable Regions"] < MINIMUM_RELIABLE_REGIONS:
                continue

            target_time = round(
                row_a["Start Time Seconds"] + offset, 3
            )

            row_b = lookup_b.get(target_time)

            if row_b is None:
                continue

            if row_b["Reliable Regions"] < MINIMUM_RELIABLE_REGIONS:
                continue

            value_a = row_a[metric_name]
            value_b = row_b[metric_name]

            if value_a is None or value_b is None:
                continue

            values_a.append(float(value_a))
            values_b.append(float(value_b))

        correlation = pearson_correlation(values_a, values_b)

        if correlation is None:
            status = "INSUFFICIENT DATA OR VARIATION"
        elif len(values_a) < MINIMUM_OVERLAPPING_INTERVALS:
            status = "INSUFFICIENT OVERLAP"
        elif correlation >= 0.60:
            status = "POSITIVE CORRELATION CANDIDATE"
        elif correlation <= -0.60:
            status = "NEGATIVE CORRELATION CANDIDATE"
        else:
            status = "NO STRONG LINEAR CORRELATION"

        results.append({
            "Metric": metric_name,
            "Offset Seconds": offset,
            "Overlapping Intervals": len(values_a),
            "Pearson Correlation":
                "" if correlation is None else round(correlation, 4),
            "Status": status,
        })

        offset += OFFSET_STEP_SECONDS

    return results


def find_best_positive_candidate(results):

    valid_results = [
        row for row in results
        if isinstance(row["Pearson Correlation"], (int, float))
        and row["Overlapping Intervals"] >= MINIMUM_OVERLAPPING_INTERVALS
    ]

    if not valid_results:
        return None

    return max(
        valid_results,
        key=lambda row: row["Pearson Correlation"]
    )


# ============================================================
# SAVE OFFSET COMPARISON RESULTS
# ============================================================

def save_offset_results(output_folder, pair_name, all_results):

    output_path = output_folder / f"{pair_name}_offset_scores.csv"

    columns = [
        "Metric",
        "Offset Seconds",
        "Overlapping Intervals",
        "Pearson Correlation",
        "Status",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"Saved: {output_path.name}")


# ============================================================
# CREATE TIME-SERIES CHART
# ============================================================

def create_pair_chart(output_folder, pair_name, data_a, data_b):

    figure, axes = plt.subplots(2, 1, figsize=(12, 9))

    for data, label in [
        (data_a, pair_name.split("_vs_")[0]),
        (data_b, pair_name.split("_vs_")[1]),
    ]:

        times = [row["Start Time Seconds"] for row in data]

        activity = [
            row["Reliability Weighted Elevated Observations"]
            for row in data
        ]

        brightness = [
            row["Average Absolute Brightness Difference"]
            if row["Average Absolute Brightness Difference"] is not None
            else float("nan")
            for row in data
        ]

        axes[0].plot(times, activity, marker="o", label=label)
        axes[1].plot(times, brightness, marker="o", label=label)

    axes[0].set_title(
        "Reliability-Weighted Elevated Residual Observations"
    )
    axes[0].set_xlabel("Video Time (seconds)")
    axes[0].set_ylabel("Weighted observations")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_title("Average Absolute Brightness Difference")
    axes[1].set_xlabel("Video Time (seconds)")
    axes[1].set_ylabel("Brightness difference")
    axes[1].grid(True)
    axes[1].legend()

    figure.suptitle(
        f"TRUSTVAULT Cross-Camera Comparison: {pair_name}"
    )

    figure.tight_layout()

    output_path = output_folder / f"{pair_name}_time_series.png"

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    print(f"Saved: {output_path.name}")


# ============================================================
# CREATE OFFSET CORRELATION CHART
# ============================================================

def create_offset_chart(output_folder, pair_name, all_results):

    figure, axis = plt.subplots(figsize=(12, 6))

    for metric in METRICS:

        metric_rows = [
            row for row in all_results
            if row["Metric"] == metric
            and isinstance(row["Pearson Correlation"], (int, float))
        ]

        if not metric_rows:
            continue

        offsets = [
            row["Offset Seconds"] for row in metric_rows
        ]

        correlations = [
            row["Pearson Correlation"] for row in metric_rows
        ]

        axis.plot(
            offsets,
            correlations,
            marker="o",
            label=metric
        )

    axis.axhline(0.60, linestyle="--")
    axis.axhline(-0.60, linestyle="--")
    axis.axvline(0, linestyle=":")

    axis.set_title(f"Offset Correlation Candidates: {pair_name}")
    axis.set_xlabel("Offset (seconds)")
    axis.set_ylabel("Pearson correlation")
    axis.set_ylim(-1.05, 1.05)
    axis.grid(True)
    axis.legend(fontsize=8)

    figure.tight_layout()

    output_path = output_folder / f"{pair_name}_offset_correlations.png"

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    print(f"Saved: {output_path.name}")


# ============================================================
# WRITE HUMAN-READABLE SUMMARY
# ============================================================

def write_summary(output_folder, pair_summaries):

    output_path = output_folder / "comparison_summary.txt"

    with open(output_path, "w", encoding="utf-8") as file:

        file.write("TRUSTVAULT CROSS-CAMERA COMPARISON\n")
        file.write("=" * 55 + "\n\n")

        file.write(
            "IMPORTANT: Correlation is a statistical pattern indicator. "
            "It does not prove that two cameras recorded the same "
            "physical event or establish video authenticity.\n\n"
        )

        file.write(
            "Tracking reliability describes measurement support only. "
            "It is not an authenticity score.\n\n"
        )

        file.write(
            "Reliability weighting used: HIGH = 1.0, "
            "MODERATE = 0.5, LOW = 0.0.\n"
        )

        file.write(
            "These weights are heuristic quality weights, "
            "not probabilities.\n\n"
        )

        for pair_name, metric_results in pair_summaries.items():

            file.write("\n" + "-" * 55 + "\n")
            file.write(f"PAIR: {pair_name}\n")
            file.write("-" * 55 + "\n")

            for metric in METRICS:

                metric_rows = [
                    row for row in metric_results
                    if row["Metric"] == metric
                ]

                best = find_best_positive_candidate(metric_rows)

                file.write(f"\nMetric: {metric}\n")

                if best is None:
                    file.write(
                        "Result: No usable positive correlation "
                        "candidate could be calculated.\n"
                    )
                else:
                    file.write(
                        f"Best positive correlation: "
                        f"{best['Pearson Correlation']}\n"
                    )

                    file.write(
                        f"Offset: {best['Offset Seconds']} seconds\n"
                    )

                    file.write(
                        f"Overlapping intervals: "
                        f"{best['Overlapping Intervals']}\n"
                    )

                    file.write(
                        "Interpretation: Candidate pattern only; "
                        "requires independent validation.\n"
                    )

    print(f"Saved: {output_path.name}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== TRUSTVAULT CROSS-CAMERA COMPARISON ==========\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_folder = (
        BASE_DIR
        / f"cross_camera_comparison_{timestamp}"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    print("Loading and validating the four source datasets...\n")

    aggregated_data = {}

    for camera_name, folder_name in DATASETS.items():

        rows = load_dataset(camera_name, folder_name)

        aggregated = aggregate_dataset(camera_name, rows)

        aggregated_data[camera_name] = aggregated

        save_time_series(
            output_folder,
            camera_name,
            aggregated
        )

    pair_summaries = {}

    for camera_a, camera_b in CAMERA_PAIRS:

        pair_name = f"{camera_a}_vs_{camera_b}"

        print(f"\n========== COMPARING {pair_name} ==========\n")

        data_a = aggregated_data[camera_a]
        data_b = aggregated_data[camera_b]

        all_results = []

        for metric in METRICS:

            metric_results = compare_metric_at_offsets(
                data_a,
                data_b,
                metric
            )

            all_results.extend(metric_results)

            best = find_best_positive_candidate(metric_results)

            if best is None:
                print(f"{metric}: INSUFFICIENT DATA OR VARIATION")
            else:
                print(
                    f"{metric}: best positive correlation "
                    f"{best['Pearson Correlation']} "
                    f"at offset {best['Offset Seconds']} sec "
                    f"({best['Overlapping Intervals']} intervals)"
                )

        pair_summaries[pair_name] = all_results

        save_offset_results(
            output_folder,
            pair_name,
            all_results
        )

        create_pair_chart(
            output_folder,
            pair_name,
            data_a,
            data_b
        )

        create_offset_chart(
            output_folder,
            pair_name,
            all_results
        )

    write_summary(output_folder, pair_summaries)

    print("\n========== COMPARISON COMPLETED ==========")
    print(f"\nOutput folder:\n{output_folder}")

    print("\nGenerated files:")
    print("- Four aggregated camera time-series CSV files")
    print("- ABC and XYZ offset-score CSV files")
    print("- ABC and XYZ time-series charts")
    print("- ABC and XYZ offset-correlation charts")
    print("- comparison_summary.txt")

    print(
        "\nRemember: correlation alone cannot establish "
        "that both cameras captured the same physical event."
    )


if __name__ == "__main__":
    main()

