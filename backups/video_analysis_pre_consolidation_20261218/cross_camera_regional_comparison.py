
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

# Never compare ABC with XYZ.
CAMERA_PAIRS = [
    ("ABC_1", "ABC_2"),
    ("XYZ_1", "XYZ_2"),
]

EXPECTED_ROWS = 180
EXPECTED_REGIONS = 9
EXPECTED_TRANSITIONS = 20

OFFSET_LIMIT_SECONDS = 30
OFFSET_STEP_SECONDS = 2

MINIMUM_OVERLAPPING_INTERVALS = 10
MINIMUM_RELIABLE_REGIONS = 6

STRONG_CORRELATION_THRESHOLD = 0.70
ISOLATED_CORRELATION_THRESHOLD = 0.60
NEIGHBOUR_CORRELATION_THRESHOLD = 0.50

NEIGHBOUR_OFFSET_DISTANCE = 2

# Maximum allowed difference between metric offsets
# within a group or between consistent groups.
GROUP_OFFSET_TOLERANCE = 4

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

METRICS = [
    "Reliability Weighted Elevated Observations",
    "Average Absolute Brightness Difference",
    "Average Signed Brightness Difference",
    "Average Residual Pixels",
    "Average RANSAC Inlier Ratio",
]

METRIC_GROUPS = {
    "Activity": [
        "Reliability Weighted Elevated Observations",
    ],
    "Lighting": [
        "Average Absolute Brightness Difference",
        "Average Signed Brightness Difference",
    ],
    "Tracking": [
        "Average Residual Pixels",
        "Average RANSAC Inlier Ratio",
    ],
}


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

    differences_a = [
        value - mean_a for value in values_a
    ]

    differences_b = [
        value - mean_b for value in values_b
    ]

    variance_a = sum(value ** 2 for value in differences_a)
    variance_b = sum(value ** 2 for value in differences_b)

    if variance_a == 0 or variance_b == 0:
        return None

    covariance = sum(
        a * b
        for a, b in zip(differences_a, differences_b)
    )

    return covariance / math.sqrt(
        variance_a * variance_b
    )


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

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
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
            f"{camera_name}: expected 9 regions, "
            f"found {len(regions)}."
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
# AGGREGATE NINE REGIONS INTO ONE TIME SERIES
# ============================================================

def aggregate_dataset(camera_name, rows):

    grouped = {}

    for row in rows:

        transition = int(row["Transition"])

        grouped.setdefault(transition, []).append(row)

    aggregated = []

    for transition in sorted(grouped):

        transition_rows = grouped[transition]

        if len(transition_rows) != EXPECTED_REGIONS:

            raise ValueError(
                f"{camera_name}, transition {transition}: "
                f"expected 9 region rows, "
                f"found {len(transition_rows)}."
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

            reliability = (
                row["Tracking Reliability"].strip().upper()
            )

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
                safe_float(
                    row["Start Time Seconds"],
                    "Start Time Seconds"
                )
            )

            end_times.append(
                safe_float(
                    row["End Time Seconds"],
                    "End Time Seconds"
                )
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

        if len(set(round(v, 3) for v in start_times)) != 1:

            raise ValueError(
                f"{camera_name}, transition {transition}: "
                "inconsistent start times across regions."
            )

        if len(set(round(v, 3) for v in end_times)) != 1:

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

            "Qualified Elevated Observations":
                qualified_elevated_total,

            "Reliability Weighted Elevated Observations":
                weighted_elevated_total,

            "Average Absolute Brightness Difference":
                average_brightness_abs,

            "Average Signed Brightness Difference":
                average_brightness_signed,

            "Average Residual Pixels":
                average_residual,

            "Average RANSAC Inlier Ratio":
                average_inlier_ratio,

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

    output_path = (
        output_folder / f"{camera_name}_aggregated.csv"
    )

    columns = list(data[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(data)

    print(f"Saved: {output_path.name}")


# ============================================================
# OFFSET-BASED TEMPORAL COMPARISON
# ============================================================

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

            if (
                row_a["Reliable Regions"]
                < MINIMUM_RELIABLE_REGIONS
            ):
                continue

            # Camera B time = Camera A time + offset.
            target_time = round(
                row_a["Start Time Seconds"] + offset,
                3
            )

            row_b = lookup_b.get(target_time)

            if row_b is None:
                continue

            if (
                row_b["Reliable Regions"]
                < MINIMUM_RELIABLE_REGIONS
            ):
                continue

            value_a = row_a[metric_name]
            value_b = row_b[metric_name]

            if value_a is None or value_b is None:
                continue

            values_a.append(float(value_a))
            values_b.append(float(value_b))

        correlation = pearson_correlation(
            values_a,
            values_b
        )

        if correlation is None:

            status = "INSUFFICIENT DATA OR VARIATION"

        elif correlation >= ISOLATED_CORRELATION_THRESHOLD:

            status = "POSITIVE CORRELATION CANDIDATE"

        elif correlation <= -ISOLATED_CORRELATION_THRESHOLD:

            status = "NEGATIVE CORRELATION CANDIDATE"

        else:

            status = "NO STRONG LINEAR CORRELATION"

        results.append({

            "Metric": metric_name,
            "Offset Seconds": offset,
            "Overlapping Intervals": len(values_a),

            "Pearson Correlation":
                "" if correlation is None
                else round(correlation, 4),

            "Status": status,
            "Neighbour Support": "NOT EVALUATED",
            "Candidate Classification": "NOT EVALUATED",
            "Best Candidate": "NO",

        })

        offset += OFFSET_STEP_SECONDS

    return results


# ============================================================
# EVALUATE NEIGHBOURING OFFSET STABILITY
# ============================================================

def evaluate_offset_stability(results):

    lookup = {
        row["Offset Seconds"]: row
        for row in results
    }

    for row in results:

        correlation = row["Pearson Correlation"]
        overlap = row["Overlapping Intervals"]

        if (
            not isinstance(correlation, (int, float))
            or overlap < MINIMUM_OVERLAPPING_INTERVALS
        ):

            row["Neighbour Support"] = "UNAVAILABLE"

            row["Candidate Classification"] = (
                "INSUFFICIENT OVERLAP"
            )

            continue

        if correlation < STRONG_CORRELATION_THRESHOLD:

            if correlation >= ISOLATED_CORRELATION_THRESHOLD:

                row["Candidate Classification"] = (
                    "ISOLATED CANDIDATE"
                )

            else:

                row["Candidate Classification"] = (
                    "NO STRONG CANDIDATE"
                )

            row["Neighbour Support"] = "NOT SUPPORTED"

            continue

        supported_neighbour = False

        for distance in [
            -NEIGHBOUR_OFFSET_DISTANCE,
            NEIGHBOUR_OFFSET_DISTANCE,
        ]:

            neighbour_offset = (
                row["Offset Seconds"] + distance
            )

            neighbour = lookup.get(neighbour_offset)

            if neighbour is None:
                continue

            neighbour_corr = neighbour["Pearson Correlation"]
            neighbour_overlap = neighbour["Overlapping Intervals"]

            if (
                isinstance(neighbour_corr, (int, float))
                and neighbour_overlap
                >= MINIMUM_OVERLAPPING_INTERVALS
                and neighbour_corr
                >= NEIGHBOUR_CORRELATION_THRESHOLD
            ):

                supported_neighbour = True
                break

        if supported_neighbour:

            row["Neighbour Support"] = "SUPPORTED"

            row["Candidate Classification"] = (
                "STRONG STABLE PATTERN"
            )

        else:

            row["Neighbour Support"] = "NOT SUPPORTED"

            row["Candidate Classification"] = (
                "ISOLATED STRONG PEAK"
            )


# ============================================================
# SELECT BEST POSITIVE CANDIDATE
# ============================================================

def find_best_positive_candidate(results):

    stable_results = [
        row for row in results
        if (
            row["Candidate Classification"]
            == "STRONG STABLE PATTERN"
        )
    ]

    if stable_results:

        return max(
            stable_results,
            key=lambda row: (
                row["Pearson Correlation"],
                row["Overlapping Intervals"]
            )
        )

    isolated_results = [
        row for row in results
        if (
            row["Candidate Classification"]
            in [
                "ISOLATED CANDIDATE",
                "ISOLATED STRONG PEAK",
            ]
        )
    ]

    if isolated_results:

        return max(
            isolated_results,
            key=lambda row: (
                row["Pearson Correlation"],
                row["Overlapping Intervals"]
            )
        )

    return None


# ============================================================
# GROUP-LEVEL INDICATOR EVALUATION
# ============================================================

def evaluate_indicator_groups(metric_results):

    group_results = {}

    usable_classifications = [
        "STRONG STABLE PATTERN",
        "ISOLATED STRONG PEAK",
        "ISOLATED CANDIDATE",
    ]

    for group_name, group_metrics in METRIC_GROUPS.items():

        candidates = []

        for metric in group_metrics:

            metric_rows = [
                row
                for row in metric_results
                if row["Metric"] == metric
            ]

            best = find_best_positive_candidate(metric_rows)

            if best is None:
                continue

            classification = best["Candidate Classification"]

            if classification not in usable_classifications:
                continue

            candidates.append({

                "Metric": metric,
                "Offset": best["Offset Seconds"],
                "Correlation": best["Pearson Correlation"],
                "Overlap": best["Overlapping Intervals"],

                "Classification": (
                    "STABLE"
                    if classification == "STRONG STABLE PATTERN"
                    else "ISOLATED"
                ),

                "Original Classification": classification,

            })

        # No usable metric candidates.
        if not candidates:

            group_results[group_name] = {
                "Offset": None,
                "Metrics": [],
                "Status": "NO STABLE INDICATOR",
            }

            continue

        # Only one metric cannot confirm its whole group.
        if len(candidates) == 1:

            group_results[group_name] = {
                "Offset": candidates[0]["Offset"],
                "Metrics": candidates,
                "Status": "SINGLE-METRIC CANDIDATE",
            }

            continue

        offsets = [
            item["Offset"]
            for item in candidates
        ]

        offset_spread = max(offsets) - min(offsets)

        # Multiple metrics disagree.
        if offset_spread > GROUP_OFFSET_TOLERANCE:

            group_results[group_name] = {
                "Offset": None,
                "Metrics": candidates,
                "Status": "MIXED INDICATORS",
            }

            continue

        # Multiple metrics agree, but not all are stable.
        stable_count = sum(
            1
            for item in candidates
            if item["Classification"] == "STABLE"
        )

        group_offset = round(
            sum(offsets) / len(offsets),
            2
        )

        if stable_count >= 2:

            group_status = "MULTI-METRIC CONSISTENT"

        else:

            group_status = (
                "MULTI-METRIC OFFSET AGREEMENT - NOT STABLE"
            )

        group_results[group_name] = {
            "Offset": group_offset,
            "Metrics": candidates,
            "Status": group_status,
        }

    return group_results


# ============================================================
# CHECK WHETHER DIFFERENT GROUPS CONVERGE
# ============================================================

def evaluate_pair_convergence(group_results):

    available_groups = [
        (name, result)
        for name, result in group_results.items()
        if (
            result["Offset"] is not None
            and result["Status"] == "MULTI-METRIC CONSISTENT"
        )
    ]

    matching_groups = []

    for index in range(len(available_groups)):

        name_a, result_a = available_groups[index]

        for other_index in range(
            index + 1,
            len(available_groups)
        ):

            name_b, result_b = available_groups[other_index]

            difference = abs(
                result_a["Offset"] - result_b["Offset"]
            )

            if difference <= GROUP_OFFSET_TOLERANCE:

                matching_groups.append({

                    "Group A": name_a,
                    "Group B": name_b,
                    "Offset A": result_a["Offset"],
                    "Offset B": result_b["Offset"],
                    "Difference": difference,

                })

    if matching_groups:

        return (
            "CONVERGING MULTI-METRIC GROUPS",
            matching_groups
        )

    if len(available_groups) >= 2:

        return (
            "MULTI-METRIC GROUPS DISAGREE",
            []
        )

    return (
        "INCONCLUSIVE - INSUFFICIENT MULTI-METRIC GROUPS",
        []
    )


# ============================================================
# SAVE OFFSET COMPARISON RESULTS
# ============================================================

def save_offset_results(
    output_folder,
    pair_name,
    all_results
):

    output_path = (
        output_folder / f"{pair_name}_offset_scores.csv"
    )

    columns = [
        "Metric",
        "Offset Seconds",
        "Overlapping Intervals",
        "Pearson Correlation",
        "Status",
        "Neighbour Support",
        "Candidate Classification",
        "Best Candidate",
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"Saved: {output_path.name}")


# ============================================================
# CREATE TIME-SERIES CHART
# ============================================================

def create_pair_chart(
    output_folder,
    pair_name,
    data_a,
    data_b
):

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9)
    )

    for data, label in [
        (data_a, pair_name.split("_vs_")[0]),
        (data_b, pair_name.split("_vs_")[1]),
    ]:

        times = [
            row["Start Time Seconds"]
            for row in data
        ]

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

        axes[0].plot(
            times,
            activity,
            marker="o",
            label=label
        )

        axes[1].plot(
            times,
            brightness,
            marker="o",
            label=label
        )

    axes[0].set_title(
        "Reliability-Weighted Elevated Residual Observations"
    )

    axes[0].set_xlabel("Video Time (seconds)")
    axes[0].set_ylabel("Weighted observations")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_title(
        "Average Absolute Brightness Difference"
    )

    axes[1].set_xlabel("Video Time (seconds)")
    axes[1].set_ylabel("Brightness difference")
    axes[1].grid(True)
    axes[1].legend()

    figure.suptitle(
        f"TRUSTVAULT Cross-Camera Comparison: {pair_name}"
    )

    figure.tight_layout()

    output_path = (
        output_folder / f"{pair_name}_time_series.png"
    )

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    print(f"Saved: {output_path.name}")


# ============================================================
# CREATE OFFSET CORRELATION CHART
# ============================================================

def create_offset_chart(
    output_folder,
    pair_name,
    all_results
):

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    for metric in METRICS:

        metric_rows = [
            row
            for row in all_results
            if (
                row["Metric"] == metric
                and isinstance(
                    row["Pearson Correlation"],
                    (int, float)
                )
            )
        ]

        if not metric_rows:
            continue

        offsets = [
            row["Offset Seconds"]
            for row in metric_rows
        ]

        correlations = [
            row["Pearson Correlation"]
            for row in metric_rows
        ]

        axis.plot(
            offsets,
            correlations,
            marker="o",
            label=metric
        )

    axis.axhline(
        STRONG_CORRELATION_THRESHOLD,
        linestyle="--"
    )

    axis.axhline(
        -STRONG_CORRELATION_THRESHOLD,
        linestyle="--"
    )

    axis.axvline(
        0,
        linestyle=":"
    )

    axis.set_title(
        f"Offset Correlation Candidates: {pair_name}"
    )

    axis.set_xlabel("Offset (seconds)")
    axis.set_ylabel("Pearson correlation")
    axis.set_ylim(-1.05, 1.05)
    axis.grid(True)
    axis.legend(fontsize=8)

    figure.tight_layout()

    output_path = (
        output_folder
        / f"{pair_name}_offset_correlations.png"
    )

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    print(f"Saved: {output_path.name}")


# ============================================================
# WRITE HUMAN-READABLE SUMMARY
# ============================================================

def write_summary(
    output_folder,
    pair_summaries
):

    output_path = (
        output_folder / "comparison_summary.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TRUSTVAULT CROSS-CAMERA COMPARISON\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write(
            "CAMERA PAIRS ARE ANALYSED INDEPENDENTLY.\n"
        )

        file.write(
            "ABC_1 is compared only with ABC_2.\n"
        )

        file.write(
            "XYZ_1 is compared only with XYZ_2.\n\n"
        )

        file.write("OFFSET CONVENTION:\n")

        file.write(
            "Camera B time = Camera A time + offset.\n"
        )

        file.write(
            "A positive offset means Camera B is compared "
            "at a later timestamp than Camera A.\n\n"
        )

        file.write(
            "Minimum overlapping intervals: "
            f"{MINIMUM_OVERLAPPING_INTERVALS}\n"
        )

        file.write(
            "Stable correlation threshold: "
            f"{STRONG_CORRELATION_THRESHOLD}\n"
        )

        file.write(
            "Neighbour correlation threshold: "
            f"{NEIGHBOUR_CORRELATION_THRESHOLD}\n"
        )

        file.write(
            "Group offset tolerance: "
            f"{GROUP_OFFSET_TOLERANCE} seconds\n\n"
        )

        file.write(
            "Reliability weighting: HIGH = 1.0, "
            "MODERATE = 0.5, LOW = 0.0.\n"
        )

        file.write(
            "These are heuristic quality weights, "
            "not probabilities.\n\n"
        )

        file.write("GROUP EVALUATION RULES:\n")

        file.write(
            "- One usable metric is a single-metric candidate.\n"
        )

        file.write(
            "- Multiple metrics must agree within the group "
            "offset tolerance.\n"
        )

        file.write(
            "- A consistent group requires at least two "
            "stable metrics.\n"
        )

        file.write(
            "- Overall convergence requires at least two "
            "consistent groups.\n\n"
        )

        file.write("IMPORTANT LIMITATIONS:\n")

        file.write(
            "- Correlation does not prove a shared physical event.\n"
        )

        file.write(
            "- Correlation does not establish video authenticity.\n"
        )

        file.write(
            "- Different indicators may be statistically related.\n"
        )

        file.write(
            "- Regional measurements are averaged equally "
            "among qualified regions.\n"
        )

        file.write(
            "- Camera viewpoint, lighting, scene content and "
            "tracking quality can affect measurements.\n"
        )

        file.write(
            "- Pearson correlation on short, sequential time "
            "series is exploratory and may be affected by "
            "temporal autocorrelation.\n\n"
        )

        for pair_name, summary in pair_summaries.items():

            metric_results = summary["Metric Results"]
            group_results = summary["Group Results"]

            pair_status = summary["Pair Status"]
            convergence = summary["Convergence"]

            file.write("\n" + "=" * 60 + "\n")
            file.write(f"PAIR: {pair_name}\n")
            file.write("=" * 60 + "\n")

            file.write(
                f"\nOverall indicator assessment: {pair_status}\n"
            )

            for metric in METRICS:

                metric_rows = [
                    row
                    for row in metric_results
                    if row["Metric"] == metric
                ]

                best = find_best_positive_candidate(
                    metric_rows
                )

                file.write(f"\nMetric: {metric}\n")

                if best is None:

                    file.write(
                        "Result: No usable positive candidate.\n"
                    )

                else:

                    file.write(
                        f"Selected offset: "
                        f"{best['Offset Seconds']} seconds\n"
                    )

                    file.write(
                        f"Correlation: "
                        f"{best['Pearson Correlation']}\n"
                    )

                    file.write(
                        f"Overlapping intervals: "
                        f"{best['Overlapping Intervals']}\n"
                    )

                    file.write(
                        f"Classification: "
                        f"{best['Candidate Classification']}\n"
                    )

            file.write("\nINDICATOR GROUPS\n")

            for group_name, result in group_results.items():

                file.write(
                    f"\n{group_name}: {result['Status']}\n"
                )

                if result["Offset"] is not None:

                    file.write(
                        f"Group candidate offset: "
                        f"{result['Offset']} seconds\n"
                    )

                for candidate in result["Metrics"]:

                    file.write(
                        f"  - {candidate['Metric']}: "
                        f"offset {candidate['Offset']} sec, "
                        f"correlation {candidate['Correlation']}, "
                        f"overlap {candidate['Overlap']}, "
                        f"classification "
                        f"{candidate['Original Classification']}\n"
                    )

            file.write("\nGROUP CONVERGENCE\n")

            if convergence:

                for item in convergence:

                    file.write(
                        f"{item['Group A']} and "
                        f"{item['Group B']} have candidate "
                        f"offsets {item['Offset A']} and "
                        f"{item['Offset B']} seconds "
                        f"(difference: {item['Difference']} sec).\n"
                    )

            else:

                file.write(
                    "No pair of multi-metric consistent groups "
                    "converged within the selected tolerance.\n"
                )

            file.write(
                "\nInterpretation: These are temporal statistical "
                "indicators only. Independent validation is required.\n"
            )

    print(f"Saved: {output_path.name}")


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n========== TRUSTVAULT CROSS-CAMERA COMPARISON ==========\n"
    )

    print("Independent comparison pairs:")
    print("1. ABC_1 vs ABC_2")
    print("2. XYZ_1 vs XYZ_2")
    print("ABC and XYZ will never be compared with each other.\n")

    print(
        f"Minimum overlapping intervals: "
        f"{MINIMUM_OVERLAPPING_INTERVALS}"
    )

    print(
        f"Offset search: -{OFFSET_LIMIT_SECONDS} to "
        f"+{OFFSET_LIMIT_SECONDS} seconds"
    )

    print(
        f"Offset step: {OFFSET_STEP_SECONDS} seconds\n"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_folder = (
        BASE_DIR
        / f"cross_camera_comparison_{timestamp}"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "Loading and validating the four source datasets...\n"
    )

    aggregated_data = {}

    for camera_name, folder_name in DATASETS.items():

        rows = load_dataset(
            camera_name,
            folder_name
        )

        aggregated = aggregate_dataset(
            camera_name,
            rows
        )

        aggregated_data[camera_name] = aggregated

        save_time_series(
            output_folder,
            camera_name,
            aggregated
        )

    pair_summaries = {}

    for camera_a, camera_b in CAMERA_PAIRS:

        pair_name = f"{camera_a}_vs_{camera_b}"

        print(
            f"\n========== COMPARING {pair_name} ==========\n"
        )

        data_a = aggregated_data[camera_a]
        data_b = aggregated_data[camera_b]

        all_results = []

        for metric in METRICS:

            metric_results = compare_metric_at_offsets(
                data_a,
                data_b,
                metric
            )

            evaluate_offset_stability(
                metric_results
            )

            best = find_best_positive_candidate(
                metric_results
            )

            if best is None:

                print(
                    f"{metric}: NO USABLE CANDIDATE"
                )

            else:

                print(
                    f"{metric}: "
                    f"{best['Candidate Classification']} | "
                    f"correlation "
                    f"{best['Pearson Correlation']} | "
                    f"offset "
                    f"{best['Offset Seconds']} sec | "
                    f"overlap "
                    f"{best['Overlapping Intervals']}"
                )

                best["Best Candidate"] = "YES"

            all_results.extend(
                metric_results
            )

        group_results = evaluate_indicator_groups(
            all_results
        )

        pair_status, convergence = (
            evaluate_pair_convergence(
                group_results
            )
        )

        print(
            f"\nPAIR ASSESSMENT: {pair_status}"
        )

        for group_name, result in group_results.items():

            if result["Offset"] is None:

                print(
                    f"{group_name}: {result['Status']}"
                )

            else:

                print(
                    f"{group_name}: "
                    f"{result['Status']} | "
                    f"offset {result['Offset']} sec"
                )

        pair_summaries[pair_name] = {

            "Metric Results": all_results,
            "Group Results": group_results,
            "Pair Status": pair_status,
            "Convergence": convergence,

        }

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

    write_summary(
        output_folder,
        pair_summaries
    )

    print(
        "\n========== COMPARISON COMPLETED =========="
    )

    print(
        f"\nOutput folder:\n{output_folder}"
    )

    print("\nGenerated files:")

    print("- Four aggregated camera time-series CSV files")
    print("- ABC and XYZ offset-score CSV files")
    print("- ABC and XYZ time-series charts")
    print("- ABC and XYZ offset-correlation charts")
    print("- comparison_summary.txt")

    print(
        "\nRemember: correlation and group convergence "
        "cannot establish video authenticity or prove "
        "that both cameras captured the same physical event."
    )


if __name__ == "__main__":
    main()
