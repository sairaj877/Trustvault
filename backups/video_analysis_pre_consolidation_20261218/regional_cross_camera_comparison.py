
import csv
import math
from pathlib import Path
from datetime import datetime
from collections import defaultdict


# ============================================================
# TRUSTVAULT - REGIONAL CROSS-CAMERA COMPARISON
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CAMERA_DATA = {
    "ABC_1": BASE_DIR / "regional_sequence_results_20261216_185850_100439",
    "ABC_2": BASE_DIR / "regional_sequence_results_20261216_190122_680062",
    "XYZ_1": BASE_DIR / "regional_sequence_results_20261216_190205_969894",
    "XYZ_2": BASE_DIR / "regional_sequence_results_20261216_190346_639932",
}

CAMERA_PAIRS = [
    ("ABC_1", "ABC_2"),
    ("XYZ_1", "XYZ_2"),
]

EXPECTED_REGIONS = 9
MIN_OVERLAP = 10

OFFSET_MIN = -30
OFFSET_MAX = 30
OFFSET_STEP = 2

STRONG_CORRELATION = 0.70
NEIGHBOUR_CORRELATION = 0.50

RELIABILITY_WEIGHTS = {
    "HIGH": 1.0,
    "MODERATE": 0.5,
    "LOW": 0.0,
}

METRICS = {
    "Elevated Residual Observations": {
        "column": "elevated_residual_observations",
        "group": "ACTIVITY",
    },
    "Repeated Elevated Tracks": {
        "column": "repeated_elevated_tracks",
        "group": "ACTIVITY",
    },
    "Absolute Brightness Difference": {
        "column": "absolute_brightness_difference",
        "group": "LIGHTING",
    },
    "Signed Brightness Difference": {
        "column": "signed_brightness_difference",
        "group": "LIGHTING",
    },
    "Average Residual Pixels": {
        "column": "average_residual_pixels",
        "group": "TRACKING",
    },
    "RANSAC Inlier Ratio": {
        "column": "ransac_inlier_ratio",
        "group": "TRACKING",
    },
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_header(value):
    return "".join(
        character.lower()
        for character in value
        if character.isalnum()
    )


def parse_number(value, field_name, file_path):
    try:
        number = float(value)

        if not math.isfinite(number):
            raise ValueError

        return number

    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid numeric value for '{field_name}' "
            f"in {file_path}: {value}"
        )


def find_column(fieldnames, possible_names):
    normalized = {
        normalize_header(name): name
        for name in fieldnames
    }

    for candidate in possible_names:
        key = normalize_header(candidate)

        if key in normalized:
            return normalized[key]

    return None


def pearson_correlation(values_a, values_b, weights):
    if not (
        len(values_a) == len(values_b) == len(weights)
    ):
        raise ValueError(
            "Correlation input lists have different lengths."
        )

    total_weight = sum(weights)

    if total_weight <= 0:
        return None

    mean_a = sum(
        value * weight
        for value, weight in zip(values_a, weights)
    ) / total_weight

    mean_b = sum(
        value * weight
        for value, weight in zip(values_b, weights)
    ) / total_weight

    covariance = sum(
        weight * (a - mean_a) * (b - mean_b)
        for a, b, weight in zip(values_a, values_b, weights)
    )

    variance_a = sum(
        weight * (a - mean_a) ** 2
        for a, weight in zip(values_a, weights)
    )

    # FIXED: use values_b and weights together.
    variance_b = sum(
        weight * (b - mean_b) ** 2
        for b, weight in zip(values_b, weights)
    )

    denominator = math.sqrt(variance_a * variance_b)

    if denominator == 0:
        return None

    return covariance / denominator


# ============================================================
# LOAD REGIONAL DATA
# ============================================================

def load_camera_data(camera_name, folder):
    csv_files = list(folder.glob("regional_time_series.csv"))

    if len(csv_files) != 1:
        raise FileNotFoundError(
            f"Expected regional_time_series.csv for {camera_name} "
            f"inside: {folder}"
        )

    file_path = csv_files[0]

    print(f"\nLoading {camera_name}")
    print(f"File: {file_path}")

    regional_data = defaultdict(dict)

    with file_path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(
                f"CSV has no header: {file_path}"
            )

        columns = {
            "start": find_column(
                reader.fieldnames,
                ["Start Time Seconds"]
            ),
            "region": find_column(
                reader.fieldnames,
                ["Region"]
            ),
            "reliability": find_column(
                reader.fieldnames,
                ["Tracking Reliability", "Reliability"]
            ),
        }

        for metric_name, metric_info in METRICS.items():
            possible_names = [
                metric_info["column"],
                metric_name,
            ]

            columns[metric_info["column"]] = find_column(
                reader.fieldnames,
                possible_names
            )

        missing = [
            key for key, value in columns.items()
            if value is None
        ]

        if missing:
            raise ValueError(
                f"Missing required CSV columns in {file_path}: "
                f"{missing}"
            )

        row_count = 0

        for row in reader:
            row_count += 1

            start_time = parse_number(
                row[columns["start"]],
                "Start Time Seconds",
                file_path
            )

            start_time = round(start_time, 3)

            region = row[columns["region"]].strip()

            if not region:
                raise ValueError(
                    f"Empty region name in {file_path}"
                )

            reliability = row[
                columns["reliability"]
            ].strip().upper()

            if reliability not in RELIABILITY_WEIGHTS:
                raise ValueError(
                    f"Unknown reliability '{reliability}' "
                    f"in {file_path}"
                )

            record = {
                "reliability": reliability,
                "weight": RELIABILITY_WEIGHTS[reliability],
            }

            for metric_name, metric_info in METRICS.items():
                column_name = metric_info["column"]

                record[column_name] = parse_number(
                    row[columns[column_name]],
                    metric_name,
                    file_path
                )

            if start_time in regional_data[region]:
                raise ValueError(
                    f"Duplicate region/time row: "
                    f"{region}, {start_time} in {file_path}"
                )

            regional_data[region][start_time] = record

    regions = sorted(regional_data.keys())

    if len(regions) != EXPECTED_REGIONS:
        raise ValueError(
            f"{camera_name} has {len(regions)} regions; "
            f"expected {EXPECTED_REGIONS}."
        )

    print(f"Rows loaded: {row_count}")
    print(f"Regions loaded: {len(regions)}")

    for region in regions:
        print(
            f"  {region}: "
            f"{len(regional_data[region])} intervals"
        )

    return regional_data


# ============================================================
# REGION-TO-REGION OFFSET COMPARISON
# ============================================================

def compare_region_pair(
    data_a,
    data_b,
    region_a,
    region_b,
    metric_name,
    metric_column
):
    results = []

    times_a = sorted(data_a[region_a].keys())
    times_b = data_b[region_b]

    for offset in range(
        OFFSET_MIN,
        OFFSET_MAX + 1,
        OFFSET_STEP
    ):

        values_a = []
        values_b = []
        weights = []

        for time_a in times_a:
            expected_time_b = round(time_a + offset, 3)

            if expected_time_b not in times_b:
                continue

            record_a = data_a[region_a][time_a]
            record_b = times_b[expected_time_b]

            combined_weight = min(
                record_a["weight"],
                record_b["weight"]
            )

            if combined_weight <= 0:
                continue

            values_a.append(
                record_a[metric_column]
            )

            values_b.append(
                record_b[metric_column]
            )

            weights.append(combined_weight)

        overlap = len(values_a)

        correlation = None

        if overlap >= MIN_OVERLAP:
            correlation = pearson_correlation(
                values_a,
                values_b,
                weights
            )

        results.append({
            "camera_a_region": region_a,
            "camera_b_region": region_b,
            "metric": metric_name,
            "group": METRICS[metric_name]["group"],
            "offset": offset,
            "overlap": overlap,
            "correlation": correlation,
        })

    return results


# ============================================================
# CLASSIFY THE BEST OFFSET
# ============================================================


def classify_best_result(offset_results):
    usable = [
        result
        for result in offset_results
        if result["correlation"] is not None
    ]

    if not usable:
        return {
            "best_offset": "",
            "best_correlation": "",
            "overlap": 0,
            "classification": "INCONCLUSIVE - NO USABLE DATA",
            "neighbour_support": False,
        }

    best = max(
        usable,
        key=lambda item: (
            item["correlation"],
            item["overlap"]
        )
    )

    best_offset = best["offset"]
    best_correlation = best["correlation"]
    best_overlap = best["overlap"]

    left_support = any(
        item["offset"] == best_offset - OFFSET_STEP
        and item["correlation"] is not None
        and item["correlation"] >= NEIGHBOUR_CORRELATION
        for item in usable
    )

    right_support = any(
        item["offset"] == best_offset + OFFSET_STEP
        and item["correlation"] is not None
        and item["correlation"] >= NEIGHBOUR_CORRELATION
        for item in usable
    )

    neighbour_support = left_support and right_support

    if best_overlap < 15:
        classification = "INCONCLUSIVE - INSUFFICIENT OVERLAP"

    elif best_correlation < 0:
        classification = "NEGATIVE CORRELATION"

    elif best_correlation < 0.40:
        classification = "WEAK CORRELATION"

    elif best_correlation < STRONG_CORRELATION:
        classification = "MODERATE - NOT STRONG"

    elif neighbour_support:
        classification = "STRONG STABLE PATTERN"

    else:
        classification = "ISOLATED STRONG PEAK"

    return {
        "best_offset": best_offset,
        "best_correlation": best_correlation,
        "overlap": best_overlap,
        "classification": classification,
        "neighbour_support": neighbour_support,
    }


# ============================================================
# SAVE CSV OUTPUT
# ============================================================

def save_csv(file_path, rows, fieldnames):
    with file_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def format_correlation(value):
    if value == "":
        return ""

    return round(value, 4)


# ============================================================
# RUN ONE CAMERA PAIR
# ============================================================

def run_camera_pair(
    camera_a,
    camera_b,
    data_a,
    data_b,
    output_folder
):
    print("\n" + "=" * 65)
    print(f"REGIONAL COMPARISON: {camera_a} vs {camera_b}")
    print("=" * 65)

    regions_a = sorted(data_a.keys())
    regions_b = sorted(data_b.keys())

    all_offset_results = []
    best_results = []

    total_region_pairs = (
        len(regions_a) * len(regions_b)
    )

    pair_number = 0

    for region_a in regions_a:
        for region_b in regions_b:

            pair_number += 1

            print(
                f"\nRegion pair {pair_number}/{total_region_pairs}: "
                f"{region_a} vs {region_b}"
            )

            for metric_name, metric_info in METRICS.items():

                offset_results = compare_region_pair(
                    data_a,
                    data_b,
                    region_a,
                    region_b,
                    metric_name,
                    metric_info["column"]
                )

                all_offset_results.extend(offset_results)

                classification = classify_best_result(
                    offset_results
                )

                best_results.append({
                    "camera_a": camera_a,
                    "camera_b": camera_b,
                    "camera_a_region": region_a,
                    "camera_b_region": region_b,
                    "metric": metric_name,
                    "group": metric_info["group"],
                    "best_offset_seconds": classification[
                        "best_offset"
                    ],
                    "best_correlation": format_correlation(
                        classification["best_correlation"]
                    ),
                    "overlapping_intervals": classification[
                        "overlap"
                    ],
                    "neighbour_support": classification[
                        "neighbour_support"
                    ],
                    "classification": classification[
                        "classification"
                    ],
                })

    offset_file = (
        output_folder
        / f"{camera_a}_vs_{camera_b}_region_pair_offset_scores.csv"
    )

    best_file = (
        output_folder
        / f"{camera_a}_vs_{camera_b}_region_pair_best_results.csv"
    )

    save_csv(
        offset_file,
        all_offset_results,
        [
            "camera_a_region",
            "camera_b_region",
            "metric",
            "group",
            "offset",
            "overlap",
            "correlation",
        ]
    )

    save_csv(
        best_file,
        best_results,
        [
            "camera_a",
            "camera_b",
            "camera_a_region",
            "camera_b_region",
            "metric",
            "group",
            "best_offset_seconds",
            "best_correlation",
            "overlapping_intervals",
            "neighbour_support",
            "classification",
        ]
    )

    print("\nPAIR SUMMARY")
    print("-" * 65)

    for metric_name in METRICS:
        metric_rows = [
            row for row in best_results
            if row["metric"] == metric_name
        ]

        stable_count = sum(
            row["classification"] == "STRONG STABLE PATTERN"
            for row in metric_rows
        )

        isolated_count = sum(
            row["classification"] == "ISOLATED STRONG PEAK"
            for row in metric_rows
        )

        print(
            f"{metric_name}: "
            f"{stable_count} stable, "
            f"{isolated_count} isolated "
            f"out of {len(metric_rows)} region pairs"
        )

    print(f"\nSaved offset scores: {offset_file}")
    print(f"Saved best results: {best_file}")

    return best_results


# ============================================================
# SUMMARY REPORT
# ============================================================

def write_summary_report(output_folder, all_best_results):
    report_path = output_folder / "regional_comparison_summary.txt"

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as report:

        report.write(
            "TRUSTVAULT - REGIONAL CROSS-CAMERA COMPARISON\n"
        )

        report.write("=" * 65 + "\n\n")

        report.write("CAMERA PAIRS\n")
        report.write("- ABC_1 vs ABC_2\n")
        report.write("- XYZ_1 vs XYZ_2\n\n")

        report.write("COMPARISON SETTINGS\n")
        report.write("- Regions per camera: 9\n")
        report.write("- Region pairs per camera pair: 81\n")
        report.write(
            f"- Offset range: {OFFSET_MIN} to {OFFSET_MAX} seconds\n"
        )
        report.write(f"- Offset step: {OFFSET_STEP} seconds\n")
        report.write(f"- Minimum overlap: {MIN_OVERLAP}\n")
        report.write(
            f"- Strong correlation threshold: "
            f"{STRONG_CORRELATION}\n"
        )
        report.write(
            f"- Neighbour support threshold: "
            f"{NEIGHBOUR_CORRELATION}\n\n"
        )

        report.write("RELIABILITY WEIGHTS\n")

        for label, weight in RELIABILITY_WEIGHTS.items():
            report.write(f"- {label}: {weight}\n")

        report.write(
            "\nLOW reliability observations are excluded. "
            "MODERATE observations receive half weight.\n\n"
        )

        for camera_a, camera_b in CAMERA_PAIRS:

            pair_rows = [
                row for row in all_best_results
                if row["camera_a"] == camera_a
                and row["camera_b"] == camera_b
            ]

            report.write("\n")
            report.write("=" * 65 + "\n")
            report.write(
                f"{camera_a} vs {camera_b}\n"
            )
            report.write("=" * 65 + "\n")

            for metric_name in METRICS:

                metric_rows = [
                    row for row in pair_rows
                    if row["metric"] == metric_name
                ]

                stable = [
                    row for row in metric_rows
                    if row["classification"]
                    == "STRONG STABLE PATTERN"
                ]

                isolated = [
                    row for row in metric_rows
                    if row["classification"]
                    == "ISOLATED STRONG PEAK"
                ]

                moderate = [
                    row for row in metric_rows
                    if row["classification"]
                    == "MODERATE - NOT STRONG"
                ]

                report.write(f"\n{metric_name}\n")
                report.write(
                    f"- Stable region pairs: {len(stable)}\n"
                )
                report.write(
                    f"- Isolated strong peaks: {len(isolated)}\n"
                )
                report.write(
                    f"- Moderate region pairs: {len(moderate)}\n"
                )

                top_results = sorted(
                    metric_rows,
                    key=lambda row: (
                        row["best_correlation"]
                        if isinstance(
                            row["best_correlation"],
                            (int, float)
                        )
                        else -2
                    ),
                    reverse=True
                )[:5]

                report.write("- Top five region-pair results:\n")

                for row in top_results:
                    report.write(
                        "  "
                        f"{row['camera_a_region']} vs "
                        f"{row['camera_b_region']} | "
                        f"offset={row['best_offset_seconds']} | "
                        f"correlation={row['best_correlation']} | "
                        f"overlap={row['overlapping_intervals']} | "
                        f"{row['classification']}\n"
                    )

        report.write("\n\nIMPORTANT LIMITATIONS\n")
        report.write("-" * 65 + "\n")

        report.write(
            "1. Region labels are image-grid positions, not physical "
            "locations shared between cameras.\n"
        )

        report.write(
            "2. All-to-all region comparison avoids assuming that "
            "the same grid position represents the same physical area.\n"
        )

        report.write(
            "3. A high correlation does not prove that the cameras "
            "recorded the same physical event.\n"
        )

        report.write(
            "4. Testing many region pairs can produce accidental "
            "high correlations. Results must be treated as exploratory.\n"
        )

        report.write(
            "5. Camera viewpoint, scene content, lighting, feature "
            "availability, and tracking quality affect the measurements.\n"
        )

        report.write(
            "6. Activity, lighting, and tracking indicators are "
            "different measurements and must not be treated as equivalent.\n"
        )

        report.write(
            "7. Spatial registration or verified landmarks would be "
            "needed to establish correspondence between physical regions.\n"
        )

        report.write(
            "8. Visual comparison does not replace cryptographic "
            "integrity verification.\n"
        )

    print(f"\nSummary report saved: {report_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n========== TRUSTVAULT REGIONAL CROSS-CAMERA COMPARISON ==========")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_folder = (
        BASE_DIR
        / f"regional_cross_camera_results_{timestamp}"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    print(f"\nOutput folder: {output_folder}")

    loaded_data = {}

    for camera_name, folder in CAMERA_DATA.items():
        loaded_data[camera_name] = load_camera_data(
            camera_name,
            folder
        )

    all_best_results = []

    for camera_a, camera_b in CAMERA_PAIRS:

        pair_results = run_camera_pair(
            camera_a,
            camera_b,
            loaded_data[camera_a],
            loaded_data[camera_b],
            output_folder
        )

        all_best_results.extend(pair_results)

    write_summary_report(
        output_folder,
        all_best_results
    )

    print("\n" + "=" * 65)
    print("REGIONAL CROSS-CAMERA COMPARISON COMPLETED")
    print("=" * 65)

    print(f"\nResults folder:\n{output_folder}")

    print("\nGenerated files:")
    print("- Region-pair offset scores CSV")
    print("- Region-pair best results CSV")
    print("- Regional comparison summary TXT")

    print(
        "\nRemember: correlation is an exploratory indicator, "
        "not proof of a shared physical event."
    )


if __name__ == "__main__":
    main()
