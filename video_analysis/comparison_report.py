"""Consolidate previously saved cross-camera results without rerunning analyses."""

import csv
import json
from collections import Counter
from pathlib import Path

from video_analysis.comparison_safety import create_pair_run_dir

EXPECTED_REGIONS = {
    "Upper Left", "Upper Centre", "Upper Right",
    "Middle Left", "Middle Centre", "Middle Right",
    "Lower Left", "Lower Centre", "Lower Right",
}


def canonical_region_label(label):
    """Return the canonical label used by the active regional loaders."""
    label = str(label).strip()
    return "Middle Centre" if label == "Centre" else label


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build_all_to_all_matrix(best_rows, camera_a="ABC_1", camera_b="ABC_2"):
    """Group the six saved metric results into exactly 81 canonical region pairs."""
    matrix = {}
    for row in best_rows:
        if row.get("camera_a") != camera_a or row.get("camera_b") != camera_b:
            raise ValueError("Saved all-to-all rows contain a different camera pair.")
        region_a = canonical_region_label(row["camera_a_region"])
        region_b = canonical_region_label(row["camera_b_region"])
        key = (region_a, region_b)
        metric = row["metric"]
        if metric in matrix.setdefault(key, {}):
            raise ValueError("Duplicate region-pair metric result: {} / {} / {}".format(*key, metric))
        matrix[key][metric] = row
    if len(matrix) != 81:
        raise ValueError("Expected 81 region pairs, found {}.".format(len(matrix)))
    if ({region_a for region_a, _ in matrix} != EXPECTED_REGIONS
            or {region_b for _, region_b in matrix} != EXPECTED_REGIONS):
        raise ValueError("All-to-all results do not contain the canonical nine regions on each camera.")
    metrics = sorted({row["metric"] for row in best_rows})
    if len(metrics) != 6 or any(len(values) != 6 for values in matrix.values()):
        raise ValueError("Expected six metric results for each of the 81 region pairs.")
    return matrix, metrics


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_all_to_all_cell(row):
    correlation = _number(row.get("best_correlation"))
    offset = row.get("best_offset_seconds") or "—"
    overlap = row.get("overlapping_intervals") or "0"
    if correlation is None:
        return "— / n={} / {}".format(overlap, row.get("classification", "INCONCLUSIVE"))
    return "{:.4f} @ {}s / n={} / {}{}".format(
        correlation,
        offset,
        overlap,
        row.get("classification", "INCONCLUSIVE"),
        " (neighbor support)" if str(row.get("neighbour_support", "")).lower() == "true" else "",
    )


def create_abc_consolidated_report(activity_json, aggregate_dir, all_to_all_dir, abc1_csv, abc2_csv, output_root):
    """Create a new report folder from saved ABC artifacts and ABC regional CSVs."""
    activity_json = Path(activity_json)
    aggregate_dir = Path(aggregate_dir)
    all_to_all_dir = Path(all_to_all_dir)
    activity = json.loads(activity_json.read_text(encoding="utf-8"))
    aggregate_rows = read_csv(aggregate_dir / "ABC_1_vs_ABC_2_offset_scores.csv")
    best_rows = read_csv(all_to_all_dir / "ABC_1_vs_ABC_2_region_pair_best_results.csv")
    source_rows = {"ABC_1": read_csv(abc1_csv), "ABC_2": read_csv(abc2_csv)}
    matrix, metrics = build_all_to_all_matrix(best_rows)

    region_names = {
        camera: {canonical_region_label(row["Region"]) for row in rows}
        for camera, rows in source_rows.items()
    }
    expected_regions = EXPECTED_REGIONS
    if any(names != expected_regions for names in region_names.values()):
        raise ValueError("ABC source data does not contain the expected nine canonical regions.")

    reliability = {}
    for camera, rows in source_rows.items():
        reliability[camera] = Counter(row["Tracking Reliability"].strip().upper() for row in rows)
    aggregate_coverage = {
        camera: read_csv(aggregate_dir / f"{camera}_aggregated.csv")
        for camera in ("ABC_1", "ABC_2")
    }
    aggregate_metric_names = sorted({row["Metric"] for row in aggregate_rows})
    activity_best = activity.get("best_candidate") or {}

    output_dir = create_pair_run_dir(output_root, "ABC_1", "ABC_2")
    report_path = output_dir / "ABC_consolidated_comparison_report.md"
    lines = [
        "# TRUSTVAULT ABC consolidated comparison report", "",
        "## Scope", "",
        "- Camera pair: ABC_1 ↔ ABC_2 only.",
        "- This report consolidates saved artifacts; it does not rerun comparison algorithms.",
        f"- Activity artifact: `{activity_json}`",
        f"- Aggregate artifact folder: `{aggregate_dir}`",
        f"- All-to-all artifact folder: `{all_to_all_dir}`", "",
        "## Activity comparison", "",
        f"- Best offset candidate: {activity_best.get('offset_seconds', 'UNKNOWN')} seconds.",
        f"- Correlation: {activity_best.get('correlation', 'UNKNOWN')}.",
        f"- Overlap: {activity_best.get('overlap_samples', 0)} samples / {activity_best.get('overlap_seconds', 0)} seconds.",
        f"- Classification: {activity.get('assessment', 'UNKNOWN')}.",
        f"- Timing limitation: {activity.get('timestamp_reliability', 'No timestamp provenance found.')}",
        f"- Interpretation limitation: {activity.get('reason', 'No interpretation recorded.')}", "",
        "## Aggregate regional results", "",
        "| Metric | Selected correlation | Offset | Overlap | Neighbor support | Classification |",
        "|---|---:|---:|---:|---|---|",
    ]
    for metric in aggregate_metric_names:
        rows = [row for row in aggregate_rows if row["Metric"] == metric]
        selected = next((row for row in rows if row.get("Best Candidate") == "YES"), None)
        if selected is None:
            raw = max((row for row in rows if row.get("Pearson Correlation") not in (None, "")),
                      key=lambda row: float(row["Pearson Correlation"]), default=None)
            if raw is None:
                lines.append(f"| {metric} | — | — | 0 | — | NO USABLE CANDIDATE |")
            else:
                lines.append(f"| {metric} | {float(raw['Pearson Correlation']):.4f} (not selected) | {raw['Offset Seconds']} sec | {raw['Overlapping Intervals']} | {raw['Neighbour Support']} | {raw['Candidate Classification']} |")
        else:
            lines.append(f"| {metric} | {float(selected['Pearson Correlation']):.4f} | {selected['Offset Seconds']} sec | {selected['Overlapping Intervals']} | {selected['Neighbour Support']} | {selected['Candidate Classification']} |")
    lines += ["", "### Aggregate reliability and coverage", "",
              "| Dataset | Transitions | HIGH | MODERATE | LOW | Regions | Missing region entries |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for camera, rows in aggregate_coverage.items():
        missing = sorted({name for row in rows for name in (row.get("Missing Regions") or "").split("; ") if name})
        counts = reliability[camera]
        lines.append(f"| {camera} | {len(rows)} | {counts['HIGH']} | {counts['MODERATE']} | {counts['LOW']} | {len(region_names[camera])}/9 | {', '.join(missing) if missing else 'none'} |")

    class_counts = Counter(row["classification"] for row in best_rows)
    neighbor_count = sum(str(row.get("neighbour_support", "")).lower() == "true" for row in best_rows)
    lines += ["", "## All-to-all regional comparison", "",
              f"All {len(matrix)} of 81 region pairs have results for six metrics ({len(best_rows)} best-result rows).",
              "Each cell shows saved correlation, best offset, overlap, unchanged original classification, and neighbor support where present.", ""]
    lines.append("| Region pair (ABC_1 vs ABC_2) | " + " | ".join(metrics) + " |")
    lines.append("|---|" + "---|" * len(metrics))
    ordered_regions = sorted(expected_regions)
    for region_a in ordered_regions:
        for region_b in ordered_regions:
            values = matrix[(region_a, region_b)]
            lines.append("| {} vs {} | {} |".format(region_a, region_b,
                          " | ".join(_format_all_to_all_cell(values[metric]) for metric in metrics)))
    lines += ["", "### Classification counts", "", "| Classification | Results |", "|---|---:|"]
    for classification, count in sorted(class_counts.items()):
        lines.append(f"| {classification} | {count} |")
    lines += ["", f"Neighboring-offset support was true for {neighbor_count} metric-pair results. Stable-pattern classifications are counted above; high isolated correlations remain isolated under the saved rules.", "",
              "## Overall interpretation", "",
              "**INCONCLUSIVE.** Activity correlation, aggregate indicators, and region-pair correlations provide exploratory temporal/statistical indications only. A large all-to-all search can produce accidental high correlations; region-grid labels do not establish physical correspondence. The results do not prove authenticity, identity, or that the videos show the same event. Visual comparison is distinct from TRUSTVAULT cryptographic integrity verification.", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    results = base / "results"
    activity = results / "activity/ABC_1_vs_ABC_2/run_20261219_013605_685056_9e25e59e/activity_comparison.json"
    aggregate = results / "aggregate_regional/ABC_1_vs_ABC_2/run_20261220_130043_364458_9641eb48"
    all_to_all = results / "all_to_all_regional/ABC_1_vs_ABC_2/run_20261220_130310_509675_48a2efa0"
    abc1 = base / "regional_sequence_results_20261216_185850_100439/regional_time_series.csv"
    abc2 = base / "regional_sequence_results_20261216_190122_680062/regional_time_series.csv"
    print(create_abc_consolidated_report(activity, aggregate, all_to_all, abc1, abc2,
                                         results / "consolidated_abc"))
