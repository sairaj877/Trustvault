"""Build the final two-pair Phase 4 report from saved comparison artifacts."""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
import uuid

from video_analysis.evidence_classifier import classify_pair


def _csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value):
    return "—" if value is None or value == "" else str(value)


def _pair_section(pair, activity_path, alignment_path, timestamp_path, aggregate_dir, all_dir):
    activity = _json(activity_path)
    alignment = _json(alignment_path)
    timestamps = json.loads(Path(timestamp_path).read_text(encoding="utf-8"))
    prior_embedded = {
        "ABC_1_vs_ABC_2": {"ABC_1.mp4": None, "ABC_2.mp4": "2026-12-15T05:23:27.000000Z"},
        "XYZ_1_vs_XYZ_2": {"XYZ_1.mp4": None, "XYZ_2.mp4": "2026-12-15T05:19:55.000000Z"},
    }[pair]
    aggregate = _csv(Path(aggregate_dir) / f"{pair}_offset_scores.csv")
    aggregate_a = _csv(Path(aggregate_dir) / f"{pair.split('_vs_')[0]}_aggregated.csv")
    aggregate_b = _csv(Path(aggregate_dir) / f"{pair.split('_vs_')[1]}_aggregated.csv")
    all_rows = _csv(Path(all_dir) / f"{pair}_region_pair_best_results.csv")
    if any(row.get("camera_a") != pair.split("_vs_")[0]
           or row.get("camera_b") != pair.split("_vs_")[1] for row in all_rows):
        raise ValueError(f"Cross-pair data found in {pair} saved results.")
    activity_best = activity.get("best_candidate") or {}
    sift = alignment.get("sift") or {}
    motion = alignment.get("motion") or {}
    aggregate_best = {}
    for metric in sorted({row.get("Metric", "") for row in aggregate}):
        metric_rows = [row for row in aggregate if row.get("Metric") == metric]
        selected = next((row for row in metric_rows if row.get("Best Candidate") == "YES"), None)
        if selected is None:
            usable = [row for row in metric_rows if _num(row.get("Pearson Correlation")) is not None]
            selected = max(usable, key=lambda row: _num(row.get("Pearson Correlation")), default=None)
        if selected is None:
            selected = {"Pearson Correlation": "", "Offset Seconds": "", "Overlapping Intervals": 0,
                        "Neighbour Support": "NOT AVAILABLE", "Candidate Classification": "NO USABLE CANDIDATE"}
        aggregate_best[metric] = selected
    metric_names = sorted({row.get("metric", "") for row in all_rows})
    represented = {(row.get("camera_a_region"), row.get("camera_b_region")) for row in all_rows}
    class_counts = Counter(row.get("classification", "UNKNOWN") for row in all_rows)
    stable_count = sum(row.get("classification") == "STRONG STABLE PATTERN" for row in all_rows)
    neighbors = sum(str(row.get("neighbour_support", "")).lower() == "true" for row in all_rows)
    offsets = [value for value in (_num(sift.get("offset_seconds")), _num(motion.get("offset_seconds"))) if value is not None]
    stable_groups = sum(row.get("Candidate Classification") == "STRONG STABLE PATTERN" for row in aggregate_best.values())
    reliability = {}
    for camera, rows in ((pair.split("_vs_")[0], aggregate_a), (pair.split("_vs_")[1], aggregate_b)):
        reliability[camera] = {key: sum(int(_num(row.get(key)) or 0) for row in rows)
                               for key in ("HIGH Regions", "MODERATE Regions", "LOW Regions")}
    evidence = {
        "activity_samples": activity_best.get("overlap_samples"),
        "activity_correlation": activity_best.get("correlation"),
        "motion_correlation": motion.get("correlation"),
        "sift_supporting_pairs": sift.get("supporting_pairs"),
        "sift_longest_sequence": sift.get("longest_sequence"),
        "sift_offset": sift.get("offset_seconds"), "motion_offset": motion.get("offset_seconds"),
        "aggregate_stable_groups": stable_groups,
        "aggregate_offsets": [_num(row.get("Offset Seconds")) for row in aggregate_best.values()],
        "aggregate_results": [
            {"offset": _num(row.get("Offset Seconds")),
             "correlation": _num(row.get("Pearson Correlation")),
             "overlap": _num(row.get("Overlapping Intervals")),
             "classification": row.get("Candidate Classification", "")}
            for row in aggregate_best.values()
        ],
        "aggregate_max_overlap": max((_num(row.get("Overlapping Intervals")) or 0 for row in aggregate_best.values()), default=0),
        "all_to_all_stable_pairs": stable_count,
        "all_to_all_neighbor_support": neighbors >= 4,
        "all_to_all_rows": [
            {"offset": _num(row.get("best_offset_seconds")),
             "correlation": _num(row.get("best_correlation")),
             "overlap": _num(row.get("overlapping_intervals")),
             "classification": row.get("classification", ""),
             "neighbour_support": row.get("neighbour_support", "")}
            for row in all_rows
        ],
        "motion_supporting_pairs": motion.get("supporting_pairs", 0),
        "regional_pair_count": len(represented), "region_count": 9 if len(represented) == 81 else 0,
        "timestamp_reliability": "VERIFIED" if any("VERIFIED" in str(item).upper() and "UNVERIFIED" not in str(item).upper() for item in (alignment.get("metadata") or [])) else "UNVERIFIED",
    }
    combined = classify_pair(evidence)
    lines = [f"## {pair.replace('_vs_', ' ↔ ')}", "",
             "### Metadata and Phase 3 timestamp alignment", "",
             f"- Phase 3 assessment: **{alignment.get('assessment', 'UNKNOWN')}**.",
             f"- Metadata extraction: {'; '.join(str(item.get('metadata_sources', {})) for item in alignment.get('metadata', [])) or 'not recorded'}.",
             f"- Recording timestamp reliability: {evidence['timestamp_reliability']}; recording start remains UNKNOWN.",
             "- Timestamp sources by file: " + "; ".join(
                 f"{item.get('filename')}: Phase 3 embedded={'present' if item.get('embedded') else 'none'}; previously supplied creation_time={prior_embedded.get(item.get('filename')) or 'none'}; recording_start={item.get('recording_start', {}).get('value') or 'UNKNOWN'} ({item.get('recording_start', {}).get('reliability', 'UNKNOWN')})"
                 for item in timestamps) + ".",
             "- Previously supplied creation_time metadata conflicts with the Phase 3 run’s unavailable FFprobe/empty embedded timestamp record; it may be export/processing metadata and is not treated as verified recording time.",
             "- Filesystem creation/modification timestamps are labeled unverified and are not treated as recording times. Phase 3 metadata used OpenCV because FFprobe was unavailable.",
             f"- SIFT candidate offset: {_fmt(sift.get('offset_seconds'))} s; supporting pairs={_fmt(sift.get('supporting_pairs'))}, longest sequence={_fmt(sift.get('longest_sequence'))}, median inliers={_fmt(sift.get('median_inliers'))}, median inlier ratio={_fmt(sift.get('median_inlier_ratio'))}.",
             f"- Motion candidate offset: {_fmt(motion.get('offset_seconds'))} s; correlation={_fmt(motion.get('correlation'))}; sequence samples={len(motion.get('sequence', []))}.",
             "- Phase 3 estimated offsets are visual candidates, not verified recording start times.", "",
             "### Activity comparison", "",
             f"- Candidate offset: {_fmt(activity_best.get('offset_seconds'))} s; correlation={_fmt(activity_best.get('correlation'))}; overlap={_fmt(activity_best.get('overlap_samples'))} samples / {_fmt(activity_best.get('overlap_seconds'))} s.",
             f"- Original classification: **{activity.get('assessment', 'UNKNOWN')}**. {activity.get('reason', '')}", "",
             "### Aggregate regional comparison", "",
             "| Metric | Correlation | Offset (s) | Overlap | Neighbor support | Original classification |",
             "|---|---:|---:|---:|---|---|"]
    for metric, row in aggregate_best.items():
        note = "not marked best" if row.get("Best Candidate") != "YES" else "selected"
        lines.append(f"| {metric} | {_fmt(row.get('Pearson Correlation'))} | {_fmt(row.get('Offset Seconds'))} | {_fmt(row.get('Overlapping Intervals'))} | {_fmt(row.get('Neighbour Support'))} | {_fmt(row.get('Candidate Classification'))} ({note}) |")
    lines += ["", "Reliability coverage totals across transition rows (counts can repeat the same region across transitions):", "",
              "| Dataset | HIGH region observations | MODERATE | LOW |", "|---|---:|---:|---:|"]
    for camera, counts in reliability.items():
        lines.append(f"| {camera} | {counts['HIGH Regions']} | {counts['MODERATE Regions']} | {counts['LOW Regions']} |")
    lines += ["", f"- Selected stable metric patterns: {stable_groups}. Aggregated CSV covers the saved transitions; see artifact `{aggregate_dir}`.",
              "", "### All-to-all regional comparison", "",
              f"- Region pairs represented: {len(represented)}/81; metrics per pair: {len(metric_names)}; saved result rows: {len(all_rows)}.",
              f"- Stable-pattern rows: {stable_count}; neighboring-offset support rows: {neighbors}.",
              "- Classification counts: " + "; ".join(f"{key}: {value}" for key, value in sorted(class_counts.items())) + ".",
              "- Correlations below are exploratory. The 81-pair search creates a multiple-comparison risk.", ""]
    for metric in metric_names:
        rows = [row for row in all_rows if row.get("metric") == metric]
        lines += [f"#### {metric}", "", "| Region A | Region B | Correlation | Offset (s) | Overlap | Neighbor support | Original classification |", "|---|---|---:|---:|---:|---|---|"]
        for row in sorted(rows, key=lambda r: (_num(r.get("best_correlation")) if _num(r.get("best_correlation")) is not None else -2), reverse=True):
            lines.append(f"| {row.get('camera_a_region')} | {row.get('camera_b_region')} | {_fmt(row.get('best_correlation'))} | {_fmt(row.get('best_offset_seconds'))} | {_fmt(row.get('overlapping_intervals'))} | {_fmt(row.get('neighbour_support'))} | {_fmt(row.get('classification'))} |")
        lines.append("")
    lines += ["### Combined conservative interpretation", "",
              f"**{combined['classification']}**", ""]
    lines.extend(f"- {reason}" for reason in combined["reasons"])
    lines += ["", "The classifier groups activity/motion as one family, feature sequence as one family, and all regional indicators as one family. It requires 20 activity samples, correlation ≥0.70, at least 5 SIFT supporting pairs with a sequence of 3, regional overlap ≥10 and ≥6 regions, and offset agreement within 4 seconds for positive support. Strong support additionally requires a verified timestamp anchor and at least 2 stable aggregate groups; moderate requires three families without that anchor; weak requires two families with offset agreement. Missing or conflicting evidence remains inconclusive. These are operational conservative thresholds, not statistical confidence levels.", ""]
    return lines, combined


def build_final_report(base=None):
    base = Path(base or Path(__file__).resolve().parent)
    results = base / "results"
    specs = {
        "ABC_1_vs_ABC_2": (
            results / "activity/ABC_1_vs_ABC_2/run_20261219_013605_685056_9e25e59e/activity_comparison.json",
            results / "phase3_20261219_run_01/ABC/phase3_alignment/alignment_report.json",
            results / "phase3_20261219_run_01/ABC/phase3_alignment/timestamp_sources.json",
            results / "aggregate_regional/ABC_1_vs_ABC_2/run_20261220_130043_364458_9641eb48",
            results / "all_to_all_regional/ABC_1_vs_ABC_2/run_20261220_130310_509675_48a2efa0"),
        "XYZ_1_vs_XYZ_2": (
            results / "activity/XYZ_1_vs_XYZ_2/run_20261220_131733_454040_78cd929a/activity_comparison.json",
            results / "phase3_20261219_run_01/XYZ/phase3_alignment/alignment_report.json",
            results / "phase3_20261219_run_01/XYZ/phase3_alignment/timestamp_sources.json",
            results / "aggregate_regional/XYZ_1_vs_XYZ_2/run_20261220_131739_928060_698620a9",
            results / "all_to_all_regional/XYZ_1_vs_XYZ_2/run_20261220_131745_335646_d360ea5a")}
    output_root = results / "final_phase4"
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}"
    output.mkdir()
    lines = ["# TRUSTVAULT Phase 4 final cross-camera comparison report", "",
             "This report consolidates prior saved ABC results and the completed XYZ runs. It does not rerun analyses.",
             "The two permitted camera pairs are evaluated separately; no ABC-to-XYZ comparison is performed.", ""]
    final = {}
    for pair, paths in specs.items():
        section, classification = _pair_section(pair, *paths)
        lines.extend(section)
        final[pair] = classification
    lines += ["## Cross-pair summary", "",
              "| Pair | Combined classification |", "|---|---|"]
    for pair, result in final.items():
        lines.append(f"| {pair.replace('_vs_', ' ↔ ')} | {result['classification']} |")
    lines += ["", "No pair is ranked by correlation. Visual comparison is separate from TRUSTVAULT cryptographic integrity verification. Neither correlation nor feature overlap establishes authenticity, identity, or that both recordings show the same real-world event.", ""]
    report = output / "phase4_final_comparison_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report, final


if __name__ == "__main__":
    path, classifications = build_final_report()
    print(path)
    for pair, result in classifications.items():
        print(pair, result["classification"])
