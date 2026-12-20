"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from cross_camera_regional_comparison.py; symbols keep a source prefix. ---
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from video_analysis.comparison_safety import create_pair_run_dir, validate_camera_pair
cross_camera_regional_comparison__BASE_DIR = Path(__file__).resolve().parent
cross_camera_regional_comparison__DATASETS = {'ABC_1': 'regional_sequence_results_20261216_185850_100439', 'ABC_2': 'regional_sequence_results_20261216_190122_680062', 'XYZ_1': 'regional_sequence_results_20261216_190205_969894', 'XYZ_2': 'regional_sequence_results_20261216_190346_639932'}
cross_camera_regional_comparison__CAMERA_PAIRS = [('ABC_1', 'ABC_2'), ('XYZ_1', 'XYZ_2')]
cross_camera_regional_comparison__EXPECTED_ROWS = 180
cross_camera_regional_comparison__EXPECTED_REGIONS = 9
cross_camera_regional_comparison__EXPECTED_REGION_NAMES = ('Upper Left', 'Upper Centre', 'Upper Right', 'Middle Left', 'Middle Centre', 'Middle Right', 'Lower Left', 'Lower Centre', 'Lower Right')
cross_camera_regional_comparison__EXPECTED_TRANSITIONS = 20
cross_camera_regional_comparison__OFFSET_LIMIT_SECONDS = 30
cross_camera_regional_comparison__OFFSET_STEP_SECONDS = 2
cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS = 10
cross_camera_regional_comparison__MINIMUM_RELIABLE_REGIONS = 6
cross_camera_regional_comparison__STRONG_CORRELATION_THRESHOLD = 0.7
cross_camera_regional_comparison__ISOLATED_CORRELATION_THRESHOLD = 0.6
cross_camera_regional_comparison__NEIGHBOUR_CORRELATION_THRESHOLD = 0.5
cross_camera_regional_comparison__NEIGHBOUR_OFFSET_DISTANCE = 2
cross_camera_regional_comparison__GROUP_OFFSET_TOLERANCE = 4
cross_camera_regional_comparison__RELIABILITY_WEIGHTS = {'HIGH': 1.0, 'MODERATE': 0.5, 'LOW': 0.0}
cross_camera_regional_comparison__REQUIRED_COLUMNS = ['Transition', 'Start Time Seconds', 'End Time Seconds', 'Region', 'Track Observations', 'Unique Tracks', 'Inlier Observations', 'Elevated Residual Observations', 'Repeated Elevated Tracks', 'RANSAC Inlier Ratio', 'Average Residual Pixels', 'Absolute Brightness Difference', 'Signed Brightness Difference', 'Tracking Reliability']
cross_camera_regional_comparison__METRICS = ['Reliability Weighted Elevated Observations', 'Average Absolute Brightness Difference', 'Average Signed Brightness Difference', 'Average Residual Pixels', 'Average RANSAC Inlier Ratio']
cross_camera_regional_comparison__METRIC_GROUPS = {'Activity': ['Reliability Weighted Elevated Observations'], 'Lighting': ['Average Absolute Brightness Difference', 'Average Signed Brightness Difference'], 'Tracking': ['Average Residual Pixels', 'Average RANSAC Inlier Ratio']}

def normalize_region_label(label):
    """Map the source spelling Centre to the canonical Middle Centre label."""
    normalized = str(label).strip()
    return 'Middle Centre' if normalized == 'Centre' else normalized

def validate_region_labels(camera_name, labels):
    normalized = {normalize_region_label(label) for label in labels}
    unexpected = sorted(normalized - set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES))
    if unexpected:
        raise ValueError(f'{camera_name}: unrecognized region labels: {unexpected}')
    return normalized

def select_camera_pair(selection=None):
    """Select exactly one permitted pair; interactive/default selection is ABC."""
    if selection is None:
        selection = input('Select pair: 1) ABC_1 vs ABC_2 [default]  2) XYZ_1 vs XYZ_2: ').strip()
    if isinstance(selection, (tuple, list)) and len(selection) == 2:
        pair_name = validate_camera_pair(selection[0], selection[1])
    else:
        choice = str(selection).strip().upper()
        if choice in ('', '1', 'ABC', 'ABC_1_VS_ABC_2'):
            pair_name = validate_camera_pair('ABC_1', 'ABC_2')
        elif choice in ('2', 'XYZ', 'XYZ_1_VS_XYZ_2'):
            pair_name = validate_camera_pair('XYZ_1', 'XYZ_2')
        else:
            raise ValueError('Choose ABC_1 vs ABC_2 (default) or XYZ_1 vs XYZ_2.')
    return tuple(pair_name.split('_vs_'))

def cross_camera_regional_comparison__safe_float(value, column_name):
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number
    except (TypeError, ValueError):
        raise ValueError(f"Invalid numeric value in column '{column_name}': {value}")

def cross_camera_regional_comparison__optional_float(value, column_name):
    if value is None or str(value).strip().lower() in ('', 'na', 'n/a', 'null', 'none'):
        return None
    return cross_camera_regional_comparison__safe_float(value, column_name)

def cross_camera_regional_comparison__pearson_correlation(values_a, values_b):
    if len(values_a) != len(values_b):
        return None
    if len(values_a) < cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS:
        return None
    mean_a = sum(values_a) / len(values_a)
    mean_b = sum(values_b) / len(values_b)
    differences_a = [value - mean_a for value in values_a]
    differences_b = [value - mean_b for value in values_b]
    variance_a = sum((value ** 2 for value in differences_a))
    variance_b = sum((value ** 2 for value in differences_b))
    if variance_a == 0 or variance_b == 0:
        return None
    covariance = sum((a * b for a, b in zip(differences_a, differences_b)))
    return covariance / math.sqrt(variance_a * variance_b)

def cross_camera_regional_comparison__z_score(values):
    if not values:
        return []
    mean_value = sum(values) / len(values)
    variance = sum(((value - mean_value) ** 2 for value in values)) / len(values)
    standard_deviation = math.sqrt(variance)
    if standard_deviation == 0:
        return [0.0 for _ in values]
    return [(value - mean_value) / standard_deviation for value in values]

def cross_camera_regional_comparison__load_dataset(camera_name, folder_name):
    csv_path = cross_camera_regional_comparison__BASE_DIR / folder_name / 'regional_time_series.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f'CSV file not found for {camera_name}:\n{csv_path}')
    with open(csv_path, 'r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f'CSV has no header: {csv_path}')
        structural_columns = ['Transition', 'Start Time Seconds', 'End Time Seconds', 'Region', 'Tracking Reliability']
        missing_columns = [column for column in structural_columns if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f'{camera_name} is missing columns: {missing_columns}')
        absent_metrics = [column for column in cross_camera_regional_comparison__REQUIRED_COLUMNS if column not in structural_columns and column not in reader.fieldnames]
        if absent_metrics:
            print(f'{camera_name}: unavailable metric columns will be reported as missing: {", ".join(absent_metrics)}')
        rows = list(reader)
    for row in rows:
        row['Region'] = normalize_region_label(row['Region'])
    regions = validate_region_labels(camera_name, (row['Region'] for row in rows))
    transitions = {row['Transition'] for row in rows}
    missing_regions = sorted(set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES) - regions)
    if not rows:
        raise ValueError(f'{camera_name}: CSV contains no regional observations.')
    print(f'{camera_name}: CSV loaded ({len(rows)} rows, {len(regions)}/9 regions, {len(transitions)} transitions)')
    if missing_regions:
        print(f'{camera_name}: missing regions: {", ".join(missing_regions)}')
    if len(rows) != cross_camera_regional_comparison__EXPECTED_ROWS or len(transitions) != cross_camera_regional_comparison__EXPECTED_TRANSITIONS:
        print(f'{camera_name}: incomplete coverage (expected up to {cross_camera_regional_comparison__EXPECTED_ROWS} rows / {cross_camera_regional_comparison__EXPECTED_TRANSITIONS} transitions).')
    return rows

def cross_camera_regional_comparison__aggregate_dataset(camera_name, rows):
    grouped = {}
    for row in rows:
        transition = int(row['Transition'])
        grouped.setdefault(transition, []).append(row)
    aggregated = []
    for transition in sorted(grouped):
        transition_rows = grouped[transition]
        region_names = [normalize_region_label(row['Region']) for row in transition_rows]
        validate_region_labels(f'{camera_name}, transition {transition}', region_names)
        if len(region_names) != len(set(region_names)):
            raise ValueError(f'{camera_name}, transition {transition}: duplicate region rows found.')
        missing_regions = sorted(set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES) - set(region_names))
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
            reliability = row['Tracking Reliability'].strip().upper()
            if reliability not in cross_camera_regional_comparison__RELIABILITY_WEIGHTS:
                raise ValueError(f'{camera_name}, transition {transition}, unknown reliability value: {reliability}')
            elevated = cross_camera_regional_comparison__optional_float(row.get('Elevated Residual Observations'), 'Elevated Residual Observations')
            if elevated is not None:
                raw_elevated_total += elevated
            start_times.append(cross_camera_regional_comparison__safe_float(row['Start Time Seconds'], 'Start Time Seconds'))
            end_times.append(cross_camera_regional_comparison__safe_float(row['End Time Seconds'], 'End Time Seconds'))
            if reliability == 'HIGH':
                high_regions += 1
            elif reliability == 'MODERATE':
                moderate_regions += 1
            else:
                low_regions += 1
            weight = cross_camera_regional_comparison__RELIABILITY_WEIGHTS[reliability]
            if weight > 0:
                if elevated is not None:
                    qualified_elevated_total += elevated
                    weighted_elevated_total += elevated * weight
                for column, target in (
                    ('Absolute Brightness Difference', qualified_brightness_abs),
                    ('Signed Brightness Difference', qualified_brightness_signed),
                    ('Average Residual Pixels', qualified_residuals),
                    ('RANSAC Inlier Ratio', qualified_inlier_ratios),
                ):
                    value = cross_camera_regional_comparison__optional_float(row.get(column), column)
                    if value is not None:
                        target.append(value)
        reliable_regions = high_regions + moderate_regions
        if len(set((round(v, 3) for v in start_times))) != 1:
            raise ValueError(f'{camera_name}, transition {transition}: inconsistent start times across regions.')
        if len(set((round(v, 3) for v in end_times))) != 1:
            raise ValueError(f'{camera_name}, transition {transition}: inconsistent end times across regions.')
        average_brightness_abs = sum(qualified_brightness_abs) / len(qualified_brightness_abs) if qualified_brightness_abs else None
        average_brightness_signed = sum(qualified_brightness_signed) / len(qualified_brightness_signed) if qualified_brightness_signed else None
        average_residual = sum(qualified_residuals) / len(qualified_residuals) if qualified_residuals else None
        average_inlier_ratio = sum(qualified_inlier_ratios) / len(qualified_inlier_ratios) if qualified_inlier_ratios else None
        aggregated.append({'Camera': camera_name, 'Transition': transition, 'Start Time Seconds': start_times[0], 'End Time Seconds': end_times[0], 'Raw Elevated Observations': raw_elevated_total, 'Qualified Elevated Observations': qualified_elevated_total, 'Reliability Weighted Elevated Observations': weighted_elevated_total, 'Average Absolute Brightness Difference': average_brightness_abs, 'Average Signed Brightness Difference': average_brightness_signed, 'Average Residual Pixels': average_residual, 'Average RANSAC Inlier Ratio': average_inlier_ratio, 'HIGH Regions': high_regions, 'MODERATE Regions': moderate_regions, 'LOW Regions': low_regions, 'Reliable Regions': reliable_regions, 'Available Regions': len(region_names), 'Missing Regions': '; '.join(missing_regions), 'Tracking Support Ratio': reliable_regions / cross_camera_regional_comparison__EXPECTED_REGIONS})
    return aggregated

def cross_camera_regional_comparison__save_time_series(output_folder, camera_name, data):
    output_path = output_folder / f'{camera_name}_aggregated.csv'
    columns = list(data[0].keys()) if data else ['Camera', 'Transition', 'Start Time Seconds', 'End Time Seconds', 'Raw Elevated Observations', 'Qualified Elevated Observations', 'Reliability Weighted Elevated Observations', 'Average Absolute Brightness Difference', 'Average Signed Brightness Difference', 'Average Residual Pixels', 'Average RANSAC Inlier Ratio', 'HIGH Regions', 'MODERATE Regions', 'LOW Regions', 'Reliable Regions', 'Available Regions', 'Missing Regions', 'Tracking Support Ratio']
    with open(output_path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data)
    print(f'Saved: {output_path.name}')

def cross_camera_regional_comparison__compare_metric_at_offsets(data_a, data_b, metric_name):
    lookup_b = {round(row['Start Time Seconds'], 3): row for row in data_b}
    results = []
    offset = -cross_camera_regional_comparison__OFFSET_LIMIT_SECONDS
    while offset <= cross_camera_regional_comparison__OFFSET_LIMIT_SECONDS:
        values_a = []
        values_b = []
        for row_a in data_a:
            if row_a['Reliable Regions'] < cross_camera_regional_comparison__MINIMUM_RELIABLE_REGIONS:
                continue
            target_time = round(row_a['Start Time Seconds'] + offset, 3)
            row_b = lookup_b.get(target_time)
            if row_b is None:
                continue
            if row_b['Reliable Regions'] < cross_camera_regional_comparison__MINIMUM_RELIABLE_REGIONS:
                continue
            value_a = row_a[metric_name]
            value_b = row_b[metric_name]
            if value_a is None or value_b is None:
                continue
            values_a.append(float(value_a))
            values_b.append(float(value_b))
        correlation = cross_camera_regional_comparison__pearson_correlation(values_a, values_b)
        if correlation is None:
            status = 'INSUFFICIENT DATA OR VARIATION'
        elif correlation >= cross_camera_regional_comparison__ISOLATED_CORRELATION_THRESHOLD:
            status = 'POSITIVE CORRELATION CANDIDATE'
        elif correlation <= -cross_camera_regional_comparison__ISOLATED_CORRELATION_THRESHOLD:
            status = 'NEGATIVE CORRELATION CANDIDATE'
        else:
            status = 'NO STRONG LINEAR CORRELATION'
        results.append({'Metric': metric_name, 'Offset Seconds': offset, 'Overlapping Intervals': len(values_a), 'Pearson Correlation': '' if correlation is None else round(correlation, 4), 'Status': status, 'Neighbour Support': 'NOT EVALUATED', 'Candidate Classification': 'NOT EVALUATED', 'Best Candidate': 'NO'})
        offset += cross_camera_regional_comparison__OFFSET_STEP_SECONDS
    return results

def cross_camera_regional_comparison__evaluate_offset_stability(results):
    lookup = {row['Offset Seconds']: row for row in results}
    for row in results:
        correlation = row['Pearson Correlation']
        overlap = row['Overlapping Intervals']
        if not isinstance(correlation, (int, float)) or overlap < cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS:
            row['Neighbour Support'] = 'UNAVAILABLE'
            row['Candidate Classification'] = 'INSUFFICIENT OVERLAP'
            continue
        if correlation < cross_camera_regional_comparison__STRONG_CORRELATION_THRESHOLD:
            if correlation >= cross_camera_regional_comparison__ISOLATED_CORRELATION_THRESHOLD:
                row['Candidate Classification'] = 'ISOLATED CANDIDATE'
            else:
                row['Candidate Classification'] = 'NO STRONG CANDIDATE'
            row['Neighbour Support'] = 'NOT SUPPORTED'
            continue
        supported_neighbour = False
        for distance in [-cross_camera_regional_comparison__NEIGHBOUR_OFFSET_DISTANCE, cross_camera_regional_comparison__NEIGHBOUR_OFFSET_DISTANCE]:
            neighbour_offset = row['Offset Seconds'] + distance
            neighbour = lookup.get(neighbour_offset)
            if neighbour is None:
                continue
            neighbour_corr = neighbour['Pearson Correlation']
            neighbour_overlap = neighbour['Overlapping Intervals']
            if isinstance(neighbour_corr, (int, float)) and neighbour_overlap >= cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS and (neighbour_corr >= cross_camera_regional_comparison__NEIGHBOUR_CORRELATION_THRESHOLD):
                supported_neighbour = True
                break
        if supported_neighbour:
            row['Neighbour Support'] = 'SUPPORTED'
            row['Candidate Classification'] = 'STRONG STABLE PATTERN'
        else:
            row['Neighbour Support'] = 'NOT SUPPORTED'
            row['Candidate Classification'] = 'ISOLATED STRONG PEAK'

def cross_camera_regional_comparison__find_best_positive_candidate(results):
    stable_results = [row for row in results if row['Candidate Classification'] == 'STRONG STABLE PATTERN']
    if stable_results:
        return max(stable_results, key=lambda row: (row['Pearson Correlation'], row['Overlapping Intervals']))
    isolated_results = [row for row in results if row['Candidate Classification'] in ['ISOLATED CANDIDATE', 'ISOLATED STRONG PEAK']]
    if isolated_results:
        return max(isolated_results, key=lambda row: (row['Pearson Correlation'], row['Overlapping Intervals']))
    return None

def cross_camera_regional_comparison__evaluate_indicator_groups(metric_results):
    group_results = {}
    usable_classifications = ['STRONG STABLE PATTERN', 'ISOLATED STRONG PEAK', 'ISOLATED CANDIDATE']
    for group_name, group_metrics in cross_camera_regional_comparison__METRIC_GROUPS.items():
        candidates = []
        for metric in group_metrics:
            metric_rows = [row for row in metric_results if row['Metric'] == metric]
            best = cross_camera_regional_comparison__find_best_positive_candidate(metric_rows)
            if best is None:
                continue
            classification = best['Candidate Classification']
            if classification not in usable_classifications:
                continue
            candidates.append({'Metric': metric, 'Offset': best['Offset Seconds'], 'Correlation': best['Pearson Correlation'], 'Overlap': best['Overlapping Intervals'], 'Classification': 'STABLE' if classification == 'STRONG STABLE PATTERN' else 'ISOLATED', 'Original Classification': classification})
        if not candidates:
            group_results[group_name] = {'Offset': None, 'Metrics': [], 'Status': 'NO STABLE INDICATOR'}
            continue
        if len(candidates) == 1:
            group_results[group_name] = {'Offset': candidates[0]['Offset'], 'Metrics': candidates, 'Status': 'SINGLE-METRIC CANDIDATE'}
            continue
        offsets = [item['Offset'] for item in candidates]
        offset_spread = max(offsets) - min(offsets)
        if offset_spread > cross_camera_regional_comparison__GROUP_OFFSET_TOLERANCE:
            group_results[group_name] = {'Offset': None, 'Metrics': candidates, 'Status': 'MIXED INDICATORS'}
            continue
        stable_count = sum((1 for item in candidates if item['Classification'] == 'STABLE'))
        group_offset = round(sum(offsets) / len(offsets), 2)
        if stable_count >= 2:
            group_status = 'MULTI-METRIC CONSISTENT'
        else:
            group_status = 'MULTI-METRIC OFFSET AGREEMENT - NOT STABLE'
        group_results[group_name] = {'Offset': group_offset, 'Metrics': candidates, 'Status': group_status}
    return group_results

def cross_camera_regional_comparison__evaluate_pair_convergence(group_results):
    available_groups = [(name, result) for name, result in group_results.items() if result['Offset'] is not None and result['Status'] == 'MULTI-METRIC CONSISTENT']
    matching_groups = []
    for index in range(len(available_groups)):
        name_a, result_a = available_groups[index]
        for other_index in range(index + 1, len(available_groups)):
            name_b, result_b = available_groups[other_index]
            difference = abs(result_a['Offset'] - result_b['Offset'])
            if difference <= cross_camera_regional_comparison__GROUP_OFFSET_TOLERANCE:
                matching_groups.append({'Group A': name_a, 'Group B': name_b, 'Offset A': result_a['Offset'], 'Offset B': result_b['Offset'], 'Difference': difference})
    if matching_groups:
        return ('CONVERGING MULTI-METRIC GROUPS', matching_groups)
    if len(available_groups) >= 2:
        return ('MULTI-METRIC GROUPS DISAGREE', [])
    return ('INCONCLUSIVE - INSUFFICIENT MULTI-METRIC GROUPS', [])

def cross_camera_regional_comparison__save_offset_results(output_folder, pair_name, all_results):
    output_path = output_folder / f'{pair_name}_offset_scores.csv'
    columns = ['Metric', 'Offset Seconds', 'Overlapping Intervals', 'Pearson Correlation', 'Status', 'Neighbour Support', 'Candidate Classification', 'Best Candidate']
    with open(output_path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_results)
    print(f'Saved: {output_path.name}')

def cross_camera_regional_comparison__create_pair_chart(output_folder, pair_name, data_a, data_b):
    figure, axes = plt.subplots(2, 1, figsize=(12, 9))
    for data, label in [(data_a, pair_name.split('_vs_')[0]), (data_b, pair_name.split('_vs_')[1])]:
        times = [row['Start Time Seconds'] for row in data]
        activity = [row['Reliability Weighted Elevated Observations'] for row in data]
        brightness = [row['Average Absolute Brightness Difference'] if row['Average Absolute Brightness Difference'] is not None else float('nan') for row in data]
        axes[0].plot(times, activity, marker='o', label=label)
        axes[1].plot(times, brightness, marker='o', label=label)
    axes[0].set_title('Reliability-Weighted Elevated Residual Observations')
    axes[0].set_xlabel('Video Time (seconds)')
    axes[0].set_ylabel('Weighted observations')
    axes[0].grid(True)
    axes[0].legend()
    axes[1].set_title('Average Absolute Brightness Difference')
    axes[1].set_xlabel('Video Time (seconds)')
    axes[1].set_ylabel('Brightness difference')
    axes[1].grid(True)
    axes[1].legend()
    figure.suptitle(f'TRUSTVAULT Cross-Camera Comparison: {pair_name}')
    figure.tight_layout()
    output_path = output_folder / f'{pair_name}_time_series.png'
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f'Saved: {output_path.name}')

def cross_camera_regional_comparison__create_offset_chart(output_folder, pair_name, all_results):
    figure, axis = plt.subplots(figsize=(12, 6))
    for metric in cross_camera_regional_comparison__METRICS:
        metric_rows = [row for row in all_results if row['Metric'] == metric and isinstance(row['Pearson Correlation'], (int, float))]
        if not metric_rows:
            continue
        offsets = [row['Offset Seconds'] for row in metric_rows]
        correlations = [row['Pearson Correlation'] for row in metric_rows]
        axis.plot(offsets, correlations, marker='o', label=metric)
    axis.axhline(cross_camera_regional_comparison__STRONG_CORRELATION_THRESHOLD, linestyle='--')
    axis.axhline(-cross_camera_regional_comparison__STRONG_CORRELATION_THRESHOLD, linestyle='--')
    axis.axvline(0, linestyle=':')
    axis.set_title(f'Offset Correlation Candidates: {pair_name}')
    axis.set_xlabel('Offset (seconds)')
    axis.set_ylabel('Pearson correlation')
    axis.set_ylim(-1.05, 1.05)
    axis.grid(True)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output_path = output_folder / f'{pair_name}_offset_correlations.png'
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f'Saved: {output_path.name}')

def cross_camera_regional_comparison__write_summary(output_folder, pair_summaries):
    output_path = output_folder / 'comparison_summary.txt'
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write('TRUSTVAULT CROSS-CAMERA COMPARISON\n')
        file.write('=' * 60 + '\n\n')
        file.write('CAMERA PAIRS ARE ANALYSED INDEPENDENTLY.\n')
        file.write('ABC_1 is compared only with ABC_2.\n')
        file.write('XYZ_1 is compared only with XYZ_2.\n\n')
        file.write('OFFSET CONVENTION:\n')
        file.write('Camera B time = Camera A time + offset.\n')
        file.write('A positive offset means Camera B is compared at a later timestamp than Camera A.\n\n')
        file.write(f'Minimum overlapping intervals: {cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS}\n')
        file.write(f'Stable correlation threshold: {cross_camera_regional_comparison__STRONG_CORRELATION_THRESHOLD}\n')
        file.write(f'Neighbour correlation threshold: {cross_camera_regional_comparison__NEIGHBOUR_CORRELATION_THRESHOLD}\n')
        file.write(f'Group offset tolerance: {cross_camera_regional_comparison__GROUP_OFFSET_TOLERANCE} seconds\n\n')
        file.write('Reliability weighting: HIGH = 1.0, MODERATE = 0.5, LOW = 0.0.\n')
        file.write('These are heuristic quality weights, not probabilities.\n\n')
        file.write('GROUP EVALUATION RULES:\n')
        file.write('- One usable metric is a single-metric candidate.\n')
        file.write('- Multiple metrics must agree within the group offset tolerance.\n')
        file.write('- A consistent group requires at least two stable metrics.\n')
        file.write('- Overall convergence requires at least two consistent groups.\n\n')
        file.write('IMPORTANT LIMITATIONS:\n')
        file.write('- Correlation does not prove a shared physical event.\n')
        file.write('- Correlation does not establish video authenticity.\n')
        file.write('- Different indicators may be statistically related.\n')
        file.write('- Regional measurements are averaged equally among qualified regions.\n')
        file.write('- Camera viewpoint, lighting, scene content and tracking quality can affect measurements.\n')
        file.write('- Pearson correlation on short, sequential time series is exploratory and may be affected by temporal autocorrelation.\n\n')
        for pair_name, summary in pair_summaries.items():
            metric_results = summary['Metric Results']
            group_results = summary['Group Results']
            pair_status = summary['Pair Status']
            convergence = summary['Convergence']
            file.write('\n' + '=' * 60 + '\n')
            file.write(f'PAIR: {pair_name}\n')
            file.write('=' * 60 + '\n')
            file.write(f'\nOverall indicator assessment: {pair_status}\n')
            for camera_name, coverage_rows in summary.get('Coverage', {}).items():
                missing = sorted({region for row in coverage_rows for region in row.get('Missing Regions', '').split('; ') if region})
                file.write(f'{camera_name}: {len(missing)} distinct missing regions across available transitions; transitions present: {len(coverage_rows)}.\n')
                if missing:
                    file.write('Missing regions: ' + ', '.join(missing) + '\n')
            for metric in cross_camera_regional_comparison__METRICS:
                metric_rows = [row for row in metric_results if row['Metric'] == metric]
                best = cross_camera_regional_comparison__find_best_positive_candidate(metric_rows)
                file.write(f'\nMetric: {metric}\n')
                if best is None:
                    file.write('Result: No usable positive candidate.\n')
                else:
                    file.write(f"Selected offset: {best['Offset Seconds']} seconds\n")
                    file.write(f"Correlation: {best['Pearson Correlation']}\n")
                    file.write(f"Overlapping intervals: {best['Overlapping Intervals']}\n")
                    file.write(f"Classification: {best['Candidate Classification']}\n")
            file.write('\nINDICATOR GROUPS\n')
            for group_name, result in group_results.items():
                file.write(f"\n{group_name}: {result['Status']}\n")
                if result['Offset'] is not None:
                    file.write(f"Group candidate offset: {result['Offset']} seconds\n")
                for candidate in result['Metrics']:
                    file.write(f"  - {candidate['Metric']}: offset {candidate['Offset']} sec, correlation {candidate['Correlation']}, overlap {candidate['Overlap']}, classification {candidate['Original Classification']}\n")
            file.write('\nGROUP CONVERGENCE\n')
            if convergence:
                for item in convergence:
                    file.write(f"{item['Group A']} and {item['Group B']} have candidate offsets {item['Offset A']} and {item['Offset B']} seconds (difference: {item['Difference']} sec).\n")
            else:
                file.write('No pair of multi-metric consistent groups converged within the selected tolerance.\n')
            file.write('\nInterpretation: These are temporal statistical indicators only. Independent validation is required.\n')
    print(f'Saved: {output_path.name}')

def cross_camera_regional_comparison__main(camera_pair=None):
    print('\n========== TRUSTVAULT CROSS-CAMERA COMPARISON ==========\n')
    try:
        selected_pair = select_camera_pair(camera_pair)
    except ValueError as error:
        print('ERROR:', error)
        return
    print(f'Selected pair only: {selected_pair[0]} vs {selected_pair[1]}\n')
    print(f'Minimum overlapping intervals: {cross_camera_regional_comparison__MINIMUM_OVERLAPPING_INTERVALS}')
    print(f'Offset search: -{cross_camera_regional_comparison__OFFSET_LIMIT_SECONDS} to +{cross_camera_regional_comparison__OFFSET_LIMIT_SECONDS} seconds')
    print(f'Offset step: {cross_camera_regional_comparison__OFFSET_STEP_SECONDS} seconds\n')
    print('Loading regional input datasets (read-only)...\n')
    aggregated_data = {}
    for camera_name in selected_pair:
        folder_name = cross_camera_regional_comparison__DATASETS[camera_name]
        rows = cross_camera_regional_comparison__load_dataset(camera_name, folder_name)
        aggregated = cross_camera_regional_comparison__aggregate_dataset(camera_name, rows)
        aggregated_data[camera_name] = aggregated
    output_folders = {}
    pair_summaries = {}
    for camera_a, camera_b in (selected_pair,):
        pair_name = validate_camera_pair(camera_a, camera_b)
        output_folder = create_pair_run_dir(cross_camera_regional_comparison__BASE_DIR / 'results' / 'aggregate_regional', camera_a, camera_b)
        output_folders[pair_name] = output_folder
        cross_camera_regional_comparison__save_time_series(output_folder, camera_a, aggregated_data[camera_a])
        cross_camera_regional_comparison__save_time_series(output_folder, camera_b, aggregated_data[camera_b])
        pair_name = f'{camera_a}_vs_{camera_b}'
        print(f'\n========== COMPARING {pair_name} ==========\n')
        data_a = aggregated_data[camera_a]
        data_b = aggregated_data[camera_b]
        all_results = []
        for metric in cross_camera_regional_comparison__METRICS:
            metric_results = cross_camera_regional_comparison__compare_metric_at_offsets(data_a, data_b, metric)
            cross_camera_regional_comparison__evaluate_offset_stability(metric_results)
            best = cross_camera_regional_comparison__find_best_positive_candidate(metric_results)
            if best is None:
                print(f'{metric}: NO USABLE CANDIDATE')
            else:
                print(f"{metric}: {best['Candidate Classification']} | correlation {best['Pearson Correlation']} | offset {best['Offset Seconds']} sec | overlap {best['Overlapping Intervals']}")
                best['Best Candidate'] = 'YES'
            all_results.extend(metric_results)
        group_results = cross_camera_regional_comparison__evaluate_indicator_groups(all_results)
        pair_status, convergence = cross_camera_regional_comparison__evaluate_pair_convergence(group_results)
        print(f'\nPAIR ASSESSMENT: {pair_status}')
        for group_name, result in group_results.items():
            if result['Offset'] is None:
                print(f"{group_name}: {result['Status']}")
            else:
                print(f"{group_name}: {result['Status']} | offset {result['Offset']} sec")
        pair_summaries[pair_name] = {
            'Metric Results': all_results,
            'Group Results': group_results,
            'Pair Status': pair_status,
            'Convergence': convergence,
            'Coverage': {camera_a: data_a, camera_b: data_b},
        }
        cross_camera_regional_comparison__save_offset_results(output_folder, pair_name, all_results)
        cross_camera_regional_comparison__create_pair_chart(output_folder, pair_name, data_a, data_b)
        cross_camera_regional_comparison__create_offset_chart(output_folder, pair_name, all_results)
        cross_camera_regional_comparison__write_summary(output_folder, {pair_name: pair_summaries[pair_name]})
    print('\n========== COMPARISON COMPLETED ==========')
    print('\nPair-specific output folders:')
    for pair_name, folder in output_folders.items():
        print(f'{pair_name}: {folder}')
    print('\nGenerated files:')
    print('- Four aggregated camera time-series CSV files')
    print('- ABC and XYZ offset-score CSV files')
    print('- ABC and XYZ time-series charts')
    print('- ABC and XYZ offset-correlation charts')
    print('- comparison_summary.txt')
    print('\nRemember: correlation and group convergence cannot establish video authenticity or prove that both cameras captured the same physical event.')

# --- Consolidated from regional_cross_camera_comparison.py; symbols keep a source prefix. ---
import csv
import math
from pathlib import Path
from collections import defaultdict
regional_cross_camera_comparison__BASE_DIR = Path(__file__).resolve().parent
regional_cross_camera_comparison__CAMERA_DATA = {'ABC_1': regional_cross_camera_comparison__BASE_DIR / 'regional_sequence_results_20261216_185850_100439', 'ABC_2': regional_cross_camera_comparison__BASE_DIR / 'regional_sequence_results_20261216_190122_680062', 'XYZ_1': regional_cross_camera_comparison__BASE_DIR / 'regional_sequence_results_20261216_190205_969894', 'XYZ_2': regional_cross_camera_comparison__BASE_DIR / 'regional_sequence_results_20261216_190346_639932'}
regional_cross_camera_comparison__CAMERA_PAIRS = [('ABC_1', 'ABC_2'), ('XYZ_1', 'XYZ_2')]
regional_cross_camera_comparison__EXPECTED_REGIONS = 9
regional_cross_camera_comparison__MIN_OVERLAP = 10
regional_cross_camera_comparison__OFFSET_MIN = -30
regional_cross_camera_comparison__OFFSET_MAX = 30
regional_cross_camera_comparison__OFFSET_STEP = 2
regional_cross_camera_comparison__STRONG_CORRELATION = 0.7
regional_cross_camera_comparison__NEIGHBOUR_CORRELATION = 0.5
regional_cross_camera_comparison__RELIABILITY_WEIGHTS = {'HIGH': 1.0, 'MODERATE': 0.5, 'LOW': 0.0}
regional_cross_camera_comparison__METRICS = {'Elevated Residual Observations': {'column': 'elevated_residual_observations', 'group': 'ACTIVITY'}, 'Repeated Elevated Tracks': {'column': 'repeated_elevated_tracks', 'group': 'ACTIVITY'}, 'Absolute Brightness Difference': {'column': 'absolute_brightness_difference', 'group': 'LIGHTING'}, 'Signed Brightness Difference': {'column': 'signed_brightness_difference', 'group': 'LIGHTING'}, 'Average Residual Pixels': {'column': 'average_residual_pixels', 'group': 'TRACKING'}, 'RANSAC Inlier Ratio': {'column': 'ransac_inlier_ratio', 'group': 'TRACKING'}}

def regional_cross_camera_comparison__normalize_header(value):
    return ''.join((character.lower() for character in value if character.isalnum()))

def regional_cross_camera_comparison__parse_number(value, field_name, file_path):
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number
    except (TypeError, ValueError):
        raise ValueError(f"Invalid numeric value for '{field_name}' in {file_path}: {value}")

def regional_cross_camera_comparison__find_column(fieldnames, possible_names):
    normalized = {regional_cross_camera_comparison__normalize_header(name): name for name in fieldnames}
    for candidate in possible_names:
        key = regional_cross_camera_comparison__normalize_header(candidate)
        if key in normalized:
            return normalized[key]
    return None

def regional_cross_camera_comparison__pearson_correlation(values_a, values_b, weights):
    if not len(values_a) == len(values_b) == len(weights):
        raise ValueError('Correlation input lists have different lengths.')
    total_weight = sum(weights)
    if total_weight <= 0:
        return None
    mean_a = sum((value * weight for value, weight in zip(values_a, weights))) / total_weight
    mean_b = sum((value * weight for value, weight in zip(values_b, weights))) / total_weight
    covariance = sum((weight * (a - mean_a) * (b - mean_b) for a, b, weight in zip(values_a, values_b, weights)))
    variance_a = sum((weight * (a - mean_a) ** 2 for a, weight in zip(values_a, weights)))
    variance_b = sum((weight * (b - mean_b) ** 2 for b, weight in zip(values_b, weights)))
    denominator = math.sqrt(variance_a * variance_b)
    if denominator == 0:
        return None
    return covariance / denominator

def regional_cross_camera_comparison__load_camera_data(camera_name, folder):
    csv_files = list(folder.glob('regional_time_series.csv'))
    if len(csv_files) != 1:
        raise FileNotFoundError(f'Expected regional_time_series.csv for {camera_name} inside: {folder}')
    file_path = csv_files[0]
    print(f'\nLoading {camera_name}')
    print(f'File: {file_path}')
    regional_data = defaultdict(dict)
    with file_path.open('r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f'CSV has no header: {file_path}')
        columns = {'start': regional_cross_camera_comparison__find_column(reader.fieldnames, ['Start Time Seconds']), 'region': regional_cross_camera_comparison__find_column(reader.fieldnames, ['Region']), 'reliability': regional_cross_camera_comparison__find_column(reader.fieldnames, ['Tracking Reliability', 'Reliability'])}
        for metric_name, metric_info in regional_cross_camera_comparison__METRICS.items():
            possible_names = [metric_info['column'], metric_name]
            columns[metric_info['column']] = regional_cross_camera_comparison__find_column(reader.fieldnames, possible_names)
        required = ['start', 'region', 'reliability']
        missing = [key for key in required if columns[key] is None]
        if missing:
            raise ValueError(f'Missing required CSV columns in {file_path}: {missing}')
        absent_metrics = [metric for metric, info in regional_cross_camera_comparison__METRICS.items() if columns[info['column']] is None]
        if absent_metrics:
            print(f'{camera_name}: missing metric columns will be treated as unavailable: {", ".join(absent_metrics)}')
        row_count = 0
        for row in reader:
            row_count += 1
            start_time = regional_cross_camera_comparison__parse_number(row[columns['start']], 'Start Time Seconds', file_path)
            start_time = round(start_time, 3)
            region = normalize_region_label(row[columns['region']])
            if not region:
                raise ValueError(f'Empty region name in {file_path}')
            reliability = row[columns['reliability']].strip().upper()
            if reliability not in regional_cross_camera_comparison__RELIABILITY_WEIGHTS:
                raise ValueError(f"Unknown reliability '{reliability}' in {file_path}")
            record = {'reliability': reliability, 'weight': regional_cross_camera_comparison__RELIABILITY_WEIGHTS[reliability]}
            for metric_name, metric_info in regional_cross_camera_comparison__METRICS.items():
                column_name = metric_info['column']
                value = row.get(columns[column_name]) if columns[column_name] else None
                record[column_name] = (cross_camera_regional_comparison__optional_float(value, metric_name)
                                       if value is not None else None)
            if start_time in regional_data[region]:
                raise ValueError(f'Duplicate region/time row: {region}, {start_time} in {file_path}')
            regional_data[region][start_time] = record
    regions = sorted(regional_data.keys())
    if not regions:
        raise ValueError(f'{camera_name} contains no regional data rows.')
    regions = sorted(validate_region_labels(camera_name, regions))
    missing_regions = sorted(set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES) - set(regions))
    print(f'Rows loaded: {row_count}')
    print(f'Regions loaded: {len(regions)}/9')
    if missing_regions:
        print(f'Missing regions: {", ".join(missing_regions)}')
    for region in regions:
        print(f'  {region}: {len(regional_data[region])} intervals')
    return regional_data

def regional_cross_camera_comparison__compare_region_pair(data_a, data_b, region_a, region_b, metric_name, metric_column):
    results = []
    times_a = sorted(data_a[region_a].keys())
    times_b = data_b[region_b]
    for offset in range(regional_cross_camera_comparison__OFFSET_MIN, regional_cross_camera_comparison__OFFSET_MAX + 1, regional_cross_camera_comparison__OFFSET_STEP):
        values_a = []
        values_b = []
        weights = []
        for time_a in times_a:
            expected_time_b = round(time_a + offset, 3)
            if expected_time_b not in times_b:
                continue
            record_a = data_a[region_a][time_a]
            record_b = times_b[expected_time_b]
            if record_a.get(metric_column) is None or record_b.get(metric_column) is None:
                continue
            combined_weight = min(record_a['weight'], record_b['weight'])
            if combined_weight <= 0:
                continue
            values_a.append(record_a[metric_column])
            values_b.append(record_b[metric_column])
            weights.append(combined_weight)
        overlap = len(values_a)
        correlation = None
        if overlap >= regional_cross_camera_comparison__MIN_OVERLAP:
            correlation = regional_cross_camera_comparison__pearson_correlation(values_a, values_b, weights)
        results.append({'camera_a_region': region_a, 'camera_b_region': region_b, 'metric': metric_name, 'group': regional_cross_camera_comparison__METRICS[metric_name]['group'], 'offset': offset, 'overlap': overlap, 'correlation': correlation})
    return results

def regional_cross_camera_comparison__classify_best_result(offset_results):
    usable = [result for result in offset_results if result['correlation'] is not None]
    if not usable:
        return {'best_offset': '', 'best_correlation': '', 'overlap': 0, 'classification': 'INCONCLUSIVE - NO USABLE DATA', 'neighbour_support': False}
    best = max(usable, key=lambda item: (item['correlation'], item['overlap']))
    best_offset = best['offset']
    best_correlation = best['correlation']
    best_overlap = best['overlap']
    left_support = any((item['offset'] == best_offset - regional_cross_camera_comparison__OFFSET_STEP and item['correlation'] is not None and (item['correlation'] >= regional_cross_camera_comparison__NEIGHBOUR_CORRELATION) for item in usable))
    right_support = any((item['offset'] == best_offset + regional_cross_camera_comparison__OFFSET_STEP and item['correlation'] is not None and (item['correlation'] >= regional_cross_camera_comparison__NEIGHBOUR_CORRELATION) for item in usable))
    neighbour_support = left_support and right_support
    if best_overlap < 15:
        classification = 'INCONCLUSIVE - INSUFFICIENT OVERLAP'
    elif best_correlation < 0:
        classification = 'NEGATIVE CORRELATION'
    elif best_correlation < 0.4:
        classification = 'WEAK CORRELATION'
    elif best_correlation < regional_cross_camera_comparison__STRONG_CORRELATION:
        classification = 'MODERATE - NOT STRONG'
    elif neighbour_support:
        classification = 'STRONG STABLE PATTERN'
    else:
        classification = 'ISOLATED STRONG PEAK'
    return {'best_offset': best_offset, 'best_correlation': best_correlation, 'overlap': best_overlap, 'classification': classification, 'neighbour_support': neighbour_support}

def regional_cross_camera_comparison__save_csv(file_path, rows, fieldnames):
    with file_path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def regional_cross_camera_comparison__format_correlation(value):
    if value == '':
        return ''
    return round(value, 4)

def regional_cross_camera_comparison__run_camera_pair(camera_a, camera_b, data_a, data_b, output_folder):
    validate_camera_pair(camera_a, camera_b)
    print('\n' + '=' * 65)
    print(f'REGIONAL COMPARISON: {camera_a} vs {camera_b}')
    print('=' * 65)
    regions_a = sorted(data_a.keys())
    regions_b = sorted(data_b.keys())
    all_offset_results = []
    best_results = []
    total_region_pairs = len(regions_a) * len(regions_b)
    pair_number = 0
    for region_a in regions_a:
        for region_b in regions_b:
            pair_number += 1
            print(f'\nRegion pair {pair_number}/{total_region_pairs}: {region_a} vs {region_b}')
            for metric_name, metric_info in regional_cross_camera_comparison__METRICS.items():
                offset_results = regional_cross_camera_comparison__compare_region_pair(data_a, data_b, region_a, region_b, metric_name, metric_info['column'])
                all_offset_results.extend(offset_results)
                classification = regional_cross_camera_comparison__classify_best_result(offset_results)
                best_results.append({'camera_a': camera_a, 'camera_b': camera_b, 'camera_a_region': region_a, 'camera_b_region': region_b, 'metric': metric_name, 'group': metric_info['group'], 'best_offset_seconds': classification['best_offset'], 'best_correlation': regional_cross_camera_comparison__format_correlation(classification['best_correlation']), 'overlapping_intervals': classification['overlap'], 'neighbour_support': classification['neighbour_support'], 'classification': classification['classification']})
    offset_file = output_folder / f'{camera_a}_vs_{camera_b}_region_pair_offset_scores.csv'
    best_file = output_folder / f'{camera_a}_vs_{camera_b}_region_pair_best_results.csv'
    regional_cross_camera_comparison__save_csv(offset_file, all_offset_results, ['camera_a_region', 'camera_b_region', 'metric', 'group', 'offset', 'overlap', 'correlation'])
    regional_cross_camera_comparison__save_csv(best_file, best_results, ['camera_a', 'camera_b', 'camera_a_region', 'camera_b_region', 'metric', 'group', 'best_offset_seconds', 'best_correlation', 'overlapping_intervals', 'neighbour_support', 'classification'])
    print('\nPAIR SUMMARY')
    print('-' * 65)
    for metric_name in regional_cross_camera_comparison__METRICS:
        metric_rows = [row for row in best_results if row['metric'] == metric_name]
        stable_count = sum((row['classification'] == 'STRONG STABLE PATTERN' for row in metric_rows))
        isolated_count = sum((row['classification'] == 'ISOLATED STRONG PEAK' for row in metric_rows))
        print(f'{metric_name}: {stable_count} stable, {isolated_count} isolated out of {len(metric_rows)} region pairs')
    print(f'\nSaved offset scores: {offset_file}')
    print(f'Saved best results: {best_file}')
    return best_results

def regional_cross_camera_comparison__write_summary_report(output_folder, all_best_results):
    report_path = output_folder / 'regional_comparison_summary.txt'
    with report_path.open('w', encoding='utf-8') as report:
        report.write('TRUSTVAULT - REGIONAL CROSS-CAMERA COMPARISON\n')
        report.write('=' * 65 + '\n\n')
        report.write('CAMERA PAIRS\n')
        report.write('- ABC_1 vs ABC_2\n')
        report.write('- XYZ_1 vs XYZ_2\n\n')
        report.write('COMPARISON SETTINGS\n')
        report.write('- Regions per camera: 9\n')
        report.write('- Region pairs per camera pair: 81\n')
        report.write(f'- Offset range: {regional_cross_camera_comparison__OFFSET_MIN} to {regional_cross_camera_comparison__OFFSET_MAX} seconds\n')
        report.write(f'- Offset step: {regional_cross_camera_comparison__OFFSET_STEP} seconds\n')
        report.write(f'- Minimum overlap: {regional_cross_camera_comparison__MIN_OVERLAP}\n')
        report.write(f'- Strong correlation threshold: {regional_cross_camera_comparison__STRONG_CORRELATION}\n')
        report.write(f'- Neighbour support threshold: {regional_cross_camera_comparison__NEIGHBOUR_CORRELATION}\n\n')
        report.write('RELIABILITY WEIGHTS\n')
        for label, weight in regional_cross_camera_comparison__RELIABILITY_WEIGHTS.items():
            report.write(f'- {label}: {weight}\n')
        report.write('\nLOW reliability observations are excluded. MODERATE observations receive half weight.\n\n')
        active_pairs = {(row['camera_a'], row['camera_b']) for row in all_best_results}
        for camera_a, camera_b in regional_cross_camera_comparison__CAMERA_PAIRS:
            if active_pairs and (camera_a, camera_b) not in active_pairs:
                continue
            pair_rows = [row for row in all_best_results if row['camera_a'] == camera_a and row['camera_b'] == camera_b]
            report.write('\n')
            report.write('=' * 65 + '\n')
            report.write(f'{camera_a} vs {camera_b}\n')
            report.write('=' * 65 + '\n')
            represented_pairs = {(row['camera_a_region'], row['camera_b_region']) for row in pair_rows}
            report.write(f'Region pairs evaluated: {len(represented_pairs)} of up to {regional_cross_camera_comparison__EXPECTED_REGIONS ** 2}.\n')
            regions_a = {row['camera_a_region'] for row in pair_rows}
            regions_b = {row['camera_b_region'] for row in pair_rows}
            missing_a = sorted(set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES) - regions_a)
            missing_b = sorted(set(cross_camera_regional_comparison__EXPECTED_REGION_NAMES) - regions_b)
            report.write(f'{camera_a} missing regions: {", ".join(missing_a) if missing_a else "none"}.\n')
            report.write(f'{camera_b} missing regions: {", ".join(missing_b) if missing_b else "none"}.\n')
            report.write('Absent region pairs have no correlation result.\n')
            for metric_name in regional_cross_camera_comparison__METRICS:
                metric_rows = [row for row in pair_rows if row['metric'] == metric_name]
                stable = [row for row in metric_rows if row['classification'] == 'STRONG STABLE PATTERN']
                isolated = [row for row in metric_rows if row['classification'] == 'ISOLATED STRONG PEAK']
                moderate = [row for row in metric_rows if row['classification'] == 'MODERATE - NOT STRONG']
                report.write(f'\n{metric_name}\n')
                report.write(f'- Stable region pairs: {len(stable)}\n')
                report.write(f'- Isolated strong peaks: {len(isolated)}\n')
                report.write(f'- Moderate region pairs: {len(moderate)}\n')
                top_results = sorted(metric_rows, key=lambda row: row['best_correlation'] if isinstance(row['best_correlation'], (int, float)) else -2, reverse=True)[:5]
                report.write('- Top five region-pair results:\n')
                for row in top_results:
                    report.write(f"  {row['camera_a_region']} vs {row['camera_b_region']} | offset={row['best_offset_seconds']} | correlation={row['best_correlation']} | overlap={row['overlapping_intervals']} | {row['classification']}\n")
        report.write('\n\nIMPORTANT LIMITATIONS\n')
        report.write('-' * 65 + '\n')
        report.write('1. Region labels are image-grid positions, not physical locations shared between cameras.\n')
        report.write('2. All-to-all region comparison avoids assuming that the same grid position represents the same physical area.\n')
        report.write('3. A high correlation does not prove that the cameras recorded the same physical event.\n')
        report.write('4. Testing many region pairs can produce accidental high correlations. Results must be treated as exploratory.\n')
        report.write('5. Camera viewpoint, scene content, lighting, feature availability, and tracking quality affect the measurements.\n')
        report.write('6. Activity, lighting, and tracking indicators are different measurements and must not be treated as equivalent.\n')
        report.write('7. Spatial registration or verified landmarks would be needed to establish correspondence between physical regions.\n')
        report.write('8. Visual comparison does not replace cryptographic integrity verification.\n')
    print(f'\nSummary report saved: {report_path}')

def regional_cross_camera_comparison__main(camera_pair=None):
    print('\n========== TRUSTVAULT REGIONAL CROSS-CAMERA COMPARISON ==========')
    try:
        selected_pair = select_camera_pair(camera_pair)
    except ValueError as error:
        print('ERROR:', error)
        return
    print(f'Selected pair only: {selected_pair[0]} vs {selected_pair[1]}')
    output_folders = {}
    loaded_data = {}
    for camera_name in selected_pair:
        folder = regional_cross_camera_comparison__CAMERA_DATA[camera_name]
        loaded_data[camera_name] = regional_cross_camera_comparison__load_camera_data(camera_name, folder)
    all_best_results = []
    for camera_a, camera_b in (selected_pair,):
        pair_name = validate_camera_pair(camera_a, camera_b)
        output_folder = create_pair_run_dir(regional_cross_camera_comparison__BASE_DIR / 'results' / 'all_to_all_regional', camera_a, camera_b)
        output_folders[pair_name] = output_folder
        pair_results = regional_cross_camera_comparison__run_camera_pair(camera_a, camera_b, loaded_data[camera_a], loaded_data[camera_b], output_folder)
        all_best_results.extend(pair_results)
        regional_cross_camera_comparison__write_summary_report(output_folder, pair_results)
    print('\n' + '=' * 65)
    print('REGIONAL CROSS-CAMERA COMPARISON COMPLETED')
    print('=' * 65)
    print('\nPair-specific result folders:')
    for pair_name, folder in output_folders.items():
        print(f'{pair_name}: {folder}')
    print('\nGenerated files:')
    print('- Region-pair offset scores CSV')
    print('- Region-pair best results CSV')
    print('- Regional comparison summary TXT')
    print('\nRemember: correlation is an exploratory indicator, not proof of a shared physical event.')

def main():
    options = {"1": ("aggregate regional-metric comparison", cross_camera_regional_comparison__main),
               "2": ("region-pair comparison", regional_cross_camera_comparison__main)}
    for key, (label, _) in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice in options: return options[choice][1]()
    print("Unknown mode.")

if __name__ == "__main__": main()

compare_aggregated_camera_metrics = cross_camera_regional_comparison__main
compare_region_pairs = regional_cross_camera_comparison__run_camera_pair
