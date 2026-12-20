# TRUSTVAULT video analysis

The top level contains 12 maintained Python modules. Related standalone scripts were consolidated into configurable modules; their original source files remain in `backups/legacy_modules/`.

## Modules

| Module | Responsibilities |
| --- | --- |
| `metadata_analyzer.py` | FFprobe-first container/stream metadata, OpenCV fallback, field provenance, and unverified timestamp candidates. |
| `video_processor.py` | Video loading and frame extraction. |
| `frame_analyzer.py` | Frame hashes and frame-level measurements such as brightness. |
| `frame_comparison.py` | Pixel-difference and template-match diagnostics. |
| `feature_matching.py` | ORB, SIFT, ratio filtering, RANSAC, spatial checks, timestamp sampling, and sequence matching. |
| `motion_analysis.py` | Optical flow, forward/backward validation, camera-motion estimates, and temporal motion checks. |
| `persistent_tracking.py` | Persistent feature IDs and residual history across transitions. |
| `regional_analysis.py` | 3×3 regional residual analysis, 3-band comparisons, regional feature matching, and temporal region checks. |
| `timestamp_alignment.py` | Cached SIFT/RANSAC and motion sequence alignment with structured reports and relative-offset visualization. |
| `cross_camera_analysis.py` | Video-to-video scene overlap and activity comparisons. |
| `regional_cross_camera_analysis.py` | CSV-based aggregate-metric and region-pair comparisons. |
| `visualization.py` | Feature-match and cross-camera activity visualizations. |

Each consolidated module can be run from the project root. Modules that combine multiple analyses show a short numbered menu, for example:

```powershell
python -m video_analysis.feature_matching
python -m video_analysis.motion_analysis
python -m video_analysis.regional_analysis
python -m video_analysis.cross_camera_analysis
python -m video_analysis.regional_cross_camera_analysis
```

Useful operations also have readable public aliases, such as `match_orb_features`, `estimate_camera_motion`, `run_regional_residual_analysis`, and `visualize_feature_matches`. Source-specific helper functions retain a prefix based on their original module name to avoid collisions between similarly named algorithms.

## Cross-camera pairing

Both CSV comparison strategies preserve the independent pair list:

- `ABC_1` with `ABC_2`
- `XYZ_1` with `XYZ_2`

The aggregate comparison evaluates metric groups and offset stability. The region-pair comparison evaluates individual region pairs. They remain separate operations because their measurements and result files differ.

## Archive and snapshot

All 30 replaced scripts, existing backup scripts, and empty placeholders are preserved in `backups/legacy_modules/`. A full pre-consolidation copy of the folder is at the project-level `backups/video_analysis_pre_consolidation_20261218/`.

## Metadata and timestamp alignment

`metadata_analyzer.analyze_video_metadata(path, ffprobe_path=None)` looks for FFprobe in this order: an explicit executable path, `TRUSTVAULT_FFPROBE`, `PATH`, then the configured known Windows installation path. It keeps the legacy metadata keys and adds FFprobe stream/format fields, field sources, conflicts, and filesystem timestamp provenance. OpenCV remains the fallback. Set `TRUSTVAULT_FFPROBE` when FFprobe is installed elsewhere.

Embedded creation times and filesystem creation/modification times are unverified indicators; they are not treated as camera recording starts. A naive timestamp remains timezone-unspecified. `timestamp_sources.describe_timestamp()` records source, original and parsed values, timezone, UTC only when determinable, reliability, and assumptions. Unknown recording starts remain `UNKNOWN`.

`timestamp_alignment.find_timestamp_alignment(video1, video2, interval=2, max_offset_seconds=30, output_dir=None, ffprobe_path=None)` retains existing SIFT and motion thresholds and returns the summary dictionary. If an output directory is supplied, it must not already exist. The run writes separate alignment, metadata, timestamp-source JSON, candidate CSV, and candidate-offset PNG files. The sign convention is `video2_time = video1_time + offset_seconds`. ABC and XYZ named inputs are prevented from being mixed. An alignment candidate is a relative visual estimate, never a verified absolute timestamp or proof of authenticity.

The current report serializes the winning SIFT and motion candidates, not every rejected offset. The PNG plots only these candidate offsets and does not depict a confidence score. Automated alignment runs on generated fixtures (low motion, corrupt/missing frames, changing frame rates, and viewpoint variation) remain outstanding; the ABC/XYZ runs are exploratory only.

## Shared helpers and tests

`feature_matching.py` uses two internal helpers to keep descriptor ratio filtering and SIFT/RANSAC homography estimation consistent across its matching modes. Each mode retains its original ratio threshold and public function name.

`video_processor.py` releases its capture when opening or processing fails. Its existing frame cadence and output paths are unchanged.

Run the safe isolated tests from the project root with:

```powershell
python -m pytest
```

Pytest discovery is limited to `tests/`. The older root-level `test_*.py` files are standalone scripts with side effects or interactive input; do not pass those files directly to pytest.
