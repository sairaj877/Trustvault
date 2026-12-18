# TRUSTVAULT video analysis

The top level contains 12 maintained Python modules. Related standalone scripts were consolidated into configurable modules; their original source files remain in `backups/legacy_modules/`.

## Modules

| Module | Responsibilities |
| --- | --- |
| `metadata_analyzer.py` | Video dimensions, FPS, duration, codec, frame count, and file size. |
| `video_processor.py` | Video loading and frame extraction. |
| `frame_analyzer.py` | Frame hashes and frame-level measurements such as brightness. |
| `frame_comparison.py` | Pixel-difference and template-match diagnostics. |
| `feature_matching.py` | ORB, SIFT, ratio filtering, RANSAC, spatial checks, timestamp sampling, and sequence matching. |
| `motion_analysis.py` | Optical flow, forward/backward validation, camera-motion estimates, and temporal motion checks. |
| `persistent_tracking.py` | Persistent feature IDs and residual history across transitions. |
| `regional_analysis.py` | 3×3 regional residual analysis, 3-band comparisons, regional feature matching, and temporal region checks. |
| `timestamp_alignment.py` | Visual SIFT and motion-based timeline alignment. |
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

## Current limitation

`timestamp_alignment.py` still defaults to a ±30-second visual search. The metadata reader currently reports container properties but does not extract a trusted recording timestamp, so minute/hour alignment using recording-time data remains future work.
