# TrustVault media screening

The Flask application imports this package directly from `trustvault_media/`:

```python
from trustvault_media.pipeline import MediaAnalyzer
```

Core detectors live beside `pipeline.py`. The GenD source is under `third_party/GenD/`, and the YuNet face-detection model is under `weights/`. `deepfake_detector.py` resolves both paths relative to this package directory.

The older nested package layout is no longer used. Keep local sample media in `test_assets/` (media files are gitignored); the example report is saved there.

Run the command-line analyzer from the project root with `python -m trustvault_media.run <file>`. Install its media-specific dependencies with `pip install -r trustvault_media/requirements.txt` (the main application's requirements are in the repository-root `requirements.txt`). Initialize the GenD submodule with `git submodule update --init --recursive` before using face-manipulation screening.
