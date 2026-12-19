# TrustVault Task 11: Privacy-Preserving Evidence Sharing (images and videos)

Self-contained Flask blueprint in `privacy_module/`. Images and videos use two separate workflows (`process_image`, `process_video`).

## Run on Windows (PowerShell)
```powershell
cd TrustVault_Task11
python -m venv venv
.\venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
python privacy_module\download_models.py     # downloads and verifies the YuNet face model
winget install Gyan.FFmpeg                   # then close and reopen PowerShell; check: ffmpeg -version
python app_demo.py                           # open http://127.0.0.1:5000/privacy
```
Run the tests: `pip install pytest scikit-image` then `python -m pytest tests -q`.

## Plug into your TrustVault app (3 lines)
Copy the `privacy_module` folder into your project, then in your Flask file:
```python
from privacy_module import bp, init_privacy
init_privacy(app, 'privacy_data')      # creates Original_Evidence, Privacy_Protected, Redaction_Reports, logs
app.register_blueprint(bp)             # page at /privacy; add a link to it in your navigation
# app.config['PRIVACY_AUTH_HOOK'] = your_login_check   # return None to allow, or a response to block
```
Not done yet because your ZIP was not uploaded: matching your existing CSS/navigation, login and database. Send the ZIP and I will wire it in.

## Models
- Faces: OpenCV YuNet 2023mar (opencv_zoo, MIT licence), installed by `download_models.py`.
- Number plates: put a YOLO licence-plate weights file at `privacy_module/models/license_plate.pt` and `pip install ultralytics`.
  Find weights yourself and check their licence (Ultralytics is AGPL-3.0). Without it, plate redaction is refused unless
  "Allow low-accuracy fallback detectors" is ticked (OpenCV Haar cascade, weak on angled or night footage).

## Known limitations
- Real YuNet and YOLO plate models were NOT run in my test environment (model downloads were blocked), so face tests used the
  fallback Haar detector and no real number plate was detected in any test. Test with your own CCTV clips.
- Video detection runs every 5th frame, using an 800-pixel YOLO pass and optical-flow tracking between detections. If fewer than two plates are found, a lower-confidence 960-pixel pass runs. H.264 encoding remains at CRF 18 with the ultrafast preset for clear output and quicker encoding. Fast movement, occlusion, or low-texture regions may still drift; review the output before release.
- The plate detector uses 960-pixel inference, a contextual crop, and an 800-pixel fallback scan when fewer than two plates are found. This favors privacy coverage and can increase false positives; review the preview and output.
- Videos are processed in full. Processing time depends on video length, resolution, and hardware; there is no guaranteed 10-second limit. H.264 uses FFmpeg's ultrafast preset for quicker encoding, which may produce larger files at the same quality setting.
- Video manual regions are entered as text (x y w h start end); only images have the click-and-drag editor.
- Image output drops EXIF data. Video output is re-encoded H.264 (hash differs from the original by design).
- One run per upload; upload again to use other settings. The JSON report is not tamper-proof; the log hash chain only detects edits to earlier lines.
- The web page was only syntax-checked and served (HTTP 200), not driven in a real browser.
