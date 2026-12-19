# Scene match: upload, detect, track, compare

## Install (Python 3.10 to 3.12 recommended)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Run
    python app.py
Open http://127.0.0.1:5000. The first run needs internet to download the YOLO model.

Images and videos can be mixed. Supported images include JPEG, PNG, BMP, GIF, WebP and TIFF. Common video containers are supported through OpenCV/FFmpeg, including MP4, MOV, AVI, MKV, WebM and MPEG formats. HEIC/HEIF support also depends on the installed Pillow codecs.

## Current comparison approach

- `tracker.py` uses YOLO for object categories and ByteTrack for within-video IDs and trajectories.
- `match.py` compares body-size-normalized movement activity (moving/stationary and relative speed patterns), detected category compatibility, start/stop events, and candidate time offsets.
- Audio energy is used as optional synchronization evidence. If it is unavailable or conflicts with activity timing, the report indicates that.
- Comparisons involving images use perceptual hashes for the still image and sampled video frames, along with detected object categories. High visual similarity is evidence of similar image content, not proof of the same physical scene.
- For image comparisons, object correspondence uses common detected-object counts and scene semantics uses shared categories. Motion, action sequence, and temporal alignment are unavailable for still images.
- Still-image detection uses a larger inference size and a lower confidence threshold than video tracking to better retain small or low-light objects; this may also increase false detections.
- Scene context is limited to detected object categories. The current version does not claim to recognize landmarks or establish that two views show the same physical location.
- Background keypoints, clothing colour, and absolute screen coordinates are not used to determine similarity. A person/vehicle Re-ID model and action-recognition network are not included: they add compute and training/domain requirements, and generic appearance embeddings are unreliable across large viewpoint changes.

The report contains an overall similarity score, a cautious verdict, confidence, matched track IDs, activity events, time alignment, common detected categories, and evidence limitations. Similarity is not a probability or proof. `SAME SCENE` requires corresponding object activity plus movement and event or timing evidence; weak or conflicting evidence stays `INCONCLUSIVE`.

Reports created before the cross-view activity matcher was introduced are displayed as legacy scores. Restart the Flask app and upload both videos again to generate a report with the current comparison method.

## Test with your own videos
1. Use clips that overlap in real time and include visible movement or start/stop events.
2. Record audio on both cameras when possible; a clap or another shared sound can help synchronization.
3. Upload both clips. Videos are analysed at 5 frames per second and limited to 30 seconds.

## Check the matching logic
    python test_match.py

## Measure accuracy
Evaluate labelled pairs from the intended camera layouts, including same/different events and same-location recordings at different times. Track false `SAME SCENE` decisions separately from `INCONCLUSIVE` results. The activity thresholds and feature weights in `match.py` are initial values and should be calibrated on held-out recordings.

## Limits
The current matcher cannot reliably identify a physical location when the views have no shared detectable activity, audio, or object categories. Motion patterns can also be ambiguous when several objects perform similar actions. A calibrated camera/ground-plane map, trained cross-camera Re-ID, action-recognition models, and semantic landmark matching are possible future additions, but require representative data and validation. The percentage is a similarity score, not a probability or proof.
