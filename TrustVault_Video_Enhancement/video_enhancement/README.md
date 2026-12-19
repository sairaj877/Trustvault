# TrustVault Video Forensic Enhancement

TrustVault is a local Flask demonstration application for measuring and applying selected image-processing operations to video and still images. Video formats are accepted when the installed FFmpeg build can probe and decode them; still-image formats are accepted when the installed Pillow build can decode them. It keeps uploaded originals separate from generated derivatives and creates video JSON manifests, PDF reports, and a local append-only hash-chain record.

## Windows setup

Requirements: Python 3.10 or later and a full FFmpeg build that provides both `ffmpeg.exe` and `ffprobe.exe` on `PATH`.

From this directory in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify FFmpeg is available in the same terminal used to start the application:

```powershell
ffmpeg -version
ffprobe -version
```

If needed, add the FFmpeg `bin` directory to the current PowerShell session:

```powershell
$env:Path = "C:\path\to\ffmpeg\bin;$env:Path"
```

Run the app:

```powershell
.\venv\Scripts\python.exe app.py
```

Open <http://127.0.0.1:5000>. To run the included tests, ensure FFmpeg and FFprobe are on `PATH`, then run:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

`run.bat` can install requirements and launch the app, but it does not overwrite `requirements.txt`.

## Storage layout

Data is stored under `data/` by default:

- `uploads/originals/` — uniquely named original evidence uploads.
- `outputs/enhanced/` — H.264 MP4 derivatives.
- `uploads/image_originals/` — uniquely named original image uploads.
- `outputs/images/` — lossless PNG image derivatives.
- `temporary/` — intermediate video encodes, removed after processing.
- `reports/` — PDF reports.
- `manifests/` — JSON processing records.
- `audit.db` — local append-only hash-chain log.

Set `TRUSTVAULT_DATA_DIR` before starting the application to use a different local data directory. This is a local demonstration app; do not expose it directly to an untrusted network.

## Processing and measurements

Available operations are fast bilateral denoising, gamma correction, Retinex, CLAHE, unsharp-mask sharpening, and 2× Lanczos interpolation. Gamma, CLAHE clip limit, and sharpening amount can be adjusted. Selected operations are applied in this order: denoising, gamma, Retinex, CLAHE, sharpening, then upscaling. Unchecked operations are not applied. Video encoding uses FFmpeg's `ultrafast` H.264 preset at CRF 18 to reduce processing time; this can produce larger files than slower presets.

Output encoding uses H.264, `yuv420p`, and fast-start MP4 metadata. Source audio is copied when present. Video is normalized to the reported source frame rate; variable-frame-rate timing is not preserved. The generated file is reopened and checked with FFprobe and OpenCV before the job is marked complete. Browser downloads use Flask's conditional file serving, including byte-range responses for seeking.

Still images use the same selected spatial operations and are saved as separate PNG derivatives. Animated or multi-frame images and images larger than 100 megapixels are rejected. Image upload responses include SHA-256 hashes and links to the preserved original and derivative. A single media picker detects photos versus videos; photo options appear inline in the same intake area. Video frames and metadata are decoded with FFmpeg to support a broader range of codecs and containers than OpenCV's video reader.

Reported brightness, contrast, Laplacian variance, and noise estimates are descriptive screening measurements. Thresholds are not calibrated for CCTV. Sharpness/brightness changes do not demonstrate authenticity or recovery of actual detail. Lanczos upscaling is not AI super-resolution.

## Limitations

- AI super-resolution, temporal denoising, deblurring, stabilization, preview rendering, and calibrated NIQE/BRISQUE/PSNR/SSIM scores are not implemented.
- The PDF and JSON reports document processing but do not prove authenticity.
- The local append-only hash chain detects record mutation but cannot defend against an administrator rewriting the complete database. Preserve hashes/audit records independently for stronger chain of custody.
- Jobs are processed in background threads but active in-memory state is lost on server restart. Completed manifest, output, report, and original files remain on disk.
- Synthetic test clips are not substitutes for validation using representative camera footage and a documented forensic workflow.
