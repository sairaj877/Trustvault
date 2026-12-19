import argparse, json
from trustvault_media import common
from trustvault_media.pipeline import MediaAnalyzer

def main():
    p = argparse.ArgumentParser(description="TrustVault AI media detection")
    p.add_argument("file")
    p.add_argument("--check", choices=["ai", "deepfake", "both"], default="both")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between sampled frames")
    p.add_argument("--max-frames", type=int, default=90)
    p.add_argument("--high", type=float, help="fake threshold (default 0.65)")
    p.add_argument("--low", type=float, help="real threshold (default 0.35)")
    p.add_argument("--save-frames", metavar="DIR", help="save flagged frames as evidence")
    p.add_argument("--batfd-csv", help="CSV from LAV-DF inference.py (optional)")
    p.add_argument("--fps", type=float, default=25.0, help="fps used by the BA-TFD+ CSV")
    p.add_argument("--out", help="write the JSON report to this file")
    a = p.parse_args()
    if a.high is not None: common.HIGH = a.high
    if a.low is not None: common.LOW = a.low
    checks = ("ai", "deepfake") if a.check == "both" else (a.check,)
    report = MediaAnalyzer().analyse(a.file, checks, a.interval, a.max_frames,
                                     a.save_frames, a.batfd_csv, a.fps)
    text = json.dumps(report, indent=2)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)

if __name__ == "__main__":
    main()
