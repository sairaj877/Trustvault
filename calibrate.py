"""Score labelled samples and suggest thresholds.
Usage: python calibrate.py --real samples/real --ai samples/ai
Put real and AI-generated images/videos in the two folders (at least ~30 of each)."""
import argparse
from pathlib import Path
import numpy as np
from trustvault_media.common import IMAGE_EXT, VIDEO_EXT, load_image, sample_frames
from trustvault_media.image_detector import AIImageDetector

def auc(neg, pos):
    allv = np.concatenate([neg, pos]); ranks = allv.argsort().argsort() + 1
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))

def best_threshold(neg, pos):
    best = (0, 0.5)
    for t in np.unique(np.concatenate([neg, pos])):
        ba = ((neg < t).mean() + (pos >= t).mean()) / 2
        if ba > best[0]: best = (ba, float(t))
    return best

def file_score(det, path):
    ext = path.suffix.lower()
    if ext in IMAGE_EXT: return "image", det.score(load_image(path))
    if ext in VIDEO_EXT:
        return "video", float(np.mean([det.score(f) for _, f in sample_frames(path, 1.0, 30)]))
    return None, None

def main():
    p = argparse.ArgumentParser(); p.add_argument("--real", required=True); p.add_argument("--ai", required=True)
    a = p.parse_args(); det = AIImageDetector(); data = {}
    for label, folder in (("real", a.real), ("ai", a.ai)):
        for f in sorted(Path(folder).iterdir()):
            kind, s = file_score(det, f)
            if kind:
                data.setdefault(kind, {"real": [], "ai": []})[label].append(s)
                print(f"{label:5} {kind:5} {s:.3f}  {f.name}")
    for kind, d in data.items():
        if len(d["real"]) < 2 or len(d["ai"]) < 2: print(f"\n{kind}: need more samples"); continue
        neg, pos = np.array(d["real"]), np.array(d["ai"])
        ba, t = best_threshold(neg, pos)
        print(f"\n{kind}: AUC={auc(neg, pos):.3f}  best threshold={t:.3f} (balanced acc {ba:.3f})"
              f"  real mean={neg.mean():.3f}  ai mean={pos.mean():.3f}")
if __name__ == "__main__":
    main()
