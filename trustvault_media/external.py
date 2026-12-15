"""Read temporal proposals written by LAV-DF's inference.py (columns: begin,end,score; in frames)."""
import csv

def load_batfd_csv(path, fps=25.0, min_score=0.5, top_k=5):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["score"]) >= min_score:
                rows.append((float(r["begin"]) / fps, float(r["end"]) / fps, float(r["score"])))
    rows.sort(key=lambda x: -x[2])
    merged = []
    for b, e, s in sorted(rows[:top_k]):
        if merged and b <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), max(merged[-1][2], s))
        else:
            merged.append((b, e, s))
    from .common import timestamp
    segs = [{"start": timestamp(b), "end": timestamp(e), "start_s": round(b, 2),
             "end_s": round(e, 2), "score": round(s, 4)} for b, e, s in merged]
    return {"classification": "partial_manipulation_suspected" if segs else "no_segments_above_threshold",
            "suspicious_segments": segs, "source": "BA-TFD+ proposals (LAV-DF)",
            "note": "Scores are uncalibrated; only meaningful for talking-head videos."}
