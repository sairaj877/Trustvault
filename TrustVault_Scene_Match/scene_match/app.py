import json
import uuid
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory

from match import compare
from tracker import analyse

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
RUNS = Path(__file__).parent / "runs"
VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg",
    ".mts", ".m2ts", ".ts", ".vob", ".wmv", ".flv", ".asf", ".3gp", ".ogv",
}
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
    ".jfif", ".heic", ".heif",
}
ALLOWED = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    files = [request.files.get("video_a"), request.files.get("video_b")]
    if any(not f or Path(f.filename).suffix.lower() not in ALLOWED for f in files):
        return render_template("index.html", error="Choose two supported image or video files."), 400

    run_id = uuid.uuid4().hex[:10]
    folder = RUNS / run_id
    folder.mkdir(parents=True)
    results, sources = [], []
    try:
        for name, file in zip("ab", files):
            # originals are kept: stage 2 needs their audio
            source = folder / f"{name}_original{Path(file.filename).suffix.lower()}"
            file.save(source)
            sources.append(source)
            suffix = Path(source).suffix.lower()
            media_is_video = suffix in VIDEO_EXTENSIONS
            output_suffix = ".mp4" if media_is_video else ".jpg"
            data = analyse(source, folder / f"{name}{output_suffix}")
            (folder / f"{name}_tracks.json").write_text(json.dumps(data))
            results.append({
                "name": name,
                "data": data,
                "is_video": media_is_video,
                "output": f"{name}{output_suffix}",
            })
        report = compare(results[0]["data"], results[1]["data"], *sources)
        (folder / "report.json").write_text(json.dumps(report, indent=2))
    except ValueError as error:
        return render_template("index.html", error=str(error)), 400

    return render_template("index.html", run_id=run_id, results=results, report=report)


@app.route("/runs/<run_id>/<filename>")
def run_file(run_id, filename):
    return send_from_directory(RUNS, f"{run_id}/{filename}")


if __name__ == "__main__":
    app.run(debug=False, port=5000)
