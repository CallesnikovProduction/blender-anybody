"""Extract a few exact-PTS stills to a private directory; audio is not read."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import re
import subprocess


def frames(source):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,time_base:stream_side_data=rotation:frame=best_effort_timestamp_time",
        "-of", "json", str(source),
    ])
    doc = json.loads(raw)
    pts = [float(f["best_effort_timestamp_time"]) for f in doc["frames"]]
    if not pts or any(b < a for a, b in zip(pts, pts[1:])):
        raise ValueError("No ordered decoded presentation timeline")
    return doc["streams"][0], pts


def nearest_index(pts, target):
    i = bisect.bisect_left(pts, target)
    moves = [j for j in (i - 1, i) if 0 <= j < len(pts)]
    return min(moves, key=lambda j: (abs(pts[j] - target), j))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="new directory, outside Git")
    parser.add_argument("--time", type=float, nargs="+", required=True, help="absolute source presentation timestamps in seconds")
    parser.add_argument("--rotate", choices=["none", "clock", "cclock"], default="none", help="explicit extra rotation after display metadata")
    args = parser.parse_args()
    stream, pts = frames(args.source)
    indexes = sorted({nearest_index(pts, t) for t in args.time})
    args.destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    filt = "select=" + "+".join(f"eq(n\\,{n})" for n in indexes)
    if args.rotate != "none":
        filt += ",transpose=" + args.rotate
    p = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostdin", "-copyts", "-i", str(args.source),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filt + ",showinfo",
        "-fps_mode", "passthrough", "-threads", "1", str(args.destination / "frame-%03d.png"),
    ], check=True, capture_output=True, text=True)
    actual = [float(t) for t in re.findall(r"pts_time:([+-]?[0-9.eE]+)\s", p.stderr)]
    if len(actual) != len(indexes) or any(abs(t - pts[i]) > 0.0002 for t, i in zip(actual, indexes)):
        raise RuntimeError("Decoder presentation timestamps differ from ffprobe")
    entries = [
        {"file": f"frame-{idx:03d}.png", "source_index": n, "source_pts_s": pts[n]}
        for idx, n in enumerate(indexes, start=1)
    ]
    doc = {"sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "stream": stream,
           "extra_rotation": args.rotate, "samples": entries}
    (args.destination / "index.json").write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
