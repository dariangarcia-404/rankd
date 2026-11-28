"""Assemble the frames from screenshots.mjs (FRAMES=n) into the README GIF.

    python demo/tools/make_gif.py /tmp/shots/demo-frame-*.png --out docs/demo.gif

Optionally crops each frame, quantises all of them to one shared palette (so
colours do not flicker) and holds the last frame. Requires Pillow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", default="", help="left,top,right,bottom in pixels (default: whole frame)")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--ms", type=int, default=70, help="per frame")
    ap.add_argument("--hold", type=int, default=2200, help="last frame, ms")
    ap.add_argument("--colors", type=int, default=128)
    args = ap.parse_args()

    frames = [Image.open(p).convert("RGB") for p in sorted(args.frames)]
    if args.crop:
        left, top, right, bottom = (int(v) for v in args.crop.split(","))
        frames = [f.crop((left, top, right, bottom)) for f in frames]
    h = round(frames[0].height * args.width / frames[0].width)
    frames = [f.resize((args.width, h), Image.LANCZOS) for f in frames]
    strip = Image.new("RGB", (args.width, h * 3))
    for i, f in enumerate([frames[0], frames[len(frames) // 2], frames[-1]]):
        strip.paste(f, (0, i * h))
    palette = strip.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [args.ms] * (len(quantised) - 1) + [args.hold]
    quantised[0].save(
        args.out, save_all=True, append_images=quantised[1:], duration=durations, loop=0, optimize=True
    )
    print(f"wrote {args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {len(quantised)} frames")


if __name__ == "__main__":
    main()
