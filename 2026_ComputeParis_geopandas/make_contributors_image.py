"""
Assemble the GitHub profile pictures of the geopandas contributors into a
single image showcasing the community.

- Fetches commit counts per author from the GitHub API
  (same data as https://github.com/geopandas/geopandas/graphs/contributors)
- Keeps authors with >= MIN_COMMITS commits, dropping bot accounts
- Downloads their avatars, skipping GitHub's auto-generated identicons
- Crops each avatar into a circle and lays them out in a grid

Requires: the `gh` CLI (authenticated), Pillow, numpy, requests.

Usage:
    python3 make_contributors_image.py [--min-commits 3] [--columns 12]
                                       [--size 120] [--output img/geopandas-contributors.png]
"""

import argparse
import io
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

REPO = "geopandas/geopandas"
EXCLUDED = {"dependabot[bot]", "pre-commit-ci[bot]", "github-actions[bot]"}


def fetch_contributor_stats(repo):
    """Return list of (login, avatar_url, total_commits), sorted by commits.

    The stats endpoint returns 202 while GitHub computes the statistics,
    so retry until it is ready.
    """
    for _ in range(10):
        proc = subprocess.run(
            ["gh", "api", "-i", f"repos/{repo}/stats/contributors"],
            capture_output=True, text=True,
        )
        out = proc.stdout
        status_line = out.splitlines()[0] if out else ""
        header, _, body = out.replace("\r\n", "\n").partition("\n\n")
        if proc.returncode == 0 and " 200" in status_line and body.strip():
            data = json.loads(body)
            break
        print("GitHub is computing the statistics, retrying ...")
        time.sleep(5)
    else:
        raise RuntimeError("Could not fetch contributor statistics")

    result = [
        (c["author"]["login"], c["author"]["avatar_url"], c["total"])
        for c in data
        if c["author"] is not None
    ]
    return sorted(result, key=lambda x: x[2], reverse=True)


def download_avatar(login, url, cache_dir, size=460):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{login}.png"
    if not path.exists():
        sep = "&" if "?" in url else "?"
        resp = requests.get(f"{url}{sep}s={size}", timeout=30)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.save(path)
    return Image.open(path).convert("RGB")


def is_identicon(img):
    """Detect GitHub's auto-generated identicon avatars.

    Those consist of a light grey background (#F0F0F0) with a 5x5,
    left-right symmetric pattern in one single colour.
    """
    arr = np.asarray(img.resize((210, 210), Image.NEAREST)).astype(int)
    pixels = arr.reshape(-1, 3)
    bg = np.all(np.abs(pixels - 240) <= 3, axis=1)
    if bg.mean() < 0.1:
        return False
    fg = pixels[~bg]
    if len(fg) == 0:
        return True
    # all non-background pixels share (nearly) one colour
    dominant = np.median(fg, axis=0)
    same = np.all(np.abs(fg - dominant) <= 10, axis=1)
    if (bg.sum() + same.sum()) / len(pixels) < 0.98:
        return False
    # the pattern is mirrored left-right
    return np.abs(arr - arr[:, ::-1]).mean() < 5


def circular(img, size, supersample=4):
    """Crop image into an anti-aliased circle (RGBA)."""
    big = size * supersample
    img = img.resize((big, big), Image.LANCZOS).convert("RGBA")
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    img.putalpha(mask)
    return img.resize((size, size), Image.LANCZOS)


def assemble(avatars, columns, size, gap, background):
    n = len(avatars)
    rows = math.ceil(n / columns)
    width = columns * size + (columns + 1) * gap
    height = rows * size + (rows + 1) * gap
    canvas = Image.new("RGBA", (width, height), background)
    for i, av in enumerate(avatars):
        row, col = divmod(i, columns)
        # center the last (incomplete) row
        n_in_row = min(columns, n - row * columns)
        offset = (columns - n_in_row) * (size + gap) // 2
        x = gap + offset + col * (size + gap)
        y = gap + row * (size + gap)
        canvas.alpha_composite(av, (x, y))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-commits", type=int, default=3)
    parser.add_argument("--columns", type=int, default=12)
    parser.add_argument("--size", type=int, default=120, help="avatar diameter (px)")
    parser.add_argument("--gap", type=int, default=12, help="spacing (px)")
    parser.add_argument("--background", default="transparent",
                        help="'transparent' or a colour such as 'white'")
    parser.add_argument("--output", default="img/geopandas-contributors.png")
    parser.add_argument("--cache-dir", default=".avatar_cache")
    args = parser.parse_args()

    contributors = fetch_contributor_stats(REPO)
    selected = [
        c for c in contributors
        if c[2] >= args.min_commits and c[0] not in EXCLUDED
        and not c[0].endswith("[bot]")
    ]
    print(f"{len(selected)} contributors with >= {args.min_commits} commits")

    avatars, skipped = [], []
    for login, url, total in selected:
        img = download_avatar(login, url, Path(args.cache_dir))
        if is_identicon(img):
            skipped.append(login)
            continue
        avatars.append(circular(img, args.size))
    print(f"Skipped {len(skipped)} default identicon avatars: {', '.join(skipped)}")

    bg = (0, 0, 0, 0) if args.background == "transparent" else args.background
    canvas = assemble(avatars, args.columns, args.size, args.gap, bg)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"Saved {len(avatars)} avatars to {args.output} ({canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()
