#!/usr/bin/env python3
"""Render an XY + XZ projection thumbnail for a 3D pyramid (neuron/mesh dataset).

Reads per-feature colors from features.json and vertices from the OBJ meshes
(in parallel), projects to XY (top) and XZ (side) orthographic views side by
side, and saves a dark-background PNG matching the viewer's per-neuron coloring.

    render_3d_thumb.py <meshes_dir> <features.json> <out.png> [max_neurons] [--y-up]

The data's frame decides which way a panel's vertical axis runs. Image coordinates
have Y down, and that is the default: Y runs down the XY panel. A mesh in a Y-up
frame is drawn with `--y-up`, which leaves Y pointing up in the XY panel (without
it such a mesh stands on its head). The XZ panel has Z running down in both cases;
for a Y-up frame that is the view from above with X to the right.
"""
import argparse
import glob
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BG = "#080810"
CAP_VERTS = 1500  # subsample per neuron


def _read_one(args):
    path, color = args
    xs = []
    with open(path) as f:
        for line in f:
            if line[:2] == "v ":
                p = line.split()
                xs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line[:2] == "f ":
                break
    v = np.asarray(xs, dtype=np.float32)
    if len(v) > CAP_VERTS:
        v = v[np.random.default_rng(0).choice(len(v), CAP_VERTS, replace=False)]
    return v, color


def panels(y_up=False):
    """The two panels, each as (horizontal axis, vertical axis, vertical axis drawn downwards).

    XY: Y runs down the image for image coordinates, up for a Y-up frame. XZ: Z runs down in both.
    """
    return ((0, 1, not y_up), (0, 2, True))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Render an XY + XZ projection thumbnail for a 3D pyramid.")
    ap.add_argument("meshes_dir", help="folder of OBJ meshes")
    ap.add_argument("features_json", help="features.json with the per-feature colours")
    ap.add_argument("out_png", help="the PNG to write")
    ap.add_argument("max_neurons", nargs="?", type=int, default=1000, help="draw at most this many meshes (default: 1000)")
    ap.add_argument("--y-up", action="store_true",
                    help="the data's Y axis points up (a mesh frame, not image coordinates): draw the XY panel with Y up")
    return ap.parse_args(argv)


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = parse_args(argv)
    meshes_dir, features_json, out_png, max_neurons = args.meshes_dir, args.features_json, args.out_png, args.max_neurons

    feats = json.load(open(features_json)).get("features", [])
    # key colors by body_id (connectomes) AND feature id (HRA organs = OBJ stem)
    col = {}
    for f in feats:
        c = f["properties"].get("color", "#888888")
        bid = f["properties"].get("body_id")
        if bid is not None:
            col[str(bid)] = c
        if f.get("id"):
            col[str(f["id"])] = c

    objs = [p for p in sorted(glob.glob(meshes_dir + "/*.obj")) if Path(p).stem in col]
    if not objs:
        objs = sorted(glob.glob(meshes_dir + "/*.obj"))
    if len(objs) > max_neurons:
        objs = random.Random(0).sample(objs, max_neurons)

    tasks = [(p, col.get(Path(p).stem, "#888888")) for p in objs]
    pts, cols = [], []
    with ProcessPoolExecutor() as ex:
        for v, color in ex.map(_read_one, tasks, chunksize=8):
            if len(v):
                pts.append(v)
                cols.extend([color] * len(v))
    P = np.vstack(pts)
    cols = np.array(cols)
    print(f"  {len(objs)} neurons, {len(P):,} points")

    fig, axs = plt.subplots(1, 2, figsize=(8, 4), facecolor=BG)
    for ax, (i, j, down) in zip(axs, panels(args.y_up)):  # XY, XZ
        order = np.random.default_rng(0).permutation(len(P))  # avoid draw-order color bias
        ax.scatter(P[order, i], P[order, j], c=cols[order], s=1.1, alpha=0.6,
                   marker=".", linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(BG)
        if down:
            ax.invert_yaxis()
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.015)
    fig.savefig(out_png, dpi=110, facecolor=BG)
    print(f"  wrote {out_png}")


if __name__ == "__main__":
    main()
