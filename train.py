"""Train atlas-mini-h on ATLAS 15k, on one GPU.

    python train.py --out runs/atlas-mini-h

1. windows  reads the surfaces of ATLAS 15k from the Hugging Face Hub and keeps, for every surface, the two 128^3
            chunks of its scan holding the most of its nodes. Chunks in 1 of 11 tiles of 1024^3 are held out for
            validation; training chunks stay 256 voxels away from them.
2. build    makes every window once into <out>/windows: the CT read from the public scan, and the targets drawn from
            all the surfaces crossing it (band 3 voxels wide, kept apart between neighbouring sheets; dark background;
            surface normal).
3. train    12k steps with the backbone frozen, then 8k steps with its last 4 blocks trained too; the EMA weights
            with the best validation dice are written to <out>/atlas-mini-h.safetensors.
Each stage is skipped when its output exists, so the command can be restarted.
"""
import argparse
import hashlib
import json
import math
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import UNFROZEN, AtlasMiniH, predict

DATASET = "Qualzz20/ATLAS-15k"
SIDE, MARGIN, SUB, JUMP = 128, 8, 4, 6.      # window, context drawn around it, samples per grid cell, cut edges
PER_SURFACE, LEAST = 2, 800                  # windows per surface, nodes needed in a window
HALF, SHELL, LATERAL, NEAR_NORMAL = 3., 4.5, 1.2, 2.5
TILE, GUARD, VALIDATION = 1024, 256, 600


# ------------------------------------------------------------------ surfaces
def surfaces():
    from datasets import load_dataset
    data = load_dataset(DATASET, split="train")
    return data.remove_columns([c for c in ("flatten",) if c in data.column_names])


def grid(table, i):
    """Nodes (rows, cols, 3) as x y z voxels of the scan; -1 where the surface has no node."""
    out = []
    for a in "xyz":
        rows = table.slice(i, 1).column(a)[0].values
        out.append(rows.flatten().to_numpy(zero_copy_only=False).reshape(len(rows), -1))
    return np.stack(out, -1).astype(np.float32)


def held(scroll, tile):
    tag = "/".join((scroll, *map(str, tile))).encode()
    return int.from_bytes(hashlib.blake2s(tag, digest_size=4).digest(), "little") % 11 == 0


def split(scroll, low):
    if held(scroll, tuple(a // TILE for a in low)):
        return "validation"
    ranges = [range((a - GUARD) // TILE, (a + SIDE + GUARD - 1) // TILE + 1) for a in low]
    return None if any(held(scroll, t) for t in product(*ranges)) else "train"


def choose_windows(data, out):
    path = out / "windows.json"
    if path.exists():
        return json.loads(path.read_text())
    table, chosen = data.data.table, {}
    scrolls, scans = (table.column(c).to_pylist() for c in ("scroll", "scan"))
    for i in range(len(data)):
        g = grid(table, i)
        nodes = g[(g >= 0).all(-1)]
        counts = Counter(map(tuple, (nodes // SIDE).astype(int) * SIDE))
        for low, n in counts.most_common(PER_SURFACE):
            if n >= LEAST:
                chosen[(scrolls[i], tuple(int(v) for v in low))] = scans[i]
        if i % 1000 == 0:
            print(f"surface {i}/{len(data)}, windows {len(chosen)}", flush=True)
    jobs = [dict(scroll=s, scan=scan, low=[int(v) for v in low], part=split(s, low)) for (s, low), scan in chosen.items()]
    jobs = [j for j in jobs if j["part"]]
    random.Random(0).shuffle(jobs)
    validation = [j for j in jobs if j["part"] == "validation"][:VALIDATION]
    jobs = validation + [j for j in jobs if j["part"] == "train"]
    path.write_text(json.dumps(jobs))
    print(f"windows: {len(validation)} validation, {len(jobs) - len(validation)} training", flush=True)
    return jobs


# ------------------------------------------------------------------ CT of the public scans
SPECS = {}


def fetch(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except OSError:
            pass
        time.sleep(1 + attempt)
    raise RuntimeError(url)


def read_ct(scan, low):
    """uint8 (z, y, x) block of SIDE^3 at low (x y z) of a zarr v2 array over https."""
    if scan not in SPECS:
        spec = json.loads(fetch(f"{scan}/.zarray"))
        codec = None
        if spec.get("compressor"):
            from numcodecs import get_codec
            codec = get_codec(spec["compressor"])
        SPECS[scan] = (np.array(spec["chunks"]), spec.get("dimension_separator", "."), codec)
    chunk, separator, codec = SPECS[scan]
    low = np.asarray(low[::-1])
    out = np.zeros((SIDE,) * 3, np.uint8)

    def one(index):
        body = fetch(f"{scan}/{separator.join(map(str, index))}")
        if body is None:
            return index, None
        return index, np.frombuffer(codec.decode(body) if codec else body, np.uint8).reshape(chunk)

    keys = product(*(range(a // c, (a + SIDE - 1) // c + 1) for a, c in zip(low, chunk)))
    with ThreadPoolExecutor(8) as pool:
        for index, block in pool.map(one, keys):
            if block is not None:
                start = np.array(index) * chunk
                lo, hi = np.maximum(start, low), np.minimum(start + chunk, low + SIDE)
                out[tuple(slice(a, b) for a, b in zip(lo - low, hi - low))] = \
                    block[tuple(slice(a, b) for a, b in zip(lo - start, hi - start))]
    return out


# ------------------------------------------------------------------ targets
def draw(place, valid, lower, upper):
    """Points (x y z) every half voxel and their cell normals, for grid cells near [lower, upper)."""
    a, b, c, d = place[:-1, :-1], place[1:, :-1], place[:-1, 1:], place[1:, 1:]
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        ok &= np.linalg.norm(p - q, axis=-1) < JUMP
    ok &= ((a >= lower - 2) & (a < upper + 2)).all(-1)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    normal = np.cross(b - a + d - c, c - a + d - b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    t = (np.arange(SUB, dtype=np.float32) + .5) / SUB
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    points = (a[:, None] * (1 - u) * (1 - v) + b[:, None] * u * (1 - v) + c[:, None] * (1 - u) * v
              + d[:, None] * u * v).reshape(-1, 3)
    return points, np.repeat(normal, SUB * SUB, axis=0)


def merged(drawn):
    """One id per physical surface: overlapping patches (30 points within 1.5 voxels) are joined."""
    root = list(range(len(drawn)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    trees = [cKDTree(p) for p, _ in drawn]
    for i, j in ((i, j) for i in range(len(drawn)) for j in range(i + 1, len(drawn))):
        if find(i) != find(j):
            small, big = (i, j) if len(drawn[i][0]) <= len(drawn[j][0]) else (j, i)
            close = np.isfinite(trees[big].query(drawn[small][0][::4], distance_upper_bound=1.5)[0]).sum()
            if close >= 30:
                root[find(i)] = find(j)
    return [find(i) for i in range(len(drawn))]


def targets(ct, drawn):
    """band target (0..1), code (0 unsupervised, 1 surface, 2 between two sheets, 3 dark background), normal."""
    size = SIDE + 2 * MARGIN
    core = (slice(MARGIN, -MARGIN),) * 3
    ids = merged(drawn)
    mask = np.zeros((size,) * 3, bool)
    owner = np.full((size,) * 3, -1, np.int16)
    seed = np.zeros((3, size, size, size), np.float32)
    voxels = {}
    for k, (points, normals) in enumerate(drawn):
        x, y, z = points.T
        mask[z, y, x], owner[z, y, x], seed[:, z, y, x] = True, ids[k], normals.T
        voxels.setdefault(ids[k], []).append(points[:, ::-1])
    voxels = {sid: np.unique(np.concatenate(v), axis=0) for sid, v in voxels.items()}
    distance, index = nd.distance_transform_edt(~mask, return_indices=True)
    d1, index = distance[core].astype(np.float32), index[(slice(None), *core)]
    nearest = seed[:, index[0], index[1], index[2]]
    nid = owner[index[0], index[1], index[2]]
    offset = np.indices((SIDE,) * 3) + MARGIN - index
    along = offset[2] * nearest[0] + offset[1] * nearest[1] + offset[0] * nearest[2]
    known = (nearest ** 2).sum(0) > .25
    facing = np.where(known, d1 ** 2 - along ** 2 <= LATERAL ** 2, d1 <= 1.5)
    d2 = np.full((SIDE,) * 3, np.inf, np.float32)
    region = d1 <= SHELL
    for sid in voxels:
        others = [v for t, v in voxels.items() if t != sid]
        where = region & (nid == sid)
        if others and where.any():
            d2[where] = cKDTree(np.concatenate(others)).query(np.argwhere(where) + MARGIN,
                                                               distance_upper_bound=SHELL + HALF)[0]
    target = np.clip(np.minimum(1 - d1 / HALF, (d2 - d1) / HALF), 0, 1)
    code = np.where(region & facing, np.where(d2 - d1 < HALF, 2, 1), 0).astype(np.uint8)
    sheet = ct[d1 <= 1.]
    dark = ct < .5 * float(np.median(sheet)) if sheet.size else np.zeros_like(ct, bool)
    code[(code == 0) & (d1 > SHELL) & dark] = 3
    normal = np.where(((d1 <= NEAR_NORMAL) & facing)[None], np.rint(127 * nearest), 0).astype(np.int8)
    return np.rint(255 * target).astype(np.uint8), code, normal


WORKER = {}


def build_one(job):
    path = WORKER["out"] / job["part"] / f"{job['scroll']}_{job['low'][0]:05d}_{job['low'][1]:05d}_{job['low'][2]:05d}.npz"
    if path.exists() or path.with_suffix(".skip").exists():
        return
    data, boxes = WORKER["data"], WORKER["boxes"]
    low = np.asarray(job["low"])
    lower, upper = low - MARGIN, low + SIDE + MARGIN
    near = np.flatnonzero((WORKER["scroll"] == job["scroll"]) & (boxes[:, 0] < upper).all(1) & (boxes[:, 1] + 1 > lower).all(1))
    ct = read_ct(job["scan"], job["low"])
    drawn = []
    if (ct == 0).mean() <= .5:
        for i in near:
            g = grid(data.data.table, int(i))
            points, normals = draw(g, (g >= 0).all(-1), lower, upper)
            local = np.rint(points - lower).astype(int)
            keep = ((local >= 0) & (local < SIDE + 2 * MARGIN)).all(1)
            if keep.sum() >= 50:
                drawn.append((local[keep], normals[keep]))
    if not drawn:
        path.with_suffix(".skip").touch()
        return
    target, code, normal = targets(ct, drawn)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, ct=ct, target=target, code=code, normal=normal)
    temporary.rename(path)


def start_worker(out):
    WORKER["out"], WORKER["data"] = out, surfaces()
    table = WORKER["data"].data.table
    WORKER["boxes"] = np.stack([np.array(table.column(c).to_pylist()) for c in ("box_min_xyz", "box_max_xyz")], 1)
    WORKER["scroll"] = np.array(table.column("scroll").to_pylist())


def build_windows(jobs, out, workers):
    for part in ("train", "validation"):
        (out / part).mkdir(parents=True, exist_ok=True)
    with Pool(workers, initializer=start_worker, initargs=(out,)) as pool:
        for n, _ in enumerate(pool.imap_unordered(build_one, jobs, chunksize=4)):
            if n % 500 == 0:
                print(f"built {n}/{len(jobs)} windows", flush=True)


# ------------------------------------------------------------------ training
class Windows(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index]) as item:
            ct, target, code, normal = item["ct"], item["target"], item["code"], item["normal"]
        rng = np.random.default_rng()
        normal = normal.astype(np.float32) / 127
        for axis in range(3):                          # array axes z, y, x; normal components x, y, z
            if rng.random() < .5:
                ct, target, code = (np.flip(v, axis) for v in (ct, target, code))
                normal = np.flip(normal, axis + 1).copy()
                normal[2 - axis] *= -1
        if rng.random() < .5:                          # exchange x and y; z stays the scroll axis
            ct, target, code = (v.swapaxes(1, 2) for v in (ct, target, code))
            normal = normal.swapaxes(2, 3)[[1, 0, 2]]
        ct = ct.astype(np.float32)
        if rng.random() < .5:
            ct = 255 * np.power(ct / 255, rng.uniform(.8, 1.25)) * rng.uniform(.85, 1.15)
            ct = np.clip(ct + rng.normal(0, rng.uniform(0, 6), ct.shape), 0, 255).astype(np.float32)
        return tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in (ct, target, code, normal))


@torch.no_grad()
def evaluate(model, paths):
    """dice of band >= 0.5 against target >= 0.5 on supervised voxels, and share of surface centres found."""
    model.eval()
    inter = pred = true = centre = centres = 0
    for path in paths:
        with np.load(path) as item:
            band = predict(model, item["ct"])[0] >= .5
            t, c = item["target"] / 255, item["code"]
        on, sup, truth = band & (c > 0), c > 0, (t >= .5) & (c > 0)
        inter, pred, true = inter + (on & truth).sum(), pred + on.sum(), true + truth.sum()
        centre, centres = centre + (band & (t >= .99) & sup).sum(), centres + ((t >= .99) & sup).sum()
    return dict(dice=float(2 * inter / max(pred + true, 1)), centre=float(centre / max(centres, 1)))


def batches(paths, batch, workers):
    while True:
        yield from DataLoader(Windows(paths), batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                              pin_memory=True)


def train(args):
    from safetensors.torch import save_file
    paths = sorted(p for p in (args.out / "windows" / "train").glob("*.npz") if ".tmp" not in p.name)
    validation = sorted(p for p in (args.out / "windows" / "validation").glob("*.npz") if ".tmp" not in p.name)
    validation = validation[:args.validation]
    print(f"training windows {len(paths)}, validation windows {len(validation)}", flush=True)
    torch.manual_seed(0)
    model = AtlasMiniH(grad_checkpointing=True).cuda()
    released = model.released_state().keys()
    parameters = dict(model.named_parameters())
    ema = {k: parameters[k].detach().clone() for k in released if k in parameters}
    weights = torch.tensor([0., 1., args.separation, args.background]).cuda()
    stream, best, step = batches(paths, args.batch, args.workers), -1., 0
    for phase, (steps, blocks, rate) in enumerate(((args.frozen_steps, 0, 1.5e-3), (args.steps - args.frozen_steps, UNFROZEN, 5e-4))):
        model.set_trainable_blocks(blocks)
        tuned = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
        groups = [dict(params=list(model.decoder.parameters()), lr=rate)] + ([dict(params=tuned, lr=1e-4)] if tuned else [])
        trainable = [p for g in groups for p in g["params"]]
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1., (s + 1) / 300) * (
            .02 + .98 * .5 * (1 + math.cos(math.pi * min(1., s / steps)))))
        started = time.time()
        for _ in range(steps):
            step += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.accum):
                ct, target, code, normal = (v.cuda(non_blocking=True) for v in next(stream))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    band, predicted = model(ct)
                w = weights[code.long()]
                loss = (F.binary_cross_entropy_with_logits(band[:, 0], target.float() / 255, reduction="none") * w).sum() \
                    / w.sum().clamp(min=1.)
                known = (normal ** 2).sum(1) > .25
                if known.any():
                    loss = loss + args.normal_weight * .5 * (1 - (predicted * normal).sum(1).abs().clamp(0, 1)[known]).mean()
                (loss / args.accum).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            schedule.step()
            decay = min(.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, kept in ema.items():
                    kept.lerp_(parameters[k], 1 - decay)
            if step % 100 == 0:
                print(f"{time.strftime('%H:%M:%S')} step {step} loss {loss.item():.4f} "
                      f"{(time.time() - started) / (step - (args.frozen_steps if phase else 0)):.2f} s/step", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                current = {k: parameters[k].detach().clone() for k in ema}
                with torch.no_grad():
                    for k, v in ema.items():
                        parameters[k].copy_(v)
                result = evaluate(model, validation)
                print(f"{time.strftime('%H:%M:%S')} EVAL step {step}: dice {result['dice']:.3f} "
                      f"centres found {result['centre']:.3f}", flush=True)
                if result["dice"] > best:
                    best = result["dice"]
                    save_file(model.released_state(), str(args.out / "atlas-mini-h.safetensors"))
                    (args.out / "best.json").write_text(json.dumps(dict(step=step, **result)))
                with torch.no_grad():
                    for k, v in current.items():
                        parameters[k].copy_(v)
    print("finished; best validation dice", round(best, 4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--frozen-steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--separation", type=float, default=10.)
    parser.add_argument("--background", type=float, default=.05)
    parser.add_argument("--normal-weight", type=float, default=.5)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-windows", type=int, help="build only this many windows (quick test)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = choose_windows(surfaces(), args.out)
    if args.max_windows:
        jobs = jobs[:args.max_windows // 10] + [j for j in jobs if j["part"] == "train"][:args.max_windows]
    build_windows(jobs, args.out / "windows", args.workers)
    train(args)


if __name__ == "__main__":
    main()
