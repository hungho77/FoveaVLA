"""Build the FoveaVLA training store for an SO101 left-arm dataset (drawer/red-block, or the merged 3-task set).

For every frame t of every episode it writes, at 224x224:
  full   - top RGB letterboxed (base_0_rgb)
  crop   - foveal crop of the top RGB around the interaction box at t (left_wrist_0_rgb slot), with the paper's crop
           sampling: 10% full image, 45% jittered, 45% exact, context scale 1.5, seeded per sample
  wrist  - wrist RGB letterboxed (only for the pi0.5 top+wrist baseline; skipped with --no-wrist)
  depth  - metric depth (m) for the full view and the crop, nearest-sampled on the same grids, f16 [2,224,224]
  qual   - depth validity for both views, u8 [2,224,224]
plus meta.parquet: episode/frame/task index, state, crop mode/bbox, future box (t+OFFSET) and its mask, and
store.json with the task strings ("prompts", indexed by task_index; "prompt" is the first, for single-task readers).
With boxes from build_focus_boxes.py, meta also holds `future_focus`: what the subtask at t+OFFSET looks at, an index
into store.json "foci" (-1 where the future box is invalid), the target of a gaze model's focus output; and
`gaze_point`: where the target of the subtask at t is, for the targets a client can measure (MEASURED: the two cubes,
by colour), xy normalized to the top view, NaN elsewhere - the anchor of a reach model's actions
(foveavla.shared.spatial.encode_reach). --add-focus adds both to an existing store without rendering anything.
Crop rendering and depth sampling reuse the official droid_foveation / foveavla functions unchanged.

Run from the repo root with PYTHONPATH=src:packages/foveavla-client/src:examples/so101 (see README.md).
"""
import argparse, glob, json, math, os, sys, types
from concurrent.futures import ProcessPoolExecutor
import av, numpy as np, pandas as pd

sys.modules.setdefault("lmdb", types.ModuleType("lmdb"))  # repack_direct imports lmdb at module level; unused here
from droid_foveation import repack_direct as rd  # noqa: E402
from foveavla.policies.so101_policy import FOCI  # noqa: E402
from foveavla.shared.fast_foundation_depth import _sample_aligned_depth  # noqa: E402

OUT = 224
OFFSET = 8  # future box offset = replan interval (code default)
MEASURED = ("red cube", "blue cube")  # foci with a locator on the client (foveavla_client.gaze.RED, BLUE)
CROP_ARGS = argparse.Namespace(seed=0, context_scale=1.5, full_image_probability=0.10, jitter_probability=0.45,
                               jitter_center_fraction=0.25, jitter_scale_min=1.0, jitter_scale_max=4.0 / 3.0)
# LeRobot depth dequantization (lerobot/datasets/depth_utils.py), parameters from meta/info.json
DEPTH_QMAX = 4095


def dequantize(code, info):
    lo, hi, shift = info["video.depth_min"], info["video.depth_max"], info["video.shift"]
    norm = code.astype(np.float32) / DEPTH_QMAX
    if info["video.use_log"]:
        lmin, lmax = math.log(lo + shift), math.log(hi + shift)
        depth = np.exp(norm * (lmax - lmin) + lmin) - shift
    else:
        depth = norm * (hi - lo) + lo
    return depth.astype(np.float32), code > 0


def decode(path, t0, n, fmt):
    out = [None] * n
    with av.open(path) as c:
        st = c.streams.video[0]
        c.seek(int(max(t0 - 1.0, 0) / st.time_base), stream=st, backward=True)
        for fr in c.decode(st):
            i = int(round((fr.time - t0) * 30))
            if i < 0:
                continue
            if i >= n:
                break
            out[i] = fr.to_ndarray(format=fmt)
    missing = [i for i, x in enumerate(out) if x is None]
    for i in missing:  # repeat the previous frame for the (rare) dropped frame
        out[i] = out[i - 1] if i else next(x for x in out if x is not None)
    return out, len(missing)


def future_focus(boxes_dir, episode, n):
    """Per frame t: index in FOCI of what the subtask at t+OFFSET looks at; -1 without focus boxes or a valid box."""
    out = np.full(n, -1, np.int64)
    path, summary = f"{boxes_dir}/episode_{episode:03d}.parquet", f"{boxes_dir}/summary.csv"
    if not (os.path.exists(path) and os.path.exists(summary)):
        return out
    B = pd.read_parquet(path)
    if "phase" not in B:
        return out
    from build_focus_boxes import focus_name
    task = pd.read_csv(summary).set_index("episode").task[episode]
    names = np.array([FOCI.index(focus_name(task, p)) for p in B["phase"]])
    valid = B["valid"].to_numpy()
    out[: n - OFFSET] = np.where(valid[OFFSET:n], names[OFFSET:n], -1)
    return out


def gaze_points(boxes_dir, episode, n):
    """Per frame t: where the target of the subtask at t is (xy normalized to the view) when it is one of MEASURED
    and was located by colour; NaN otherwise. The point is the target itself from the first frame of the subtask,
    not the window on its way there: a locator finds the target as soon as the focus changes."""
    out = np.full((n, 2), np.nan, np.float32)
    path, summary = f"{boxes_dir}/episode_{episode:03d}.parquet", f"{boxes_dir}/summary.csv"
    if not (os.path.exists(path) and os.path.exists(summary)):
        return out
    B = pd.read_parquet(path)
    if "phase" not in B:
        return out
    from build_focus_boxes import FOCUS, focus_name
    row = pd.read_csv(summary).set_index("episode").loc[episode]
    for phase in B["phase"].unique():
        role = FOCUS[row.task][phase]
        if focus_name(row.task, phase) not in MEASURED or row.get("from_tip") == role or f"{role}_x1" not in B:
            continue
        at = (B["phase"] == phase).to_numpy()[:n] & B["valid"].to_numpy()[:n]
        box = B.loc[:, [f"{role}_{c}" for c in ("x1", "y1", "x2", "y2")]].to_numpy(np.float32)[:n]
        out[at] = (box[at, :2] + box[at, 2:]) / 2
    return out


def add_focus(boxes_dir, out_dir):
    meta = pd.read_parquet(f"{out_dir}/meta.parquet")
    focus = np.full(len(meta), -1, np.int64)
    for e, g in meta.groupby("episode_index"):
        assert (g.frame_index.to_numpy() == np.arange(len(g))).all(), f"episode {e}: frames out of order"
        focus[g.index.to_numpy()] = future_focus(boxes_dir, int(e), len(g))
    assert not (focus >= 0)[~meta.future_mask.to_numpy()].any(), "focus where the future box is invalid"
    meta["future_focus"] = focus
    point = np.full((len(meta), 2), np.nan, np.float32)
    for e, g in meta.groupby("episode_index"):
        point[g.index.to_numpy()] = gaze_points(boxes_dir, int(e), len(g))
    meta["gaze_point"] = list(point)
    meta.to_parquet(f"{out_dir}/meta.parquet.tmp")
    os.replace(f"{out_dir}/meta.parquet.tmp", f"{out_dir}/meta.parquet")
    store = json.load(open(f"{out_dir}/store.json")) | {"foci": list(FOCI)}
    json.dump(store, open(f"{out_dir}/store.json.tmp", "w"), indent=1)
    os.replace(f"{out_dir}/store.json.tmp", f"{out_dir}/store.json")
    print("future_focus:", pd.Series(focus).map(lambda k: FOCI[k] if k >= 0 else "-").value_counts().to_dict())
    print(f"gaze_point: {np.isfinite(point[:, 0]).mean():.3f} of the frames")


def process(job):
    root, row, offset0, boxes_path, out_dir, info, key_prefix, wrist = job
    e, n = int(row["episode_index"]), int(row["length"])
    vids = {}
    for cam, fmt in (("top", "rgb24"), ("wrist", "rgb24"), ("top_depth", "gray12le")):
        if cam == "wrist" and not wrist:
            continue
        k = f"videos/observation.images.{cam}"
        p = f"{root}/{k}/chunk-{int(row[k + '/chunk_index']):03d}/file-{int(row[k + '/file_index']):03d}.mp4"
        vids[cam], miss = decode(p, float(row[k + "/from_timestamp"]), n, fmt)
        if miss > 2:
            raise RuntimeError(f"episode {e} {cam}: {miss} missing frames")
    B = pd.read_parquet(boxes_path) if os.path.exists(boxes_path) else None
    box = B[["x1", "y1", "x2", "y2"]].to_numpy(np.float32) if B is not None else np.full((n, 4), np.nan, np.float32)
    valid = B["valid"].to_numpy() if B is not None else np.zeros(n, bool)
    views = ("full", "crop", "depth", "qual") + ("wrist",) * wrist
    mm = {k: np.load(f"{out_dir}/{k}.npy", mmap_mode="r+") for k in views}
    meta = []
    for t in range(n):
        g = offset0 + t
        img = vids["top"][t]
        key = f"{key_prefix}--{e}--{t}"
        if valid[t]:
            mode, cb = rd.choose_crop(img.shape, box[t], key, CROP_ARGS)
        else:
            mode, cb = rd.CROP_MODE_FULL, (0, 0, img.shape[1], img.shape[0])
        mm["full"][g] = rd.resize_with_pad(img, OUT)
        mm["crop"][g] = rd.resize_with_pad(img, OUT) if mode == rd.CROP_MODE_FULL else rd.render_square_crop(img, cb, OUT)
        if wrist:
            mm["wrist"][g] = rd.resize_with_pad(vids["wrist"][t], OUT)
        depth, dvalid = dequantize(vids["top_depth"][t], info)
        fd, fv = _sample_aligned_depth(depth, dvalid, OUT, crop_bbox=None)
        cd, cv = (fd, fv) if mode == rd.CROP_MODE_FULL else _sample_aligned_depth(depth, dvalid, OUT, crop_bbox=cb)
        mm["depth"][g] = np.stack([fd, cd]).astype(np.float16)
        mm["qual"][g] = np.stack([fv, cv]).astype(np.uint8)
        f = t + OFFSET
        fmask = bool(f < n and valid[f])
        meta.append(dict(index=g, episode_index=e, frame_index=t, crop_mode=int(mode), crop_bbox=list(map(int, cb)),
                         box_valid=bool(valid[t]), future_box=(box[f] if fmask else np.zeros(4, np.float32)).tolist(),
                         future_mask=fmask))
    for m in mm.values():
        m.flush()
    return pd.DataFrame(meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    # Seeds the per-sample crop sampling; the drawer/red-block store used "so101_drawer".
    ap.add_argument("--key-prefix", default="so101_drawer")
    ap.add_argument("--no-wrist", action="store_true", help="skip the wrist view (FoveaVLA does not read it)")
    ap.add_argument("--add-focus", action="store_true",
                    help="only add future_focus and gaze_point to the store at --out")
    a = ap.parse_args()
    if a.add_focus:
        add_focus(a.boxes, a.out)
        return
    os.makedirs(a.out, exist_ok=True)
    info = json.load(open(f"{a.root}/meta/info.json"))["features"]["observation.images.top_depth"]["info"]
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.root}/meta/episodes/chunk-*/*.parquet"))])
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    N = int(eps["length"].sum())
    shapes = {"full": ((N, OUT, OUT, 3), np.uint8), "crop": ((N, OUT, OUT, 3), np.uint8),
              "wrist": ((N, OUT, OUT, 3), np.uint8), "depth": ((N, 2, OUT, OUT), np.float16),
              "qual": ((N, 2, OUT, OUT), np.uint8)}
    if a.no_wrist:
        del shapes["wrist"]
    for k, (shape, dt) in shapes.items():
        np.lib.format.open_memmap(f"{a.out}/{k}.npy", mode="w+", dtype=dt, shape=shape).flush()
    offsets = np.concatenate([[0], eps["length"].cumsum().to_numpy()[:-1]])
    jobs = [(a.root, r, int(o), f"{a.boxes}/episode_{int(r['episode_index']):03d}.parquet", a.out, info, a.key_prefix,
             not a.no_wrist)
            for (_, r), o in zip(eps.iterrows(), offsets)]
    metas = []
    with ProcessPoolExecutor(a.workers) as ex:
        for m in ex.map(process, jobs):
            metas.append(m)
            print(f"episode {int(m.episode_index.iloc[0])}: {len(m)} frames, box valid {m.box_valid.mean():.2f}, "
                  f"future mask {m.future_mask.mean():.2f}", flush=True)
    meta = pd.concat(metas).sort_values("index").reset_index(drop=True)
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "index", "task_index",
                                                "observation.state", "action"])
                    for f in sorted(glob.glob(f"{a.root}/data/chunk-*/*.parquet"))]).sort_values("index")
    assert (df["index"].to_numpy() == meta["index"].to_numpy()).all(), "store index != dataset index"
    meta["state"] = df["observation.state"].to_numpy()
    meta["action"] = df["action"].to_numpy()
    meta["task_index"] = df["task_index"].to_numpy()
    meta["future_focus"] = np.concatenate([future_focus(a.boxes, int(r["episode_index"]), int(r["length"]))
                                           for _, r in eps.iterrows()])
    meta["gaze_point"] = list(np.concatenate([gaze_points(a.boxes, int(r["episode_index"]), int(r["length"]))
                                              for _, r in eps.iterrows()]))
    meta.to_parquet(f"{a.out}/meta.parquet")
    tasks = pd.read_parquet(f"{a.root}/meta/tasks.parquet")
    prompts = tasks.sort_values("task_index").index.tolist()
    assert sorted(tasks["task_index"]) == list(range(len(tasks))), "task_index must be 0..T-1"
    top = json.load(open(f"{a.root}/meta/info.json"))["features"]["observation.images.top"]["shape"]
    json.dump({"frames": N, "episodes": len(eps), "offset": OFFSET, "prompt": prompts[0], "prompts": prompts,
               "key_prefix": a.key_prefix, "crop_args": vars(CROP_ARGS), "image_size": [top[1], top[0]], "foci": list(FOCI)}, open(f"{a.out}/store.json", "w"), indent=1)
    print("done", N)


if __name__ == "__main__":
    main()
