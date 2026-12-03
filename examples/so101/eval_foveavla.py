"""Open-loop eval of a FoveaVLA-SO101 checkpoint on held-out episodes.

Queries every REPLAN frames. The crop at each query comes from one of these sources:
  self - the box the model predicted at the previous query (the first query sees the full frame), as on the robot;
  gt   - an exact crop around the labelled interaction box at t (full frame where the label is invalid);
  full - no fovea: the crop slot shows the full frame at every query (as in a tenth of the training samples).
Reports action-chunk MAE against the recorded absolute actions, and IoU of the predicted future box against the
label at t+REPLAN where that label is valid.

It also reports the error in millimetres: the distance between where the predicted and the recorded joint targets
put the hand (forward kinematics, foveavla.shared.spatial) - over the executed steps of every query (hand_mm), over
the queries of the last second before a grasp or release (near), and at the grasp / release frame itself, from the
query that executes it (now) and from the query before (ahead, 8-15 steps earlier). The grasp and release frames
come from summary.csv of the focus boxes.

--episodes picks other episodes than the single-task held-out set, each prompted with its own task. With --steps the
summary also holds the open-loop MSE/MAE of openpi's scripts/eval_so101_open_loop.py (the gr00t protocol: chunks tiled
over the first --steps frames, one error per episode, mean over episodes), for comparison with the pi0.5 runs.

A model with a motion stream gets the motion image of the full view against the frame --motion-lag steps earlier (a
still image at the start of the episode); --motion off hides the stream from the model instead.
A model with the spatial state gets the region of the full view its crop shows (none at the first self query), from
which the policy computes the gaze offset; --gaze off hides the gaze from the model instead.

A gaze model (foveavla_client.gaze: focus, recall box, foveal box) is run as on the robot in the self mode: a
GazeController turns its outputs into the box of the next crop, correcting the recalled box with the colour locators
of the two cubes (--locators off: none) and with the foveal box (--foveal-box off: not used), and holding it. A third
mode, shift, crops around the labelled box displaced by a random offset of up to --shift pixels and reports how far
the foveal box is from the label: whether the model measures where the target is in its fovea. Per query the csv
holds the focus, and the centre error in pixels of the recall box, of the foveal box and of the gaze (the box the next
crop uses); summary.json adds their medians per mode and per focus.

A reach model (foveavla.shared.spatial.encode_reach) also gets the pixel where the target was measured: in the self
mode what the GazeController measured (its locators), in the other modes the store's gaze point (the labelled cube);
--reach off sends none, so the model acts by joint deltas everywhere. The csv says per query whether the actions were
anchored to a target. hand_end_mm is the hand error at the last step of the chunk.

Run from the repo root with PYTHONPATH=src:packages/foveavla-client/src:examples/so101 (see README.md).
"""
import argparse, dataclasses, glob, json, os
import numpy as np, pandas as pd

import build_store as bs
from build_store import rd, _sample_aligned_depth
from foveavla.policies import policy_config, so101_policy
from foveavla.shared import motion as _motion
from foveavla.shared import spatial as _spatial
from foveavla.training import config as _config
from foveavla_client import gaze as _gaze

REPLAN = 8
LOCATORS = {so101_policy.FOCI.index("red cube"): _gaze.RED, so101_policy.FOCI.index("blue cube"): _gaze.BLUE}


def centre_px(box, shape):
    return np.array([(box[0] + box[2]) / 2 * shape[1], (box[1] + box[3]) / 2 * shape[0]])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def obs_for(img, depth, dvalid, state, prompt, box, earlier=None, motion_on=True, gaze_on=True, point=None):
    if box is None:
        mode, cb = rd.CROP_MODE_FULL, (0, 0, img.shape[1], img.shape[0])
    else:
        mode, cb = rd.CROP_MODE_EXACT, rd.exact_crop_bbox(img.shape, box, bs.CROP_ARGS.context_scale)
    full = rd.resize_with_pad(img, bs.OUT)
    crop = full if mode == rd.CROP_MODE_FULL else rd.render_square_crop(img, cb, bs.OUT)
    fd, fv = _sample_aligned_depth(depth, dvalid, bs.OUT, crop_bbox=None)
    cd, cv = (fd, fv) if mode == rd.CROP_MODE_FULL else _sample_aligned_depth(depth, dvalid, bs.OUT, crop_bbox=cb)
    region = np.asarray(cb, np.float32) / np.tile(np.asarray(img.shape[1::-1], np.float32), 2)
    extra = {"observation/foveal_region": np.full(4, np.nan, np.float32) if mode == rd.CROP_MODE_FULL else region,
             "observation/gaze_mask": gaze_on,
             "observation/gaze_point": np.full(2, np.nan, np.float32) if point is None else np.asarray(point, np.float32)}
    if earlier is not None:
        extra |= {"observation/motion_image": _motion.motion_image(full, rd.resize_with_pad(earlier, bs.OUT)),
                 "observation/motion_image_mask": motion_on}
    return extra | {
        "observation/exterior_image_1_left": full,
        "observation/foveal_image": crop,
        "observation/joint_position": state[:5],
        "observation/gripper_position": state[5:6],
        "observation/metric_depth_full": fd,
        "observation/metric_depth_crop": cd,
        "observation/pointmap_quality_full": fv.astype(np.float32),
        "observation/pointmap_quality_crop": cv.astype(np.float32),
        "prompt": prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="foveavla_so101_single")
    ap.add_argument("--modes", default="self,gt")
    ap.add_argument("--episodes", type=int, nargs="+", default=list(_config.SO101_HELDOUT_EPISODES))
    ap.add_argument("--steps", type=int, default=None, help="also report the tiled open-loop MSE/MAE over this many frames")
    ap.add_argument("--norm-std", type=float, default=None, help="absolute action std, for the normalized MAE")
    ap.add_argument("--motion-lag", type=int, default=REPLAN, help="frame lag of the motion image (motion models)")
    ap.add_argument("--motion", choices=("on", "off"), default="on", help="off: hide the motion stream from the model")
    ap.add_argument("--gaze", choices=("on", "off"), default="on", help="off: hide the gaze (spatial models)")
    ap.add_argument("--locators", choices=("on", "off"), default="on", help="gaze models: colour locators of the cubes")
    ap.add_argument("--foveal-box", choices=("on", "off"), default="on", help="gaze models: correct with the foveal box")
    ap.add_argument("--shift", type=float, default=45.0, help="gaze models, shift mode: largest crop offset in pixels")
    ap.add_argument("--reach", choices=("on", "off"), default="on", help="off: no measured target (reach models)")
    ap.add_argument("--homing", default=None, help="reach models: near,far in metres (the config's reach_homing)")
    ap.add_argument("--glide", type=float, default=0.0, help="gaze models: queries over which the box moves to a measured target")
    ap.add_argument("--search", choices=("on", "off"), default="on", help="gaze models: locators look in the whole view")
    ap.add_argument("--noise-seed", type=int, default=None, help="draw the action noise of each query from this seed")
    a = ap.parse_args()
    cfg = _config.get_config(a.config)
    if a.homing:
        homing = tuple(float(v) for v in a.homing.split(","))
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, reach_homing=homing))
    policy = policy_config.create_trained_policy(cfg, a.checkpoint)
    has_motion = getattr(cfg.model, "motion_image_key", None) is not None
    is_gaze = bool(getattr(cfg.data, "gaze_targets", False))
    is_reach = getattr(cfg.data, "reach_calibration", None) is not None
    rng = np.random.default_rng(0)
    calibration = _spatial.Calibration.load(so101_policy.LEFTARM_CALIBRATION)
    events = {}
    if os.path.exists(f"{a.boxes}/summary.csv"):
        sm = pd.read_csv(f"{a.boxes}/summary.csv")
        if {"grasp", "release"} <= set(sm.columns):
            events = {int(r.episode): {"grasp": int(r.grasp), "release": int(r.release)}
                      for r in sm.dropna(subset=["grasp", "release"]).itertuples()}
    info = json.load(open(f"{a.root}/meta/info.json"))["features"]["observation.images.top_depth"]["info"]
    prompts = pd.read_parquet(f"{a.root}/meta/tasks.parquet").sort_values("task_index").index.tolist()
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.root}/meta/episodes/chunk-*/*.parquet"))])
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "task_index", "observation.state", "action"])
                    for f in sorted(glob.glob(f"{a.root}/data/chunk-*/*.parquet"))])
    rows, tiled = [], []
    for e in a.episodes:
        r = eps[eps.episode_index == e].iloc[0]
        n = int(r["length"])
        vids = {}
        for cam, fmt in (("top", "rgb24"), ("top_depth", "gray12le")):
            k = f"videos/observation.images.{cam}"
            p = f"{a.root}/{k}/chunk-{int(r[k + '/chunk_index']):03d}/file-{int(r[k + '/file_index']):03d}.mp4"
            vids[cam], _ = bs.decode(p, float(r[k + "/from_timestamp"]), n, fmt)
        d = df[df.episode_index == e].sort_values("frame_index")
        state = np.stack(d["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(d["action"].to_numpy()).astype(np.float32)
        prompt = prompts[int(d["task_index"].iloc[0])]
        B = pd.read_parquet(f"{a.boxes}/episode_{e:03d}.parquet")
        gt_box = B[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
        gt_valid = B["valid"].to_numpy()
        focus_true = bs.future_focus(a.boxes, e, n)
        gaze_point = bs.gaze_points(a.boxes, e, n)
        shape = vids["top"][0].shape
        for mode in a.modes.split(","):
            if mode == "shift" and not is_gaze:
                continue
            prev, errs = None, []
            controller = _gaze.GazeController(LOCATORS if a.locators == "on" else None,
                                              use_foveal_box=a.foveal_box == "on", search=a.search == "on", glide=a.glide)
            for t in range(0, n, REPLAN):
                depth, dvalid = bs.dequantize(vids["top_depth"][t], info)
                box = prev if mode == "self" else (gt_box[t] if gt_valid[t] and mode != "full" else None)
                if mode == "shift" and box is not None:
                    half = (box[2:] - box[:2]) / 2
                    c = np.clip((box[:2] + box[2:]) / 2 + rng.uniform(-a.shift, a.shift, 2) / shape[1::-1], half, 1 - half)
                    box = np.concatenate([c - half, c + half]).astype(np.float32)
                earlier = vids["top"][max(t - a.motion_lag, 0)] if has_motion else None
                point = None
                if is_reach and a.reach == "on":
                    point = controller.measured if mode == "self" else gaze_point[t]
                    point = None if point is None or not np.all(np.isfinite(point)) else point
                obs = obs_for(vids["top"][t], depth, dvalid, state[t], prompt, box, earlier, a.motion == "on",
                              a.gaze == "on", point)
                noise = None
                if a.noise_seed is not None:  # the same noise for a query in every mode and run: paired comparisons
                    noise = np.random.default_rng([a.noise_seed, e, t]).standard_normal(
                        (cfg.model.action_horizon, cfg.model.action_dim)).astype(np.float32)
                out = policy.infer(obs, noise=noise)
                chunk = np.asarray(out["actions"])
                target = action[np.minimum(np.arange(t, t + len(chunk)), n - 1)]
                err = np.abs(chunk - target)
                hand_err = 1000 * np.linalg.norm(calibration.hand(chunk[:, :5]) - calibration.hand(target[:, :5]), axis=-1)
                hand = dict(hand_mm=float(hand_err[:REPLAN].mean()), hand_end_mm=float(hand_err[-1]), near=False)
                if is_reach:
                    hand["anchored"] = point is not None
                for name, frame in events.get(e, {}).items():
                    if 0 <= frame - t < len(chunk):
                        hand |= {f"{name}_mm": float(hand_err[frame - t]), f"{name}_steps": frame - t}
                    hand["near"] |= 0 <= frame - t <= 30
                if a.steps and t % len(chunk) == 0 and t < min(a.steps, n - len(chunk)):
                    errs.append(chunk - target)
                pb, pv = np.asarray(out["future_interaction_box"], np.float32), bool(out["future_interaction_box_valid"])
                f = t + REPLAN
                labelled = f < n and gt_valid[f]
                extra = {}
                if is_gaze:
                    # The recall box drives the gaze as before; the controller corrects and holds it.
                    region = obs["observation/foveal_region"]
                    region = region if np.all(np.isfinite(region)) else None
                    foveal = np.asarray(out["foveal_box"], np.float32) if bool(out.get("foveal_box_valid", False)) else None
                    focus = int(out["focus"])
                    target = centre_px(gt_box[f], shape) if labelled else None
                    dist = lambda b: float(np.hypot(*(centre_px(b, shape) - target))) if labelled and b is not None else np.nan  # noqa: E731
                    seen = None if foveal is None or region is None else _gaze.from_foveal_frame(foveal, region)
                    extra = dict(focus=focus, focus_true=int(focus_true[t]), recall_err=dist(pb if pv else None),
                                 foveal_err=dist(seen), crop_err=dist(box))
                    prev = controller.update(vids["top"][t], focus, pb, foveal, region) if mode == "self" else None
                    if prev is not None:
                        extra |= dict(gaze_err=dist(prev), gaze_iou=float(iou(prev, gt_box[f])) if labelled else np.nan,
                                      source=controller.source, locked=controller.locked,
                                      **dict(zip(("gx1", "gy1", "gx2", "gy2"), map(float, prev))))
                elif pv:
                    prev = pb
                rows.append(dict(mode=mode, episode=e, t=t, mae=float(err.mean()), mae_exec=float(err[:REPLAN].mean()),
                                 **{f"mae_j{j}": float(err[:, j].mean()) for j in range(6)}, box_valid=pv,
                                 **dict(zip(("px1", "py1", "px2", "py2"), map(float, pb))),
                                 iou=float(iou(pb, gt_box[f])) if (pv and labelled) else np.nan, **hand, **extra))
            if errs:
                d_ = np.concatenate(errs)
                tiled.append(dict(mode=mode, episode=e, mse=float((d_ ** 2).mean()), mae=float(np.abs(d_).mean()),
                                  steps=len(d_)))
        print(f"episode {e} done", flush=True)
    R = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(f"{a.out}/queries.csv", index=False)
    summary = {m: {k: float(g[k].mean()) for k in ["mae", "mae_exec"] + [f"mae_j{j}" for j in range(6)] + ["box_valid", "iou"]}
               | {"queries": int(len(g))} for m, g in R.groupby("mode")}
    result = {"checkpoint": a.checkpoint, "episodes": list(a.episodes), "replan": REPLAN, "summary": summary}
    hand = {}
    for m, g in R.groupby("mode"):
        hand[m] = {"all": float(g.hand_mm.mean()), "near": float(g.hand_mm[g.near].mean()) if g.near.any() else None,
                   "end": float(g.hand_end_mm.mean())}
        if is_reach:
            hand[m] |= {"anchored_share": float(g.anchored.mean())} | {
                f"{key}_{name}": float(g.loc[g.anchored == flag, col].mean()) if (g.anchored == flag).any() else None
                for flag, name in ((True, "anchored"), (False, "free")) for key, col in (("all", "hand_mm"), ("end", "hand_end_mm"))}
        for name in ("grasp", "release"):
            if f"{name}_mm" in g:
                k = g[f"{name}_steps"]
                for label, pick in (("now", k < REPLAN), ("ahead", (k >= REPLAN) & (k < 2 * REPLAN))):
                    v = g.loc[pick, f"{name}_mm"]
                    hand[m][f"{name}_{label}"] = {"median": float(v.median()), "mean": float(v.mean()), "events": int(len(v))}
    result["hand_mm"] = hand
    if has_motion:
        result["motion"] = {"lag": a.motion_lag, "stream": a.motion}
    if getattr(cfg.data, "spatial_calibration", None) is not None:
        result["gaze"] = a.gaze
    if is_reach:
        result["reach"] = a.reach
    if is_gaze:
        R["focus_ok"] = (R.focus == R.focus_true).where(R.focus_true >= 0)
        R["focus_name"] = R.focus_true.map(lambda k: so101_policy.FOCI[k] if k >= 0 else "-")
        cols = [c for c in ("focus_ok", "recall_err", "foveal_err", "gaze_err", "crop_err", "gaze_iou", "locked") if c in R]
        med = lambda g: {c: float(g[c].astype(float).mean() if c in ("focus_ok", "gaze_iou", "locked") else g[c].median()) for c in cols}  # noqa: E731
        result["gaze_model"] = {
            "locators": a.locators, "foveal_box": a.foveal_box, "shift_px": a.shift,
            "note": "focus_ok, gaze_iou, locked: means; *_err: median centre error in pixels against the label",
            "by_mode": {m: med(g) for m, g in R.groupby("mode")},
            "by_mode_and_focus": {m: {k: med(h) | {"queries": int(len(h))} for k, h in g.groupby("focus_name")}
                                  for m, g in R.groupby("mode")},
        }
    if tiled:
        T = pd.DataFrame(tiled)
        T.to_csv(f"{a.out}/open_loop.csv", index=False)
        result["open_loop"] = {"steps": a.steps, "per_episode": tiled, "average": {
            m: {"mse": float(g.mse.mean()), "mae": float(g.mae.mean())}
            | ({"mae_normalized": float(g.mae.mean() / a.norm_std)} if a.norm_std else {}) for m, g in T.groupby("mode")}}
    json.dump(result, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
