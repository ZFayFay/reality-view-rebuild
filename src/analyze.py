"""Score the saved rollouts and write results.json. Every number in the write-up comes from this file's output.
    python src/analyze.py
Unit of resampling: the test segment (paired bootstrap, 2,000 draws, 95% intervals). Models with two seeds are
averaged over seeds per segment first.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import EARLY, LATE, image_error, match_counts, read_centers, vehicles
from reader import load_reader, read_images, true_u8
from train import ROOT, device, load_segments, split_files

N_BOOT, SEED = 2000, 0
FRONT_BITS = 0b00111                 # cells whose true color came from the front, front-left or front-right camera


def per_segment(pred, seg, reader, dev):
    """One rollout (T, 4, G, G) uint8 of one segment -> dict of per-frame arrays (T,)."""
    T = pred.shape[0]
    bev, mask, src = seg["bev"][:T], seg["mask"][:T], seg["src"][:T]
    prob = read_images(reader, pred, dev)
    c = np.array([match_counts(read_centers(prob[t]), vehicles(seg["boxes"], t)) for t in range(T)])
    return {"err": image_error(pred, bev, mask), "err_front": image_error(pred, bev, mask, (src & FRONT_BITS) > 0),
            "labeled": c[:, 0], "hit": c[:, 1], "read": c[:, 2], "unmatched": c[:, 3]}


def summarize(frames):
    """List over segments of per-frame dicts -> dict of per-segment arrays (S,) used by every statistic."""
    f = lambda k, sl=slice(None): np.array([x[k][sl].mean() for x in frames])
    s = lambda k, sl=slice(None): np.array([x[k][sl].sum() for x in frames], float)
    return {"err": f("err"), "err_early": f("err", EARLY), "err_late": f("err", LATE), "err_front": f("err_front"),
            "labeled": s("labeled"), "hit": s("hit"), "unmatched": f("unmatched"), "unmatched_late": f("unmatched", LATE),
            "curve": np.array([x["err"] for x in frames])}


def mean_seeds(parts):
    return {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}


def boot(fn, n, rng):
    """fn(index array) -> number. Returns value on all segments and a 95% interval over resampled segments."""
    draws = np.array([fn(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    return {"value": float(fn(np.arange(n))), "ci95": [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]}


def main():
    dev = device()
    segs = load_segments(split_files("test"))
    S = len(segs)
    reader = load_reader(dev)
    runs = ROOT / "results" / "test_runs"
    log = json.load(open(ROOT / "results" / "test_log.json"))
    assert log["segments"] == [s["name"] for s in segs], "segment order changed since the rollouts"
    V = {}
    for f in sorted(runs.glob("*.npz")):
        pred = np.load(f)["pred"]
        V[f.stem] = summarize([per_segment(pred[i], segs[i], reader, dev) for i in range(S)])
        print("scored", f.stem, flush=True)
    V["truth"] = summarize([per_segment(true_u8(s)[:99], s, reader, dev) for s in segs])
    M = {"regression": V["regression_s0"], "diffusion": mean_seeds([V["diffusion_s0"], V["diffusion_s1"]]),
         "fix": mean_seeds([V["fix_s0"], V["fix_s1"]]), "fix_front3": mean_seeds([V["fix_front3_s0"], V["fix_front3_s1"]]),
         "fix_4steps": mean_seeds([V["fix_4steps_s0"], V["fix_4steps_s1"]]), "truth": V["truth"]}
    rng = np.random.default_rng(SEED)
    B = lambda fn: boot(fn, S, rng)
    recall = lambda m, i: m["hit"][i].sum() / max(m["labeled"][i].sum(), 1)
    mean = lambda m, k, i: m[k][i].mean()
    drift = lambda m, i: mean(m, "err_late", i) / mean(m, "err_early", i) - 1
    gap = lambda m, i: mean(m, "err_late", i) - mean(m, "err_early", i)
    extra = lambda m, k, i: mean(m, k, i) - mean(M["truth"], k, i)       # read vehicles with no label, beyond what true images give

    def hyp(d, f, r):
        h1 = B(lambda i: recall(d, i) - recall(r, i))
        h2 = B(lambda i: mean(d, "unmatched", i) - mean(r, "unmatched", i))
        h3 = B(lambda i: drift(d, i))
        h4a = B(lambda i: gap(f, i) / gap(d, i) - 1 if gap(d, i) > 0 else np.nan)
        h4b = B(lambda i: mean(f, "err_early", i) / mean(d, "err_early", i) - 1)
        h5 = B(lambda i: extra(f, "unmatched_late", i) / extra(d, "unmatched_late", i) - 1 if extra(d, "unmatched_late", i) > 0 else np.nan)
        return h1, h2, h3, h4a, h4b, h5

    h1, h2, h3, h4a, h4b, h5 = hyp(M["diffusion"], M["fix"], M["regression"])
    h6a = B(lambda i: mean(M["fix_4steps"], "err", i) / mean(M["fix"], "err", i) - 1)
    h6b = B(lambda i: recall(M["fix_4steps"], i) - recall(M["fix"], i))
    h7 = B(lambda i: mean(M["fix_front3"], "err_front", i) / mean(M["fix"], "err_front", i) - 1)
    all_i = np.arange(S)
    plain_gap, plain_extra = gap(M["diffusion"], all_i), extra(M["diffusion"], "unmatched_late", all_i)
    H = {
        "H1": {"claim": "Diffusion shows more of the real vehicles than regression (recall at least 3 points higher, interval above 0)",
               "recall_diffusion_minus_regression": h1, "pass": bool(h1["value"] >= 0.03 and h1["ci95"][0] > 0)},
        "H2": {"claim": "Diffusion invents more vehicles than regression (interval above 0)",
               "unmatched_per_frame_diffusion_minus_regression": h2, "pass": bool(h2["ci95"][0] > 0)},
        "H3": {"claim": "Plain diffusion drifts: image error in the last 5 s is at least 20% above seconds 1 to 5",
               "late_over_early_minus_1": h3, "pass": bool(h3["value"] >= 0.20)},
        "H4": {"claim": "The fix cuts the late-minus-early gap by at least 50% and costs at most 5% early error",
               "gap_change": h4a, "early_error_change": h4b, "plain_gap": float(plain_gap),
               "pass": bool(plain_gap > 0 and h4a["value"] <= -0.50 and h4b["value"] <= 0.05)},
        "H5": {"claim": "The fix lowers the hallucination rate in the last 5 s by at least 25%",
               "late_rate_change": h5, "plain_late_rate_beyond_truth": float(plain_extra),
               "pass": bool(plain_extra > 0 and h5["value"] <= -0.25)},
        "H6": {"claim": "4 sampling steps instead of 32: image error at most 5% higher and recall at most 2 points lower",
               "error_change": h6a, "recall_change": h6b, "pass": bool(h6a["value"] <= 0.05 and h6b["value"] >= -0.02)},
        "H7": {"claim": "With only the three front cameras, error on the cells they see is at most 10% higher",
               "front_error_change": h7, "pass": bool(h7["value"] <= 0.10)},
    }
    table = {k: {"image_error": B(lambda i, m=m: mean(m, "err", i)), "error_seconds_1_to_5": B(lambda i, m=m: mean(m, "err_early", i)),
                 "error_last_5_seconds": B(lambda i, m=m: mean(m, "err_late", i)), "vehicle_recall": B(lambda i, m=m: recall(m, i)),
                 "unmatched_per_frame": B(lambda i, m=m: mean(m, "unmatched", i))} for k, m in M.items()}

    # checks fixed in advance
    speed = np.array([np.linalg.norm(np.diff(s["pose"][:, :3, 3], axis=0), axis=1).mean() * 5 for s in segs])      # m/s at 5 Hz
    bright = np.array([s["cams"][:, 0].mean() for s in segs])
    sub = lambda sel: {"segments": int(sel.sum()), "drift_plain": float(drift(M["diffusion"], np.nonzero(sel)[0])) if sel.any() else None,
                       "drift_fix": float(drift(M["fix"], np.nonzero(sel)[0])) if sel.any() else None}
    per_seed = {}
    for s in (0, 1):
        a = hyp(V[f"diffusion_s{s}"], V[f"fix_s{s}"], V["regression_s0"])
        per_seed[f"seed_{s}"] = dict(zip(["H1", "H2", "H3", "H4_gap", "H4_early", "H5"], a))
    checks = {
        "per_seed": per_seed,
        "by_ego_speed": {"below_5_m_s": sub(speed < 5), "at_least_5_m_s": sub(speed >= 5)},
        "by_brightness": {"note": "proxy for day and night: mean front-camera brightness below 60 of 255 counts as dark",
                          "dark": sub(bright < 60), "bright": sub(bright >= 60)},
        "reader_on_true_images": {"recall": float(recall(M["truth"], all_i)), "unmatched_per_frame": float(mean(M["truth"], "unmatched", all_i))},
        "teacher_forcing_diffusion_s0": {"error_seconds_1_to_5": float(mean(V["diffusion_teacher_s0"], "err_early", all_i)),
                                         "error_last_5_seconds": float(mean(V["diffusion_teacher_s0"], "err_late", all_i)),
                                         "note": "the true previous frame is fed in; a reference, not something a car could do"},
        "regression_front3_error_change": B(lambda i: mean(V["regression_front3_s0"], "err_front", i) / mean(V["regression_s0"], "err_front", i) - 1),
        "drift_regression": B(lambda i: drift(M["regression"], i)), "drift_fix": B(lambda i: drift(M["fix"], i)),
        "frames_per_second": {k: v["frames"] / v["seconds"] for k, v in log["runs"].items()},
    }
    curves = {k: m["curve"].mean(0).tolist() for k, m in M.items() if k != "truth"}
    res = {"n_segments": S, "frames_per_segment": int(M["fix"]["curve"].shape[1]), "labeled_vehicles": int(M["truth"]["labeled"].sum()),
           "dev_choice": json.load(open(ROOT / "results" / "dev_choice.json")), "hypotheses": H, "main_table": table, "checks": checks,
           "error_by_frame": curves, "reader": json.load(open(ROOT / "runs" / "reader" / "meta.json"))}
    json.dump(res, open(ROOT / "results.json", "w"), indent=1)
    print({k: v["pass"] for k, v in H.items()})
    samples(segs, runs)


def samples(segs, runs):
    """Small files for figures and two side-by-side clips (true | regression | diffusion | diffusion with the fix)."""
    names = ["regression_s0", "diffusion_s0", "fix_s0"]
    P = {n: np.load(runs / f"{n}.npz")["pred"] for n in names}
    pick, frames = [0, len(segs) // 3, 2 * len(segs) // 3, len(segs) - 1], [0, 24, 49, 74, 98]
    np.savez_compressed(ROOT / "results" / "samples.npz", segments=np.array(pick), frames=np.array(frames),
                        truth=np.stack([true_u8(segs[i])[frames] for i in pick]), cams=np.stack([segs[i]["cams"][frames] for i in pick]),
                        **{n: np.stack([P[n][i][frames] for i in pick]) for n in names})

    def show(u8):                                    # (4, G, G) uint8 -> RGB image, dark where the image says "no data"
        rgb = u8[:3].transpose(1, 2, 0).copy()
        rgb[u8[3] < 128] = (24, 20, 40)
        return Image.fromarray(rgb).resize((256, 256), Image.NEAREST)

    for i in pick[1:3]:
        tu, out = true_u8(segs[i]), []
        for t in range(P[names[0]].shape[1]):
            canvas = Image.new("RGB", (4 * 256 + 3 * 8, 256 + 128 + 8), (0, 0, 0))
            for k, im in enumerate([show(tu[t])] + [show(P[n][i, t]) for n in names]):
                canvas.paste(im, (k * 264, 136))
            for k, c in enumerate([1, 0, 2]):         # front-left, front, front-right
                canvas.paste(Image.fromarray(segs[i]["cams"][t, c]), (k * 200 + 220, 0))
            out.append(canvas)
        out[0].save(ROOT / "results" / f"demo_{i}.gif", save_all=True, append_images=out[1:], duration=200, loop=0)


if __name__ == "__main__":
    main()
