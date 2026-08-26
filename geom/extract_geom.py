import zipfile, json, io, os, sys, time, collections
import numpy as np, trimesh
from multiprocessing import Pool
from scipy.spatial import cKDTree

Z   = "/N/slate/skachole/b2t/Bite2Text.zip"
IDX = "/N/slate/skachole/b2t/meta/dataset_index.jsonl"
OUT = "/N/slate/skachole/b2t/geom/geom_features.jsonl"

def sub(v, n=20000, seed=0):
    return v if len(v) <= n else v[np.random.default_rng(seed).choice(len(v), n, False)]

def canonical(vu, vl):
    """rows of R = [LR, AP, VERT]; +VERT up (upper above lower), +AP anterior."""
    ext = ((vu.max(0)-vu.min(0)) + (vl.max(0)-vl.min(0))) / 2
    d = vl.mean(0) - vu.mean(0)
    vert = int(np.argmin(ext))
    agree = vert == int(np.argmax(np.abs(d)))
    horiz = [a for a in range(3) if a != vert]
    P = sub(np.vstack([vu, vl]), 8000); C = P.mean(0); tree = cKDTree(P)
    def asym(ax):
        M = P.copy(); M[:, ax] = 2*C[ax] - M[:, ax]
        return float(tree.query(M)[0].mean())
    sc = {a: asym(a) for a in horiz}
    lr = min(sc, key=sc.get)
    ap = [a for a in horiz if a != lr][0]
    sv = 1.0 if vu.mean(0)[vert] > vl.mean(0)[vert] else -1.0
    q = np.quantile(vl[:, ap], [0.12, 0.88])
    w_lo = np.ptp(vl[vl[:, ap] < q[0]][:, lr]) if (vl[:, ap] < q[0]).sum() > 10 else 0
    w_hi = np.ptp(vl[vl[:, ap] > q[1]][:, lr]) if (vl[:, ap] > q[1]).sum() > 10 else 0
    sa = 1.0 if w_hi < w_lo else -1.0
    R = np.zeros((3, 3)); R[0, lr] = 1; R[1, ap] = sa; R[2, vert] = sv
    return R, dict(vert_axis=vert, vert_agree=bool(agree), lr_axis=lr, ap_axis=ap,
                   asym={str(k): round(v, 3) for k, v in sc.items()})

def anterior_edge(P, upper, ap_max, halfwidth=9.0, depth=12.0):
    """Incisal edge point: extreme in AP/vertical, but LR taken as the
    centroid of the edge band so a single stray vertex cannot shift it."""
    m = (P[:, 1] > ap_max - depth) & (np.abs(P[:, 0]) < halfwidth)
    if m.sum() < 50: return None
    Q = P[m]
    k = Q[:, 2].argmin() if upper else Q[:, 2].argmax()
    e = Q[k].copy()
    band = Q[np.abs(Q[:, 2] - e[2]) < 1.5]          # points at the incisal level
    if len(band) >= 10:
        e[0] = float(np.median(band[:, 0]))          # robust LR centre
        e[1] = float(np.percentile(band[:, 1], 90 if True else 50))
    return e

def arch_width(P, ap_frac):
    """LR width at a given fraction along the AP axis."""
    lo, hi = np.quantile(P[:, 1], [ap_frac-0.06, ap_frac+0.06])
    m = (P[:, 1] > lo) & (P[:, 1] < hi)
    return float(np.ptp(P[m][:, 0])) if m.sum() > 20 else None

def spee_depth(L):
    """Max deviation of posterior cusp tips from the incisal-molar plane (mm)."""
    ap = L[:, 1]; lo, hi = np.quantile(ap, [0.05, 0.95])
    bins = np.linspace(lo, hi, 12); pts = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (ap >= a) & (ap < b) & (np.abs(L[:, 0]) < 22)
        if m.sum() > 20: pts.append([(a+b)/2, L[m][:, 2].max()])
    if len(pts) < 6: return None
    pts = np.array(pts)
    a0, a1 = pts[0], pts[-1]
    t = (pts[:, 0]-a0[0]) / max(1e-6, a1[0]-a0[0])
    line = a0[1] + t*(a1[1]-a0[1])
    return float(np.max(line - pts[:, 1]))

def wilson_curve(L):
    """Curve of Wilson: transverse cusp-height difference across the molar band.
    Positive = buccal cusps higher than lingual (accentuated curve)."""
    ap = L[:, 1]
    lo, hi = np.quantile(ap, [0.05, 0.30])           # posterior third
    m = (ap >= lo) & (ap <= hi)
    if m.sum() < 100: return None
    Q = M = L[m]
    out = []
    for side in (-1, 1):
        S = Q[np.sign(Q[:, 0]) == side]
        if len(S) < 50: continue
        x = np.abs(S[:, 0])
        buccal  = S[x > np.percentile(x, 75)]        # outer = buccal
        lingual = S[x < np.percentile(x, 25)]        # inner = lingual
        if len(buccal) < 15 or len(lingual) < 15: continue
        out.append(float(np.percentile(buccal[:, 2], 90) - np.percentile(lingual[:, 2], 90)))
    return float(np.mean(out)) if out else None

def process(rec):
    case, up_p, lo_p = rec
    try:
        with zipfile.ZipFile(Z) as z:
            def _load(b):
                m = trimesh.load(io.BytesIO(b), file_type="stl")
                if isinstance(m, trimesh.Scene):
                    m = trimesh.util.concatenate(list(m.geometry.values()))
                return m
            up, lo = _load(z.read(up_p)), _load(z.read(lo_p))
        vu, vl = np.asarray(up.vertices), np.asarray(lo.vertices)
        R, info = canonical(vu, vl)
        U, L = sub(vu) @ R.T, sub(vl) @ R.T
        ap_max = max(U[:, 1].max(), L[:, 1].max())
        eu, el = anterior_edge(U, True, ap_max), anterior_edge(L, False, ap_max)

        out = dict(case=case, ok=True, **info)
        out["n_up"], out["n_lo"] = len(vu), len(vl)
        if eu is not None and el is not None:
            out["overjet"]  = float(eu[1] - el[1])
            out["overbite"] = float(el[2] - eu[2])
            out["midline_offset"] = float(eu[0] - el[0])
        else:
            out["overjet"] = out["overbite"] = out["midline_offset"] = None

        wu_post, wl_post = arch_width(U, 0.15), arch_width(L, 0.15)
        wu_ant,  wl_ant  = arch_width(U, 0.85), arch_width(L, 0.85)
        out["w_up_post"], out["w_lo_post"] = wu_post, wl_post
        out["w_up_ant"],  out["w_lo_ant"]  = wu_ant,  wl_ant
        out["transverse_ratio"] = (wu_post / wl_post) if (wu_post and wl_post) else None
        out["spee"]   = spee_depth(L)
        out["wilson"] = wilson_curve(L)

        # occlusion sanity: vertical centroid gap should be anatomically plausible
        gap = float(L[:, 2].mean() - U[:, 2].mean())
        out["vert_gap"] = gap
        out["occlusion_ok"] = bool(-25 < gap < -2 and abs(out["overbite"] or 99) < 15)
        return out
    except Exception as e:
        return dict(case=case, ok=False, err=f"{type(e).__name__}: {e}"[:120])

if __name__ == "__main__":
    DROP = {"F4967", "F5143", "F5430", "F5445"}
    idx = [json.loads(l) for l in open(IDX, encoding="utf-8")]
    jobs = [(o["case"], o["stl_upper"], o["stl_lower"]) for o in idx
            if o["case"] not in DROP and o["stl_upper"] and o["stl_lower"]]
    print(f"cases to process: {len(jobs)}", flush=True)

    t0 = time.time(); res = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=4)):
            res.append(r)
            if i % 100 == 0: print(f"  {i}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)

    with open(OUT, "w") as f:
        for r in sorted(res, key=lambda x: x["case"]):
            f.write(json.dumps(r) + "\n")

    ok = [r for r in res if r.get("ok")]
    print(f"\ndone in {time.time()-t0:.0f}s   ok={len(ok)}  failed={len(res)-len(ok)}")
    for r in res:
        if not r.get("ok"): print("  FAIL", r["case"], r.get("err"))
    print("vert_agree:", sum(r.get("vert_agree", False) for r in ok), "/", len(ok))
    print("occlusion_ok:", sum(r.get("occlusion_ok", False) for r in ok), "/", len(ok))
    import statistics as st
    for k in ["overjet","overbite","midline_offset","transverse_ratio","spee","wilson"]:
        v = [r[k] for r in ok if r.get(k) is not None]
        if v: print(f"  {k:17s} n={len(v):4d} median={st.median(v):7.2f} "
                    f"p10={np.percentile(v,10):7.2f} p90={np.percentile(v,90):7.2f}")
