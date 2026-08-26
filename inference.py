"""Bite2Text ? mid pipeline: DINOv2 retrieval -> mid-filter -> geometry-correct.
Layered fallback: full pipeline -> geometry-only medoid -> constant medoid.
Never crashes; always writes a report."""
import glob, json, sys, io, re, traceback
from pathlib import Path
import numpy as np

INPUT_PATH  = Path("/input")
OUTPUT_PATH = Path("/output")
MODEL_PATH  = Path("/opt/ml/model")
APP_PATH    = Path("/opt/app")

FALLBACK = (
    "The patient presents correct transverse and vertical relationships. "
    "Sagittally, there is a Class I molar and canine relationship with overjet "
    "within normal limits. The dental midlines are coincident. The Curve of Spee "
    "and the Curve of Wilson are within normal limits. Mild crowding is present "
    "in the upper and lower arches."
)

# ---------- asset loading ----------
def _asset(name):
    for base in (APP_PATH, MODEL_PATH):
        p = base / name
        if p.exists(): return p
    return None

def load_medoid():
    for p in (APP_PATH / "baselines.json", MODEL_PATH / "baselines.json"):
        try:
            if p.exists():
                t = json.loads(p.read_text(encoding="utf-8")).get("medoid","").strip()
                if t: return t
        except Exception as e: print(f"medoid read {p}: {e}")
    return FALLBACK

# ---------- geometry (lifted from extract_geom.py, file-based, format-agnostic) ----------
import trimesh
from scipy.spatial import cKDTree

def sub(v, n=20000, seed=0):
    return v if len(v) <= n else v[np.random.default_rng(seed).choice(len(v), n, False)]

def _load_mesh(path):
    ft = Path(path).suffix.lower().lstrip(".")           # 'stl' or 'obj' -> format-agnostic
    if ft not in ("stl","obj","ply"): ft = None
    m = trimesh.load(str(path), file_type=ft) if ft else trimesh.load(str(path))
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    return m

def canonical(vu, vl):
    ext = ((vu.max(0)-vu.min(0)) + (vl.max(0)-vl.min(0)))/2
    d = vl.mean(0)-vu.mean(0); vert=int(np.argmin(ext))
    horiz=[a for a in range(3) if a!=vert]
    P=sub(np.vstack([vu,vl]),8000); C=P.mean(0); tree=cKDTree(P)
    def asym(ax):
        M=P.copy(); M[:,ax]=2*C[ax]-M[:,ax]; return float(tree.query(M)[0].mean())
    sc={a:asym(a) for a in horiz}; lr=min(sc,key=sc.get); ap=[a for a in horiz if a!=lr][0]
    sv=1.0 if vu.mean(0)[vert]>vl.mean(0)[vert] else -1.0
    q=np.quantile(vl[:,ap],[0.12,0.88])
    w_lo=np.ptp(vl[vl[:,ap]<q[0]][:,lr]) if (vl[:,ap]<q[0]).sum()>10 else 0
    w_hi=np.ptp(vl[vl[:,ap]>q[1]][:,lr]) if (vl[:,ap]>q[1]).sum()>10 else 0
    sa=1.0 if w_hi<w_lo else -1.0
    R=np.zeros((3,3)); R[0,lr]=1; R[1,ap]=sa; R[2,vert]=sv
    return R

def anterior_edge(P, upper, ap_max, halfwidth=9.0, depth=12.0):
    m = (P[:, 1] > ap_max - depth) & (np.abs(P[:, 0]) < halfwidth)
    if m.sum() < 50: return None
    Q = P[m]
    k = Q[:, 2].argmin() if upper else Q[:, 2].argmax()
    e = Q[k].copy()
    band = Q[np.abs(Q[:, 2] - e[2]) < 1.5]
    if len(band) >= 10:
        e[0] = float(np.median(band[:, 0]))
        e[1] = float(np.percentile(band[:, 1], 90))
    return e

def geom_from_meshes(lower, upper):
    """returns dict with overjet/overbite/... or {} on failure"""
    try:
        up=_load_mesh(upper); lo=_load_mesh(lower)
        vu,vl=np.asarray(up.vertices),np.asarray(lo.vertices)
        R=canonical(vu,vl); U,L=sub(vu)@R.T, sub(vl)@R.T
        ap_max=max(U[:,1].max(),L[:,1].max())
        eu,el=anterior_edge(U,True,ap_max),anterior_edge(L,False,ap_max)
        out={}
        if eu is not None and el is not None:
            out["overjet"]=float(eu[1]-el[1]); out["overbite"]=float(el[2]-eu[2])
        return out
    except Exception as e:
        print(f"geom failed: {e}"); return {}

# ---------- DINOv2 embedding + retrieval ----------
_MODEL=None; _PROC=None
def _get_dino():
    global _MODEL,_PROC
    if _MODEL is None:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        mp=_asset("dinov2") or "facebook/dinov2-base"
        _PROC=AutoImageProcessor.from_pretrained(str(mp))
        _MODEL=AutoModel.from_pretrained(str(mp),torch_dtype=torch.float16)
        _MODEL=_MODEL.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return _MODEL,_PROC

def load_photos_as_images(photos):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES=True
    imgs=[]
    for p in photos:
        try:
            im=Image.open(str(p))
            # multi-frame TIFF: iterate frames
            n=getattr(im,"n_frames",1)
            for fr in range(n):
                im.seek(fr); f=im.convert("RGB")
                s=448/min(f.size)
                if s<1: f=f.resize((round(f.width*s),round(f.height*s)),Image.BICUBIC)
                imgs.append(f)
                if len(imgs)>=4: return imgs
        except Exception as e:
            print(f"photo {p} failed: {e}")
    return imgs

def embed_query(imgs):
    import torch
    model,proc=_get_dino(); vs=[]
    for im in imgs[:4]:
        im=_gray_world(im)
        x=proc(images=im,return_tensors="pt")
        x={k:(v.half() if v.dtype==torch.float32 else v).to(model.device) for k,v in x.items()}
        with torch.no_grad(): out=model(**x).last_hidden_state[:,0]
        vs.append(out.float().cpu().numpy()[0])
    if not vs: return None
    v=np.mean(vs,0); return v/(np.linalg.norm(v)+1e-6)

# ---------- mid-filter + geom-correct (validated config) ----------
def mid_filter(t):
    keep=[]
    for s in re.split(r'(?<=[.!?])\s+', t.strip()):
        s2=re.sub(r'\b[1-4][1-8](\s*[-\u2013,and ]+\s*[1-4][1-8])*\b',' ',s)
        s2=re.sub(r'\bteeth\s*[\u2013-]\s*','',s2)                    # "teeth ?" leftover
        # drop dangling references: "on tooth", "on teeth", "at the level", "on the ... teeth"
        s2=re.sub(r'\b(on|of|at|involving|from|against|between)\s+(the\s+)?tooth\b','',s2,flags=re.I)
        s2=re.sub(r'\b(on|of|at|involving|from|against|between)\s+(the\s+)?teeth\b','',s2,flags=re.I)
        s2=re.sub(r'\bat the level\s*(of\s*)?(?=[.,;]|$)','',s2,flags=re.I)
        s2=re.sub(r'\b(on|of|at|involving|from|against|between|and)\s*([.,;])',r'\2',s2,flags=re.I)
        s2=re.sub(r'\b(on|of|at|involving|from|against|between)\s+(the\s+)?(?=[.,;]|$)','',s2,flags=re.I)
        s2=re.sub(r'\s{2,}',' ',s2).strip()
        s2=re.sub(r'\s+([.,;])',r'\1',s2)            # no space before punct
        s2=re.sub(r'([;,])\s*([;,])',r'\1',s2)       # collapse ";," -> ";"
        s2=re.sub(r'[;,]\s*$','.',s2)                # trailing ;/, -> .
        # drop clause fragments with no verb-ish content or too short
        words=re.findall(r'[a-z]+',s2.lower())
        if len(words)<4: continue
        # drop sentences that became subjectless fragments (start with lowercase conjunction/verb after strip)
        if re.match(r'^(however|while|whereas|is|are|was|were)\b', s2.strip(), flags=re.I): continue
        if not s2.endswith((".","!","?")): s2=s2.rstrip(",;")+"."
        keep.append(s2)
    return " ".join(keep).strip() or t

def ojd(v): return "reduced" if v<0 else ("increased" if v>4.5 else "normal")
def obd(v): return "reduced" if v<0.5 else ("increased" if v>4.5 else "normal")
def _desc_long(w):
    return "within normal limits" if w=="normal" else w
def geom_correct(t, g):
    # normalize existing overjet/overbite descriptor to match measured geometry.
    # handle "within normal limits" as an atomic unit to avoid "within increased limits".
    oj=g.get("overjet"); ob=g.get("overbite")
    if oj is not None:
        w=ojd(oj); L=_desc_long(w)
        t=re.sub(r'overjet\s+within normal limits', f'overjet {L}', t, flags=re.I)
        t=re.sub(r'within normal limits\s+overjet', f'{L} overjet' if w!="normal" else 'overjet within normal limits', t, flags=re.I)
        t=re.sub(r'(increased|reduced|normal)(\s+overjet)', rf'{w}\2', t, flags=re.I)
        t=re.sub(r'(overjet\s+(?:is\s+|appears\s+)?)(increased|reduced|normal)\b', rf'\g<1>{w}', t, flags=re.I)
    if ob is not None:
        w=obd(ob); L=_desc_long(w)
        if w=="normal":
            t=re.sub(r'\b(a\s+)?deep bite\b', 'overbite within normal limits', t, flags=re.I)
            t=re.sub(r'\b(an?\s+)?open bite\b', 'overbite within normal limits', t, flags=re.I)
        elif w=="increased":
            t=re.sub(r'\b(an?\s+)?open bite\b', 'deep bite', t, flags=re.I)
        elif w=="reduced":
            t=re.sub(r'\b(a\s+)?deep bite\b', 'reduced overbite', t, flags=re.I)
        t=re.sub(r'overbite\s+within normal limits', f'overbite {L}', t, flags=re.I)
        t=re.sub(r'(increased|reduced|normal)(\s+overbite)', rf'{w}\2', t, flags=re.I)
        t=re.sub(r'(overbite\s+(?:is\s+|appears\s+)?)(increased|reduced|normal)\b', rf'\g<1>{w}', t, flags=re.I)
    return t
def tidy(t):
    t=re.sub(r'\s+([.,;])', r'\1', t)
    t=re.sub(r'([;,])\s*([;,])', r'\1', t)
    t=re.sub(r'\.{2,}', '.', t)                       # ".." or "..." -> "."
    t=re.sub(r'\.\s*\.', '.', t)
    # drop subjectless "; however, is/are impacted..." fragments -> end sentence cleanly
    t=re.sub(r';\s*however,\s+(is|are|was|were)\b[^.]*', '', t, flags=re.I)
    t=re.sub(r'\b(while|whereas)\s+([^,]*),\s+(is|are)\b[^.]*', r'\1 \2', t, flags=re.I)
    t=re.sub(r'\s{2,}', ' ', t)
    t=re.sub(r'\ban\s+(?=[bcdfghjklmnpqrstvwxyz])', 'a ', t)
    t=re.sub(r'\ba\s+(?=[aeiou])', 'an ', t)
    t=re.sub(r'\s+([.,;])', r'\1', t)
    t=re.sub(r'\.{2,}', '.', t)
    t=" ".join(s.strip().capitalize() if s.strip() and s.strip()[0].islower() else s.strip()
                for s in re.split(r'(?<=[.!?])\s+', t))
    t=re.sub(r'\.{2,}', '.', t)
    # fix trailing "on teeth"/"on the ... teeth" with nothing after -> drop the dangling phrase
    t=re.sub(r'\s+(on|of|in|at)\s+(the\s+)?teeth\s*\.', '.', t, flags=re.I)
    t=re.sub(r'\s{2,}', ' ', t)
    return t.strip()

# ---------- input discovery (kept from medoid container) ----------
def find_one(dirs, patterns):
    for d in dirs:
        for pat in patterns:
            hits=sorted(glob.glob(str(d/pat)))
            if hits: return Path(hits[0])
    return None
def find_many(dirs, patterns):
    out=[]
    for d in dirs:
        for pat in patterns: out+=[Path(p) for p in glob.glob(str(d/pat))]
    return sorted({p.resolve():p for p in out}.values(), key=lambda p:p.name)

# ---------- main pipeline ----------
_TRAIN_GEOM=None; _GEOM_STATS=None
def _load_geom_assets():
    global _TRAIN_GEOM,_GEOM_STATS
    if _TRAIN_GEOM is None:
        tg=_asset("train_geom_full.json"); gs=_asset("geom_stats.json")
        _TRAIN_GEOM=json.loads(Path(tg).read_text()) if tg else {}
        _GEOM_STATS=json.loads(Path(gs).read_text()) if gs else {"mean":[0,0],"std":[1,1]}
    return _TRAIN_GEOM,_GEOM_STATS

def _gray_world(im):
    """Color-constancy normalization: equalize channel means to reduce
    cross-center white-balance differences before embedding. +0.010 val BLEU."""
    try:
        import numpy as _np
        a=_np.asarray(im).astype(_np.float32)
        if a.ndim!=3 or a.shape[2]!=3: return im
        m=a.reshape(-1,3).mean(0); g=m.mean()
        a=a*(g/(m+1e-6))
        from PIL import Image as _I
        return _I.fromarray(_np.clip(a,0,255).astype("uint8"))
    except Exception:
        return im
def geom_rerank(cand, g):
    """Among image candidates, pick the one whose overjet/overbite (z-scored) is closest
    to the query geometry g. Falls back to first candidate if query geom unavailable."""
    try:
        oj=g.get("overjet"); ob=g.get("overbite")
        if oj is None or ob is None: return cand[0]
        tg,st=_load_geom_assets()
        mu=st["mean"]; sd=st["std"]
        qz=[(oj-mu[0])/sd[0], (ob-mu[1])/sd[1]]
        best=cand[0]; bestd=1e9
        for c in cand:
            v=tg.get(c) or tg.get(str(c))
            if not v: continue
            cz=[(v[0]-mu[0])/sd[0], (v[1]-mu[1])/sd[1]]
            dd=(qz[0]-cz[0])**2+(qz[1]-cz[1])**2
            if dd<bestd: bestd=dd; best=c
        return best
    except Exception as e:
        print(f"geom_rerank fallback: {e}"); return cand[0]
def run_model(lower, upper, photos):
    medoid=load_medoid()
    # geometry (best-effort)
    g={}
    if lower and upper:
        g=geom_from_meshes(lower, upper)
        print(f"geom: overjet={g.get('overjet')} overbite={g.get('overbite')}")
    # retrieval (needs photos + baked embeddings + report bank)
    try:
        bank_p=_asset("report_bank_full.json"); emb_p=_asset("train_img_embeds_full.npz")
        if photos and bank_p and emb_p:
            imgs=load_photos_as_images(photos)
            if imgs:
                q=embed_query(imgs)
                if q is not None:
                    d=np.load(str(emb_p), allow_pickle=True)
                    cases=list(d["cases"]); M=d["embeds"]
                    Mn=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-6)
                    sims=Mn@q
                    order=np.argsort(-sims)[:5]                 # top-5 image candidates
                    cand=[cases[i] for i in order]
                    nn=geom_rerank(cand, g)                     # pick best by overjet/overbite match
                    bank=json.loads(Path(bank_p).read_text(encoding="utf-8"))
                    draft=bank.get(nn) or bank.get(str(nn))
                    if draft:
                        rep=tidy(geom_correct(mid_filter(draft), g))
                        print(f"retrieved NN={nn}, mid+geom applied ({len(rep)} chars)")
                        return rep
        print("retrieval path unavailable ? falling back")
    except Exception:
        traceback.print_exc()
    # geom-only fallback: correct the medoid's occlusal terms with measured geometry
    try:
        if g:
            return tidy(geom_correct(medoid, g))
    except Exception:
        traceback.print_exc()
    return medoid

def main():
    report=FALLBACK
    try:
        try:
            inputs=json.loads((INPUT_PATH/"inputs.json").read_text(encoding="utf-8"))
            print("slugs:", sorted(str((v.get("socket") or {}).get("slug") or "") for v in inputs))
        except Exception as e: print(f"inputs.json: {e}")
        lower=find_one([INPUT_PATH/"files"/"ios-lower", INPUT_PATH], ("*.stl","*.obj","3d-lower-teeth-scan.*"))
        upper=find_one([INPUT_PATH/"files"/"ios-upper", INPUT_PATH], ("*.stl","*.obj","3d-upper-teeth-scan.*"))
        photos=find_many([INPUT_PATH/"images"/"2d-intraoral-photographs", INPUT_PATH/"images"/"intraoral-photo"],
                         ("*.tiff","*.tif","*.mha","*.jpg","*.jpeg","*.png","*.dzi"))
        print(f"lower={lower} upper={upper} photos={len(photos)}")
        report=run_model(lower, upper, photos)
    except Exception:
        traceback.print_exc(); print("run_model failed ? fallback")
    try:
        OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
        (OUTPUT_PATH/"diagnostic-imaging-report.json").write_text(
            json.dumps({"report":report}, indent=4), encoding="utf-8")
        print(f"wrote report ({len(report)} chars)")
    except Exception:
        traceback.print_exc(); return 1
    return 0

if __name__=="__main__":
    sys.exit(main())








