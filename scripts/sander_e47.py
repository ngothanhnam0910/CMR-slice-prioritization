"""E47 (docs/PREREGISTRATION_LOG.md 'E47'): Sander-inspired failure detector (Sander, de Vos, Isgum, Sci Rep 2020), RV failures, slice-level ranking scores.
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/sander_e47.py train            -> e47_sander_fold{0..3}.pt, e47_sander_train.txt (CV diagnostics)
       OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/sander_e47.py apply <cellmode>  -> e47_sander_{cellmode}.pkl  {(model, case): (S_max[Z], S_sum[Z])}"""
import os, sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
import torch, torch.nn as nn, torch.nn.functional as F

ND = "@NNUNET_DATA@/"
SA = "@OUT_DIR@/qc/"
R = ND + "results/nnUNet/"; T = "nnUNetTrainerV2_MLflow_250epochs__nnUNetPlansv2.1"
DEV = "cuda:0"; PS = 8; CROP = 80; ITERS = 20000; BS = 32
# E48 options (defaults = E47 as registered): w_pos over all patches or only scoring-box patches; augmentation; file tag
WPOS = os.environ.get("SANDER_WPOS", "all"); AUG = os.environ.get("SANDER_AUG", "0") == "1"; TAG = os.environ.get("SANDER_TAG", "")


def img_dir(gt):
    return gt.replace("labelsTr", "imagesTr").replace("labelsTs", "imagesTs")


def load_case(args):
    case, sdir, gt = args[:3]; mk = args[3] if len(args) > 3 else None
    gi = sitk.ReadImage(f"{gt}/{case}.nii.gz"); g = sitk.GetArrayFromImage(gi)
    im = sitk.GetArrayFromImage(sitk.ReadImage(f"{img_dir(gt)}/{case}_0000.nii.gz")).astype(np.float32)
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    if sm.shape[1:] != g.shape:
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    lo, hi = np.percentile(im, [1, 99]); im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
    E = -(sm * np.log(np.clip(sm, 1e-8, 1.0))).sum(0) / np.log(sm.shape[0])
    pred = sm.argmax(0); rv = pred == 1; gr = g == 1
    fail = np.stack([sander_fail(rv[z], gr[z]) for z in range(len(g))])
    conf = np.array([1.0 - float(sm[:, z].max(0)[rv[z]].mean()) if rv[z].any() else 1.0 for z in range(len(g))])
    fg = pred > 0
    k = int(os.environ.get("SANDER_ROT", "0"))  # E52: score M&Ms-2 also in the variant-B orientation (rot90 k=1 on Z,H,W arrays); per-slice scores unchanged in order
    if k: im, E, fg = (np.ascontiguousarray(np.rot90(a, k, axes=(1, 2))) for a in (im, E, fg))
    return dict(case=case, m=mk, im=im.astype(np.float16), E=E.astype(np.float16), fail=fail, fg=fg, conf=conf)


def sander_fail(rvz, grz):
    """RV failure voxels (Sander 2020): errors > 3 voxels outside / > 2 voxels inside the reference boundary, in 4-connected clusters >= 10 voxels; no reference RV -> all predicted RV voxels."""
    if not grz.any(): return rvz.copy()
    fp = rvz & ~grz; fn = grz & ~rvz
    cand = (fp & (ndi.distance_transform_edt(~grz) > 3)) | (fn & (ndi.distance_transform_edt(grz) > 2))
    if not cand.any(): return cand
    lab, n = ndi.label(cand); sizes = ndi.sum(cand, lab, range(1, n + 1))
    return np.isin(lab, np.where(sizes >= 10)[0] + 1)


class Block(nn.Module):
    def __init__(s, ci, co):
        super().__init__()
        s.c1 = nn.Conv2d(ci, co, 3, 2, 1, bias=False); s.b1 = nn.BatchNorm2d(co)
        s.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(co)
        s.sk = nn.Sequential(nn.Conv2d(ci, co, 1, 2, bias=False), nn.BatchNorm2d(co))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))


class SResNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.l1 = nn.Sequential(nn.Conv2d(2, 16, 7, 1, 3, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        s.res = nn.Sequential(Block(32, 32), Block(32, 64), Block(64, 128))
        s.head = nn.Sequential(nn.Dropout2d(0.5), nn.Conv2d(128, 128, 1), nn.ReLU(), nn.Conv2d(128, 128, 1), nn.ReLU(), nn.Conv2d(128, 1, 1))
    def forward(s, x): return s.head(s.res(s.l1(x)))[:, 0]


def pad8(a, mn=CROP):
    H, W = a.shape[-2:]; Hp, Wp = max(mn, -(-H // PS) * PS), max(mn, -(-W // PS) * PS)
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, Hp - H), (0, Wp - W)])


def box(v, z):
    """Scoring box of slice z: predicted-heart bounding box (whole-volume box if the slice has none), enlarged to >= 80 x 80."""
    Z, H, W = v["im"].shape
    m = v["fg"][z] if v["fg"][z].any() else v["fg"].any(0)
    if not m.any(): return 0, H, 0, W
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2; hy, hx = max(y1 - y0, CROP) / 2, max(x1 - x0, CROP) / 2
    return int(max(0, cy - hy)), int(min(H, cy + hy)), int(max(0, cx - hx)), int(min(W, cx + hx))


def slices_of(vols):
    X, Y, B = [], [], []
    for v in vols:
        for z in range(len(v["im"])):
            X.append(pad8(np.stack([v["im"][z], v["E"][z]]).astype(np.float32))); Y.append(pad8(v["fail"][z].astype(np.float32)))
            y0, y1, x0, x1 = box(v, z); b = np.zeros((Y[-1].shape[0] // PS, Y[-1].shape[1] // PS), bool)
            b[y0 // PS:-(-y1 // PS), x0 // PS:-(-x1 // PS)] = True; B.append(b)
    return X, Y, B


def train_fold(X, Y, seed, log, B=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if WPOS == "bbox":
        pos = sum(F.max_pool2d(torch.tensor(y)[None], PS)[0].numpy()[b].sum() for y, b in zip(Y, B)); tot = sum(b.sum() for b in B)
    else:
        pos = sum(F.max_pool2d(torch.tensor(y)[None], PS).sum().item() for y in Y); tot = sum((y.shape[0] // PS) * (y.shape[1] // PS) for y in Y)
    wpos = (tot - pos) / max(pos, 1)
    failing = [i for i, y in enumerate(Y) if y.any()]
    net = SResNet().to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, 10000, 0.1); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(wpos, device=DEV))
    log(f"  train slices {len(X)}, failing slices {len(failing)}, positive patch share {pos / tot:.4f}, w_pos {wpos:.1f}")
    for it in range(ITERS):
        xb, yb = [], []
        for b in range(BS):
            if b < BS // 2 and failing:
                i = failing[rng.integers(len(failing))]; ys, xs = np.nonzero(Y[i]); j = rng.integers(len(ys))
                H, W = Y[i].shape
                y0 = int(np.clip(ys[j] - rng.integers(CROP), 0, H - CROP)); x0 = int(np.clip(xs[j] - rng.integers(CROP), 0, W - CROP))
            else:
                i = rng.integers(len(X)); H, W = Y[i].shape; y0 = rng.integers(H - CROP + 1); x0 = rng.integers(W - CROP + 1)
            xc, yc = X[i][:, y0:y0 + CROP, x0:x0 + CROP], Y[i][y0:y0 + CROP, x0:x0 + CROP]
            if AUG:
                if rng.random() < 0.5: xc, yc = xc[:, ::-1], yc[::-1]
                if rng.random() < 0.5: xc, yc = xc[:, :, ::-1], yc[:, ::-1]
                r = int(rng.integers(4)); xc, yc = np.rot90(xc, r, (1, 2)), np.rot90(yc, r)
                xc = xc.copy(); xc[0] = np.clip(xc[0] ** rng.uniform(0.7, 1.5) * rng.uniform(0.9, 1.1), 0, 1)
            xb.append(np.ascontiguousarray(xc)); yb.append(np.ascontiguousarray(yc))
        xb = torch.tensor(np.stack(xb), device=DEV); yb = F.max_pool2d(torch.tensor(np.stack(yb), device=DEV)[:, None], PS)[:, 0]
        loss = lossf(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (it + 1) % 5000 == 0: log(f"  iter {it + 1} loss {loss.item():.4f}")
    return net.eval()


@torch.no_grad()
def slice_scores(nets, v):
    """S_max, S_sum per slice over patches inside the (>= 80 x 80) predicted-heart bounding box."""
    Z, H, W = v["im"].shape
    x = torch.tensor(np.stack([pad8(np.stack([v["im"][z], v["E"][z]]).astype(np.float32)) for z in range(Z)]), device=DEV)
    p = torch.stack([torch.sigmoid(n(x)) for n in nets]).mean(0).cpu().numpy()   # Z x H/8 x W/8
    smax, ssum = np.zeros(Z), np.zeros(Z)
    for z in range(Z):
        y0, y1, x0, x1 = box(v, z)
        q = p[z, y0 // PS:-(-y1 // PS), x0 // PS:-(-x1 // PS)]
        smax[z], ssum[z] = q.max(), q.sum()
    return smax, ssum


def main_train():
    out = open(SA + f"e47_sander{TAG}_train.txt", "w")
    def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
    from sklearn.metrics import roc_auc_score
    cs = pd.read_csv("@OUT_DIR@/nnunet_2d_oof/cases.csv").drop_duplicates("case").set_index("case")
    pmap = {k: r["patient"] for k, r in cs.iterrows()}
    gt = ND + "raw/nnUNet_raw_data/Task027_ACDC/labelsTr"
    jobs = [(f[:-4], d, gt, mk) for net_, mk in (("2d", "A1"), ("3d_fullres", "A2")) for fo in range(5) for d in [f"{R}{net_}/Task027_ACDC/{T}/fold_{fo}/validation_raw/"] for f in sorted(os.listdir(d)) if f.endswith(".npz")]
    with Pool(16) as pl: vols = pl.map(load_case, jobs)
    pats = sorted({pmap[v["case"]] for v in vols}); fold = {p: i % 4 for i, p in enumerate(pats)}
    P(f"E47/E48 train{TAG}: {len(vols)} volumes (A1 + A2 OOF), {len(pats)} patients, patient-grouped 4-fold; w_pos over {WPOS} patches; augmentation {AUG}")
    nets, rows, oof = [], [], {}
    for f in range(4):
        tr = [v for v in vols if fold[pmap[v["case"]]] != f]; te = [v for v in vols if fold[pmap[v["case"]]] == f]
        P(f"fold {f}"); X, Y, B = slices_of(tr); net = train_fold(X, Y, seed=0, log=P, B=B)
        torch.save(net.state_dict(), f"{SA}e47_sander{TAG}_fold{f}.pt"); nets.append(net)
        for v in te:
            smax, ssum = slice_scores([net], v); oof[(v["m"], v["case"])] = (smax, ssum)
            for z in range(len(smax)): rows.append(dict(y=float(v["fail"][z].any()), smax=smax[z], ssum=ssum[z], conf=v["conf"][z], rvpred=float((v["fg"][z]).any())))
    pickle.dump(oof, open(f"{SA}e47_sander{TAG}_oof.pkl", "wb"))
    D = pd.DataFrame(rows)
    P(f"CV slice-level RV failure (Sander definition): {len(D)} slices, failure rate {D.y.mean():.3f}")
    P(f"  AUROC S_max {roc_auc_score(D.y, D.smax):.3f}; S_sum {roc_auc_score(D.y, D.ssum):.3f}; confidence (empty=1) {roc_auc_score(D.y, D.conf):.3f}")


def main_apply(cell):
    sys.argv = [sys.argv[0], cell]
    import review_budget24 as rb
    c = rb.cfg()
    nets = []
    for f in range(4):
        n = SResNet().to(DEV); n.load_state_dict(torch.load(f"{SA}e47_sander{TAG}_fold{f}.pt", map_location=DEV)); nets.append(n.eval())
    res = {}
    for m, dirs in c["models"].items():
        jobs = [(f[:-4], d, c["gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
        with Pool(16) as pl:
            for v in pl.imap(load_case, jobs, chunksize=4):
                res[(m, v["case"])] = slice_scores(nets, v)
    RS = f"_rot{os.environ['SANDER_ROT']}" if os.environ.get("SANDER_ROT", "0") != "0" else ""
    pickle.dump(res, open(f"{SA}e47_sander{TAG}_{cell}{RS}.pkl", "wb"))
    print(f"E47 apply{TAG} {cell}: {len(res)} volumes scored")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if sys.argv[1] == "train": main_train()
    else: main_apply(sys.argv[2])
