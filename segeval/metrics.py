"""Per-case / per-slice metrics and structural flags. Pure numpy/scipy, no I/O except analyze_case()."""
import numpy as np
from scipy import ndimage as ndi

from . import config, io

POSITIONS = ("apex", "mid", "base", "outside")


# ------------------------------------------------------------------ basic metrics
def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return np.nan
    return 2.0 * int((a & b).sum()) / (sa + sb)


def _surface(m):
    return m & ~ndi.binary_erosion(m, structure=ndi.generate_binary_structure(m.ndim, 1))


def _directed(a, b, spacing):
    """distances (mm) from the surface voxels of a to the surface of b"""
    return ndi.distance_transform_edt(~_surface(b), sampling=spacing)[_surface(a)]


def surface_metrics(a, b, spacing):
    """-> (hd95, assd) in mm, medpy conventions (hd95 = max of both directed 95th percentiles, assd = mean of both means)."""
    if not a.any() or not b.any():
        return np.nan, np.nan
    d_ab, d_ba = _directed(a, b, spacing), _directed(b, a, spacing)
    return max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)), float(np.mean((d_ab.mean(), d_ba.mean())))


def slice_positions(gt, labels):
    """Per-slice position label from the GT extent of LV+Myo: apex = end with the smaller LV area, thirds apex/mid/base,
    slices outside that extent = 'outside'. Heuristic (documented in the report)."""
    lv = [k for k, v in labels.items() if v == "LV"][0]
    myo = [k for k, v in labels.items() if v == "Myo"][0]
    z = np.where(((gt == lv) | (gt == myo)).any(axis=(1, 2)))[0]
    pos = np.array(["outside"] * gt.shape[0], dtype=object)
    rel = np.full(gt.shape[0], np.nan)
    if len(z) == 0:
        return pos, rel
    z0, z1 = z.min(), z.max()
    apex_low = (gt[z0] == lv).sum() <= (gt[z1] == lv).sum()
    n = z1 - z0 + 1
    for zz in range(z0, z1 + 1):
        t = ((zz - z0) if apex_low else (z1 - zz)) + 0.5
        t /= n
        rel[zz] = t
        pos[zz] = "apex" if t < 1 / 3 else "mid" if t < 2 / 3 else "base"
    return pos, rel


# ------------------------------------------------------------------ flags
def _big_components(m, frac):
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3)))
    if n == 0:
        return 0, []
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= frac * sizes.max()).sum()), sorted(sizes.tolist(), reverse=True)


def _rim_open_fraction(lv2d, label2d, myo):
    ring = ndi.binary_dilation(lv2d, structure=ndi.generate_binary_structure(2, 1)) & ~lv2d
    if not ring.any():
        return np.nan
    return float((label2d[ring] != myo).mean())


def _centroid_mm(m, spacing):
    return np.array(ndi.center_of_mass(m)) * np.array(spacing)


def structural_flags(pred, gt, spacing, labels, pos, case_dice):
    """-> list of (flag, value, detail)"""
    names = {v: k for k, v in labels.items()}
    rv, myo, lv = names["RV"], names["Myo"], names["LV"]
    out = []
    for c, nm in labels.items():
        if (gt == c).any() and not (pred == c).any():
            out.append(("missing_class", 1.0, nm))
    for c, nm in labels.items():
        npred, sp = _big_components(pred == c, config.EXTRA_COMPONENT_FRAC)
        ngt, _ = _big_components(gt == c, config.EXTRA_COMPONENT_FRAC)
        if npred > max(ngt, 1):
            out.append(("extra_components", float(npred), "%s: %d big components in prediction (GT %d), sizes %s" % (nm, npred, ngt, sp[:4])))
    bad, worst = [], 0.0
    for z in range(gt.shape[0]):
        if pos[z] != "mid" or not (pred[z] == lv).any():
            continue
        fp = _rim_open_fraction(pred[z] == lv, pred[z], myo)
        fg = _rim_open_fraction(gt[z] == lv, gt[z], myo) if (gt[z] == lv).any() else 0.0
        if fp > config.LV_OPEN_FRAC and not fg > config.LV_OPEN_FRAC:
            bad.append(z)
            worst = max(worst, fp)
    if bad:
        out.append(("lv_not_enclosed", worst, "slices %s: LV rim not covered by Myo" % bad))
    n_pred = int(((pred == lv) | (pred == myo)).any(axis=(1, 2)).sum())
    n_gt = int(((gt == lv) | (gt == myo)).any(axis=(1, 2)).sum())
    if abs(n_pred - n_gt) >= config.SLICE_EXTENT_TOL:
        out.append(("slice_extent_mismatch", float(n_pred - n_gt), "LV+Myo on %d slices in prediction vs %d in GT" % (n_pred, n_gt)))
    if (gt == rv).any() and (pred == rv).any():
        d = float(np.linalg.norm(_centroid_mm(gt == rv, spacing) - _centroid_mm(pred == rv, spacing)))
        if d > config.RV_FAR_MM:
            out.append(("rv_far", d, "RV centroid %.0f mm from GT" % d))
    if np.isfinite(case_dice) and case_dice < config.LOW_DICE:
        out.append(("low_dice", float(case_dice), "case mean Dice %.3f" % case_dice))
    return out


# ------------------------------------------------------------------ one case
def analyze_case(case, pred_path, gt_path, labels):
    """-> (case_rows, slice_rows, flag_rows) as lists of dicts. Raises on grid mismatch."""
    gt_v, pr_v = io.read(gt_path), io.read(pred_path)
    io.check_same_grid(gt_v, pr_v, case)
    gt, pred, sp = gt_v.arr.astype(np.int16), pr_v.arr.astype(np.int16), gt_v.spacing
    vox_ml = float(np.prod(sp)) / 1000.0
    pos, rel = slice_positions(gt, labels)
    rows, srows = [], []
    for c, nm in labels.items():
        g, p = gt == c, pred == c
        hd, assd = surface_metrics(g, p, sp)
        vg, vp = g.sum() * vox_ml, p.sum() * vox_ml
        rows.append({"case": case, "class": nm, "dice": dice(g, p), "hd95_mm": hd, "assd_mm": assd,
                     "vol_gt_ml": vg, "vol_pred_ml": vp, "vol_err_ml": vp - vg,
                     "vol_err_pct": 100.0 * (vp - vg) / vg if vg > 0 else np.nan,
                     "n_slices": gt.shape[0], "spacing_z": sp[0], "spacing_xy": sp[1]})
        for z in range(gt.shape[0]):
            srows.append({"case": case, "slice": z, "class": nm, "dice": dice(g[z], p[z]), "gt_area_px": int(g[z].sum()),
                          "pred_area_px": int(p[z].sum()), "position": pos[z], "rel_pos": rel[z]})
    case_dice = float(np.nanmean([r["dice"] for r in rows])) if any(np.isfinite(r["dice"]) for r in rows) else np.nan
    flags = [{"case": case, "flag": f, "value": v, "detail": d}
             for f, v, d in structural_flags(pred, gt, sp, labels, pos, case_dice)]
    return rows, srows, flags
