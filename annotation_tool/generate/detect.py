"""Run the trained YOLO-OBB on all images, back-project each detected module quad
to geographic coords via the camera model + DEM, fuse multi-image detections of
the same physical module, snap to clean rectangles, and write ONE shapefile in
the Rack/Panel/Module/EPSG:4326 schema the annotation tool consumes.

Ported from `4t/detect_to_shapefile.py`. `main()`/argparse replaced by
`detect_to_shapefile(...)` with a `progress_cb(done, total)` hook so the UI can
show a real progress bar + ETA over the batched inference loop. The NO-DMY
lattice path (self-supervised, no existing layout) is the default; the dmy-based
ID-assignment path is retained for when a layout shapefile is supplied.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .cam_model import Chunk, DEMSampler, rays_to_geo

BATCH_CPU = 16
BATCH_GPU = 32


def detect_to_shapefile(
    weights, images, cameras, dem, out,
    *,
    conf: float = 0.3,
    imgsz: int = 1024,
    modules: str | None = None,
    eps_m: float = 0.6,
    min_views: int = 2,
    flat: bool = False,
    aisle_m: float = 2.2,
    band_m: float = 2.6,
    rack_cols: int = 16,
    device: str | None = None,
    reuse: bool = False,
    cache_dir=None,
    progress_cb=None,
    log=print,
) -> int:
    """Detect modules and write `out` (.shp). Returns module count written.

    progress_cb(done_images, total_images) is called after each inference batch.
    When `reuse` is set, raw back-projected detections are cached to
    `<out_stem>_detections.npz` and reused so an interrupted/re-run detect stage
    skips the expensive YOLO pass entirely.
    """
    import geopandas as gpd
    from shapely.geometry import Polygon
    from shapely import minimum_rotated_rectangle
    from sklearn.cluster import DBSCAN

    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir or out.parent) / (out.stem + "_detections.npz")

    if reuse and cache.exists():
        log(f"resume: loading cached detections -> {cache.name}")
        d = np.load(cache)
        corners, cents, confs = d["corners"], d["cents"], d["confs"]
        if progress_cb:
            progress_cb(1, 1)
    else:
        from ultralytics import YOLO
        if device is None:
            from .hardware import cuda_available
            device = "cuda" if cuda_available() else "cpu"
        on_gpu = str(device).startswith("cuda")
        half = on_gpu                       # fp16 on GPU: ~2x faster, negligible loss
        bsz = BATCH_GPU if on_gpu else BATCH_CPU
        log(f"detection device: {device}  half={half}  batch={bsz}  imgsz={imgsz}  conf={conf}")

        ch = Chunk(str(cameras))
        dem_s = DEMSampler(str(dem), flat=flat)
        if flat:
            log(f"FLAT mode: single ground plane at {dem_s.med:.2f} m")
        model = YOLO(str(weights))
        imgs = sorted({p.resolve() for p in Path(images).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg")})
        imgs = [p for p in imgs if p.stem in ch.cams]
        total = len(imgs)
        log(f"running detection on {total} images")
        if progress_cb:
            progress_cb(0, total)

        cs, ctr, conf_all = [], [], []
        for i in range(0, total, bsz):
            batch = imgs[i:i + bsz]
            res = model.predict([str(p) for p in batch], imgsz=imgsz,
                                conf=conf, device=device, half=half, verbose=False)
            for p, r in zip(batch, res):
                if r.obb is None or len(r.obb) == 0:
                    continue
                quads = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
                cf = r.obb.conf.cpu().numpy()
                uv = quads.reshape(-1, 2)
                C, rays = ch.cam_center_and_rays_chunk(uv, p.stem)
                lon, lat, _ = rays_to_geo(ch, dem_s, C, rays)
                g = np.column_stack([lon, lat]).reshape(-1, 4, 2)
                cs.append(g); ctr.append(g.mean(1)); conf_all.append(cf)
            if progress_cb:
                progress_cb(min(i + bsz, total), total)

        if not cs:
            raise RuntimeError("no module detections in any image — check weights/conf/imgsz")

        corners = np.vstack(cs)
        cents = np.vstack(ctr)
        confs = np.concatenate(conf_all)
        if reuse:
            try:
                np.savez(cache, corners=corners, cents=cents, confs=confs)
                log(f"cached detections -> {cache.name}")
            except Exception as e:
                log(f"WARN could not cache detections: {e}")
    log(f"raw detections: {len(corners)}")

    # ---- fuse: cluster detections of the same physical module ----
    # `scale` (deg -> local metres) is handed down to the layout stages, so it
    # is built here rather than hidden inside lonlat_to_local_meters().
    from ..ai.geo_utils import M_PER_DEG
    scale = np.array([M_PER_DEG * np.cos(np.radians(cents[:, 1].mean())), M_PER_DEG])
    xy_m = cents * scale
    lab = DBSCAN(eps=eps_m, min_samples=min_views).fit(xy_m).labels_
    log(f"clusters: {lab.max() + 1}  noise: {(lab == -1).sum()}")

    # ---- NO-DMY mode: reconstruct the lattice purely from detections ----
    if not modules or not Path(modules).exists():
        log("no modules layout -> NO-DMY mode (self-supervised lattice)")
        n = _nodmy_lattice(
            corners, cents, confs, lab, scale, out, gpd, Polygon,
            minimum_rotated_rectangle, DBSCAN, aisle_m, band_m, rack_cols, log)
        return n

    # ---- dmy-based ID assignment (existing layout supplied) ----
    from scipy.spatial import cKDTree
    n = _dmy_assign(
        corners, cents, confs, lab, scale, modules, out, gpd, Polygon,
        minimum_rotated_rectangle, cKDTree, log)
    return n


# --------------------------------------------------------------------------- #
def _nodmy_lattice(corners, cents, confs, lab, scale, out, gpd, Polygon,
                   minimum_rotated_rectangle, DBSCAN, aisle_m, band_m, rack_cols, log):
    cen_m = []; wl = []; ang2 = []
    for cl in range(lab.max() + 1):
        idx = np.where(lab == cl)[0]
        best = idx[np.argmax(confs[idx])]
        rq = np.asarray(minimum_rotated_rectangle(Polygon(corners[best]))
                        .exterior.coords)[:4] * scale
        e = np.linalg.norm(np.roll(rq, -1, 0) - rq, axis=1)
        v = (rq[1] - rq[0]) if e[0] >= e[1] else (rq[2] - rq[1])
        cen_m.append(cents[idx].mean(0) * scale)
        wl.append((min(e[0], e[1]), max(e[0], e[1])))
        ang2.append(np.exp(2j * np.arctan2(v[1], v[0])))
    cen_m = np.array(cen_m); wl = np.array(wl)
    W, L = np.median(wl[:, 0]), np.median(wl[:, 1])
    a = np.angle(np.mean(ang2)) / 2
    Uh = np.array([np.cos(a), np.sin(a)])
    Vh = np.array([-np.sin(a), np.cos(a)])

    x = cen_m @ Vh; y = cen_m @ Uh
    rl = DBSCAN(eps=W * 0.6, min_samples=3).fit(y[:, None]).labels_

    diffs = []
    for r in np.unique(rl[rl >= 0]):
        xs = np.sort(x[rl == r]); d = np.diff(xs)
        diffs += list(d[d > W * 0.3])
    pitch = np.median([d for d in diffs if d < 1.6 * np.median(diffs)])
    phase = np.median(np.mod(x, pitch))
    aisle = aisle_m
    band_gap = band_m

    rows = []
    for r in np.unique(rl[rl >= 0]):
        m = rl == r
        xm = x[m]; ym = y[m]
        s = np.round((xm - phase) / pitch).astype(int)
        rows.append(dict(y=float(np.median(ym)), slot=s, x=xm, yy=ym,
                         slots=set(s.tolist()), lo=int(s.min()), hi=int(s.max())))
    rows.sort(key=lambda d: d["y"])

    bands = []; cur = [0]
    for i in range(1, len(rows)):
        if rows[i]["y"] - rows[i - 1]["y"] <= band_gap:
            cur.append(i)
        else:
            bands.append(cur); cur = [i]
    bands.append(cur)

    def segments(sl):
        s = sorted(sl); segs = []; a0 = prev = s[0]
        for v in s[1:]:
            if (v - prev) * pitch > aisle:
                segs.append((a0, prev)); a0 = v
            prev = v
        segs.append((a0, prev)); return segs

    RC = rack_cols
    recs = []; rack_id = 0
    for band in bands:
        subrows = [rows[i] for i in band]
        iv = []
        for sr in subrows:
            iv += segments(sr["slots"])
        iv.sort()
        merged = []
        for lo, hi in iv:
            if merged and lo <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        for lo, hi in merged:
            for rs in range(lo, hi + 1, RC):
                rack_id += 1
                re = min(rs + RC - 1, hi)
                C = []; Rn = []; X = []; Y = []
                for li, sr in enumerate(subrows):
                    mk = (sr["slot"] >= rs) & (sr["slot"] <= re)
                    C += list(sr["slot"][mk] - rs); Rn += [li] * mk.sum()
                    X += list(sr["x"][mk]); Y += list(sr["yy"][mk])
                C = np.array(C); Rn = np.array(Rn); X = np.array(X); Y = np.array(Y)
                # Require decent column coverage, not just a point count — a
                # handful of detections bunched in 3 adjacent columns can
                # satisfy len(C)>=5 while leaving the fit free to tilt across
                # the columns it never saw (exactly the diagonal-skew defect
                # this produced near sparsely-detected aisle edges).
                fit_ok = len(C) >= 8 and len(np.unique(C)) >= max(3, int(0.5 * (re - rs + 1)))
                cxf = cyf = None
                if fit_ok:
                    A = np.column_stack([np.ones_like(C), C, Rn])
                    cxf = np.linalg.lstsq(A, X, rcond=None)[0]
                    cyf = np.linalg.lstsq(A, Y, rcond=None)[0]
                    resid = np.hypot(X - A @ cxf, Y - A @ cyf)
                    # A clean rack's columns run along X with Y ~constant per
                    # row, and its rows run along Y with X ~constant per
                    # column, in this lattice-aligned (U, V) basis. cyf[1]
                    # (Y drift per column) or cxf[2] (X drift per row) being
                    # large means the fitted plane tilts diagonally across
                    # the rack instead of describing a flat rectangular grid
                    # — an overfit to noise, not real geometry.
                    skew_col = abs(cyf[1])
                    skew_row = abs(cxf[2])
                    if (np.median(resid) > 0.5 or abs(cxf[1]) > 2 * pitch
                            or skew_col > 0.25 * pitch or skew_row > 0.25 * pitch):
                        fit_ok = False
                for li, sr in enumerate(subrows):
                    letter = chr(ord('A') + li)
                    for s in range(rs, re + 1):
                        num = s - rs + 1; col = s - rs
                        if fit_ok:
                            xc = cxf[0] + cxf[1] * col + cxf[2] * li
                            yc = cyf[0] + cyf[1] * col + cyf[2] * li
                        else:
                            xc = phase + s * pitch; yc = sr["y"]
                        c = xc * Vh + yc * Uh
                        corn = np.array([c + L / 2 * Uh + W / 2 * Vh, c + L / 2 * Uh - W / 2 * Vh,
                                         c - L / 2 * Uh - W / 2 * Vh, c - L / 2 * Uh + W / 2 * Vh]) / scale
                        recs.append(dict(Rack=str(rack_id), Panel=str(li * RC + num),
                                         Module=f"{letter} - {num}", geometry=Polygon(corn)))
    gdf = gpd.GeoDataFrame(recs, crs=4326)[["Rack", "Panel", "Module", "geometry"]]
    gdf.to_file(out)
    log(f"done: {len(gdf)} modules  racks {rack_id}  bands {len(bands)}  "
        f"pitch {pitch:.3f}m  size {W:.2f}x{L:.2f}m -> {out}")
    return len(gdf)


# --------------------------------------------------------------------------- #
def _dmy_assign(corners, cents, confs, lab, scale, modules, out, gpd, Polygon,
                minimum_rotated_rectangle, cKDTree, log):
    dmy = gpd.read_file(modules).to_crs(4326).reset_index(drop=True)
    dcen = np.array([np.asarray(g.exterior.coords)[:4].mean(0) for g in dmy.geometry])
    tree = cKDTree(dcen * scale)

    cen_m = []; wl = []; ids = []
    for cl in range(lab.max() + 1):
        idx = np.where(lab == cl)[0]
        cen = cents[idx].mean(0)
        best = idx[np.argmax(confs[idx])]
        rq = np.asarray(minimum_rotated_rectangle(Polygon(corners[best]))
                        .exterior.coords)[:4] * scale
        e = np.linalg.norm(np.roll(rq, -1, 0) - rq, axis=1)
        cen_m.append(cen * scale); wl.append((min(e[0], e[1]), max(e[0], e[1])))
        ids.append(tree.query(cen * scale)[1])
    cen_m = np.array(cen_m); wl = np.array(wl); ids = np.array(ids)
    W, L = np.median(wl[:, 0]), np.median(wl[:, 1])

    let = dmy.Module.str.extract(r'^\s*([A-Za-z])')[0]
    num = dmy.Module.str.extract(r'(\d+)\s*$')[0].astype(float)
    dmy = dmy.assign(_row=let.map({c: i for i, c in enumerate(sorted(let.dropna().unique()))}),
                     _col=num, _rack=dmy.Rack.astype(str))

    d_rack = dmy._rack.values[ids]; d_col = dmy._col.values[ids]; d_row = dmy._row.values[ids]

    def fit(cols, rows, X, Y):
        A = np.column_stack([np.ones_like(cols), cols, rows])
        keep = np.ones(len(cols), bool)
        for _ in range(4):
            cx = np.linalg.lstsq(A[keep], X[keep], rcond=None)[0]
            cy = np.linalg.lstsq(A[keep], Y[keep], rcond=None)[0]
            r = np.hypot(X - A @ cx, Y - A @ cy)
            nk = r < max(0.35, 3 * np.median(r[keep]))
            if nk.sum() == keep.sum() or nk.sum() < 6:
                break
            keep = nk
        return cx, cy, keep

    rack_cells = {rk: cells for rk, cells in dmy.groupby("_rack")}
    us = []; vs = []; imaged = []
    for rk in rack_cells:
        m = d_rack == rk
        uc = np.unique(np.column_stack([d_col[m], d_row[m]]), axis=0) if m.any() else []
        if m.sum() >= 6 and len(uc) >= 6:
            cx, cy, _ = fit(d_col[m], d_row[m], cen_m[m, 0], cen_m[m, 1])
            us.append([cx[1], cy[1]]); vs.append([cx[2], cy[2]]); imaged.append(rk)
    U = np.median(us, 0); V = np.median(vs, 0)
    Uh = U / np.linalg.norm(U); Vh = V / np.linalg.norm(V)
    ang = math.degrees(math.atan2(U[1], U[0]))
    log(f"global lattice: col-pitch {np.linalg.norm(U):.3f}m  row-pitch "
        f"{np.linalg.norm(V):.3f}m  angle {ang:.2f} deg   imaged racks {len(imaged)}")

    recs = []
    for rk in imaged:
        m = d_rack == rk
        off = cen_m[m] - np.outer(d_col[m], U) - np.outer(d_row[m], V)
        r = np.hypot(off[:, 0] - np.median(off[:, 0]), off[:, 1] - np.median(off[:, 1]))
        inl = r < max(0.35, 3 * np.median(r))
        origin = off[inl].mean(0)
        for _, rr in rack_cells[rk].iterrows():
            c = origin + rr._col * U + rr._row * V
            corn = np.array([c + W / 2 * Uh + L / 2 * Vh, c + W / 2 * Uh - L / 2 * Vh,
                             c - W / 2 * Uh - L / 2 * Vh, c - W / 2 * Uh + L / 2 * Vh]) / scale
            recs.append(dict(Rack=rr.Rack, Panel=rr.Panel, Module=rr.Module,
                             geometry=Polygon(corn)))
    log(f"racks placed {len(imaged)}  skipped (not imaged) {len(rack_cells) - len(imaged)}")

    gdf = gpd.GeoDataFrame(recs, crs=4326)[["Rack", "Panel", "Module", "geometry"]]
    gdf = gdf.drop_duplicates(subset=["Rack", "Panel", "Module"])
    gdf.to_file(out)
    log(f"done: {len(gdf)} modules -> {out}")
    return len(gdf)
