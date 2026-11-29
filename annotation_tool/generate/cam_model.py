"""
Agisoft Metashape camera model: forward (geo->pixel) and inverse (pixel->geo
via DEM ray intersection). Shared by label generation and back-projection.

Coordinate chain:
    geo(lon,lat,h) --ECEF--> world --component(R,t,s)--> chunk --cam T--> camera --calib--> pixel
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
import numpy as np
import rasterio
from pyproj import Transformer


class Chunk:
    def __init__(self, cameras_xml: str):
        chunk = ET.parse(cameras_xml).getroot().find("chunk")
        s = chunk.find("./sensors/sensor")
        res = s.find("resolution")
        self.w, self.h = int(res.get("width")), int(res.get("height"))
        cal = s.find("calibration")
        g = lambda t: float(cal.findtext(t, "0"))
        self.k = dict(f=g("f"), cx=g("cx"), cy=g("cy"), b1=g("b1"), b2=g("b2"),
                      k1=g("k1"), k2=g("k2"), k3=g("k3"), k4=g("k4"),
                      p1=g("p1"), p2=g("p2"))
        tr = chunk.find("./components/component/transform")
        self.R = np.array(tr.findtext("rotation").split(), float).reshape(3, 3)
        self.t = np.array(tr.findtext("translation").split(), float)
        self.s = float(tr.findtext("scale"))
        self.Rw2c = self.R.T / self.s          # world->chunk rot (P_chunk = R.T@(Pw-t)/s)
        self.cams = {}
        for cam in chunk.findall("./cameras/camera"):
            tn = cam.find("transform")
            if tn is not None and tn.text:
                self.cams[cam.get("label")] = np.array(tn.text.split(), float).reshape(4, 4)
        self._ecef_f = Transformer.from_crs(4326, 4978, always_xy=True)
        self._ecef_i = Transformer.from_crs(4978, 4326, always_xy=True)

    # ---- geo <-> world(ECEF) ----
    def geo_to_world(self, lon, lat, h):
        X, Y, Z = self._ecef_f.transform(lon, lat, h)
        return np.column_stack([X, Y, Z])

    def world_to_geo(self, P):
        lon, lat, h = self._ecef_i.transform(P[:, 0], P[:, 1], P[:, 2])
        return lon, lat, h

    def world_to_chunk(self, P):
        return (P - self.t) @ self.Rw2c.T

    def chunk_to_world(self, P):
        return (P @ self.R.T) * self.s + self.t       # inverse of world_to_chunk

    # ---- forward: chunk -> pixel for a given camera label ----
    def project(self, Pchunk, label):
        T = self.cams[label]
        Tc2w = np.linalg.inv(T)                 # chunk->camera
        Pc = Pchunk @ Tc2w[:3, :3].T + Tc2w[:3, 3]
        u, v, Z = self._cam_to_pixel(Pc)
        return np.column_stack([u, v]), Z

    def _cam_to_pixel(self, Pc):
        k, w, h = self.k, self.w, self.h
        X, Y, Z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
        x, y = X / Z, Y / Z
        r2 = x * x + y * y
        rad = 1 + k["k1"]*r2 + k["k2"]*r2**2 + k["k3"]*r2**3 + k["k4"]*r2**4
        xp = x*rad + (k["p1"]*(r2 + 2*x*x) + 2*k["p2"]*x*y)
        yp = y*rad + (k["p2"]*(r2 + 2*y*y) + 2*k["p1"]*x*y)
        u = w*0.5 + k["cx"] + xp*k["f"] + xp*k["b1"] + yp*k["b2"]
        v = h*0.5 + k["cy"] + yp*k["f"]
        return u, v, Z

    # ---- inverse: pixel -> camera-space unit ray ----
    def pixel_to_ray(self, uv):
        """Undistort pixels to normalized camera rays (Nx3, forward +Z)."""
        k, w, h = self.k, self.w, self.h
        u, v = uv[:, 0], uv[:, 1]
        yp = (v - h*0.5 - k["cy"]) / k["f"]
        xp = (u - w*0.5 - k["cx"] - yp*k["b2"]) / (k["f"] + k["b1"])
        # iteratively invert radial+tangential distortion
        x, y = xp.copy(), yp.copy()
        for _ in range(20):
            r2 = x*x + y*y
            rad = 1 + k["k1"]*r2 + k["k2"]*r2**2 + k["k3"]*r2**3 + k["k4"]*r2**4
            dx = k["p1"]*(r2 + 2*x*x) + 2*k["p2"]*x*y
            dy = k["p2"]*(r2 + 2*y*y) + 2*k["p1"]*x*y
            x = (xp - dx) / rad
            y = (yp - dy) / rad
        ray = np.column_stack([x, y, np.ones_like(x)])
        return ray / np.linalg.norm(ray, axis=1, keepdims=True)

    def cam_center_and_rays_chunk(self, uv, label):
        """Return camera center (chunk) and per-pixel ray dirs (chunk)."""
        T = self.cams[label]
        C = T[:3, 3]                            # camera center in chunk
        rays_cam = self.pixel_to_ray(uv)
        rays_chunk = rays_cam @ T[:3, :3].T     # rotate cam->chunk
        return C, rays_chunk


class DEMSampler:
    def __init__(self, dem_tif: str, flat: bool = False):
        self.ds = rasterio.open(dem_tif)
        self.band = self.ds.read(1).astype(np.float32)
        self.inv = ~self.ds.transform
        self.nod = self.ds.nodata
        m = self.band[self.band != self.nod] if self.nod is not None else self.band
        self.med = float(np.median(m))
        self.flat = flat            # if True, return constant median height everywhere

    def z(self, lon, lat):
        if self.flat:
            return np.full(np.shape(lon), self.med, float)
        col, row = self.inv * (np.asarray(lon), np.asarray(lat))
        col = np.clip(col.astype(int), 0, self.ds.width - 1)
        row = np.clip(row.astype(int), 0, self.ds.height - 1)
        z = self.band[row, col].astype(float)
        if self.nod is not None:
            z[z == self.nod] = self.med
        return z


def rays_to_geo(chunk: Chunk, dem: DEMSampler, C_chunk, rays_chunk,
                z_lo=None, z_hi=None, iters=25):
    """
    Intersect chunk-space rays (from camera center C) with the DEM surface.
    Marches world-space height: for each ray find scale s.t. sampled DEM height
    at the ray's ground point matches the ray point height. Returns lon,lat,h.
    """
    C_world = chunk.chunk_to_world(C_chunk[None, :])[0]
    # ray directions in world
    dirs_world = rays_chunk @ chunk.R.T
    dirs_world /= np.linalg.norm(dirs_world, axis=1, keepdims=True)
    n = len(rays_chunk)
    # bracket distance along ray using approximate flat ground height
    lonC, latC, hC = chunk.world_to_geo(C_world[None, :])
    hC = hC[0]
    ground = dem.med
    # initial guess: distance so that height drops from hC to ground
    # solve iteratively: t s.t. height(C + t*dir) == dem(lon,lat at that point)
    t = np.full(n, (hC - ground) * 1.2 / max(1e-6, 1.0))
    # better init via vertical component
    _, _, hdir = chunk.world_to_geo((C_world + dirs_world)[:])
    dh = hdir - hC                     # height change per unit distance
    dh[np.abs(dh) < 1e-6] = -1e-6
    t = (ground - hC) / dh
    for _ in range(iters):
        P = C_world + t[:, None] * dirs_world
        lon, lat, h = chunk.world_to_geo(P)
        zt = dem.z(lon, lat)           # terrain height at current ground pos
        # adjust t so ray height meets terrain height
        P1 = C_world + (t + 1.0)[:, None] * dirs_world
        _, _, h1 = chunk.world_to_geo(P1)
        dhdt = h1 - h
        dhdt[np.abs(dhdt) < 1e-9] = -1e-9
        t = t + (zt - h) / dhdt
    P = C_world + t[:, None] * dirs_world
    return chunk.world_to_geo(P)
