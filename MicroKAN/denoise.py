import ctypes
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.ndimage import (
    binary_erosion,
    gaussian_filter,
    minimum_filter,
    uniform_filter,
)
from scipy.optimize import brentq

GROUP = 40
DEPTH = 6
PATCH = 27
K = GROUP
B = PATCH * 7


def lib():
    src = Path(__file__).with_name("patches.cpp")
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "patches.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-fopenmp",
                "-O3",
                str(src),
                "-o",
                str(binary),
            ],
            check=True,
        )
        d = ctypes.CDLL(str(binary))
    ci = ctypes.c_int
    ii = np.ctypeslib.ndpointer(dtype="i4", flags="C_CONTIGUOUS")
    ff = np.ctypeslib.ndpointer(dtype="f4", flags="C_CONTIGUOUS")
    dd = np.ctypeslib.ndpointer(dtype="f8", flags="C_CONTIGUOUS")
    d.groups.argtypes = [ci, ci, ci, ii, ii, ii, ff, ii, ff]
    d.groups.restype = ci
    d.aggregate.argtypes = [ci, ci, ii, ii, ii, dd, dd, dd, dd]
    d.aggregate.restype = ci
    return d


def mp_quantile(frac=0.25, rows=GROUP - 1, cols=6 * PATCH):
    aspect = rows / cols
    lo = (1 - np.sqrt(aspect)) ** 2
    hi = (1 + np.sqrt(aspect)) ** 2

    def density(x):
        return np.sqrt(max(0.0, (hi - x) * (x - lo))) / (2 * np.pi * x * aspect)

    def cdf(x):
        return quad(density, lo, x)[0]

    return brentq(lambda q: cdf(q) - frac, lo, hi)


def offsets(n):
    return np.array(list(itertools.product(range(-n, n + 1), repeat=3)), dtype="i4")


def geometry(mask):
    core = minimum_filter(mask.astype("u1"), size=3, mode="constant") > 0
    dim = 2 * DEPTH + 1
    size = np.rint(
        uniform_filter(core.astype("f4"), size=dim, mode="constant") * dim**3
    )
    valid = core & (size >= GROUP)
    anchor = np.zeros_like(mask)
    anchor[::2, ::2, ::2] = valid[::2, ::2, ::2]
    centers = np.flatnonzero(core.ravel()).astype("i4")
    lut = np.full(mask.shape, -1, "i4")
    lut[core] = np.arange(len(centers))
    ifield = np.ascontiguousarray(
        np.pad(lut, DEPTH, mode="constant", constant_values=-1)
    )
    pts = np.flatnonzero(np.pad(anchor, DEPTH).ravel()).astype("i4")
    search = (offsets(DEPTH) @ (np.array(ifield.strides) // 4)).astype("i4")
    patch = offsets(1)
    local = (patch @ (np.array(lut.strides) // 4)).astype("i4")
    taper = np.prod(2 - np.abs(patch), 1).astype("f8")
    assert (
        len(pts) > 0
        and np.all(ifield.ravel()[pts] >= 0)
        and (search.shape == (dim**3,))
    )
    assert pts.min() + search.min() >= 0 and pts.max() + search.max() < ifield.size
    assert centers.min() + local.min() >= 0 and centers.max() + local.max() < mask.size
    return (centers, local, taper, ifield, pts, search)


def allpatches(vol, centers, local, mult):
    n = len(centers)
    c = vol.shape[-1]
    buf = np.empty((n, 27, c), "f4")
    vol = vol.reshape(-1, c)
    for i in range(0, n, 4096):
        v = centers[i : i + 4096]
        buf[i : i + len(v)] = vol[v[:, None] + local] * mult
    return buf.reshape(n, 27 * c)


def estimate(vol, m):
    x = vol.astype("f8")
    mean = x[..., 1:].mean(-1)
    pool = (
        binary_erosion(m, iterations=4)
        & (x[..., 0] > 0.6)
        & (x[..., 0] < 1.3)
        & (mean > 0.25)
        & (mean < 0.65)
    )
    power = np.zeros_like(mean)
    for j in range(7):
        g = gaussian_filter(x[..., j], 1.5)
        for a in np.gradient(g):
            power += a * a
    cutoff = np.quantile(power[pool], 0.25)
    flat = pool & (power <= cutoff)
    interior = minimum_filter(flat.astype("u1"), size=3, mode="constant") > 0
    p = np.flatnonzero(interior)
    assert len(p) > B and np.all(interior <= flat)
    offs = offsets(1) @ np.asarray(np.empty(m.shape, "u1").strides)
    ij = p[:, None] + offs
    patch = np.empty((len(p), 27, 7), "f8")
    sigma = []
    for j in range(7):
        res = x[..., j] - gaussian_filter(x[..., j], 0.9)
        med = np.median(res[flat])
        s = np.median(abs(res[flat] - med)) / 0.6744897501960817
        sigma.append(float(s))
        patch[..., j] = np.clip((res.ravel()[ij] - med) / s, -3.0, 3.0)
    corr = np.corrcoef(patch.reshape(len(p), B), rowvar=False)
    corr = (corr + corr.T) * 0.5
    return dict(sigma=sigma, corr=corr, mp_q25=mp_quantile(0.25, K - 1, B))


def matrices(noise):
    corr = np.asarray(noise["corr"])
    s = np.asarray(noise["sigma"])
    ev, U0 = np.linalg.eigh(corr)
    assert ev[0] > 1e-08 and corr.shape == (B, B) and (s.shape == (7,)) and (min(s) > 0)
    w = U0 / np.sqrt(ev) @ U0.T / np.tile(s, 27)[:, None]
    return w


def project(x, t, q):
    t = t - t.mean(1, keepdims=True)
    ev, u = np.linalg.eigh(t @ t.swapaxes(1, 2))
    ev = np.maximum(ev, 0.0)
    a = K - 1
    var = np.clip(np.quantile(ev[:, 1:], 0.25, axis=1) / B / q, 0.0, 1.0)
    top = var * (np.sqrt(a) + np.sqrt(B)) ** 2
    d = ev - var[:, None] * (a + B)
    g = np.where(
        ev > top[:, None],
        np.sqrt(np.maximum(d * d - 4 * a * B * var[:, None] ** 2, 0.0))
        / np.maximum(ev, 1e-12),
        0.0,
    )
    g[:, 0] = 0.0
    mu = x.mean(1, keepdims=True)
    y = mu + u * g[:, None, :] @ u.swapaxes(1, 2) @ (x - mu)
    weight = 1.0 / (1.0 + (g * g).sum(1))
    return y, weight


def scatter(lib, ids, local, centers, values, wt, taper, votes):
    v = values.reshape(len(ids), K, 27, 7)
    for i in range(2):
        buf = np.ascontiguousarray(v[..., i : i + 6], dtype="f8")
        status = lib.aggregate(
            len(ids), K, ids, local, centers, buf, wt, taper, votes[i]
        )
        if status:
            raise RuntimeError(status)


def apply(vol, m, noise, lib):
    centers, local, taper, lut, pts, search = geometry(m)
    w = matrices(noise)
    mix = 0.8 * taper / taper.sum()
    mix[13] += 0.2
    taper189 = np.sqrt(np.repeat(mix, 7) / 7.0).astype("f4")
    patches = allpatches(vol, centers, local, 1.0)
    white = np.empty_like(patches)
    features = np.empty_like(patches)
    for i in range(0, len(patches), 4096):
        sl = slice(i, i + 4096)
        white[sl] = patches[sl].astype("f8") @ w
        features[sl] = white[sl] * taper189
    ids = np.empty((len(pts), K), "i4")
    cost = np.empty(ids.shape, "f4")
    assert len(search) == 13**3 and features.shape == (len(centers), B)
    status = lib.groups(len(pts), K, len(search), pts, lut, search, features, ids, cost)
    if status:
        raise RuntimeError(status)
    assert (
        np.all(ids[:, 0] == lut.ravel()[pts])
        and ids.min() >= 0
        and (ids.max() < len(centers))
    )
    del features
    votes = np.zeros((2, m.size, 7), "f8")
    for i in range(0, len(ids), 192):
        group = ids[i : i + 192]
        fitted, wt = project(
            patches[group].astype("f8"), white[group].astype("f8"), noise["mp_q25"]
        )
        scatter(lib, group, local, centers, fitted, wt, taper, votes)
    hit = votes[0, :, 6] > 0
    fit = np.column_stack((votes[0, hit, :6], votes[1, hit, 5])) / votes[0, hit, 6:7]
    return hit.reshape(m.shape), np.maximum(fit, 0.0)


def shrink(x):
    n = len(x) - 1
    m = x.mean(0)
    z = x - m
    e, V = np.linalg.eigh(z.T @ z / n)
    e = e.clip(0)
    noise = e.cumsum() / np.arange(1, 49)
    limit = noise * (1 + np.sqrt(np.arange(1, 49) / n)) ** 2
    select = np.where(e <= limit + 1e-15)[0]
    k = int(select[-1]) + 1
    sigma2 = noise[k - 1]
    w = np.where(
        e > 0,
        np.sqrt(
            np.maximum(0, (e - sigma2 * (1 + 48 / n)) ** 2 - 4 * 48 / n * sigma2**2)
        )
        / np.maximum(e, 1e-16),
        0,
    ).clip(0, 1)
    w[:k] = 0
    return m + z @ V * w @ V.T


def denoise_dti(volume, mask):
    hit, fit = apply(volume, mask, estimate(volume, mask), lib())
    result = volume.copy()
    result[hit] = np.maximum(fit, 2e-16)
    return result


def denoise_noddi(volume, mask):
    X = volume[mask].astype(np.float64)
    m = mask
    ids = np.full(m.shape, -1, np.int32)
    ids[m] = np.arange(len(X))
    rad, step = (2, 3)
    y = np.zeros_like(X)
    c = np.zeros(len(X))
    for ijk in itertools.product(*(range(rad, dim - rad, step) for dim in m.shape)):
        sl = tuple((slice(i - rad, i + rad + 1) for i in ijk))
        idx = ids[sl].reshape(-1)
        idx = idx[idx >= 0]
        if len(idx) < 65:
            continue
        y[idx] += shrink(X[idx])
        c[idx] += 1
    y /= np.maximum(1, c[:, None])
    y[c == 0] = X[c == 0]
    y = np.maximum(y, 0).astype("float32")
    vol = volume.astype(np.float32)
    vol[m] = y
    return vol
