"""中心線の補間・再サンプリング・干渉チェック。"""
from __future__ import annotations

import numpy as np


def catmull_rom(points: np.ndarray, samples_per_seg: int = 12, alpha: float = 0.5) -> np.ndarray:
    """制御点を通る centripetal Catmull-Rom 曲線（端点は複製）。"""
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        raise ValueError("制御点は2点以上必要")
    ext = np.vstack([p[0] - (p[1] - p[0]), p, p[-1] + (p[-1] - p[-2])])
    out = [p[0]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-12) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-12) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-12) ** alpha
        for t in np.linspace(t1, t2, samples_per_seg + 1)[1:]:
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


def arc_length(points: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """弧長で等間隔に再サンプリング（要素長 = spacing 付近）。"""
    s = arc_length(points)
    n = max(int(round(s[-1] / spacing)), 1)
    target = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(target, s, points[:, k]) for k in range(3)])


def min_self_distance(points: np.ndarray, exclude_arc: float) -> tuple[float, int, int]:
    """弧長で exclude_arc 以上離れた点どうしの最小距離。

    中心線どうしの距離が線径以上なら、梁どうしは初期状態で食い込んでいない。
    戻り値は (最小距離, i, j)。
    """
    p = np.asarray(points)
    s = arc_length(p)
    best = (np.inf, -1, -1)
    for i in range(len(p)):
        far = np.nonzero(s - s[i] >= exclude_arc)[0]
        if far.size == 0:
            continue
        d = np.linalg.norm(p[far] - p[i], axis=1)
        k = int(np.argmin(d))
        if d[k] < best[0]:
            best = (float(d[k]), i, int(far[k]))
    return best


def min_distance_to_ring(points: np.ndarray, ring_radius: float) -> float:
    """x=0 面上の円（y^2+z^2=R^2、アイ線材の中心線）までの最小距離。"""
    p = np.asarray(points)
    rho = np.hypot(p[:, 1], p[:, 2])
    return float(np.min(np.hypot(p[:, 0], rho - ring_radius)))


def curvature(points: np.ndarray) -> np.ndarray:
    """頂点ごとの離散曲率 [1/mm]（両端は 0）。2 tan(φ/2) / 平均エッジ長。"""
    p = np.asarray(points, float)
    e0, e1 = p[1:-1] - p[:-2], p[2:] - p[1:-1]
    n0, n1 = np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1)
    kb = 2 * np.linalg.norm(np.cross(e0, e1), axis=1) / (n0 * n1 + np.einsum("ij,ij->i", e0, e1))
    return np.concatenate([[0.0], kb / (0.5 * (n0 + n1)), [0.0]])


def fair_curvature(points: np.ndarray, min_radius: float, max_iter: int = 400, spread: int = 4) -> np.ndarray:
    """曲率半径が min_radius を下回る所（と前後 spread 点）だけをラプラシアン平滑化する。端点は動かさない。

    制御点補間で生じる折れを除くためのもの。平滑化すると曲線がわずかに内側へ寄るので、
    呼び出し側で食い込みチェックをやり直すこと。
    """
    p = np.array(points, float)
    for _ in range(max_iter):
        k = curvature(p)
        bad = np.nonzero(k > 1.0 / min_radius)[0]
        if bad.size == 0:
            break
        mask = np.zeros(len(p), bool)
        for o in range(-spread, spread + 1):
            mask[np.clip(bad + o, 1, len(p) - 2)] = True
        idx = np.nonzero(mask)[0]
        p[idx] += 0.5 * (0.5 * (p[idx - 1] + p[idx + 1]) - p[idx])
    return p
