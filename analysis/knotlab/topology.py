"""結び方の検査（トポロジー）。

形状が意図した結び方になっているか、解析中に糸がすり抜けていないかを、位相不変量で確かめる。

- knot_determinant : 両端を遠方で閉じた曲線の「結び目の行列式」|Δ(-1)|（Fox 彩色行列の小行列式）。
                     ほどけている = 1、ひと結び（三葉）= 3、8 の字 = 5、二重のひと結び（5_2）= 7 …
                     アイは含めない（アイを抜き取ったときの糸だけの結び目）。
- eye_linking      : 閉じた曲線がアイの円板（x=0 面、半径 R）を通る回数（符号付き = 絡み数）と、
                     符号なしの通過回数。
両端の閉じ方：各端を端の接線方向へ遠くまで伸ばし、さらに遠くの1点で結ぶ。端の延長が結び目を
貫かない限り（端が外へ向いていれば）一意に決まる。
"""
from __future__ import annotations

import numpy as np


def close_curve(points: np.ndarray, scale: float = 50.0) -> np.ndarray:
    p = np.asarray(points, float)
    size = float(np.max(np.ptp(p, axis=0))) or 1.0
    far = scale * size
    c = p.mean(axis=0)
    u0 = p[0] - p[1]
    u1 = p[-1] - p[-2]
    u0 /= np.linalg.norm(u0)
    u1 /= np.linalg.norm(u1)
    a = p[0] + far * u0
    b = p[-1] + far * u1
    m = u0 + u1
    if np.linalg.norm(m) < 1e-6:
        m = np.cross(u0, [0.0, 0.0, 1.0])
        if np.linalg.norm(m) < 1e-6:
            m = np.cross(u0, [0.0, 1.0, 0.0])
    m = c + 3.0 * far * m / np.linalg.norm(m)
    return np.vstack([[a], p, [b], [m]])   # 閉曲線（最後 → 最初の線分を含む）


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def _crossings(P: np.ndarray):
    """閉ポリライン P の xy 射影での交差：(下側の位置, 上側の位置)。位置は 線分番号 + パラメータ。"""
    n = len(P)
    A, B = P, np.roll(P, -1, axis=0)
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]
    a, b, c, d = A[i, :2], B[i, :2], A[j, :2], B[j, :2]
    r, s = b - a, d - c
    den = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    # ほぼ平行（同一直線上の延長など）は交差とみなさない
    ok = np.abs(den) > 1e-9 * np.hypot(r[:, 0], r[:, 1]) * np.hypot(s[:, 0], s[:, 1])
    qa = c - a
    t = np.where(ok, (qa[:, 0] * s[:, 1] - qa[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (qa[:, 0] * r[:, 1] - qa[:, 1] * r[:, 0]) / np.where(ok, den, 1), -1)
    eps = 1e-9
    hit = ok & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    i, j, t, u = i[hit], j[hit], np.clip(t[hit], 0, 1), np.clip(u[hit], 0, 1)
    # 線分の端点ちょうどの交差は隣の線分でも拾われるので、位置で重複を除く
    pos = np.column_stack([(i + t) % n, (j + u) % n])
    if len(pos):
        key = np.round(pos * 1e6).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        first = np.sort(first)
        i, j, t, u = i[first], j[first], t[first], u[first]
    zi = A[i, 2] + t * (B[i, 2] - A[i, 2])
    zj = A[j, 2] + u * (B[j, 2] - A[j, 2])
    pi, pj = (i + t) % n, (j + u) % n
    under = np.where(zi < zj, pi, pj)
    over = np.where(zi < zj, pj, pi)
    return under, over


def _bareiss_det(m: list[list[int]]) -> int:
    n = len(m)
    if n == 0:
        return 1
    a = [row[:] for row in m]
    sign, prev = 1, 1
    for k in range(n - 1):
        if a[k][k] == 0:
            sw = next((r for r in range(k + 1, n) if a[r][k] != 0), None)
            if sw is None:
                return 0
            a[k], a[sw] = a[sw], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


def _determinant_once(P: np.ndarray) -> int:
    under, over = _crossings(P)
    nc = len(under)
    if nc == 0:
        return 1
    order = np.sort(under)
    # 弧 k は under の k 番目から k+1 番目まで（巡回）。位置 p を含む弧の番号
    def arc_of(p):
        return int(np.searchsorted(order, p, side="right") - 1) % nc
    rows = []
    for u, o in zip(under, over):
        k = int(np.searchsorted(order, u))      # この交差で始まる弧
        row = [0] * nc
        row[arc_of(o)] += 2
        row[(k - 1) % nc] -= 1                  # 入ってくる弧
        row[k] -= 1                             # 出ていく弧
        rows.append(row)
    minor = [r[:-1] for r in rows[:-1]]
    return abs(_bareiss_det(minor))


def knot_determinant(points: np.ndarray, trials: int = 5, seed: int = 0) -> int:
    """両端を閉じた中心線の結び目の行列式。射影の向きを変えて数回計算し、多数決をとる。"""
    P0 = close_curve(points)
    rng = np.random.default_rng(seed)
    vals = [_determinant_once(P0 @ _rotation(rng).T) for _ in range(trials)]
    odd = [v for v in vals if v % 2 == 1]          # 結び目の行列式は必ず奇数
    if not odd:
        raise ValueError(f"結び目の行列式が求まらない（射影が退化）: {vals}")
    return max(set(odd), key=odd.count)


def eye_linking(points: np.ndarray, ring_radius: float) -> tuple[int, int]:
    """(絡み数, 円板の通過回数)。アイは x=0 面・中心原点・半径 ring_radius の円。

    両端は接線方向ではなく +x 方向（本線の引張方向）へ延ばしてから遠くで閉じる。接線方向に延ばすと、
    アイから外れた端糸の先端がたまたまリングの方を向いていたとき、延長線が円板を通って
    「掛かっている」と誤判定するため（ユニで実際に起きた）。
    """
    p = np.asarray(points, float)
    size = float(np.max(np.ptp(p, axis=0))) or 1.0
    xf = p[:, 0].max() + 10.0 * size
    far = 10.0 * size + ring_radius
    a = [xf, p[0, 1], p[0, 2]]
    b = [xf, p[-1, 1], p[-1, 2]]
    P = np.vstack([[[xf, far, far]], [a], p, [b]])
    A, B = P, np.roll(P, -1, axis=0)
    cross = (A[:, 0] == 0) | (np.sign(A[:, 0]) != np.sign(B[:, 0]))
    cross &= A[:, 0] != B[:, 0]
    t = -A[cross, 0] / (B[cross, 0] - A[cross, 0])
    q = A[cross] + t[:, None] * (B[cross] - A[cross])
    inside = np.hypot(q[:, 1], q[:, 2]) < ring_radius
    s = np.sign(B[cross, 0] - A[cross, 0])[inside]
    return int(s.sum()), int(inside.sum())


# ---------------------------------------------------------------- 糸＋アイの絡み目

def _determinant_multi(comps: list[np.ndarray]) -> int:
    """複数の閉ポリライン（成分）からなる絡み目の行列式（Fox 彩色行列の小行列式）。分離した絡み目は 0。"""
    segs_a, segs_b, cid, loc, sizes = [], [], [], [], []
    for c, P in enumerate(comps):
        n = len(P)
        segs_a.append(P)
        segs_b.append(np.roll(P, -1, axis=0))
        cid.append(np.full(n, c))
        loc.append(np.arange(n))
        sizes.append(n)
    A, B = np.vstack(segs_a), np.vstack(segs_b)
    cid, loc = np.concatenate(cid), np.concatenate(loc)
    sizes = np.array(sizes)
    off = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    i, j = np.triu_indices(len(A), k=1)
    same = cid[i] == cid[j]
    nloc = sizes[cid[i]]
    adj = same & ((np.abs(loc[i] - loc[j]) == 1) | (np.abs(loc[i] - loc[j]) == nloc - 1))
    i, j = i[~adj], j[~adj]
    a, b, c_, d = A[i, :2], B[i, :2], A[j, :2], B[j, :2]
    r, s = b - a, d - c_
    den = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    ok = np.abs(den) > 1e-9 * np.hypot(r[:, 0], r[:, 1]) * np.hypot(s[:, 0], s[:, 1])
    qa = c_ - a
    t = np.where(ok, (qa[:, 0] * s[:, 1] - qa[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (qa[:, 0] * r[:, 1] - qa[:, 1] * r[:, 0]) / np.where(ok, den, 1), -1)
    eps = 1e-9
    hit = ok & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    i, j, t, u = i[hit], j[hit], np.clip(t[hit], 0, 1), np.clip(u[hit], 0, 1)
    # 位置 = 成分の先頭 + 線分番号 + パラメータ（成分内で巡回）
    def gpos(k, w):
        return off[cid[k]] + (loc[k] + w) % sizes[cid[k]]
    pi, pj = gpos(i, t), gpos(j, u)
    if len(pi):
        key = np.round(np.column_stack([pi, pj]) * 1e6).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        first = np.sort(first)
        i, j, t, u, pi, pj = i[first], j[first], t[first], u[first], pi[first], pj[first]
    zi = A[i, 2] + t * (B[i, 2] - A[i, 2])
    zj = A[j, 2] + u * (B[j, 2] - A[j, 2])
    under = np.where(zi < zj, pi, pj)
    over = np.where(zi < zj, pj, pi)
    # 弧：成分ごとに under の位置で区切る（under のない成分は成分全体で1つの弧）
    arcs = []          # (成分, 区切り位置の配列)
    arc_base = []
    n_arcs = 0
    comp_of = lambda p: int(np.searchsorted(off, p, side="right") - 1)
    unders_by = [np.sort(under[[comp_of(p) == c for p in under]]) for c in range(len(comps))]
    for c in range(len(comps)):
        arc_base.append(n_arcs)
        n_arcs += max(len(unders_by[c]), 1)

    def arc_of(p):
        c = comp_of(p)
        ub = unders_by[c]
        if len(ub) == 0:
            return arc_base[c]
        return arc_base[c] + int(np.searchsorted(ub, p, side="right") - 1) % len(ub)

    rows = []
    for uu, oo in zip(under, over):
        c = comp_of(uu)
        ub = unders_by[c]
        k = int(np.searchsorted(ub, uu))
        row = [0] * n_arcs
        row[arc_of(oo)] += 2
        row[arc_base[c] + (k - 1) % len(ub)] -= 1
        row[arc_base[c] + k] -= 1
        rows.append(row)
    if not rows:
        return 0 if len(comps) > 1 else 1
    minor = [r[:-1] for r in rows[:-1]]
    return abs(_bareiss_det(minor))


def ring_curve(ring_radius: float, n: int = 240) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.zeros(n), ring_radius * np.cos(th), ring_radius * np.sin(th)])


def link_determinant(points: np.ndarray, ring_radius: float, trials: int = 5, seed: int = 0) -> int:
    """（両端を閉じた糸）＋（アイの中心線の円）の2成分の絡み目の行列式。多数決。

    ヌース型（ユニ・パロマーなど）はアイを抜くと糸だけではほどける（knot_determinant = 1）ので、
    アイと合わせた絡み目で結び方を判別する。糸がアイを1回くぐるだけ（ホップの絡み目）なら 2。
    """
    P0 = close_curve(points)
    ring = ring_curve(ring_radius)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        Rm = _rotation(rng)
        vals.append(_determinant_multi([P0 @ Rm.T, ring @ Rm.T]))
    return max(set(vals), key=vals.count)


def tag_knot_determinant(points: np.ndarray, start: int, back: tuple[float, float, float] = (-1.0, 0.0, 0.0),
                         reach: float = 30.0) -> int:
    """端糸の部分（points[start:]）だけの結び目の行列式。始点を back 方向へ遠くまで伸ばして閉じる。

    ユニ・パロマーのようなヌース型は、本線やアイと合わせると位相的には外せてしまう
    （コイルを折り返しの端やアイの上から抜き取れる）ので、端糸が自分で作っている結び目で判別する。
    """
    tag = np.asarray(points)[start:]
    b = np.asarray(back, float)
    b /= np.linalg.norm(b)
    left = np.linspace(tag[0] + reach * b, tag[0], 60)[:-1]
    return knot_determinant(np.vstack([left, tag]))
