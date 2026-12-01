"""離散弾性ロッド（DER）の系：エネルギー・勾配・ヘッセ行列。

参考：Bergou ら "Discrete Elastic Rods"（2008）、Choi・Jawed ら（2021）、
      Li ら "Incremental Potential Contact"（2020）の遅延（lagged）摩擦。

自由度は節点位置のみ（ねじれ角なし）。円形断面・等方性で、自然形状が直線なので、
両端が回転自由ならねじりは解に影響しない（CLAUDE.md の設計方針どおり小さく扱う）。

エネルギー
  伸び   : Σ L0_j Ψ(ε_j)              ε = |e|/L0 - 1（公称ひずみ）
  曲げ   : Σ EI |κb_i - c_i|² / (L0_{i-1}+L0_i)   κb = 2 e0×e1 / (|e0||e1| + e0·e1)
           c_i = rest_scale × κb_i(初期形状)。糸の自然形状は直線（c = 0）。rest_scale は
           ゆるい初期形状を自然になじませるホモトピー用で、両端を固定したまま 1→0 と下げてから荷重をかける。
           c をベクトルで持つので c ≠ 0 の間は剛体回転に不変でない（途中経過だけの話で、c = 0 の解は影響を受けない）。
           大きさだけ（(|κb|-c)²）にすると曲げの向きが自由に回れて悪条件になるため、こちらにしている
  曲げ塑性: rest_scale = 0 のとき、自然曲率を大きさ c_p（plastic_c）で持ち E = EI (|κb| - c_p)² / (L0_{i-1}+L0_i)。
           収束した各ステップの後に update_plastic() で弾完全塑性のリターンマッピングをする：
           ||κb| - c_p| が降伏曲率 κ_p·ℓ を超えたら超えた分だけ c_p を動かす。κ_p = M_p / EI、
           M_p = σy d³/6（円形断面の全塑性モーメント）。ねじれを持たないので曲げの向きは記憶しない
  接触   : Σ ½ k (d - dist)²            非隣接エッジ間（中心線距離 < 線径）
  剛体   : Σ ½ k (d/2 - φ(x))²          節点と剛体（トーラス・円柱）の符号付き距離 φ
  摩擦   : Σ μ λ f0(|u_T|)              正則化クーロン（λ・接線面は荷重ステップの始めで固定）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .material import Section


# ---------------------------------------------------------------- 剛体

@dataclass(frozen=True)
class Torus:
    """x=0 面のリング（中心＝原点、軸＝x）。KnotLab のアイ。"""
    ring_radius: float
    wire_radius: float

    def sdf(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rho = np.hypot(x[:, 1], x[:, 2])
        rho_s = np.maximum(rho, 1e-12)
        qx, qr = x[:, 0], rho - self.ring_radius
        q = np.maximum(np.hypot(qx, qr), 1e-12)
        n = np.column_stack([qx / q, qr / q * x[:, 1] / rho_s, qr / q * x[:, 2] / rho_s])
        return q - self.wire_radius, n


@dataclass(frozen=True)
class Cylinder:
    """無限円柱（軸 = axis、点 center を通る）。キャプスタン検証用。"""
    radius: float
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def sdf(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(self.axis, float)
        a = a / np.linalg.norm(a)
        r = x - np.asarray(self.center, float)
        r = r - np.outer(r @ a, a)
        dist = np.maximum(np.linalg.norm(r, axis=1), 1e-12)
        return dist - self.radius, r / dist[:, None]


@dataclass
class LineContinuation:
    """本線の引張端の先に続く糸を表す半無限円柱（origin から direction へ、半径 radius）。

    モデルの本線は有限長で切ってあるので、そのままだとループが本線の端から抜けられてしまう。
    実際の本線はリールまで続いているので、端の先を剛体の円柱で塞ぐ。origin は引張端に合わせて動かす。
    exclude の節点（本線自身の端付近）は接触を見ない。
    """
    origin: np.ndarray
    direction: np.ndarray
    radius: float
    exclude: np.ndarray

    def sdf(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = self.direction / np.linalg.norm(self.direction)
        r = x - self.origin
        t = np.maximum(r @ u, 0.0)
        v = r - np.outer(t, u)
        dist = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
        phi = dist - self.radius
        phi[self.exclude] = np.inf
        return phi, v / dist[:, None]


# ---------------------------------------------------------------- 補助

def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(m,3) どうしの外積（np.cross より速い）。"""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def _psd(h: np.ndarray) -> np.ndarray:
    """局所ヘッセ行列（m,k,k）の負の固有値を 0 に切って半正定値にする。"""
    w, v = np.linalg.eigh(h)
    return (v * np.clip(w, 0.0, None)[:, None, :]) @ np.swapaxes(v, 1, 2)


class Assembly:
    """エネルギー・勾配・疎ヘッセ行列の足し込み。"""

    def __init__(self, n_nodes: int, need_hess: bool = True, project: bool = True):
        self.n = n_nodes
        self.project = project          # False なら要素ヘッセ行列を半正定値に切り詰めない（本来のニュートン）
        self.energy = 0.0
        self.grad = np.zeros((n_nodes, 3))
        self.need_hess = need_hess
        self._r: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._v: list[np.ndarray] = []

    def add_grad(self, nodes: np.ndarray, g: np.ndarray) -> None:
        """nodes (m,k), g (m,k,3)"""
        np.add.at(self.grad, nodes.ravel(), g.reshape(-1, 3))

    def add_hess(self, nodes: np.ndarray, h: np.ndarray) -> None:
        """nodes (m,k), h (m,3k,3k)"""
        if not self.need_hess or len(nodes) == 0:
            return
        m, k = nodes.shape
        dof = (3 * nodes[:, :, None] + np.arange(3)).reshape(m, 3 * k)
        self._r.append(np.repeat(dof[:, :, None], 3 * k, axis=2).ravel())
        self._c.append(np.repeat(dof[:, None, :], 3 * k, axis=1).ravel())
        self._v.append(h.ravel())

    def matrix(self) -> sp.csr_matrix:
        n = 3 * self.n
        if not self._r:
            return sp.csr_matrix((n, n))
        return sp.coo_matrix(
            (np.concatenate(self._v), (np.concatenate(self._r), np.concatenate(self._c))), shape=(n, n)
        ).tocsr()


def segment_closest(p1, q1, p2, q2) -> tuple[np.ndarray, np.ndarray]:
    """線分 p1q1 と p2q2 の最近接点パラメータ (s, t)（Ericson, Real-Time Collision Detection 5.1.9）。"""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    den = a * e - b * b
    s = np.where(den > 1e-14 * a * e, np.clip((b * f - c * e) / np.maximum(den, 1e-300), 0, 1), 0.0)
    t = (b * s + f) / e
    lo, hi = t < 0, t > 1
    s = np.where(lo, np.clip(-c / a, 0, 1), np.where(hi, np.clip((b - c) / a, 0, 1), s))
    t = np.clip(t, 0, 1)
    return s, t


def _f0_f1(y: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """IPC の摩擦正則化：f0(y)（エネルギー）と f1 = f0'（|u| < eps で滑らかに 0 へ）。"""
    small = y < eps
    f0 = np.where(small, y * y / eps - y ** 3 / (3 * eps * eps) + eps / 3, y)
    f1 = np.where(small, 2 * y / eps - y * y / (eps * eps), 1.0)
    return f0, f1


# ---------------------------------------------------------------- 摩擦（遅延）

@dataclass
class FrictionLag:
    """荷重ステップ中は固定する摩擦の情報。nodes (m,k)・重み w (m,k)・接線射影 P (m,3,3)・法線力 λ (m)。"""
    nodes: np.ndarray
    w: np.ndarray
    P: np.ndarray
    lam: np.ndarray
    x_ref: np.ndarray            # ステップ開始時の節点位置（すべり量の基準）

    @staticmethod
    def empty(x_ref: np.ndarray) -> "FrictionLag":
        return FrictionLag(np.zeros((0, 1), int), np.zeros((0, 1)), np.zeros((0, 3, 3)), np.zeros(0), x_ref.copy())


# ---------------------------------------------------------------- 系

@dataclass
class RodSystem:
    """複数本のロッド（同じ断面）＋剛体。points_list の各要素が1本の中心線 (n_i,3)。"""
    points_list: list[np.ndarray]
    section: Section
    contact_stiffness: float | None = None   # k [N/mm]（None なら 50·EA/d）
    friction: float = 0.0                    # μ
    friction_eps: float = 1e-2               # 正則化のすべり量 [mm]（これ以下は付着扱い。2号の線径の約4%）
    obstacles: list = field(default_factory=list)
    self_contact: bool = True
    exclude_arc: float | None = None         # 同じロッド内で接触を見ない弧長（None なら 1.5·d）
    bend_scale: float = 1.0                  # 曲げ剛性の倍率（検証用）
    rest_scale: float = 0.0                  # 自然曲率 = rest_scale × 初期形状の曲率（0 = 直線）
    plastic: bool = False                    # 曲げ塑性（自然曲率の大きさ plastic_c を更新する）

    def __post_init__(self) -> None:
        pts = [np.asarray(p, float) for p in self.points_list]
        self.X0 = np.vstack(pts)
        self.n_nodes = len(self.X0)
        starts = np.cumsum([0] + [len(p) for p in pts])
        self.rod_ranges = [(int(starts[i]), int(starts[i + 1])) for i in range(len(pts))]
        ea, eb, er, el, tri = [], [], [], [], []
        for r, (a, b) in enumerate(self.rod_ranges):
            idx = np.arange(a, b)
            ea.append(idx[:-1]); eb.append(idx[1:])
            er.append(np.full(b - a - 1, r)); el.append(np.arange(b - a - 1))
            if b - a >= 3:
                tri.append(np.column_stack([idx[:-2], idx[1:-1], idx[2:]]))
        self.edge_a = np.concatenate(ea)
        self.edge_b = np.concatenate(eb)
        self.edge_rod = np.concatenate(er)
        self.edge_local = np.concatenate(el)
        self.L0 = np.linalg.norm(self.X0[self.edge_b] - self.X0[self.edge_a], axis=1)
        self.tri = np.vstack(tri) if tri else np.zeros((0, 3), int)
        # 三つ組 (i-1,i,i+1) の両側エッジ。同じロッド内なのでエッジ番号は節点番号 - ロッド番号
        node_rod = np.zeros(self.n_nodes, int)
        for r, (a, b) in enumerate(self.rod_ranges):
            node_rod[a:b] = r
        e0 = self.tri[:, 0] - node_rod[self.tri[:, 0]]
        self.tri_lsum = self.L0[e0] + self.L0[e0 + 1]
        if len(self.tri):
            i0, i1, i2 = self.tri.T
            kb0, *_ = self._kb(self.X0[i1] - self.X0[i0], self.X0[i2] - self.X0[i1])
            self.kb0 = kb0
        else:
            self.kb0 = np.zeros((0, 3))
        self.plastic_c = np.zeros(len(self.tri))       # 塑性で残った自然曲率の大きさ（κb 単位）
        ax = self.section.axial
        d = self.section.diameter
        self.plastic_moment = (ax.yield_stress * d ** 3 / 6.0) if ax.bilinear else math.inf
        kp = self.plastic_moment / self.section.bending_stiffness
        self.kb_yield = kp * 0.5 * self.tri_lsum      # 降伏曲率を κb の単位にしたもの
        d = self.section.diameter
        self.k = self.contact_stiffness or 50.0 * self.section.axial.youngs * self.section.axial.area / d
        arc = self.exclude_arc if self.exclude_arc is not None else 1.5 * d
        self.exclude_edges = max(int(math.ceil(arc / self.L0.min())), 1)

    # ------------------------------------------------ 伸び
    def _stretch(self, x: np.ndarray, asm: Assembly) -> None:
        a, b = self.edge_a, self.edge_b
        e = x[b] - x[a]
        l = np.linalg.norm(e, axis=1)
        eps = l / self.L0 - 1.0
        law = self.section.axial
        asm.energy += float(np.sum(self.L0 * law.energy_density(eps)))
        nf, dn = law.force(eps)
        t = e / l[:, None]
        f = nf[:, None] * t
        asm.add_grad(np.column_stack([a, b]), np.stack([-f, f], axis=1))
        if asm.need_hess:
            tt = np.einsum("mi,mj->mij", t, t)
            K = (dn / self.L0)[:, None, None] * tt + ((np.maximum(nf, 0) if asm.project else nf) / l)[:, None, None] * (np.eye(3) - tt)
            H = np.zeros((len(a), 6, 6))
            H[:, :3, :3] = K; H[:, 3:, 3:] = K; H[:, :3, 3:] = -K; H[:, 3:, :3] = -K
            asm.add_hess(np.column_stack([a, b]), H)

    # ------------------------------------------------ 曲げ
    @staticmethod
    def _kb(e0: np.ndarray, e1: np.ndarray):
        n0 = _norm(e0)
        n1 = _norm(e1)
        D = n0 * n1 + np.einsum("ij,ij->i", e0, e1)
        kb = 2.0 * _cross(e0, e1) / D[:, None]
        return kb, D, n0, n1

    def _bend_grad_local(self, xa, xb, xc, w, c=None, cmag=None):
        e0, e1 = xb - xa, xc - xb
        kb, D, n0, n1 = self._kb(e0, e1)
        k2 = np.einsum("ij,ij->i", kb, kb)
        if cmag is not None:
            # E = w (|κb| - c)²：dE/dκb = 2w (1 - c/|κb|) κb
            kn = np.sqrt(np.maximum(k2, 1e-24))
            energy = w * (kn - cmag) ** 2
            kmod = kb * (1.0 - cmag / kn)[:, None]
            kv = np.einsum("ij,ij->i", kb, kmod)
            dD0 = (n1 / n0)[:, None] * e0 + e1
            dD1 = (n0 / n1)[:, None] * e1 + e0
            g0 = 2 * w[:, None] * (2 * _cross(e1, kmod) / D[:, None] - dD0 * (kv / D)[:, None])
            g1 = 2 * w[:, None] * (-2 * _cross(e0, kmod) / D[:, None] - dD1 * (kv / D)[:, None])
            return energy, np.stack([-g0, g0 - g1, g1], axis=1)
        if c is not None:
            # E = w |κb - c|²：dE/dκb = 2w (κb - c) なので κb を κb - c に置き換えれば下の式がそのまま使える
            kb = kb - c
            energy = w * np.einsum("ij,ij->i", kb, kb)
        else:
            energy = None
        dD0 = (n1 / n0)[:, None] * e0 + e1
        dD1 = (n0 / n1)[:, None] * e1 + e0
        # dE/de = 2w J^T κb（J = ∂κb/∂e）
        # J^T v = (2/D)(e1×v) - dD0 (κb·v)/D（v = dE/dκb / 2w）
        kv = k2 if c is None else np.einsum("ij,ij->i", kb + c, kb)
        g0 = 2 * w[:, None] * (2 * _cross(e1, kb) / D[:, None] - dD0 * (kv / D)[:, None])
        g1 = 2 * w[:, None] * (-2 * _cross(e0, kb) / D[:, None] - dD1 * (kv / D)[:, None])
        return (w * k2 if energy is None else energy), np.stack([-g0, g0 - g1, g1], axis=1)

    def _bend(self, x: np.ndarray, asm: Assembly) -> None:
        if len(self.tri) == 0 or self.bend_scale == 0:
            return
        i0, i1, i2 = self.tri.T
        w = self.bend_scale * self.section.bending_stiffness / self.tri_lsum
        c = self.rest_scale * self.kb0 if self.rest_scale > 0 else None
        cm = self.plastic_c if (c is None and self.plastic and np.any(self.plastic_c > 0)) else None
        E, g = self._bend_grad_local(x[i0], x[i1], x[i2], w, c, cm)
        asm.energy += float(E.sum())
        asm.add_grad(self.tri, g)
        if asm.need_hess:
            # 局所 9×9 は解析勾配の中心差分で作り、半正定値化する
            m = len(i0)
            loc = np.stack([x[i0], x[i1], x[i2]], axis=1).reshape(m, 9)
            h = 1e-6 * self.L0.mean()
            H = np.empty((m, 9, 9))
            for j in range(9):
                lp, lm = loc.copy(), loc.copy()
                lp[:, j] += h; lm[:, j] -= h
                gp = self._bend_grad_local(lp[:, 0:3], lp[:, 3:6], lp[:, 6:9], w, c, cm)[1].reshape(m, 9)
                gm = self._bend_grad_local(lm[:, 0:3], lm[:, 3:6], lm[:, 6:9], w, c, cm)[1].reshape(m, 9)
                H[:, :, j] = (gp - gm) / (2 * h)
            H = 0.5 * (H + np.swapaxes(H, 1, 2))
            asm.add_hess(self.tri, _psd(H) if asm.project else H)

    # ------------------------------------------------ 接触（ロッド同士）
    def candidate_pairs(self, x: np.ndarray, margin: float) -> np.ndarray:
        """エッジ中点の近傍探索（KD 木）で候補ペア (m,2) を返す。"""
        if not self.self_contact and len(self.rod_ranges) == 1:
            return np.zeros((0, 2), int)
        mid = 0.5 * (x[self.edge_a] + x[self.edge_b])
        lmax = float(np.max(np.linalg.norm(x[self.edge_b] - x[self.edge_a], axis=1)))
        pairs = cKDTree(mid).query_pairs(self.section.diameter + lmax + margin, output_type="ndarray")
        if len(pairs) == 0:
            return np.zeros((0, 2), int)
        i, j = pairs[:, 0], pairs[:, 1]
        same = self.edge_rod[i] == self.edge_rod[j]
        near = same & (np.abs(self.edge_local[i] - self.edge_local[j]) <= self.exclude_edges)
        keep = ~near if self.self_contact else ~same
        return pairs[keep]

    def _edge_geometry(self, x: np.ndarray, pairs: np.ndarray):
        i, j = pairs[:, 0], pairs[:, 1]
        a0, a1, b0, b1 = self.edge_a[i], self.edge_b[i], self.edge_a[j], self.edge_b[j]
        s, t = segment_closest(x[a0], x[a1], x[b0], x[b1])
        pa = x[a0] + s[:, None] * (x[a1] - x[a0])
        pb = x[b0] + t[:, None] * (x[b1] - x[b0])
        r = pa - pb
        dist = np.maximum(_norm(r), 1e-12)
        nodes = np.column_stack([a0, a1, b0, b1])
        w = np.column_stack([1 - s, s, -(1 - t), -t])
        return nodes, w, r / dist[:, None], dist

    def near_pairs(self, x: np.ndarray, pairs: np.ndarray, reach: float) -> np.ndarray:
        """候補ペアのうち、中心線距離が 線径 + reach 未満のものだけ残す。"""
        if len(pairs) == 0:
            return pairs
        *_, dist = self._edge_geometry(x, pairs)
        return pairs[dist < self.section.diameter + reach]

    def _contact(self, x: np.ndarray, pairs: np.ndarray, asm: Assembly) -> None:
        if len(pairs) == 0:
            return
        nodes, w, n, dist = self._edge_geometry(x, pairs)
        gap = dist - self.section.diameter
        act = gap < 0
        if not act.any():
            return
        nodes, w, n, gap = nodes[act], w[act], n[act], gap[act]
        asm.energy += float(0.5 * self.k * np.sum(gap ** 2))
        asm.add_grad(nodes, (self.k * gap)[:, None, None] * w[:, :, None] * n[:, None, :])
        a = (w[:, :, None] * n[:, None, :]).reshape(len(gap), 12)
        asm.add_hess(nodes, self.k * np.einsum("mi,mj->mij", a, a))

    def _obstacle(self, x: np.ndarray, asm: Assembly) -> None:
        r = self.section.diameter / 2
        for ob in self.obstacles:
            phi, n = ob.sdf(x)
            gap = phi - r
            act = np.nonzero(gap < 0)[0]
            if len(act) == 0:
                continue
            g, nn = gap[act], n[act]
            asm.energy += float(0.5 * self.k * np.sum(g ** 2))
            asm.add_grad(act[:, None], (self.k * g)[:, None, None] * nn[:, None, :])
            asm.add_hess(act[:, None], self.k * np.einsum("mi,mj->mij", nn, nn))

    # ------------------------------------------------ 摩擦
    def friction_lag(self, x: np.ndarray, x_ref: np.ndarray, margin: float = 0.0) -> FrictionLag:
        """x の接触状態（法線・法線力）と、すべり量の基準 x_ref から遅延摩擦を作る。"""
        if self.friction <= 0:
            return FrictionLag.empty(x_ref)
        nodes_l, w_l, n_l, lam_l = [], [], [], []
        pairs = self.candidate_pairs(x, margin)
        if len(pairs):
            nodes, w, n, dist = self._edge_geometry(x, pairs)
            gap = dist - self.section.diameter
            act = gap < 0
            nodes_l.append(nodes[act]); w_l.append(w[act]); n_l.append(n[act]); lam_l.append(-self.k * gap[act])
        r = self.section.diameter / 2
        for ob in self.obstacles:
            phi, n = ob.sdf(x)
            act = np.nonzero(phi - r < 0)[0]
            pad = np.full((len(act), 3), -1)
            nodes_l.append(np.column_stack([act, pad]))
            w_l.append(np.column_stack([np.ones(len(act)), np.zeros((len(act), 3))]))
            n_l.append(n[act]); lam_l.append(-self.k * (phi[act] - r))
        if not nodes_l or sum(len(v) for v in lam_l) == 0:
            return FrictionLag.empty(x_ref)
        nodes = np.vstack(nodes_l)
        w = np.vstack(w_l)
        nodes = np.where(nodes < 0, 0, nodes)   # 剛体側のダミー節点（重み 0）
        n = np.vstack(n_l)
        P = np.eye(3) - np.einsum("mi,mj->mij", n, n)
        return FrictionLag(nodes, w, P, np.concatenate(lam_l), x_ref.copy())

    def _friction(self, x: np.ndarray, lag: FrictionLag, asm: Assembly) -> None:
        if self.friction <= 0 or len(lag.lam) == 0:
            return
        dx = x[lag.nodes] - lag.x_ref[lag.nodes]                    # (m,k,3)
        rel = np.einsum("mk,mki->mi", lag.w, dx)
        u = np.einsum("mij,mj->mi", lag.P, rel)
        y = np.linalg.norm(u, axis=1)
        f0, f1 = _f0_f1(y, self.friction_eps)
        ml = self.friction * lag.lam
        asm.energy += float(np.sum(ml * f0))
        uhat = u / np.maximum(y, 1e-300)[:, None]
        asm.add_grad(lag.nodes, (ml * f1)[:, None, None] * lag.w[:, :, None] * uhat[:, None, :])
        if asm.need_hess:
            coef = ml * np.where(y > 1e-300, f1 / np.maximum(y, 1e-300), 2.0 / self.friction_eps)
            k = lag.nodes.shape[1]
            H = np.einsum("m,mi,mj,mab->miajb", coef, lag.w, lag.w, lag.P).reshape(len(y), 3 * k, 3 * k)
            asm.add_hess(lag.nodes, H)

    # ------------------------------------------------ 合計
    def internal(self, x: np.ndarray, pairs: np.ndarray, lag: FrictionLag | None, need_hess: bool = True,
                 project: bool = True) -> Assembly:
        asm = Assembly(self.n_nodes, need_hess, project)
        self._stretch(x, asm)
        self._bend(x, asm)
        self._contact(x, pairs, asm)
        self._obstacle(x, asm)
        if lag is not None:
            self._friction(x, lag, asm)
        return asm

    # ------------------------------------------------ 出力用の量
    def vertex_kb_norm(self, x: np.ndarray) -> np.ndarray:
        """三つ組ごとの |κb|。"""
        if len(self.tri) == 0:
            return np.zeros(0)
        i0, i1, i2 = self.tri.T
        kb, *_ = self._kb(x[i1] - x[i0], x[i2] - x[i1])
        return _norm(kb)

    def update_plastic(self, x: np.ndarray) -> float:
        """弾完全塑性のリターンマッピング（収束した状態 x で呼ぶ）。c_p の最大変化量（κb 単位）を返す。"""
        if not self.plastic or not np.isfinite(self.plastic_moment) or len(self.tri) == 0:
            return 0.0
        kn = self.vertex_kb_norm(x)
        e = kn - self.plastic_c
        ky = self.kb_yield
        new = np.where(e > ky, kn - ky, np.where(e < -ky, kn + ky, self.plastic_c))
        new = np.maximum(new, 0.0)
        dmax = float(np.max(np.abs(new - self.plastic_c)))
        self.plastic_c = new
        return dmax

    def edge_fields(self, x: np.ndarray, kappa_ref: np.ndarray | None = None,
                    elastic: bool = False) -> dict[str, np.ndarray]:
        """要素（エッジ）ごとの SE1・SF1・SK1・SK2・SM1・SM2（extract.json と同じ意味）。

        曲率は頂点で κ = |κb| / (½(L0_{i-1}+L0_i)) とし、エッジ両端の頂点の平均を要素値にする。
        ねじれ角を持たないので材料座標系の2成分に分けられない。SK1 に大きさを入れ、SK2 = 0 とする
        （判定 A/B は hypot(SK1,SK2) しか使わないので結果は同じ）。
        kappa_ref（頂点ごとの曲率 [1/mm]、長さ n_nodes）を与えると、SK1 = |κ - κ_ref| の要素平均
        （基準状態からの曲率の大きさの変化）とし、SM1 = min(EI·SK1, M_p)（全塑性モーメントで頭打ち）とする。
        elastic=True なら曲率は弾性曲率（曲率の大きさ − くせ）で測る。引張中に塑性で曲がっていく分は
        くせの更新に入るので判定には数えない（ユーザー了承の案2）。kappa_ref も弾性曲率で渡すこと。
        """
        e = x[self.edge_b] - x[self.edge_a]
        eps = np.linalg.norm(e, axis=1) / self.L0 - 1.0
        nf, _ = self.section.axial.force(eps)
        kv = self.vertex_curvature(x, elastic)
        if kappa_ref is not None:
            kv = np.abs(kv - kappa_ref)
        kappa = 0.5 * (kv[self.edge_a] + kv[self.edge_b])
        ei = self.bend_scale * self.section.bending_stiffness
        m = ei * kappa if kappa_ref is None else np.minimum(ei * kappa, self.plastic_moment)
        z = np.zeros_like(eps)
        return {"SE1": eps, "SF1": nf, "SK1": kappa, "SK2": z, "SM1": m, "SM2": z}

    def vertex_curvature(self, x: np.ndarray, elastic: bool = False) -> np.ndarray:
        """節点ごとの曲率 [1/mm]（端は 0）。elastic=True なら弾性曲率 = 曲率の大きさ − くせ（塑性で残った分）。"""
        kv = np.zeros(self.n_nodes)
        if len(self.tri):
            kn = self.vertex_kb_norm(x)
            if elastic and self.plastic:
                kn = kn - self.plastic_c
            kv[self.tri[:, 1]] = kn / (0.5 * self.tri_lsum)
        return kv
