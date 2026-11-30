"""準静的ソルバ：荷重ステップごとに増分ポテンシャルをニュートン法で最小化する。

各ステップで解く問題（x_n は前ステップの収束解）
    min_x  E_int(x) + D_fric(x; x_n) - f_ext·x
    s.t.   拘束自由度 = 指定値
剛体モード（ゆるい端糸など）でヘッセ行列が特異になるのを避けるため、ニュートン方向は (H + cI) で解く
（Levenberg–Marquardt の減衰。目的関数には入れないので収束解は偏らない）。
反力は拘束自由度での ∂E_int/∂x（外力は含めない）。Abaqus の RF と同じ向き。

摩擦は IPC と同じく遅延で扱う：接触法線・法線力はステップ開始時（2回目以降は前回解）で固定し、
すべり量は x_n からの接線方向変位で測る。lag_iters 回くり返して法線力の遅れを小さくする。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from .system import FrictionLag, RodSystem


@dataclass
class SolveOptions:
    tol_force: float = 1e-7        # 自由度の残差（最大値）[N]
    max_iter: int = 200
    max_move: float | None = None  # 1回のニュートン更新での節点移動の上限（None なら 0.1·d）
    reg: float = 1e-8              # 減衰 c = reg × EA / 平均要素長（ヘッセ行列にのみ加える）
    lag_iters: int = 2


@dataclass
class StepResult:
    x: np.ndarray
    iterations: int
    residual: float
    converged: bool
    reaction: np.ndarray           # (N,3)：拘束自由度での内力（その他は 0）
    history: list = field(default_factory=list)


class QuasiStaticSolver:
    def __init__(self, system: RodSystem, fixed: np.ndarray, options: SolveOptions | None = None):
        """fixed: (N,3) bool。True の自由度は各ステップで指定値に拘束する。"""
        self.sys = system
        self.fixed = np.asarray(fixed, bool).reshape(system.n_nodes, 3)
        self.free = ~self.fixed.ravel()
        self.opt = options or SolveOptions()
        d = system.section.diameter
        self.max_move = self.opt.max_move or 0.1 * d
        ax = system.section.axial
        self.c = self.opt.reg * ax.youngs * ax.area / float(system.L0.mean())

    # ------------------------------------------------------------------
    def _objective(self, x, x_n, pairs, lag, f_ext, need_hess):
        asm = self.sys.internal(x, pairs, lag, need_hess)
        e = asm.energy - float(np.sum(f_ext * x))
        g = asm.grad - f_ext
        return e, g, asm

    def step(self, x_n: np.ndarray, prescribed: np.ndarray, f_ext: np.ndarray | None = None,
             lag: FrictionLag | None = None, x_init: np.ndarray | None = None) -> StepResult:
        """1 荷重ステップ。prescribed は (N,3) で、fixed の位置の値だけ使う。"""
        sys, opt = self.sys, self.opt
        f_ext = np.zeros_like(x_n) if f_ext is None else f_ext
        x = (x_n if x_init is None else x_init).copy()
        x[self.fixed] = prescribed[self.fixed]
        margin = 4.0 * self.max_move
        hist = []
        res = np.inf
        it = 0
        for it in range(1, opt.max_iter + 1):
            pairs = sys.candidate_pairs(x, margin)
            e, g, asm = self._objective(x, x_n, pairs, lag, f_ext, True)
            gf = g.ravel()[self.free]
            res = float(np.max(np.abs(gf))) if gf.size else 0.0
            hist.append(res)
            if res < opt.tol_force:
                break
            H = asm.matrix()
            Hff = H[self.free][:, self.free] + self.c * _eye(gf.size)
            try:
                p = spla.spsolve(Hff.tocsc(), -gf)
            except RuntimeError:
                p = -gf
            if not np.all(np.isfinite(p)) or p @ gf >= 0:
                p = -gf
            dx = np.zeros(x.size)
            dx[self.free] = p
            dx = dx.reshape(-1, 3)
            mv = float(np.max(np.linalg.norm(dx, axis=1)))
            alpha = min(1.0, self.max_move / mv) if mv > 0 else 1.0
            slope = float(p @ gf)
            for _ in range(30):
                xt = x + alpha * dx
                et = self._objective(xt, x_n, pairs, lag, f_ext, False)[0]
                if et <= e + 1e-4 * alpha * slope:
                    break
                alpha *= 0.5
            else:
                xt = x + alpha * dx
            x = xt
        asm = sys.internal(x, sys.candidate_pairs(x, margin), lag, False)
        reac = np.where(self.fixed, asm.grad, 0.0)
        return StepResult(x, it, res, res < opt.tol_force, reac, hist)

    def solve(self, x_n: np.ndarray, prescribed: np.ndarray, f_ext: np.ndarray | None = None) -> StepResult:
        """遅延摩擦をくり返し更新して 1 荷重ステップを解く。"""
        lag = self.sys.friction_lag(x_n, x_n) if self.sys.friction > 0 else None
        out = self.step(x_n, prescribed, f_ext, lag)
        for _ in range(self.opt.lag_iters - 1):
            if lag is None:
                break
            lag = self.sys.friction_lag(out.x, x_n)
            out = self.step(x_n, prescribed, f_ext, lag, x_init=out.x)
        return out


def _eye(n: int):
    import scipy.sparse as sp
    return sp.identity(n, format="csr")
