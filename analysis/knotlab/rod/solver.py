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
    max_move: float | None = None  # 1回のニュートン更新での節点移動の上限（None なら 0.25·d）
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
        self.max_move = self.opt.max_move or 0.25 * d
        ax = system.section.axial
        self.lm = 0.0                # 現在の LM 減衰
        self.eta = 0.0               # 粘性減衰（擬似時間ステップ用）。0 なら静的
        self.trace: list = []
        self.sub_log: list = []      # 擬似時間サブステップ (η/k_ref, 反復, 収束, 最大移動量)：診断用        # (残差, α, 本来のヘッセ行列を使ったか)：診断用
        self.c = self.opt.reg * ax.youngs * ax.area / float(system.L0.mean())

    # ------------------------------------------------------------------
    def _objective(self, x, x_n, pairs, lag, f_ext, need_hess, project=True):
        asm = self.sys.internal(x, pairs, lag, need_hess, project)
        e = asm.energy - float(np.sum(f_ext * x))
        g = asm.grad - f_ext
        if self.eta > 0:
            dx = x - x_n
            e += 0.5 * self.eta * float(np.sum(dx * dx))
            g = g + self.eta * dx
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
        full_step = False
        self.lm = self.c
        for it in range(1, opt.max_iter + 1):
            # 直線探索中の相対移動は 2·max_move 以下なので、それより遠いペアは評価しない
            pairs = sys.near_pairs(x, sys.candidate_pairs(x, margin), 2.0 * self.max_move)
            # 直前に全ステップが通ったら（解の近く）切り詰めないヘッセ行列を試し、二次収束させる。
            # 降下方向にならなければ半正定値に切り詰めた方へ戻す
            p = None
            used_raw = False
            if full_step:
                e, g, asm = self._objective(x, x_n, pairs, lag, f_ext, True, project=False)
                gf = g.ravel()[self.free]
                res = float(np.max(np.abs(gf))) if gf.size else 0.0
                if res < opt.tol_force:
                    hist.append(res)
                    break
                p = self._direction(asm, gf)
                used_raw = p is not None
                if p is not None and p @ gf >= -1e-12 * np.linalg.norm(p) * np.linalg.norm(gf):
                    p = None
                # 移動量の上限を超えるなら、まだ二次収束域ではない
                if p is not None and np.max(np.linalg.norm(_expand(p, self.free, x.shape), axis=1)) > self.max_move:
                    p = None
            if p is None:
                e, g, asm = self._objective(x, x_n, pairs, lag, f_ext, True)
                gf = g.ravel()[self.free]
                res = float(np.max(np.abs(gf))) if gf.size else 0.0
                if res < opt.tol_force:
                    hist.append(res)
                    break
                used_raw = False
                p = self._direction(asm, gf)
                if p is None or p @ gf >= 0:
                    p = -gf
            hist.append(res)
            dx = np.zeros(x.size)
            dx[self.free] = p
            dx = dx.reshape(-1, 3)
            mv = float(np.max(np.linalg.norm(dx, axis=1)))
            alpha = min(1.0, self.max_move / mv) if mv > 0 else 1.0
            slope = float(p @ gf)
            d0 = sys._edge_geometry(x, pairs)[3] if len(pairs) else None
            for _ in range(30):
                xt = x + alpha * dx
                # すり抜け防止：中心線距離が線径の半分を切る（かつ縮む）ペアが出る試行点は受け付けない。
                # ペナルティ接触は障壁ではないので、大きく引いた状態ではエネルギーが下がる向きに
                # 糸が糸を通り抜けうる。1 回の更新の相対移動は 2·max_move = 線径の半分以下なので、
                # 両端で距離が線径の半分以上あれば途中で中心線が交わることはない
                if d0 is not None:
                    dt = sys._edge_geometry(xt, pairs)[3]
                    if np.any((dt < 0.5 * sys.section.diameter) & (dt < d0)):
                        alpha *= 0.3
                        continue
                et = self._objective(xt, x_n, pairs, lag, f_ext, False)[0]
                if et <= e + 1e-4 * alpha * slope:
                    break
                alpha *= 0.3
            else:
                xt = x + alpha * dx
            full_step = alpha == 1.0
            # LM 減衰の適応：全ステップが通れば弱め、縮めたら強める（目的関数には入らないので解は偏らない）
            self.lm = max(self.lm * 0.1, self.c) if full_step else min(self.lm * 10.0, 1e6 * self.c * 1e4)
            self.trace.append((res, alpha, used_raw))
            x = xt
        asm = sys.internal(x, sys.candidate_pairs(x, margin), lag, False)
        reac = np.where(self.fixed, asm.grad, 0.0)
        return StepResult(x, it, res, res < opt.tol_force, reac, hist)

    def _direction(self, asm, gf):
        H = asm.matrix()
        Hff = H[self.free][:, self.free] + (self.lm + self.eta) * _eye(gf.size)
        try:
            p = spla.spsolve(Hff.tocsc(), -gf)
        except RuntimeError:
            return None
        return p if np.all(np.isfinite(p)) else None

    def solve(self, x_n: np.ndarray, prescribed: np.ndarray, f_ext: np.ndarray | None = None,
              x_init: np.ndarray | None = None) -> StepResult:
        """遅延摩擦をくり返し更新して 1 荷重ステップを解く。"""
        lag = self.sys.friction_lag(x_n, x_n) if self.sys.friction > 0 else None
        out = self.step(x_n, prescribed, f_ext, lag, x_init=x_init)
        for _ in range(self.opt.lag_iters - 1):
            if lag is None:
                break
            lag = self.sys.friction_lag(out.x, x_n)
            out = self.step(x_n, prescribed, f_ext, lag, x_init=out.x)
        return out


    def static_residual(self, x: np.ndarray, f_ext: np.ndarray | None = None, lag: FrictionLag | None = None) -> float:
        """減衰なしの自由度残差（最大値）。"""
        f_ext = np.zeros_like(x) if f_ext is None else f_ext
        asm = self.sys.internal(x, self.sys.candidate_pairs(x, 4.0 * self.max_move), lag, False)
        g = (asm.grad - f_ext).ravel()[self.free]
        return float(np.max(np.abs(g))) if g.size else 0.0

    def solve_robust(self, x_n: np.ndarray, prescribed: np.ndarray, f_ext: np.ndarray | None = None,
                     eta0: float = 1e-3, max_sub: int = 300, x_init: np.ndarray | None = None) -> StepResult:
        """まず静的に解き、収束しなければ減衰付きの擬似時間ステップで釣り合いまで進める（陰的 Euler）。

        飛び移り（スナップスルー）や締め込みで急に形が変わる所を通すため。サブステップごとに
        摩擦のすべり量の基準を更新する（経路に沿った摩擦散逸になる）。η は EA/平均要素長 に対する比。
        サブステップでほとんど動かなくなったら、減衰なし（摩擦込み）で解き直し、収束すればそれを返す。
        固着中は弾性力が摩擦力と釣り合うので、摩擦を除いた残差では判定しない。
        """
        out = self.solve(x_n, prescribed, f_ext, x_init=x_init)
        if out.converged:
            return out
        ax = self.sys.section.axial
        k_ref = ax.youngs * ax.area / float(self.sys.L0.mean())
        eta = eta0 * k_ref
        x = x_n.copy()
        iters = out.iterations
        for _ in range(max_sub):
            self.eta = eta
            r = self.solve(x, prescribed, f_ext)
            self.eta = 0.0
            iters += r.iterations
            moved = float(np.max(np.linalg.norm(r.x - x, axis=1)))
            x = r.x
            self.sub_log.append((eta / k_ref, r.iterations, r.converged, moved))
            if r.converged and moved < 0.05 * self.max_move:
                fin = self.solve(x, prescribed, f_ext)
                iters += fin.iterations
                if fin.converged:
                    fin.iterations = iters
                    return fin
                x = fin.x
            if r.converged and r.iterations < 20:
                eta = max(eta * 0.5, 1e-7 * k_ref)
            elif not r.converged:
                eta *= 4.0
        out = self.solve(x, prescribed, f_ext)
        out.iterations += iters
        return out


def _expand(p: np.ndarray, free: np.ndarray, shape) -> np.ndarray:
    out = np.zeros(int(np.prod(shape)))
    out[free] = p
    return out.reshape(shape)


def _eye(n: int):
    import scipy.sparse as sp
    return sp.identity(n, format="csr")
