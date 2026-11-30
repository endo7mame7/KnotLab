"""ノット・直線引張を DER で解き、extract.json と同じ形式の dict を返す。

荷重は Abaqus 版（abaqus_inp.py）と同じ考え方：
  アイ        : 剛体トーラスで固定
  本線端      : y・z 拘束（全ステップ）
  Step Cinch  : 本線端 +x と端糸先端（tag_pull_dir 方向）に 公称強力 × cinch_ratio を力制御で与える。
                このとき自然曲率は初期形状の曲率（Abaqus の B31 と同じく初期形状が無応力）
  Step Settle : 締め込み力をかけたまま、自然曲率を 0（直線）まで段階的に下げる。
                糸の自然形状は直線。ゆるい形のまま自然曲率を抜くと巻きが大きく開いて結び目が崩れる
                （指で形を保ったまま締める操作に相当）。Pull 以降の曲げは直線基準
本線端の先には「その先も続く本線」を表す半無限の剛体円柱を置き、ループが本線の端から抜けないようにする。
  Step Pull   : 端糸は解放（力 0）。本線端を締め込み後の位置から +x へ変位制御で引く
直線引張（アイなし）は、端糸側の端を全固定して本線端を引く（Cinch なし）。

出力（Pull の各ステップ = 1 フレーム）
  time（引張量 / 糸長）, pullU1, pullRF1, SE1, SK1, SK2, SF1, SM1, SM2, U（初期形状からの変位）
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from ..criteria import CRITERIA
from ..knots import KnotGeometry
from ..lines import Line
from ..topology import eye_linking, knot_determinant
from .material import section_from_line
from .solver import QuasiStaticSolver, SolveOptions
from .system import LineContinuation, RodSystem, Torus


@dataclass
class RunSettings:
    settle_steps: int = 5           # 締め込み後に自然曲率を初期形状→直線へ下げる段数
    cinch_ratio: float = 0.10       # 締め込み力 / 公称強力
    cinch_steps: int = 10           # 締め込み力の増分数
    pull_step: float = 0.005        # 1 ステップの引張量 / 糸長
    pull_max: float = 0.8           # 引張量の上限 / 糸長
    stop_util: float = 1.1          # 判定 A・B の両方がこの値を超えたら打ち切る
    tol_ratio: float = 1e-5         # 残差の許容値 / 公称強力（2号で 3.6e-4 N）
    max_iter: int = 100             # 静的ニュートンの反復上限（超えたら減衰付き擬似時間ステップへ）
    checkpoint: str | None = None   # 締め込み後の状態の保存先（.npy）。あれば読み込んで Cinch/Settle を省く


def _system(geo: KnotGeometry, line: Line) -> RodSystem:
    obstacles = []
    if geo.eye is not None:
        p = geo.points
        pull = geo.standing_end % len(p)
        nb = pull + 1 if pull == 0 else pull - 1
        u = p[pull] - p[nb]
        u /= np.linalg.norm(u)
        d = line.diameter
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        near = np.nonzero(np.abs(arc - arc[pull]) < 4.0 * d)[0]
        # 円柱は引張端の 2d 手前から始める（Cinch で端が動くぶんの遅れを吸収する）
        obstacles = [Torus(geo.eye.ring_radius, geo.eye.wire_radius),
                     LineContinuation(p[pull] - 2.0 * d * u, u, d / 2, near)]
    return RodSystem([geo.points], section_from_line(line), friction=line.material.friction, obstacles=obstacles)


def _track_continuation(s: RodSystem, x: np.ndarray, pull: int) -> None:
    for ob in s.obstacles:
        if isinstance(ob, LineContinuation):
            ob.origin = x[pull] - 2.0 * s.section.diameter * ob.direction / np.linalg.norm(ob.direction)


def _frame(s: RodSystem, x: np.ndarray, X0: np.ndarray, pull: int, reac: np.ndarray, t: float) -> dict:
    f = s.edge_fields(x)
    row = {k: v.tolist() for k, v in f.items()}
    row.update(time=t, pullU1=float(x[pull, 0] - X0[pull, 0]), pullRF1=float(reac[pull, 0]),
               U=(x - X0).tolist())
    return row


def solve_case(geo: KnotGeometry, line: Line, settings: RunSettings | None = None, log=print) -> dict:
    st = settings or RunSettings()
    s = _system(geo, line)
    X0 = s.X0
    n = s.n_nodes
    pull = geo.standing_end % n
    tag = geo.tag_end % n
    fixed = np.zeros((n, 3), bool)
    fixed[pull, 1:] = True
    knot = geo.eye is not None
    if not knot:
        fixed[tag] = True
    opts = SolveOptions(tol_force=st.tol_ratio * line.nominal_strength_n, max_iter=st.max_iter)
    sol = QuasiStaticSolver(s, fixed, opts)
    x = X0.copy()
    stats = {"cinchSteps": 0, "pullSteps": 0, "newtonIterations": 0, "unconverged": 0}
    t0 = time.time()

    def run(prescribed, f_ext, x_init=None):
        nonlocal x
        r = sol.solve_robust(x, prescribed, f_ext, x_init=x_init)
        x = r.x
        stats["newtonIterations"] += r.iterations
        if not r.converged:
            stats["unconverged"] += 1
        return r

    # ---- Cinch（力制御。本線端の x は自由。自然曲率 = 初期形状）
    resumed = False
    if knot and st.checkpoint:
        import os
        if os.path.exists(st.checkpoint):
            x = np.load(st.checkpoint)
            resumed = True
            fc = st.cinch_ratio * line.nominal_strength_n
            log(f"  resumed from {st.checkpoint}")
    if knot and not resumed:
        fc = st.cinch_ratio * line.nominal_strength_n
        tdir = np.asarray(geo.tag_pull_dir or (1.0, 0.0, 0.0), float)
        f = np.zeros_like(X0)
        s.rest_scale = 1.0
        for k in range(1, st.cinch_steps + 1):
            f = np.zeros_like(X0)
            f[pull, 0] = fc * k / st.cinch_steps
            f[tag] += tdir * fc * k / st.cinch_steps
            _track_continuation(s, x, pull)
            r = run(X0, f)
            stats["cinchSteps"] += 1
            log(f"  cinch {k}/{st.cinch_steps}: F={fc * k / st.cinch_steps:.3f} N, it={r.iterations}, "
                f"res={r.residual:.1e}, {time.time() - t0:.0f}s")
        # ---- Settle（締め込み力をかけたまま自然曲率を直線へ）
        for k in range(1, st.settle_steps + 1):
            s.rest_scale = 1.0 - k / st.settle_steps
            _track_continuation(s, x, pull)
            r = run(X0, f)
            log(f"  settle {k}/{st.settle_steps}: it={r.iterations}, res={r.residual:.1e}, {time.time() - t0:.0f}s")
        s.rest_scale = 0.0
        if st.checkpoint:
            np.save(st.checkpoint, x)
    if knot:
        stats["topologyAfterCinch"] = knot_determinant(x)
        log(f"  det after cinch = {stats['topologyAfterCinch']}")

    # ---- Pull（変位制御）
    fixed[pull, 0] = True
    sol = QuasiStaticSolver(s, fixed, opts)
    length = geo.length
    start = x.copy()
    reac0 = np.zeros_like(x)
    if knot:
        reac0[pull, 0] = fc          # 締め込み後は本線端に締め込み力がかかって釣り合っている
    frames = [_frame(s, x, X0, pull, reac0, 0.0)]
    nsteps = int(round(st.pull_max / st.pull_step))
    du = st.pull_step * length
    # 予測子：1 段目は本線端から結び目（アイに最も近い節点、直線引張なら固定端）まで一様に伸ばす。
    # 2 段目以降は前段の増分を外挿する。端の 1 要素だけが大きく伸びた初期推定から解かないため
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
    arc = np.abs(arc - arc[pull])
    if knot:
        anchor = int(np.argmin(np.abs(s.obstacles[0].sdf(x)[0])))
    else:
        anchor = tag
    w = np.clip(1.0 - arc / max(arc[anchor], 1e-9), 0.0, 1.0)
    x_prev = None
    for k in range(1, nsteps + 1):
        pres = start.copy()
        pres[pull, 0] += du * k
        if x_prev is None:
            guess = x.copy()
            guess[:, 0] += du * w
        else:
            guess = x + (x - x_prev)
        x_prev = x.copy()
        _track_continuation(s, pres, pull)
        r = run(pres, None, guess)
        stats["pullSteps"] += 1
        fr = _frame(s, x, X0, pull, r.reaction, st.pull_step * k)
        frames.append(fr)
        util = {c: float(np.max(fn(fr, line))) for c, fn in CRITERIA.items()}
        if k % 5 == 0 or min(util.values()) > st.stop_util:
            log(f"  pull {k}: u={fr['pullU1']:.3f} mm, RF={fr['pullRF1']:.3f} N, "
                f"A={util['A']:.3f}, B={util['B']:.3f}, it={r.iterations}, {time.time() - t0:.0f}s")
        if min(util.values()) > st.stop_util:
            break
        # すべって抜けた（最大荷重の後に荷重が 2 割未満まで落ちた）
        peak = max(abs(f_["pullRF1"]) for f_ in frames)
        if peak > 0 and abs(fr["pullRF1"]) < 0.2 * peak and k > 10:
            log(f"  slipped: RF {fr['pullRF1']:.3f} N < 20% of peak {peak:.3f} N")
            break
    stats["seconds"] = round(time.time() - t0, 1)
    # すり抜け（糸が糸やアイを通り抜ける）が起きていないかを位相不変量で確かめる
    topo = {"detInitial": knot_determinant(X0), "detFinal": knot_determinant(x)}
    if geo.eye is not None:
        topo["eyeLinkInitial"] = list(eye_linking(X0, geo.eye.ring_radius))
        topo["eyeLinkFinal"] = list(eye_linking(x, geo.eye.ring_radius))
    topo["preserved"] = topo["detInitial"] == topo["detFinal"] and topo.get("eyeLinkInitial") == topo.get("eyeLinkFinal")
    stats["topology"] = topo
    log(f"  topology: {topo}")
    return {
        "elements": list(range(1, n)),
        "frames": frames,
        "meta": {"solver": "KnotLab DER", "settings": asdict(st), "stats": stats},
    }
