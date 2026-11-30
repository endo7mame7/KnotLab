"""ノット・直線引張を DER で解き、extract.json と同じ形式の dict を返す。

荷重は Abaqus 版（abaqus_inp.py）と同じ考え方：
  アイ        : 剛体トーラスで固定
  本線端      : y・z 拘束（全ステップ）
  Step Hold   : 両端を固定し、自然曲率を「初期形状の曲率」から 0（直線）まで段階的に下げる。
                糸の自然形状は直線なので、ゆるい初期形状には曲げ内力がある。指で両端を持って
                なじませた状態を作る（Abaqus の B31 は初期形状が無応力なので、ここが異なる）
  Step Cinch  : 本線端 +x と端糸先端（tag_pull_dir 方向）に 公称強力 × cinch_ratio を力制御で与える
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
from .system import RodSystem, Torus


@dataclass
class RunSettings:
    hold_steps: int = 3             # 自然曲率を初期形状→直線へ下げる段数（両端固定）
    cinch_ratio: float = 0.10       # 締め込み力 / 公称強力
    cinch_steps: int = 10           # 締め込み力の増分数
    pull_step: float = 0.005        # 1 ステップの引張量 / 糸長
    pull_max: float = 0.8           # 引張量の上限 / 糸長
    stop_util: float = 1.1          # 判定 A・B の両方がこの値を超えたら打ち切る
    tol_ratio: float = 1e-5         # 残差の許容値 / 公称強力（2号で 3.6e-4 N）
    max_iter: int = 100             # 静的ニュートンの反復上限（超えたら減衰付き擬似時間ステップへ）


def _system(geo: KnotGeometry, line: Line) -> RodSystem:
    obstacles = [Torus(geo.eye.ring_radius, geo.eye.wire_radius)] if geo.eye is not None else []
    return RodSystem([geo.points], section_from_line(line), friction=line.material.friction, obstacles=obstacles)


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

    def run(prescribed, f_ext):
        nonlocal x
        r = sol.solve_robust(x, prescribed, f_ext)
        x = r.x
        stats["newtonIterations"] += r.iterations
        if not r.converged:
            stats["unconverged"] += 1
        return r

    # ---- Hold（両端固定で自然曲率を直線へ）
    if knot:
        hold = fixed.copy()
        hold[pull] = True
        hold[tag] = True
        hsol = QuasiStaticSolver(s, hold, opts)
        for k in range(1, st.hold_steps + 1):
            s.rest_scale = 1.0 - k / st.hold_steps
            r = hsol.solve_robust(x, X0)
            x = r.x
            stats["newtonIterations"] += r.iterations
            stats["unconverged"] += int(not r.converged)
            log(f"  hold {k}/{st.hold_steps}: it={r.iterations}, res={r.residual:.1e}, {time.time() - t0:.0f}s")
        s.rest_scale = 0.0

    # ---- Cinch（力制御。本線端の x は自由）
    if knot:
        fc = st.cinch_ratio * line.nominal_strength_n
        tdir = np.asarray(geo.tag_pull_dir or (1.0, 0.0, 0.0), float)
        for k in range(1, st.cinch_steps + 1):
            f = np.zeros_like(X0)
            f[pull, 0] = fc * k / st.cinch_steps
            f[tag] += tdir * fc * k / st.cinch_steps
            r = run(X0, f)
            stats["cinchSteps"] += 1
            log(f"  cinch {k}/{st.cinch_steps}: F={fc * k / st.cinch_steps:.3f} N, it={r.iterations}, "
                f"res={r.residual:.1e}, {time.time() - t0:.0f}s")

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
    for k in range(1, nsteps + 1):
        pres = start.copy()
        pres[pull, 0] += st.pull_step * k * length
        r = run(pres, None)
        stats["pullSteps"] += 1
        fr = _frame(s, x, X0, pull, r.reaction, st.pull_step * k)
        frames.append(fr)
        util = {c: float(np.max(fn(fr, line))) for c, fn in CRITERIA.items()}
        if k % 5 == 0 or min(util.values()) > st.stop_util:
            log(f"  pull {k}: u={fr['pullU1']:.3f} mm, RF={fr['pullRF1']:.3f} N, "
                f"A={util['A']:.3f}, B={util['B']:.3f}, it={r.iterations}, {time.time() - t0:.0f}s")
        if min(util.values()) > st.stop_util:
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
