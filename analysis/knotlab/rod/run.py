"""ノット・直線引張を DER で解き、extract.json と同じ形式の dict を返す。

荷重は Abaqus 版（abaqus_inp.py）と同じ考え方：
  アイ        : 剛体トーラスで固定
  本線端      : y・z 拘束（全ステップ）
  Step Cinch  : 本線端 +x に 公称強力 × cinch_ratio、端糸先端（tag_pull_dir 方向）にその tag_hold_ratio 倍を
                力制御で与える（本線を引き、端糸は軽く持つ。実際の締め方）。
                このとき自然曲率は初期形状の曲率（Abaqus の B31 と同じく初期形状が無応力）
                ノットごとに notes["cinchMode"] = "wrap_then_slide" なら2段にする（ユニ）：
                まず本線端を固定して端糸を引き巻きを締め（力は notes["wrapRatio"] 倍）、次に端糸を引いたまま本線を引いてアイまで滑らせる。
  Step Set    : 糸の自然形状は直線とし、締め込んだ形の曲率から曲げ塑性のくせを付ける
                （直線から単調に曲げたとみなし、c_p = max(|κ| - κ_p, 0)。弾完全塑性）。
                締め込み力をかけたまま釣り合わせ、くせの更新が収まるまでくり返す
  Step Pull   : 端糸は解放（力 0）。本線端を締め込み後の位置から +x へ変位制御で引く。各段でくせを更新
本線端の先には「その先も続く本線」を表す半無限の剛体円柱を置き、ループが本線の端から抜けないようにする。

判定に渡す曲率 SK1 は締め込み後（Set 終了時）からの弾性曲率（曲率の大きさ − くせ）の変化、
SM1 = min(EI·SK1, M_p)。引張中に塑性で曲がっていく分はくせに入るので数えない。
巻き付き部の曲率半径は ≈ 線径なので、曲率そのもので判定すると締め込んだだけで「破断」になるため。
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
    settle_steps: int = 8           # くせの更新と釣り合いのくり返しの上限
    cinch_ratio: float = 0.10       # 締め込み力 / 公称強力（本線端）
    tag_hold_ratio: float = 0.2     # 締め込み中に端糸を引く力 / 締め込み力（軽く持つ程度）。端糸を同じ力で
                                    # 引くと、端糸でできたコイルが本線に沿ってアイから離れ、座らない
    cinch_steps: int = 10           # 締め込み力の増分数
    pull_step: float = 0.005        # 1 ステップの引張量 / 糸長
    pull_max: float = 0.8           # 引張量の上限 / 糸長
    stop_util: float = 1.1          # 判定 A・B の両方がこの値を超えたら打ち切る
    tol_ratio: float = 1e-5         # 残差の許容値 / 公称強力（2号で 3.6e-4 N）
    max_iter: int = 100             # 静的ニュートンの反復上限（超えたら減衰付き擬似時間ステップへ）
    checkpoint: str | None = None   # 締め込み後の状態の保存先（.npz）。あれば読み込んで Cinch/Set を省く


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
        tag = geo.tag_end % len(p)
        # 本線自身の端付近と、端糸の先端付近（先端が引っかかって一緒に引かれないように）は接触を見ない
        near = np.nonzero((np.abs(arc - arc[pull]) < 4.0 * d) | (np.abs(arc - arc[tag]) < 10.0 * d))[0]
        # 円柱は引張端の 2d 手前から始める（Cinch で端が動くぶんの遅れを吸収する）
        obstacles = [Torus(geo.eye.ring_radius, geo.eye.wire_radius),
                     LineContinuation(p[pull] - 2.0 * d * u, u, d / 2, near)]
    return RodSystem([geo.points], section_from_line(line), friction=line.material.friction, obstacles=obstacles)


def _track_continuation(s: RodSystem, x: np.ndarray, pull: int) -> None:
    for ob in s.obstacles:
        if isinstance(ob, LineContinuation):
            ob.origin = x[pull] - 2.0 * s.section.diameter * ob.direction / np.linalg.norm(ob.direction)


def _frame(s: RodSystem, x: np.ndarray, X0: np.ndarray, pull: int, reac: np.ndarray, t: float,
           kappa_ref: np.ndarray | None = None) -> dict:
    f = s.edge_fields(x, kappa_ref, elastic=True)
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
    if knot:
        fc = st.cinch_ratio * line.nominal_strength_n
        tdir = np.asarray(geo.tag_pull_dir or (1.0, 0.0, 0.0), float)
        f = np.zeros_like(X0)
        f[pull, 0] = fc
        # 端糸を引く力の比はノットごとに上書きできる（パロマーは本線と端糸の2本をそろえて引く＝1.0）
        hold = float(geo.notes.get("tagHoldRatio", st.tag_hold_ratio))
        f[tag] += tdir * fc * hold
    if knot and st.checkpoint:
        import os
        if os.path.exists(st.checkpoint):
            ck = np.load(st.checkpoint)
            x, s.plastic_c = ck["x"], ck["plastic_c"]
            s.plastic = True
            resumed = True
            log(f"  resumed from {st.checkpoint}")
    if knot and not resumed:
        s.rest_scale = 1.0
        mode = geo.notes.get("cinchMode", "simultaneous")
        if mode == "wrap_then_slide":
            # 1段目：本線端を固定し、端糸だけを引いて巻きを締める（ユニの実際の締め方）
            # 巻きを締める力 / 締め込み力（notes["wrapRatio"]、既定は tagHoldRatio と同じ）
            wrap = float(geo.notes.get("wrapRatio", hold))
            base_sol = sol
            hold1 = fixed.copy()
            hold1[pull] = True
            sol = QuasiStaticSolver(s, hold1, opts)
            for k in range(1, st.cinch_steps + 1):
                fk = np.zeros_like(X0)
                fk[tag] = tdir * fc * wrap * (k / st.cinch_steps)
                r = run(X0, fk)
                stats["cinchSteps"] += 1
                log(f"  wrap {k}/{st.cinch_steps}: tag F={np.linalg.norm(fk[tag]):.3f} N, it={r.iterations}, "
                    f"res={r.residual:.1e}, {time.time() - t0:.0f}s")
            # 2段目：端糸は引いたまま、本線を引いて結び目をアイまで滑らせる
            sol = base_sol
            for k in range(1, st.cinch_steps + 1):
                fk = f.copy()
                fk[pull, 0] = fc * (k / st.cinch_steps)
                _track_continuation(s, x, pull)
                r = run(X0, fk)
                stats["cinchSteps"] += 1
                log(f"  slide {k}/{st.cinch_steps}: F={fc * k / st.cinch_steps:.3f} N, it={r.iterations}, "
                    f"res={r.residual:.1e}, {time.time() - t0:.0f}s")
        else:
            for k in range(1, st.cinch_steps + 1):
                fk = f * (k / st.cinch_steps)
                _track_continuation(s, x, pull)
                r = run(X0, fk)
                stats["cinchSteps"] += 1
                log(f"  cinch {k}/{st.cinch_steps}: F={fc * k / st.cinch_steps:.3f} N, it={r.iterations}, "
                    f"res={r.residual:.1e}, {time.time() - t0:.0f}s")
        # ---- Set（直線を自然形状とし、締め込んだ形から曲げ塑性のくせを付けて釣り合わせる）
        s.rest_scale = 0.0
        s.plastic = True
        s.plastic_c = np.maximum(s.vertex_kb_norm(x) - s.kb_yield, 0.0)
        for k in range(1, st.settle_steps + 1):
            _track_continuation(s, x, pull)
            r = run(X0, f)
            dmax = s.update_plastic(x)
            log(f"  set {k}: it={r.iterations}, res={r.residual:.1e}, Δc/κy={dmax / s.kb_yield.max():.3f}, "
                f"{time.time() - t0:.0f}s")
            if dmax < 0.01 * s.kb_yield.max():
                break
        if st.checkpoint:
            np.savez(st.checkpoint, x=x, plastic_c=s.plastic_c)
    if knot:
        stats["topologyAfterCinch"] = knot_determinant(x)
        log(f"  det after cinch = {stats['topologyAfterCinch']}")
    else:
        s.plastic = True

    # ---- Pull（変位制御）
    fixed[pull, 0] = True
    sol = QuasiStaticSolver(s, fixed, opts)
    length = geo.length
    start = x.copy()
    reac0 = np.zeros_like(x)
    if knot:
        reac0[pull, 0] = fc          # 締め込み後は本線端に締め込み力がかかって釣り合っている
    # 判定の曲率は締め込み後からの弾性曲率（曲率 − くせ）の変化で測る（塑性で曲がる分は数えない）
    kappa_ref = s.vertex_curvature(x, elastic=True)
    frames = [_frame(s, x, X0, pull, reac0, 0.0, kappa_ref)]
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
        s.update_plastic(x)
        stats["pullSteps"] += 1
        fr = _frame(s, x, X0, pull, r.reaction, st.pull_step * k, kappa_ref)
        frames.append(fr)
        util = {c: float(np.max(fn(fr, line))) for c, fn in CRITERIA.items()}
        if k % 5 == 0 or min(util.values()) > st.stop_util:
            log(f"  pull {k}: u={fr['pullU1']:.3f} mm, RF={fr['pullRF1']:.3f} N, "
                f"A={util['A']:.3f}, B={util['B']:.3f}, it={r.iterations}, {time.time() - t0:.0f}s")
        if min(util.values()) > st.stop_util:
            break
        # すべって抜けた（引張区間の最大荷重の後に 2 割未満まで落ちた）。締め込み荷重（フレーム 0）は含めない。
        # ヌース型（ユニなど）は引張の初めに輪がアイまで滑って締まる区間があり、そこは荷重が小さいので、
        # 最大荷重が締め込み荷重の 1.5 倍を超えてから判定する
        peak = max(abs(f_["pullRF1"]) for f_ in frames[1:])
        if peak > 1.5 * abs(frames[0]["pullRF1"]) and abs(fr["pullRF1"]) < 0.2 * peak:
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
