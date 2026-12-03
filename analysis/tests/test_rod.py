"""DER ソルバの検証（解析解との比較）。ノットを解く前にここが通っていること。"""
import math

import numpy as np
import pytest

from knotlab.lines import make_line
from knotlab.rod import Cylinder, QuasiStaticSolver, RodSystem, SolveOptions, Torus, section_from_line
from knotlab.rod.system import segment_closest

LINE = make_line("nylon", 2)


def _straight(n: int, length: float) -> np.ndarray:
    return np.column_stack([np.linspace(0, length, n), np.zeros(n), np.zeros(n)])


@pytest.mark.parametrize("rest_scale", [0.0, 0.6])
def test_gradient_and_hessian_match_finite_difference(rest_scale):
    """伸び（塑性域）・曲げ（自然曲率あり/なし）・ロッド同士の接触・トーラス接触・摩擦の勾配を数値微分と比べる。"""
    sec = section_from_line(LINE)
    d = sec.diameter
    rng = np.random.default_rng(0)
    a = np.column_stack([np.linspace(-1.3, 1.3, 12), np.zeros(12), np.zeros(12)]) + rng.normal(0, 0.01, (12, 3))
    b = np.column_stack([np.zeros(10), np.linspace(-1, 1, 10), np.full(10, 0.8 * d)]) + rng.normal(0, 0.01, (10, 3))
    s = RodSystem([a, b], sec, friction=0.2, obstacles=[Torus(2.0, 0.5)], rest_scale=rest_scale)
    x = s.X0 + rng.normal(0, 0.01, s.X0.shape)
    lag = s.friction_lag(x, x + rng.normal(0, 0.002, x.shape))
    assert len(lag.lam) > 0
    pairs = s.candidate_pairs(x, 0.1)
    asm = s.internal(x, pairs, lag)
    g = asm.grad.ravel()
    num = np.zeros_like(g)
    h = 1e-7
    for i in range(g.size):
        xp, xm = x.ravel().copy(), x.ravel().copy()
        xp[i] += h
        xm[i] -= h
        ep = s.internal(xp.reshape(-1, 3), pairs, lag, False).energy
        em = s.internal(xm.reshape(-1, 3), pairs, lag, False).energy
        num[i] = (ep - em) / (2 * h)
    assert np.max(np.abs(num - g)) < 1e-6 * np.max(np.abs(g))
    H = asm.matrix().toarray()
    assert np.allclose(H, H.T, atol=1e-8)
    assert np.linalg.eigvalsh(H).min() > -1e-8


def test_straight_tension_follows_stress_strain():
    """直線引張：反力 = A σ(ε)（二直線、破断伸度の先まで）。"""
    sec = section_from_line(LINE)
    L, n = 10.0, 41
    X = _straight(n, L)
    s = RodSystem([X], sec, self_contact=False)
    fixed = np.zeros((n, 3), bool)
    fixed[[0, -1]] = True
    sol = QuasiStaticSolver(s, fixed)
    x = X.copy()
    for eps in np.linspace(0, 0.4, 11)[1:]:
        pres = X.copy()
        pres[-1, 0] = L * (1 + eps)
        r = sol.solve(x, pres)
        x = r.x
        assert r.converged
        ref = float(sec.axial.force(np.array(eps))[0])
        assert r.reaction[-1, 0] == pytest.approx(ref, rel=1e-5)
    # 出力の SE1・SF1 も一様
    f = s.edge_fields(x)
    assert np.allclose(f["SE1"], 0.4, rtol=1e-5)
    assert np.allclose(f["SF1"], sec.axial.force(np.array(0.4))[0], rtol=1e-5)


def test_cantilever_small_deflection():
    """片持ち梁の小たわみ：δ = PL³/3EI（固定端は節点0-1、有効長 L - h/2）。"""
    sec = section_from_line(LINE, elastic_only=True)
    L, n = 10.0, 101
    h = L / (n - 1)
    X = _straight(n, L)
    s = RodSystem([X], sec, self_contact=False)
    fixed = np.zeros((n, 3), bool)
    fixed[:2] = True
    P = 1e-4
    f = np.zeros_like(X)
    f[-1, 1] = -P
    r = QuasiStaticSolver(s, fixed, SolveOptions(tol_force=1e-11)).solve(X, X, f)  # 荷重が小さいので厳しめ
    assert r.converged
    ref = P * (L - h / 2) ** 3 / (3 * sec.bending_stiffness)
    assert -r.x[-1, 1] == pytest.approx(ref, rel=0.01)
    assert r.reaction[:, 1].sum() == pytest.approx(P, rel=1e-4)
    # 曲げモーメント出力：固定端付近で M ≈ P L
    m = s.edge_fields(r.x)["SM1"]
    assert m[2] == pytest.approx(P * (L - 2.5 * h), rel=0.03)


def _capstan(mu: float, theta: float, t1: float, bend_scale: float):
    sec = section_from_line(LINE, elastic_only=True)
    d = sec.diameter
    rc = 2.0
    rl = rc + d / 2
    h = d / 2
    leg = 3.0
    nl = int(leg / h)
    leg_a = np.column_stack([np.linspace(-leg, 0, nl + 1)[:-1], np.full(nl, rl), np.zeros(nl)])
    th = np.linspace(np.pi / 2, np.pi / 2 - theta, int(rl * theta / h) + 1)
    arc = np.column_stack([rl * np.cos(th), rl * np.sin(th), np.zeros_like(th)])
    tan = np.array([np.sin(th[-1]), -np.cos(th[-1]), 0.0])
    leg_b = arc[-1] + np.outer(np.arange(1, nl + 1) * h, tan)
    X = np.vstack([leg_a, arc, leg_b])
    n = len(X)
    s = RodSystem([X], sec, friction=0.0, obstacles=[Cylinder(rc)], bend_scale=bend_scale)
    fixed = np.zeros((n, 3), bool)
    fixed[-1] = True
    fixed[:, 2] = True          # 面内問題
    sol = QuasiStaticSolver(s, fixed)
    f = np.zeros_like(X)
    f[0, 0] = -t1               # A 端：一定張力
    x = sol.solve(X, X, f).x    # まず摩擦なしで張る
    s.friction = mu
    ratios = []
    for k in range(1, 13):      # B 端を接線方向へ引き、全すべりさせる
        pres = X.copy()
        pres[-1] += tan * 0.04 * k
        r = sol.solve(x, pres, f)
        assert r.converged
        x = r.x
        ratios.append(np.linalg.norm(r.reaction[-1]) / t1)
    slip = x[0, 0] + leg          # A 端が円柱側へ動いた量（> 0 ならすべっている）
    return ratios, slip


def test_capstan_equation():
    """キャプスタン：全すべり時 T2/T1 = e^(μθ)。曲げの影響を除くため曲げ剛性を 1/100 にする。"""
    mu, theta = 0.2, math.pi
    ratios, slip = _capstan(mu, theta, t1=2.0, bend_scale=0.01)
    assert slip > 0.1
    assert ratios[-1] == pytest.approx(math.exp(mu * theta), rel=0.005)
    assert ratios[-3] == pytest.approx(ratios[-1], rel=0.002)   # 定常すべり


def test_crossing_lines_do_not_interpenetrate():
    """2本の糸の交差：上の糸の両端を下げて張り、下の糸に押し付ける。食い込みは線径の 1% 以内。"""
    sec = section_from_line(LINE)
    d = sec.diameter
    L, h = 2.5, d / 4
    na = int(2 * L / h) + 1
    A = np.column_stack([np.linspace(-L, L, na), np.zeros(na), np.zeros(na)])
    B = np.column_stack([np.zeros(na), np.linspace(-L, L, na), np.full(na, 1.05 * d)])
    s = RodSystem([A, B], sec, friction=LINE.material.friction)
    fixed = np.zeros((s.n_nodes, 3), bool)
    ends = [0, na - 1, na, 2 * na - 1]
    fixed[ends] = True
    sol = QuasiStaticSolver(s, fixed)
    x = s.X0.copy()
    for k in range(1, 11):
        a = k / 10
        pres = s.X0.copy()
        pres[na, 1], pres[2 * na - 1, 1] = -L * (1 + 0.03 * a), L * (1 + 0.03 * a)
        pres[[na, 2 * na - 1], 2] = 1.05 * d - a * 1.0
        r = sol.solve(x, pres)
        assert r.converged
        x = r.x
    xa, xb = x[:na], x[na:]
    i, j = (v.ravel() for v in np.meshgrid(np.arange(na - 1), np.arange(na - 1), indexing="ij"))
    sp_, tp = segment_closest(xa[:-1][i], xa[1:][i], xb[:-1][j], xb[1:][j])
    pa = xa[:-1][i] + sp_[:, None] * (xa[1:][i] - xa[:-1][i])
    pb = xb[:-1][j] + tp[:, None] * (xb[1:][j] - xb[:-1][j])
    dmin = np.linalg.norm(pa - pb, axis=1).min()
    contact_force = r.reaction[[0, na - 1], 2].sum()
    assert contact_force > 1.0                       # 締め込み相当（公称強力の約6%）の力で押し付けている
    assert dmin > 0.99 * d
    # 力のつり合い（全反力の和 = 0）
    assert np.allclose(r.reaction[ends].sum(axis=0), 0.0, atol=1e-5)


def test_straight_case_through_criteria():
    """DER で直線引張を解き、extract.json 形式 → 判定 A/B まで通す。破断荷重 ≈ 公称強力。"""
    from knotlab.criteria import CRITERIA, find_break
    from knotlab.knots import straight
    from knotlab.rod.run import solve_case

    ext = solve_case(straight(LINE), LINE, log=lambda *_: None)
    fr = ext["frames"][-1]
    assert {"SE1", "SK1", "SK2", "SF1", "SM1", "SM2", "pullU1", "pullRF1", "U"} <= set(fr)
    assert len(fr["SE1"]) == len(ext["elements"]) == len(fr["U"]) - 1
    for c in CRITERIA:
        br = find_break(ext["frames"], LINE, c)
        assert br.load_n == pytest.approx(LINE.nominal_strength_n, rel=0.01)


def test_plastic_bending_gradient():
    """くせ（自然曲率の大きさ）ありの曲げエネルギーの勾配を数値微分と比べる。"""
    sec = section_from_line(LINE)
    t = np.linspace(0, 2.0, 15)
    X = np.column_stack([np.sin(t), 1 - np.cos(t), 0.1 * t])
    s = RodSystem([X], sec, self_contact=False, plastic=True)
    s.plastic_c = 0.5 * s.vertex_kb_norm(X)
    x = X + np.random.default_rng(3).normal(0, 0.01, X.shape)
    asm = s.internal(x, np.zeros((0, 2), int), None)
    g = asm.grad.ravel()
    num = np.zeros_like(g)
    for i in range(g.size):
        xp, xm = x.ravel().copy(), x.ravel().copy()
        xp[i] += 1e-7
        xm[i] -= 1e-7
        num[i] = (s.internal(xp.reshape(-1, 3), np.zeros((0, 2), int), None, False).energy
                  - s.internal(xm.reshape(-1, 3), np.zeros((0, 2), int), None, False).energy) / 2e-7
    assert np.max(np.abs(num - g)) < 1e-6 * np.max(np.abs(g))


def test_plastic_springback():
    """降伏曲率 κ_p を超える円弧（κ）に曲げて離すと、曲率は κ - κ_p に戻る（弾完全塑性）。"""
    sec = section_from_line(LINE)
    d = sec.diameter
    probe = RodSystem([_straight(3, 1.0)], sec, plastic=True)
    kp = probe.plastic_moment / sec.bending_stiffness
    kappa = 3.0 * kp
    n = 61
    t = np.linspace(0, 1.2 / kappa, n) * kappa            # 円弧（中心角 1.2 rad）
    X = np.column_stack([np.sin(t), 1 - np.cos(t), 0 * t]) / kappa
    s = RodSystem([_straight(n, 1.2 / kappa)], sec, self_contact=False, plastic=True)
    s.update_plastic(X)                                    # 円弧に押し付けた状態で降伏
    k_set = s.plastic_c / (0.5 * s.tri_lsum)
    assert np.allclose(k_set[1:-1], kappa - kp, rtol=0.02)
    fixed = np.zeros((n, 3), bool)
    fixed[:2] = True
    fixed[:, 2] = True                                     # 面内
    r = QuasiStaticSolver(s, fixed, SolveOptions(tol_force=1e-9)).solve(X, X)
    assert r.converged
    kv = s.vertex_curvature(r.x)[3:-3]
    assert np.allclose(kv, kappa - kp, rtol=0.02)
    assert d > 0


def test_elastic_curvature_excludes_plastic_set():
    """弾性曲率 = 曲率 − くせ。降伏を超えて曲げると、弾性曲率は降伏曲率 κ_p で頭打ちになる。"""
    sec = section_from_line(LINE)
    n = 41
    kp = RodSystem([_straight(3, 1.0)], sec, plastic=True).plastic_moment / sec.bending_stiffness
    kappa = 4.0 * kp
    s = RodSystem([_straight(n, 1.0 / kappa)], sec, self_contact=False, plastic=True)
    t = np.linspace(0, 1.0, n)
    X = np.column_stack([np.sin(t), 1 - np.cos(t), 0 * t]) / kappa
    s.update_plastic(X)
    ke = s.vertex_curvature(X, elastic=True)[2:-2]
    assert np.allclose(ke, kp, rtol=0.02)
    f = s.edge_fields(X, np.zeros(n), elastic=True)
    assert np.all(f["SM1"] <= s.plastic_moment * (1 + 1e-9))


def _rod_capstan(hf: float, mu: float = 0.2, theta: float = math.pi, t1: float = 5.0) -> float:
    """同径の固定ロッドに巻いた糸のキャプスタン（曲げ剛性 1/100）。全すべり時の T2/T1 を返す。"""
    sec = section_from_line(LINE, elastic_only=True)
    d = sec.diameter
    h = hf * d
    rl = d
    leg = 6 * d
    nl = int(round(leg / h))
    leg_a = np.column_stack([np.linspace(-leg, 0, nl + 1)[:-1], np.full(nl, rl), np.zeros(nl)])
    th = np.linspace(np.pi / 2, np.pi / 2 - theta, int(round(rl * theta / h)) + 1)
    arc = np.column_stack([rl * np.cos(th), rl * np.sin(th), np.zeros_like(th)])
    tan = np.array([np.sin(th[-1]), -np.cos(th[-1]), 0.0])
    leg_b = arc[-1] + np.outer(np.arange(1, nl + 1) * h, tan)
    X = np.vstack([leg_a, arc, leg_b])
    n = len(X)
    nz = int(round(8 * d / h)) + 1
    Z = np.column_stack([np.zeros(nz), np.zeros(nz), np.linspace(-4 * d, 4 * d, nz)])
    s = RodSystem([X, Z], sec, friction=0.0, bend_scale=0.01)
    fixed = np.zeros((s.n_nodes, 3), bool)
    fixed[n - 1] = True
    fixed[:n, 2] = True
    fixed[n:] = True
    sol = QuasiStaticSolver(s, fixed)
    f = np.zeros_like(s.X0)
    f[0, 0] = -t1
    x = sol.solve(s.X0, s.X0, f).x
    s.friction = mu
    for k in range(1, 13):
        pres = s.X0.copy()
        pres[n - 1] += tan * 0.1 * d * k
        r = sol.solve(x, pres, f)
        assert r.converged
        x = r.x
    return float(np.linalg.norm(r.reaction[n - 1]) / t1)


def test_rod_on_rod_capstan_is_mesh_independent():
    """ロッド同士の摩擦接触が要素長に依存しない（0.25d と 0.13d で T2/T1 の差 1% 以内、e^(μθ) と 2% 以内）。"""
    coarse, fine = _rod_capstan(0.25), _rod_capstan(0.13)
    assert fine == pytest.approx(coarse, rel=0.01)
    assert fine == pytest.approx(math.exp(0.2 * math.pi), rel=0.02)
