import math

import numpy as np
import pytest

from knotlab.abaqus_inp import write_inp
from knotlab.criteria import find_break, utilization_a, utilization_b
from knotlab.curve import arc_length, catmull_rom, resample
from knotlab.knots import check_clearance, clinch, element_length, straight
from knotlab.lines import EYES, MATERIALS, make_line


@pytest.mark.parametrize("material", ["nylon", "fluoro"])
@pytest.mark.parametrize("gou", [1.0, 2.0, 4.0, 8.0])
@pytest.mark.parametrize("eye", sorted(EYES))
def test_clinch_initial_shape_has_no_interpenetration(material, gou, eye):
    geo = clinch(make_line(material, gou), EYES[eye])
    chk = check_clearance(geo)
    assert chk["clear"], chk


def test_resample_spacing_is_uniform():
    line = make_line("nylon", 4)
    geo = clinch(line, EYES["eye1"])
    seg = np.linalg.norm(np.diff(geo.points, axis=0), axis=1)
    h = element_length(line)
    assert seg.min() > 0.7 * h and seg.max() < 1.3 * h


def test_catmull_rom_passes_through_control_points():
    ctrl = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 1]], float)
    dense = catmull_rom(ctrl, samples_per_seg=10)
    for c in ctrl:
        assert np.min(np.linalg.norm(dense - c, axis=1)) < 1e-9


def test_clinch_tag_passes_through_small_loop():
    """端糸の先端部分が z=0 面を、本線と端糸の間（アイ近くの小ループ内）で横切ること。"""
    eye = EYES["eye1"]
    line = make_line("nylon", 4)
    geo = clinch(line, eye)
    p = geo.points
    tail = p[-60:]
    cross = np.nonzero(np.sign(tail[:-1, 2]) != np.sign(tail[1:, 2]))[0]
    assert cross.size >= 1
    x, y = tail[cross[-1], 0], tail[cross[-1], 1]
    rho = eye.wire_radius + line.diameter / 2 + line.diameter
    assert 0 < x < 2 * (eye.wire_radius + 2 * line.diameter)
    assert eye.ring_radius - rho < y < eye.ring_radius + rho


def test_inp_contains_steps_sets_and_contact():
    line = make_line("nylon", 2)
    geo = clinch(line, EYES["eye1"])
    inp = write_inp(geo, line, "t")
    for key in ["*STEP, NAME=Cinch", "*STEP, NAME=Pull", "*RIGID BODY", "*CONTACT INCLUSIONS",
                "*NSET, NSET=PULL_END", "*NSET, NSET=TAG_END", "TYPE=VELOCITY", "*FRICTION"]:
        assert key in inp
    n_nodes = len(geo.points)
    assert f"\n{n_nodes - 1}, {n_nodes - 1}, {n_nodes}\n" in inp  # 最後の要素


def test_inp_rejects_inconsistent_material():
    import dataclasses
    from knotlab.lines import Line
    bad = dataclasses.replace(MATERIALS["nylon"], youngs_mpa=2000.0, failure_strain=0.2)
    with pytest.raises(ValueError):
        write_inp(straight(Line(bad, 2.0)), Line(bad, 2.0), "bad")


def _frames_straight(line, strains):
    """一様引張の合成フレーム（判定ロジックの確認用。解析結果ではない）。"""
    E = line.material.youngs_mpa
    out = []
    for e in strains:
        out.append({"SE1": [e, e], "SK1": [0, 0], "SK2": [0, 0],
                    "SF1": [E * e * line.area] * 2, "SM1": [0, 0], "SM2": [0, 0],
                    "pullRF1": -E * e * line.area})
    return out


def test_criterion_a_interpolates_between_frames():
    line = make_line("nylon", 2)
    ef = line.material.failure_strain
    br = find_break(_frames_straight(line, [0.0, 0.5 * ef, 1.5 * ef]), line, "A")
    assert br.frame == pytest.approx(1.5)
    assert br.load_n == pytest.approx(line.material.youngs_mpa * ef * line.area)


def test_bending_raises_utilization():
    line = make_line("fluoro", 4)
    straight_fr = {"SE1": [0.1], "SK1": [0.0], "SK2": [0.0], "SF1": [10.0], "SM1": [0.0], "SM2": [0.0]}
    bent = dict(straight_fr, SK1=[1.0], SM1=[0.05])
    assert utilization_a(bent, line)[0] > utilization_a(straight_fr, line)[0]
    assert utilization_b(bent, line)[0] > utilization_b(straight_fr, line)[0]


def test_no_break_returns_none():
    line = make_line("nylon", 2)
    br = find_break(_frames_straight(line, [0.0, 0.01]), line, "A")
    assert br.load_n is None


def test_tensile_strength_from_nominal_strength():
    line = make_line("nylon", 2)
    assert line.nominal_strength_n == pytest.approx(2 * 1.814 * 9.80665)
    assert 700 < line.tensile_strength_mpa < 900


def test_criteria_ignore_elements_off_the_load_path():
    """荷重をほとんど受けない要素（端糸など）は、曲げが大きくても判定に入らない。"""
    line = make_line("nylon", 2)
    fr = {"SE1": [0.05, 0.0], "SK1": [0.0, 3.0], "SK2": [0.0, 0.0],
          "SF1": [10.0, 0.1], "SM1": [0.0, 1.0], "SM2": [0.0, 0.0], "pullRF1": 10.0}
    assert utilization_a(fr, line)[1] == 0.0 and utilization_b(fr, line)[1] == 0.0
    assert utilization_a(fr, line)[0] > 0


def test_plastic_interaction_end_points():
    """全塑性の相互作用：純引張は n、純曲げは m、曲げ降伏（m = σy/σu = 0.5）では n ≈ 0.724 で破断。"""
    from knotlab.criteria import plastic_interaction_utilization as u
    assert u(np.array([0.8]), np.array([0.0]))[0] == pytest.approx(0.8, rel=1e-6)
    assert u(np.array([0.0]), np.array([0.6]))[0] == pytest.approx(0.6, rel=1e-6)
    th = 0.6550   # cos³θ = 0.5
    n_b = (2 * th + np.sin(2 * th)) / np.pi
    assert u(np.array([n_b]), np.array([0.5]))[0] == pytest.approx(1.0, abs=2e-3)


def test_criterion_b_matches_straight_tension():
    line = make_line("nylon", 2)
    fr = {"SE1": [0.1], "SK1": [0.0], "SK2": [0.0], "SF1": [0.5 * line.nominal_strength_n],
          "SM1": [0.0], "SM2": [0.0]}
    assert utilization_b(fr, line)[0] == pytest.approx(0.5 * line.nominal_strength_n
                                                       / (line.tensile_strength_mpa * line.area), rel=1e-6)
