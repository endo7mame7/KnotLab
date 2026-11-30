"""コマンドライン。

    # 形状と Abaqus 入力（参考）を作る（直線引張の基準モデルも同時に作る）
    python -m knotlab build --knot clinch --material nylon --gou 2 4 8 --eye eye1

    # DER で解く（形状生成 → 直線引張とノットを解く → extract.json → result.json まで）
    python -m knotlab solve --knot clinch --material nylon --gou 2 --eye eye1

    # Abaqus 実行後：ODB から抜き出した JSON を判定して result.json を作る
    abaqus python abaqus_scripts/extract_odb.py runs/<id>/<id>.odb runs/<id>/extract.json
    python -m knotlab result <knot case id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .abaqus_inp import write_inp
from .criteria import CRITERIA, find_break
from .export import case_id, geometry_json, rebuild_index, result_json, write_json
from .knots import KNOTS, check_clearance, straight
from .lines import EYES, MATERIALS, make_line

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "analysis" / "runs"
DATA = ROOT / "web" / "public" / "data"


def cmd_build(a: argparse.Namespace) -> None:
    for gou in a.gou:
        line = make_line(a.material, gou)
        # 直線引張（分母）
        sid = case_id("straight", line, None)
        _write_run(sid, straight(line), line, web=False)
        for eye_key in a.eye:
            geo = KNOTS[a.knot](line, EYES[eye_key])
            chk = check_clearance(geo)
            if not chk["clear"]:
                raise SystemExit(f"{a.knot} {line.slug} {eye_key}: 初期形状が食い込んでいる {chk}")
            cid = case_id(a.knot, line, eye_key)
            _write_run(cid, geo, line, web=True)
            print(f"{cid}: {len(geo.points)} nodes, L={geo.length:.2f} mm, selfMin={chk['selfMin']:.3f} mm")
    rebuild_index(DATA)


def _write_run(cid: str, geo, line, web: bool) -> None:
    run = RUNS / cid
    run.mkdir(parents=True, exist_ok=True)
    try:
        (run / f"{cid}.inp").write_text(write_inp(geo, line, cid), encoding="utf-8")
    except ValueError as e:     # Abaqus 入力は参考実装。作れない形状（パロマーなど）は飛ばす
        print(f"{cid}: Abaqus 入力は作らない（{e}）")
    meta = geometry_json(cid, geo, line)
    write_json(run / "geometry.json", meta)
    if web:
        write_json(DATA / "cases" / cid / "geometry.json", meta)


def cmd_solve(a: argparse.Namespace) -> None:
    from .rod.run import RunSettings, solve_case

    for gou in a.gou:
        line = make_line(a.material, gou)
        sid = case_id("straight", line, None)
        sgeo = straight(line)
        _write_run(sid, sgeo, line, web=False)
        if a.force or not (RUNS / sid / "extract.json").exists():
            print(f"{sid}: solving")
            ext = solve_case(sgeo, line, RunSettings())
            write_json(RUNS / sid / "extract.json", ext)
        for eye_key in a.eye:
            geo = KNOTS[a.knot](line, EYES[eye_key])
            chk = check_clearance(geo)
            if not chk["clear"]:
                raise SystemExit(f"{a.knot} {line.slug} {eye_key}: 初期形状が食い込んでいる {chk}")
            cid = case_id(a.knot, line, eye_key)
            _write_run(cid, geo, line, web=True)
            print(f"{cid}: solving ({len(geo.points)} nodes)")
            ext = solve_case(geo, line, RunSettings())
            print(f"{cid}: {ext['meta']['stats']}")
            write_json(RUNS / cid / "extract.json", ext)
            cmd_result(argparse.Namespace(case=cid))
    rebuild_index(DATA)


def cmd_result(a: argparse.Namespace) -> None:
    cid = a.case
    geo = json.loads((RUNS / cid / "geometry.json").read_text(encoding="utf-8"))
    line = make_line(geo["material"], geo["gou"])
    sid = case_id("straight", line, None)
    ext = json.loads((RUNS / cid / "extract.json").read_text(encoding="utf-8"))
    sext = json.loads((RUNS / sid / "extract.json").read_text(encoding="utf-8"))
    breaks = {k: find_break(ext["frames"], line, k) for k in CRITERIA}
    sbreaks = {k: find_break(sext["frames"], line, k) for k in CRITERIA}
    res = result_json(cid, line, ext, breaks, sbreaks)
    write_json(DATA / "cases" / cid / "result.json", res)
    rebuild_index(DATA)
    for k, v in res["criteria"].items():
        print(k, v)


def main() -> None:
    p = argparse.ArgumentParser(prog="knotlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="形状・Abaqus 入力・Web 用形状データを作る")
    b.add_argument("--knot", choices=sorted(KNOTS), required=True)
    b.add_argument("--material", choices=[m for m in MATERIALS if m != "pe"], default="nylon")
    b.add_argument("--gou", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    b.add_argument("--eye", choices=sorted(EYES), nargs="+", default=["eye1"])
    b.set_defaults(func=cmd_build)
    v = sub.add_parser("solve", help="DER で直線引張とノットを解き、result.json まで作る")
    v.add_argument("--knot", choices=sorted(KNOTS), required=True)
    v.add_argument("--material", choices=[m for m in MATERIALS if m != "pe"], default="nylon")
    v.add_argument("--gou", type=float, nargs="+", default=[2.0])
    v.add_argument("--eye", choices=sorted(EYES), nargs="+", default=["eye1"])
    v.add_argument("--force", action="store_true", help="直線引張の extract.json があっても解き直す")
    v.set_defaults(func=cmd_solve)
    r = sub.add_parser("result", help="extract.json から破断判定して result.json を作る")
    r.add_argument("case")
    r.set_defaults(func=cmd_result)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
