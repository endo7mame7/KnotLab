"""Web（public/data）へ渡すファイルの書き出し。仕様書「Web側へのデータ出力仕様」節。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .criteria import CRITERIA, Break, efficiency
from .knots import KnotGeometry
from .lines import Line

SCHEMA_VERSION = 1


def case_id(knot: str, line: Line, eye_key: str | None, model: str = "beam") -> str:
    parts = [knot, line.slug] + ([eye_key] if eye_key else []) + [model]
    return "_".join(parts)


def _r(a, nd: int = 5):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def geometry_json(cid: str, geo: KnotGeometry, line: Line) -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "caseId": cid,
        "knot": geo.knot,
        "material": line.material.key,
        "gou": line.gou,
        "diameterMm": geo.diameter,
        "lengthMm": round(geo.length, 4),
        "points": _r(geo.points),
        "standingEnd": geo.standing_end,
        "tagEnd": geo.tag_end % len(geo.points),
        "eye": None if geo.eye is None else {
            "key": geo.eye.key, "ringRadiusMm": geo.eye.ring_radius, "wireRadiusMm": geo.eye.wire_radius,
        },
        "notes": geo.notes,
    }


def result_json(cid: str, line: Line, extract: dict, breaks: dict[str, Break],
                 straight_breaks: dict[str, Break], max_frames: int = 30) -> dict:
    frames = extract["frames"]
    idx = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int))
    out_frames = []
    for k in idx:
        fr = frames[k]
        out_frames.append({
            "frame": int(k),
            "loadN": round(abs(fr["pullRF1"]), 5),
            "pullMm": round(fr["pullU1"], 5),
            "U": _r(fr["U"], 5),
            "fields": {
                "axialStrain": _r(fr["SE1"], 6),
                "curvature": _r(np.hypot(fr["SK1"], fr["SK2"]), 6),
                "utilA": _r(CRITERIA["A"](fr, line), 4),
                "utilB": _r(CRITERIA["B"](fr, line), 4),
            },
        })
    crit = {}
    for key, br in breaks.items():
        sb = straight_breaks.get(key)
        crit[key] = {
            "breakLoadN": br.load_n,
            "efficiency": efficiency(br, sb) if sb else None,
            "breakElement": br.element_index,
            "breakFrame": br.frame,
        }
    straight = straight_breaks.get("A")
    loads = [abs(float(f["pullRF1"])) for f in frames]
    peak = max(loads) if loads else 0.0
    # 引張区間（フレーム 1 以降）の最大荷重のあと 2 割未満まで落ちていれば、すべって抜けたとみなす
    pull = loads[1:]
    ppeak = max(pull) if pull else 0.0
    slipped = bool(pull) and ppeak > 1.5 * loads[0] and pull[-1] < 0.2 * ppeak and pull.index(ppeak) < len(pull) - 1
    s_load = None if straight is None else straight.load_n
    return {
        "schema": SCHEMA_VERSION,
        "caseId": cid,
        "straightStrengthN": None if straight is None else straight.load_n,
        "criteria": crit,
        "peakLoadN": round(peak, 5),
        "slipped": slipped,
        "slipEfficiency": (peak / s_load) if (slipped and s_load) else None,
        "frames": out_frames,
        "meta": {
            "youngsMpa": line.material.youngs_mpa,
            "tensileStrengthMpa": round(line.tensile_strength_mpa, 2),
            "failureStrain": line.material.failure_strain,
            "friction": line.material.friction,
            "solver": extract.get("meta", {}).get("solver", "Abaqus/Explicit B31"),
            "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def rebuild_index(data_dir: Path) -> dict:
    """cases/ 以下を走査して index.json を作り直す。"""
    cases = []
    for d in sorted((data_dir / "cases").glob("*")):
        g = d / "geometry.json"
        if not g.exists():
            continue
        geo = json.loads(g.read_text(encoding="utf-8"))
        res_path = d / "result.json"
        eff = None
        if res_path.exists():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            eff = {k: v.get("efficiency") for k, v in res["criteria"].items()}
        cases.append({
            "id": geo["caseId"],
            "knot": geo["knot"],
            "material": geo["material"],
            "gou": geo["gou"],
            "eye": None if geo["eye"] is None else geo["eye"]["key"],
            "model": "beam",
            "status": "result" if res_path.exists() else "geometry",
            "efficiency": eff,
        })
    index = {"schema": SCHEMA_VERSION, "cases": cases}
    write_json(data_dir / "index.json", index)
    return index
