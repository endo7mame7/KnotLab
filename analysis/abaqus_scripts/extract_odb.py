# -*- coding: utf-8 -*-
"""ODB から破断判定に必要な量を JSON に抜き出す（Abaqus Python で実行）。

    abaqus python extract_odb.py <case.odb> <out.json>

出力（Pull ステップの各フレーム）
  time, pullU1, pullRF1,
  elements: 要素番号の並び（LINE 要素集合）,
  SE1 / SK1 / SK2 : 断面ひずみ・曲率変化（要素ごと、積分点平均）,
  SF1 / SM1 / SM2 : 断面力・曲げモーメント,
  U : LINE 節点の変位（表示用）

フィールド名とラベルはバージョンで 'SE' に SK が含まれる場合と別フィールドの場合があるため、
ラベル名で拾う。Python 2/3 どちらでも動く書き方にしている。
"""
from __future__ import print_function

import json
import sys

from odbAccess import openOdb

WANTED = {"SE1", "SK1", "SK2", "SF1", "SM1", "SM2"}


def collect(frame, region):
    per = dict((k, {}) for k in WANTED)
    for fname in ("SE", "SK", "SF", "SM"):
        if fname not in frame.fieldOutputs:
            continue
        fo = frame.fieldOutputs[fname].getSubset(region=region)
        labels = list(fo.componentLabels)
        for v in fo.values:
            for ci, lab in enumerate(labels):
                if lab in WANTED:
                    per[lab].setdefault(v.elementLabel, []).append(float(v.data[ci]))
    return per


def main(odb_path, out_path):
    odb = openOdb(odb_path, readOnly=True)
    asm = odb.rootAssembly
    inst = list(asm.instances.values())[0]
    elset = inst.elementSets["LINE"] if "LINE" in inst.elementSets else asm.elementSets["LINE"]
    nset_line = inst.nodeSets["LINE_N"] if "LINE_N" in inst.nodeSets else asm.nodeSets["LINE_N"]
    pull = inst.nodeSets["PULL_END"] if "PULL_END" in inst.nodeSets else asm.nodeSets["PULL_END"]

    step = odb.steps["Pull"]
    frames = []
    elements = None
    for fr in step.frames:
        per = collect(fr, elset)
        if elements is None:
            elements = sorted(per["SE1"].keys())
        row = {"time": fr.frameValue}
        for lab in WANTED:
            row[lab] = [sum(per[lab].get(e, [0.0])) / max(len(per[lab].get(e, [0.0])), 1) for e in elements]
        u = fr.fieldOutputs["U"].getSubset(region=pull).values[0].data
        rf = fr.fieldOutputs["RF"].getSubset(region=pull).values[0].data
        row["pullU1"] = float(u[0])
        row["pullRF1"] = float(rf[0])
        row["U"] = [[float(c) for c in v.data] for v in fr.fieldOutputs["U"].getSubset(region=nset_line).values]
        frames.append(row)

    with open(out_path, "w") as f:
        json.dump({"elements": elements, "frames": frames}, f)
    odb.close()
    print("wrote", out_path, len(frames), "frames")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
