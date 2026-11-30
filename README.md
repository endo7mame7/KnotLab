# KnotLab

釣り糸の結び方（ノット）による強度を、FEM の結果をもとにブラウザで見える化するシミュレーター。
GitHub Pages で公開する静的サイトで、解析は自作のロッドソルバ（離散弾性ロッド）で事前に行い、結果だけを配信する。
商用ソルバは使わない（Abaqus 用の入力生成は参考実装として残している）。

フェーズ構成：**1. 糸同士（いまここ）** → 2. 仕掛け（オモリ・ルアー・ジグ・エギ） → 3. ファイト（魚）

## 構成

```
analysis/                 解析側（Python）
  knotlab/
    lines.py              糸・アイの諸元（号数→線径、公称強力、物性の仮値）
    curve.py              中心線の補間・再サンプリング・食い込みチェック
    knots.py              ノットの初期形状（クリンチ・改良クリンチ・ユニ・直線引張）
    topology.py           結び方の検査（結び目の行列式・アイとの絡み数）
    plot.py               中心線の3方向図（matplotlib）
    abaqus_inp.py         （参考）Abaqus/Explicit 梁モデルの入力ファイル生成
    rod/                  自作の離散弾性ロッド（DER）ソルバと、ノットを解く手順（run.py）
    criteria.py           破断判定 A（表面ひずみ）/ B（張力＋曲げ）
    export.py             Web 用 JSON（geometry / result / index）の書き出し
  abaqus_scripts/
    extract_odb.py        （参考）ODB → extract.json
  tests/                  pytest
web/                      表示側（Vite + TypeScript + Three.js）
  public/data/            解析から書き出したデータ（index.json, cases/<id>/）
.github/workflows/        テスト → ビルド → Pages へデプロイ
```

## 解析の流れ（DER）

```bash
cd analysis
pip install numpy scipy pytest matplotlib

# 形状生成 → 直線引張とノットを DER で解く → extract.json → result.json（index.json も更新）
python -m knotlab solve --knot clinch --material nylon --gou 2 --eye eye1
#   → analysis/runs/<case>/extract.json      （git 管理外）
#   → web/public/data/cases/<case>/geometry.json, result.json

# 形状だけ作る（Abaqus 用の inp も参考として出る）
python -m knotlab build --knot clinch --material nylon --gou 2 4 8 --eye eye1

# 形状を3方向から描く
python -m knotlab.plot --knot clinch --gou 2 --eye eye1 --out runs/clinch.png
```

DER の荷重手順（`analysis/knotlab/rod/run.py`）：Cinch（初期形状を無応力として、本線端と端糸を +x へ公称強力の 10%）
→ Set（自然形状を直線とし、締め込んだ形から曲げ塑性のくせを付けて釣り合わせる）→ Pull（端糸を解放し、
本線端を変位制御で引く。各段でくせを更新）。判定 A/B の曲げは締め込み後からの曲率変化で測る。
解析後に結び目の行列式とアイとの絡み数（`topology.py`）で、すり抜けが起きていないかを確かめる。

<details><summary>参考：Abaqus 経路（主経路ではない）</summary>

```bash
abaqus job=<case> input=runs/<case>/<case>.inp
abaqus python abaqus_scripts/extract_odb.py runs/<case>/<case>.odb runs/<case>/extract.json
python -m knotlab result <case>
```
</details>

ケース ID は `{ノット}_{材料}_{号数}go_{アイ}_{beam|solid}`（例：`clinch_nylon_2go_eye1_beam`）。

### モデルの前提（DER）

- 単位系 mm / N / tonne / s。糸は節点位置だけを自由度とする離散弾性ロッド（ねじりなし）、アイは剛体トーラス
- 軸方向は二直線の非線形弾性（除荷で塑性ひずみは残らない）。曲げは弾完全塑性（全塑性モーメント σy d³/6 で
  自然曲率＝くせを更新）。糸の自然形状は直線
- 接触はペナルティ（k = 50·EA/d）、摩擦は正則化クーロン（すべり 0.01 mm 以下は付着扱い）
- 物性・摩擦係数は仕様書の仮値。破断は要素削除せず後処理で判定（判定基準の扱いは CLAUDE.md の課題を参照）

## Web

```bash
cd web
npm install
npm run dev      # http://localhost:5173
npm run build    # web/dist
```

`main` に push すると GitHub Actions がテスト・ビルドして Pages に公開する。
初回だけ、リポジトリの Settings → Pages → Source を「GitHub Actions」にする。
