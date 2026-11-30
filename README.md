# KnotLab

釣り糸の結び方（ノット）による強度を、FEM の結果をもとにブラウザで見える化するシミュレーター。
GitHub Pages で公開する静的サイトで、重い解析は事前に Abaqus で行い、結果だけを配信する。

フェーズ構成：**1. 糸同士（いまここ）** → 2. 仕掛け（オモリ・ルアー・ジグ・エギ） → 3. ファイト（魚）

## 構成

```
analysis/                 解析側（Python）
  knotlab/
    lines.py              糸・アイの諸元（号数→線径、公称強力、物性の仮値）
    curve.py              中心線の補間・再サンプリング・食い込みチェック
    knots.py              ノットの初期形状（いまはクリンチと直線引張）
    abaqus_inp.py         Abaqus/Explicit 梁モデル（B31）の入力ファイル生成
    criteria.py           破断判定 A（表面ひずみ）/ B（張力＋曲げ）
    export.py             Web 用 JSON（geometry / result / index）の書き出し
  abaqus_scripts/
    extract_odb.py        ODB → extract.json（abaqus python で実行）
  tests/                  pytest
web/                      表示側（Vite + TypeScript + Three.js）
  public/data/            解析から書き出したデータ（index.json, cases/<id>/）
.github/workflows/        テスト → ビルド → Pages へデプロイ
```

## 解析の流れ

```bash
cd analysis
pip install numpy pytest

# 1. 形状と Abaqus 入力を作る（直線引張の基準モデルも同時に作る）
python -m knotlab build --knot clinch --material nylon --gou 2 4 8 --eye eye1
#   → analysis/runs/<case>/<case>.inp       （Abaqus 入力。git 管理外）
#   → web/public/data/cases/<case>/geometry.json

# 2. Abaqus で実行（クリンチと、対応する straight_* の両方）
abaqus job=<case> input=runs/<case>/<case>.inp

# 3. ODB から必要な量を抜き出す
abaqus python abaqus_scripts/extract_odb.py runs/<case>/<case>.odb runs/<case>/extract.json

# 4. 破断判定して result.json を作る（index.json も更新される）
python -m knotlab result <case>
```

ケース ID は `{ノット}_{材料}_{号数}go_{アイ}_{beam|solid}`（例：`clinch_nylon_2go_eye1_beam`）。

### モデルの前提（初版）

- 単位系 mm / N / tonne / s。糸は B31、アイは剛体リング（線径 1.0 mm または 0.6 mm）
- Step-1 Cinch：本線端と端糸に公称強力の 10% を与えて締め込む
- Step-2 Pull：端糸を解放し、本線端を速度指定で引く。破断は要素削除せず後処理で判定
- 物性・摩擦係数は仕様書の仮値。準静的かどうかは ALLKE / ALLIE（5% 以下目安）で確認する
- 梁どうしの一般接触の書式は Abaqus のバージョンで要確認

## Web

```bash
cd web
npm install
npm run dev      # http://localhost:5173
npm run build    # web/dist
```

`main` に push すると GitHub Actions がテスト・ビルドして Pages に公開する。
初回だけ、リポジトリの Settings → Pages → Source を「GitHub Actions」にする。
