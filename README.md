# README

## 概要

本プロジェクトは、DEAMデータセット（Database for Emotional Analysis of Music）を用いた音楽感情認識の研究です。楽曲の感情をArousal（覚醒度）とValence（快不快度）の2次元空間で予測し、複数の機械学習モデルの性能を比較・評価します。

### 主な目的
- 楽曲の音響特徴量からArousal/Valence値を予測
- ベースラインモデル（Ridge回帰、Random Forest、LightGBM）と提案手法（Transformer）の性能比較
- K-Meansクラスタリングによる楽曲グループ別の精度評価

### データセット
- **楽曲数**: 1,802曲
- **特徴量**: 音響特徴量（MFCC、Chroma、Spectral featuresなど）
- **アノテーション**: 複数のアノテーターによるArousal/Valence値（静的・動的）

### 評価指標
- **RMSE（Root Mean Squared Error）**:
    - 予測値と実測値の平均二乗誤差の平方根。値が小さいほど予測精度が高い
- **R²（決定係数）**:
    - モデルの説明力を表す指標（0〜1）。1に近いほど予測精度が高い
- **ユークリッド距離**:
    - Arousal-Valence空間における予測値と実測値の直線距離。値が小さいほど予測精度が高い

---

## DEAMデータセット

本プロジェクトで使用する**DEAM (Database for Emotional Analysis of Music)** データセットは、1,802曲の音楽ファイルとそれに対する感情アノテーションを含んでいます。各楽曲には、複数のアノテーターによるArousal（覚醒度）とValence（快不快度）の評価が静的（楽曲全体）および動的（時系列）の両方で付与されています。

### フォルダ構成

プロジェクトで使用する主要なデータは、以下の3つのディレクトリに格納されています。

#### 1. 音声ファイル (`DEAM_audio/`)

| パス | 内容 | ファイル数 |
|------|------|-----------|
| `DEAM_audio/MEMD_audio/` | 音楽ファイル（MP3形式） | 1,802曲 |

#### 2. アノテーションデータ (`DEAM_Annotations/annotations/`)

感情評価データは、**平均化データ**と**個別アノテーターデータ**の2種類があります。

##### (A) 平均化データ (`annotations averaged per song/`)

複数のアノテーターの評価を平均化したデータです。

| データ種別 | パス | ファイル名 | 内容 |
|-----------|------|-----------|------|
| **静的評価**<br>(楽曲全体) | `song_level/` | `static_annotations_averaged_songs_1_2000.csv` | 楽曲ID 1〜2000の平均Arousal/Valence値 |
| | | `static_annotations_averaged_songs_2000_2058.csv` | 楽曲ID 2000〜2058の平均Arousal/Valence値 |
| **動的評価**<br>(時系列) | `dynamic (per second annotations)/` | `arousal.csv` | 全楽曲のArousal時系列データ（0.5秒ごと） |
| | | `valence.csv` | 全楽曲のValence時系列データ（0.5秒ごと） |

##### (B) 個別アノテーターデータ (`annotations per each rater/`)

各アノテーター個別の評価データです。

| データ種別 | パス | 内容 | ファイル数 |
|-----------|------|------|-----------|
| **静的評価**<br>(楽曲全体) | `song_level/` | 各アノテーターによる楽曲全体のArousal/Valence評価 | - |
| **動的評価**<br>(時系列) | `dynamic (per second annotations)/arousal/` | 各楽曲のArousal時系列データ | 1,802ファイル |
| | `dynamic (per second annotations)/valence/` | 各楽曲のValence時系列データ | 1,802ファイル |

#### 3. 音響特徴量 (`features/`)

| パス | 内容 | ファイル数 |
|------|------|-----------|
| `features/features/` | 各楽曲から抽出した音響特徴量のCSVファイル<br>（MFCC、Chroma、Spectral featuresなど） | 1,802ファイル |



## 自作ファイル

以下は本プロジェクトで作成したJupyter Notebookファイルの一覧です。

### 1. データ前処理

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `create_features.ipynb` | ベースラインモデル用の特徴量Xを作成 | `./features/features/*.csv` (1802ファイル) | `baseline_features.csv` (1802曲×260特徴量) |
| `reduce_features_by_correlation.ipynb` | 相関の高い特徴量を除去して選別 | `baseline_features.csv` | `baseline_features_selected.csv` (選別後の特徴量) |
| `create_targets.ipynb` | ベースラインモデル用のターゲットy（Arousal/Valence値）を作成 | `static_annotations_averaged_songs_*.csv` | `baseline_targets.csv` (1802曲のArousal/Valence値) |
| `create_targets_tf.ipynb` | Transformer用の時系列データセットを作成（60フレーム×38特徴量） | `baseline_features_selected.csv`<br>`DEAM_Annotations/` (動的アノテーション)<br>`./features/features/*.csv` | `X_transformer_30sec.npy`（特徴量）<br>`y_valence.npy`<br>`y_arousal.npy`<br>`song_ids.npy` |

### 2. ベースラインモデル

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `train_ridge.ipynb` | Ridge回帰による学習と評価 | `baseline_features_selected.csv`<br>`baseline_targets.csv` | 評価指標（RMSE、R²、ユークリッド距離）<br>散布図（実測値 vs 予測値） |
| `train_rf.ipynb` | Random Forestによる学習と評価 | 同上 | 同上 |
| `train_lightgbm.ipynb` | LightGBMによる学習と評価 | 同上 | 評価指標、散布図<br>特徴量重要度 Top 10<br>`lgbm_prediction.csv` (予測結果) |

### 3. 提案手法（Transformer）

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `train_transformer.ipynb` | Transformerモデルによる時系列学習と評価 | `X_transformer_30sec.npy`<br>`y_valence.npy`<br>`y_arousal.npy`<br>`song_ids.npy` | `best_model.pth` (学習済みモデル)<br>評価指標、学習曲線、散布図<br>時系列予測グラフ<br>`transformer_prediction.csv` (予測結果) |
| `transformer_vi.ipynb` | Transformerモデルの可視化と分析 | `best_model.pth`<br>Transformerモデルの出力 | モデルの可視化結果 |

### 4. クラスタリングと評価

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `k_means_clustering.ipynb` | K-Meansクラスタリング（K=4）による楽曲のグループ分け | `baseline_features_selected.csv`<br>`baseline_targets.csv` | クラスタ別散布図<br>クラスタ統計（平均Arousal/Valence値）<br>`deam_with_clusters.csv` (クラスタラベル付きデータ) |
| `cluster_evaluation.ipynb` | クラスタ別のモデル精度評価（LightGBM vs Transformer） | `deam_with_clusters.csv`<br>`lgbm_prediction.csv`<br>`transformer_prediction.csv` | クラスタ別評価指標（RMSE、ユークリッド距離）<br>分析結果のヒストグラム |

### 5. データ分析・検証

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `deam_audio_analysis.ipynb` | DEAM音声データの基本統計分析と可視化 | `DEAM_audio/`<br>`DEAM_Annotations/` | 音声データの統計情報<br>分布グラフ |
| `check_binary_data.ipynb` | バイナリデータ（.npy）の内容検証 | `X_transformer_30sec.npy`<br>`y_valence.npy`<br>`y_arousal.npy`<br>`song_ids.npy` | データの形状とサンプル確認 |

### 6. 生理指標との比較分析 (`HR/`)

| ファイル名 | 目的 | 主な入力 | 主な出力 |
|-----------|------|---------|---------|
| `HR/Identifier_HR.ipynb` | Apple Healthから心拍数（HR）データを抽出・リサンプリング | `apple_health_export/export.xml` | `HR_data.csv`（時系列HRデータ）<br>`HR_data_YYYYMMDD_HHMM-HHMM.csv`（時間指定・リサンプリング済み）<br>`HR_graph_YYYYMMDD_HHMM-HHMM.png`（HRグラフ） |
| `HR/vsHR_True_Pred.ipynb` | Transformerモデルの予測値と実際の心拍数データの相関分析 | `X_transformer_30sec.npy`<br>`y_valence.npy`<br>`y_arousal.npy`<br>`HR_data.csv` | 相関係数<br>Arousal予測値とHRの時系列比較グラフ<br>`Physiological_Correlation_Result.png` |




## 実行手順

### 1. 環境構築

#### 1-1. DEAMデータセットのダウンロード

1. **KaggleからDEAMデータセットをダウンロード**
   - データセットURL: https://www.kaggle.com/datasets/imsparsh/deam-mediaeval-dataset-emotional-analysis-in-music
   - ダウンロード後、プロジェクトのルートディレクトリに以下のように配置してください：
     - `DEAM_audio/` - 音楽ファイル
     - `DEAM_Annotations/` - アノテーションデータ
     - `features/` - 音響特徴量

#### 1-2. Python環境のセットアップ
```bash
# Python仮想環境の作成と有効化（macOS）
python3 -m venv pyenv
source pyenv/bin/activate

# 必要なパッケージのインストール
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn tqdm torch jupyter
```

### 2. データの前処理

#### 2-1. ベースラインモデル用データの作成
以下の順序でJupyter Notebookを実行してください。

1. **特徴量の作成**
   ```bash
   jupyter notebook create_features.ipynb
   ```
   - `./features/features/*.csv` から特徴量を抽出
   - 出力: `baseline_features.csv` (1802曲 × 260特徴量)

2. **特徴量の選別**
   ```bash
   jupyter notebook reduce_features_by_correlation.ipynb
   ```
   - 相関の高い特徴量を除去
   - 出力: `baseline_features_selected.csv` (選別後の特徴量)

3. **ターゲット値の作成**
   ```bash
   jupyter notebook create_targets.ipynb
   ```
   - `DEAM_Annotations/annotations/annotations averaged per song/static (song level) annotations/` のCSVファイルから平均Arousal/Valence値を抽出
   - 出力: `baseline_targets.csv` (1802曲のArousal/Valence値)

#### 2-2. Transformer用データの作成
```bash
jupyter notebook create_targets_tf.ipynb
```
- 時系列データとして整形（60フレーム × 38特徴量）
- 出力:
  - `X_transformer_30sec.npy`: 特徴量（楽曲数, 60, 38）
  - `y_valence.npy`: Valence値（楽曲数, 60）
  - `y_arousal.npy`: Arousal値（楽曲数, 60）
  - `song_ids.npy`: 曲ID（楽曲数）

### 3. ベースラインモデルの学習と評価

以下の3つのモデルを実行できます。

1. **Ridge回帰**
   ```bash
   jupyter notebook train_ridge.ipynb
   ```

2. **Random Forest**
   ```bash
   jupyter notebook train_rf.ipynb
   ```

3. **LightGBM**
   ```bash
   jupyter notebook train_lightgbm.ipynb
   ```
   - 出力: `lgbm_prediction.csv` (クラスタ評価に使用)

各モデルで以下の評価指標が出力されます：
- RMSE (Root Mean Squared Error)
- R² (決定係数)
- ユークリッド距離
- 散布図（実測値 vs 予測値）

### 4. Transformerモデルの学習と評価

```bash
jupyter notebook train_transformer.ipynb
```
- 入力: `X_transformer_30sec.npy`, `y_valence.npy`, `y_arousal.npy`, `song_ids.npy`
- 出力:
  - `best_model.pth`: 学習済みモデル
  - `transformer_prediction.csv`: 予測結果（クラスタ評価に使用）
  - 学習曲線、散布図、時系列予測グラフ

### 5. クラスタリングと評価

#### 5-1. K-Meansクラスタリング
```bash
jupyter notebook k_means_clustering.ipynb
```
- K=4でクラスタリングを実行
- 出力: `deam_with_clusters.csv` (クラスタラベル付きデータ)

#### 5-2. クラスタ別精度評価
```bash
jupyter notebook cluster_evaluation.ipynb
```
- LightGBMとTransformerのクラスタ別性能を比較
- 入力:
  - `deam_with_clusters.csv`
  - `lgbm_prediction.csv`
  - `transformer_prediction.csv`
- 出力: クラスタ別のRMSEとユークリッド距離のヒストグラム

#### 5-3. 生理指標との比較分析（オプション）

Transformerモデルの予測値と実際の心拍数（HR）データを比較して、感情予測の妥当性を検証できます。

1. **心拍数データの抽出**
   ```bash
   jupyter notebook HR/Identifier_HR.ipynb
   ```
   - Apple Healthの`export.xml`から心拍数データを抽出し、0.5秒間隔でリサンプリング
   - 出力: `HR/HR_data.csv`、時間指定したCSVとグラフ

2. **相関分析**
   ```bash
   jupyter notebook HR/vsHR_True_Pred.ipynb
   ```
   - Transformerモデルを学習（または既存モデルを使用）
   - 予測されたArousal値と実際の心拍数の相関を分析
   - 出力: 相関係数、時系列比較グラフ、`Physiological_Correlation_Result.png`

### 6. その他の分析

- `deam_audio_analysis.ipynb`: DEAM音声データの基本統計分析
- `transformer_vi.ipynb`: Transformerモデルの可視化
- `check_binary_data.ipynb`: バイナリデータの検証

### 注意事項
- DEAMデータセットは `DEAM_audio/` と `DEAM_Annotations/` に配置してください
- 特徴量ファイル（`./features/features/`）が必要です
- 各ノートブックは上記の順序で実行することを推奨します
