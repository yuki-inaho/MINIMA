# COLMAP学習実装ガイド - MINIMAプロジェクト

このドキュメントは、MINIMAプロジェクトでCOLMAPデータを使用した学習を実装するための包括的なガイドです。

## 目次

1. [概要](#概要)
2. [COLMAPデータフォーマット](#colmapデータフォーマット)
3. [データローダ実装](#データローダ実装)
4. [学習パイプラインの構築](#学習パイプラインの構築)
5. [スパース深度の活用](#スパース深度の活用)
6. [実装例とベストプラクティス](#実装例とベストプラクティス)

---

## 概要

### MINIMAとCOLMAPの統合

MINIMAは複数のモダリティに対応した画像マッチングフレームワークですが、より正確な学習のためにはCOLMAP（Structure from Motion）の3D再構成データを活用することが推奨されます。

**従来の方法 vs COLMAP活用**

| 項目 | ホモグラフィベース | COLMAPベース |
|------|------------------|-------------|
| 教師信号 | 平面仮定のホモグラフィ | 実際の3D構造 |
| マッチ可能点数/ペア | ~1.8点 | 10点以上 |
| 適用範囲 | 平面シーンのみ | 一般的な3Dシーン |
| 精度 | 平面仮定による誤差 | SfM測定による高精度 |

**主なメリット**

1. **実際のカメラジオメトリを尊重** - 平面仮定の制約を回避
2. **3D構造の活用** - COLMAPから得られた実際の3D点群を使用
3. **より正確な教師信号** - 推定ではなく観測された深度値
4. **マッチング品質の向上** - 実深度監督による学習効果の改善

---

## COLMAPデータフォーマット

### ディレクトリ構造

```
data/your_dataset/
├── images/                    # 画像データ
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
├── sparse/0/                  # COLMAPスパース再構成（バイナリ形式）
│   ├── cameras.bin           # カメラパラメータ
│   ├── images.bin            # 画像メタデータとポーズ
│   └── points3D.bin          # 3Dポイントクラウド
├── cameras.txt               # テキスト形式（可読性重視）
├── images.txt                # 詳細な特徴点観測データ
├── points3D.txt              # 色情報とトラック情報
└── database.db               # COLMAP処理の全データ（オプション）
```

### データファイルの詳細

#### cameras.bin / cameras.txt

カメラの内部パラメータを格納します。

**形式**:
```
CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
```

**例（SIMPLE_PINHOLE）**:
```
1 SIMPLE_PINHOLE 1280 720 1167.50 640.0 360.0
```

- `CAMERA_ID`: カメラID
- `MODEL`: カメラモデル（SIMPLE_PINHOLE、PINHOLE、RADIAL等）
- `WIDTH, HEIGHT`: 画像サイズ
- `PARAMS[]`: 焦点距離、主点座標など

#### images.bin / images.txt

各画像のポーズ情報と観測された特徴点を格納します。

**形式**:
```
IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
POINTS2D[] as (X, Y, POINT3D_ID)
```

**主要データ**:
- `IMAGE_ID`: 画像ID
- `QW, QX, QY, QZ`: 回転クォータニオン
- `TX, TY, TZ`: 平行移動ベクトル
- `CAMERA_ID`: 使用したカメラID
- `IMAGE_NAME`: ファイル名
- `POINTS2D[]`: 2D特徴点とそれに対応する3D点のID

#### points3D.bin / points3D.txt

3Dポイントクラウドのデータを格納します。

**形式**:
```
POINT3D_ID X Y Z R G B ERROR TRACK[]
```

**主要データ**:
- `POINT3D_ID`: 3D点のID
- `X, Y, Z`: ワールド座標系での3D座標
- `R, G, B`: 色情報（0-255）
- `ERROR`: 再投影誤差
- `TRACK[]`: この3D点を観測している画像とその2D点のリスト

### pycolmapでの読み込み

```python
import pycolmap

# スパース再構成の読み込み
reconstruction = pycolmap.Reconstruction("data/your_dataset/sparse/0")

# カメラ情報の取得
cameras = reconstruction.cameras
for camera_id, camera in cameras.items():
    print(f"Camera {camera_id}: {camera.model_name}")
    print(f"  Focal: {camera.focal_length}")
    print(f"  Size: {camera.width}x{camera.height}")

# 画像とポーズの取得
images = reconstruction.images
for image_id, image in images.items():
    print(f"Image {image_id}: {image.name}")
    print(f"  Rotation: {image.rotation_matrix()}")
    print(f"  Translation: {image.projection_center()}")

# 3Dポイントの取得
points3D = reconstruction.points3D
print(f"Total 3D points: {len(points3D)}")
```

---

## データローダ実装

### データセットクラスの基本構造

MINIMAプロジェクトでは、PyTorchのDatasetクラスを継承してカスタムデータローダを実装します。

```python
import torch
from torch.utils.data import Dataset
import pycolmap
import cv2
import numpy as np
from pathlib import Path

class COLMAPDataset(Dataset):
    """COLMAPデータセット用のカスタムデータローダ"""

    def __init__(self, data_root, split='train', config=None):
        """
        Args:
            data_root: データセットのルートディレクトリ
            split: 'train', 'val', 'test'のいずれか
            config: 設定パラメータ（画像サイズ、前処理等）
        """
        self.data_root = Path(data_root)
        self.split = split
        self.config = config or {}

        # COLMAPデータの読み込み
        self.reconstruction = pycolmap.Reconstruction(
            str(self.data_root / "sparse" / "0")
        )

        # 画像ペアの生成
        self.pairs = self._generate_pairs()

    def _generate_pairs(self):
        """共視可能性に基づいて画像ペアを生成"""
        pairs = []
        images = list(self.reconstruction.images.values())

        for i, img0 in enumerate(images):
            for img1 in images[i+1:]:
                # 共視可能な3Dポイントを確認
                points0 = set(img0.point2D_ids())
                points1 = set(img1.point2D_ids())
                covisible = points0 & points1

                # 十分な共視可能ポイントがある場合のみペアを作成
                if len(covisible) >= self.config.get('min_covisible', 50):
                    pairs.append((img0.image_id, img1.image_id))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        """データセットアイテムの取得"""
        img0_id, img1_id = self.pairs[idx]

        # 画像とメタデータの取得
        img0_data = self._load_image(img0_id)
        img1_data = self._load_image(img1_id)

        # スパース深度の生成
        depth0 = self._generate_sparse_depth(img0_id, img0_data['keypoints'])
        depth1 = self._generate_sparse_depth(img1_id, img1_data['keypoints'])

        return {
            'image0': img0_data['image'],
            'image1': img1_data['image'],
            'keypoints0': img0_data['keypoints'],
            'keypoints1': img1_data['keypoints'],
            'depth_keypoints0': depth0['depth'],
            'valid_depth_keypoints0': depth0['valid'],
            'depth_keypoints1': depth1['depth'],
            'valid_depth_keypoints1': depth1['valid'],
            'T_0to1': self._compute_relative_pose(img0_id, img1_id),
            'K0': img0_data['intrinsics'],
            'K1': img1_data['intrinsics'],
        }

    def _load_image(self, image_id):
        """画像とメタデータの読み込み"""
        image = self.reconstruction.images[image_id]
        camera = self.reconstruction.cameras[image.camera_id]

        # 画像の読み込み
        img_path = self.data_root / "images" / image.name
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # リサイズ（設定されている場合）
        if 'image_size' in self.config:
            img = cv2.resize(img, self.config['image_size'])

        # キーポイントの抽出（ここではCOLMAPの2D点を使用）
        keypoints = np.array([p.xy for p in image.points2D])

        # 内部パラメータ行列の構築
        K = self._build_intrinsics_matrix(camera)

        return {
            'image': torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            'keypoints': torch.from_numpy(keypoints).float(),
            'intrinsics': torch.from_numpy(K).float(),
        }

    def _build_intrinsics_matrix(self, camera):
        """内部パラメータ行列の構築"""
        K = np.eye(3)
        if camera.model_name == 'SIMPLE_PINHOLE':
            f = camera.focal_length
            cx, cy = camera.principal_point
            K[0, 0] = f
            K[1, 1] = f
            K[0, 2] = cx
            K[1, 2] = cy
        elif camera.model_name == 'PINHOLE':
            fx, fy = camera.focal_length_x, camera.focal_length_y
            cx, cy = camera.principal_point
            K[0, 0] = fx
            K[1, 1] = fy
            K[0, 2] = cx
            K[1, 2] = cy
        return K

    def _generate_sparse_depth(self, image_id, keypoints):
        """
        COLMAPの3Dポイントからスパース深度を生成

        処理フロー:
        1. 画像で観測された3Dポイントを取得
        2. カメラ座標系に変換
        3. 深度値（Z成分）を抽出
        4. キーポイントに深度をマッピング
        """
        image = self.reconstruction.images[image_id]
        camera = self.reconstruction.cameras[image.camera_id]

        # ワールド→カメラ座標変換行列
        T_world2cam = image.cam_from_world

        # キーポイント数
        num_kpts = len(keypoints)
        depths = np.zeros(num_kpts, dtype=np.float32)
        valid_mask = np.zeros(num_kpts, dtype=bool)

        # 各キーポイントに対して深度を計算
        for kpt_idx, point2D in enumerate(image.points2D):
            if point2D.point3D_id == -1:
                # 3Dポイントに対応していない
                continue

            # 3Dポイントの取得
            point3D_id = point2D.point3D_id
            if point3D_id not in self.reconstruction.points3D:
                continue

            point3D = self.reconstruction.points3D[point3D_id]
            p_world = point3D.xyz

            # カメラ座標系に変換
            p_cam = T_world2cam.transform(p_world)

            # 深度を抽出（Z成分）
            depth = p_cam[2]

            # 有効な深度値（正の値）の場合のみ保存
            if depth > 0:
                depths[kpt_idx] = depth
                valid_mask[kpt_idx] = True

        return {
            'depth': torch.from_numpy(depths).unsqueeze(1).float(),
            'valid': torch.from_numpy(valid_mask).unsqueeze(1),
        }

    def _compute_relative_pose(self, img0_id, img1_id):
        """相対ポーズの計算"""
        img0 = self.reconstruction.images[img0_id]
        img1 = self.reconstruction.images[img1_id]

        # ワールド座標系でのポーズ
        T0 = img0.cam_from_world.matrix()
        T1 = img1.cam_from_world.matrix()

        # 相対ポーズ: T_0to1 = T1 @ inv(T0)
        T_0to1 = T1 @ np.linalg.inv(T0)

        return torch.from_numpy(T_0to1).float()
```

---

## 学習パイプラインの構築

### 設定ファイルの作成

MINIMAプロジェクトの`train_orders/`ディレクトリに、COLMAP学習用の設定ファイルを作成します。

#### colmap_train_config.yaml

```yaml
MINIMA_COLMAP:
  dataset:
    name: colmap_custom
    data_root: ./data/your_dataset/
    modality: ['visible']  # 基本はRGBのみ
    min_covisible: 50      # 最小共視可能ポイント数
    image_size: [640, 640] # リサイズ後のサイズ

  train:
    method: lightglue      # または loftr, roma
    lr_scale: 0.1
    n_nodes: 1
    n_gpus_per_node: 4
    batch_size: 2
    max_epochs: 30
    save_top_k: 10

    # スパース深度設定
    use_sparse_depth: true
    depth_threshold: 5.0   # ピクセル単位の深度マッチング閾値

  weight:
    pre_trained: true
    pre_trained_path: './weights/superpoint_lightglue.pth'
    resume_from_checkpoint: false
    resume_path: null
```

### 訓練スクリプトの作成

#### train_orders/minima_colmap.sh

```bash
#!/bin/bash

# 設定ファイルのパス
CONFIG_PATH="train_orders/colmap_train_config.yaml"
SAVE_DIR="train_results/minima_colmap"

# yqで設定を読み込み
method=$(yq '.MINIMA_COLMAP.train.method' "$CONFIG_PATH")
lr_scale=$(yq '.MINIMA_COLMAP.train.lr_scale' "$CONFIG_PATH")
n_gpus=$(yq '.MINIMA_COLMAP.train.n_gpus_per_node' "$CONFIG_PATH")
batch_size=$(yq '.MINIMA_COLMAP.train.batch_size' "$CONFIG_PATH")
max_epochs=$(yq '.MINIMA_COLMAP.train.max_epochs' "$CONFIG_PATH")
data_root=$(yq '.MINIMA_COLMAP.dataset.data_root' "$CONFIG_PATH")

# 事前学習とチェックポイントの設定
pretrained=$(yq '.MINIMA_COLMAP.weight.pre_trained' "$CONFIG_PATH")
pretrained_path=$(yq '.MINIMA_COLMAP.weight.pre_trained_path' "$CONFIG_PATH")
resume=$(yq '.MINIMA_COLMAP.weight.resume_from_checkpoint' "$CONFIG_PATH")
resume_path=$(yq '.MINIMA_COLMAP.weight.resume_path' "$CONFIG_PATH")

# エラーチェック
if [[ "$pretrained" == "true" && "$resume" == "true" ]]; then
    echo "[Error] Cannot enable both 'pre_trained' and 'resume_from_checkpoint'."
    exit 1
fi

# 訓練実行
echo "Starting COLMAP-based training with ${method}..."
echo "Data root: ${data_root}"
echo "Save directory: ${SAVE_DIR}"

if [ "$method" == "lightglue" ]; then
    # LightGlue訓練
    python -m gluefactory.train sp+lg_colmap \
        --conf gluefactory/configs/superpoint+lightglue_colmap.yaml \
        --distributed \
        --no_eval_0 \
        --lr_scale=${lr_scale} \
        --experiment=minima_colmap_lightglue \
        --save_dir=${SAVE_DIR} \
        data.root=${data_root} \
        data.use_sparse_depth=true

elif [ "$method" == "loftr" ]; then
    # LoFTR訓練
    cd third_party/LoFTR_minima/
    python -u ./train.py \
        configs/data/colmap_trainval.py \
        configs/loftr/outdoor/loftr_ds_dense.py \
        --exp_name=minima_colmap_loftr \
        --gpus=${n_gpus} \
        --batch_size=${batch_size} \
        --max_epochs=${max_epochs} \
        --lr_scale=${lr_scale} \
        --save_dir=../../${SAVE_DIR}

elif [ "$method" == "roma" ]; then
    # RoMA訓練
    cd third_party/RoMa_minima/
    torchrun --nproc_per_node=${n_gpus} \
        train_roma_outdoor.py \
        --e_name minima_colmap_roma \
        --lr_scale=${lr_scale} \
        --save_dir=../../${SAVE_DIR} \
        --gpu_batch_size=${batch_size}
fi

echo "Training completed. Results saved to ${SAVE_DIR}"
```

---

## スパース深度の活用

### depth_matcherの実装

スパース深度を教師信号として使用するためのマッチャーを実装します。

```python
import torch
import torch.nn as nn

class DepthMatcher(nn.Module):
    """スパース深度を使用したGround Truthマッチャー"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.depth_threshold = config.get('depth_threshold', 5.0)

    def forward(self, data):
        """
        スパース深度からGround Truthの対応関係を生成

        Args:
            data: データセットから取得した辞書
                - keypoints0: [B, N, 2]
                - keypoints1: [B, M, 2]
                - depth_keypoints0: [B, N, 1]
                - valid_depth_keypoints0: [B, N, 1]
                - depth_keypoints1: [B, M, 1]
                - valid_depth_keypoints1: [B, M, 1]
                - T_0to1: [B, 4, 4] 相対ポーズ
                - K0, K1: [B, 3, 3] 内部パラメータ

        Returns:
            gt_assignment: [B, N, M+1] Ground Truthの対応行列
        """
        B = data['keypoints0'].shape[0]
        N = data['keypoints0'].shape[1]
        M = data['keypoints1'].shape[1]

        # デバイスの取得
        device = data['keypoints0'].device

        # Ground Truth対応行列の初期化（N x (M+1)）
        # 最後の列はunmatchedを表す
        gt_assignment = torch.zeros(B, N, M + 1, device=device)

        for b in range(B):
            # 有効な深度を持つキーポイントのみを処理
            valid0 = data['valid_depth_keypoints0'][b].squeeze()
            valid1 = data['valid_depth_keypoints1'][b].squeeze()

            if valid0.sum() == 0 or valid1.sum() == 0:
                # 有効な深度がない場合、全てunmatchedにする
                gt_assignment[b, :, -1] = 1.0
                continue

            # 3D点の再構成
            points3D_0 = self._backproject(
                data['keypoints0'][b],
                data['depth_keypoints0'][b],
                data['K0'][b],
                valid0
            )

            points3D_1 = self._backproject(
                data['keypoints1'][b],
                data['depth_keypoints1'][b],
                data['K1'][b],
                valid1
            )

            # 画像0の3D点を画像1のカメラ座標系に変換
            T_0to1 = data['T_0to1'][b]
            points3D_0_in_1 = self._transform_points(points3D_0, T_0to1)

            # 画像1の画像平面に投影
            projected_kpts = self._project(points3D_0_in_1, data['K1'][b])

            # 最近傍マッチング
            for i in range(N):
                if not valid0[i]:
                    gt_assignment[b, i, -1] = 1.0  # unmatched
                    continue

                # 投影された点と画像1のキーポイントの距離を計算
                distances = torch.norm(
                    projected_kpts[i:i+1] - data['keypoints1'][b],
                    dim=-1
                )

                # 最小距離とそのインデックス
                min_dist, min_idx = distances.min(dim=0)

                # 閾値以下かつ有効な深度を持つ場合のみマッチング
                if min_dist < self.depth_threshold and valid1[min_idx]:
                    gt_assignment[b, i, min_idx] = 1.0
                else:
                    gt_assignment[b, i, -1] = 1.0  # unmatched

        return {'gt_assignment': gt_assignment}

    def _backproject(self, keypoints, depths, K, valid_mask):
        """
        2D点と深度から3D点を復元

        Args:
            keypoints: [N, 2] 2Dキーポイント
            depths: [N, 1] 深度値
            K: [3, 3] 内部パラメータ行列
            valid_mask: [N] 有効性マスク

        Returns:
            points3D: [N, 3] 3D点（カメラ座標系）
        """
        N = keypoints.shape[0]
        device = keypoints.device

        # 正規化座標に変換
        K_inv = torch.inverse(K)
        homo_coords = torch.cat([keypoints, torch.ones(N, 1, device=device)], dim=1)
        normalized = (K_inv @ homo_coords.T).T  # [N, 3]

        # 深度をかけて3D座標を復元
        points3D = normalized * depths

        return points3D

    def _transform_points(self, points, T):
        """
        3D点を変換行列で変換

        Args:
            points: [N, 3] 3D点
            T: [4, 4] 変換行列

        Returns:
            transformed: [N, 3] 変換後の3D点
        """
        N = points.shape[0]
        device = points.device

        # 同次座標に変換
        homo = torch.cat([points, torch.ones(N, 1, device=device)], dim=1)

        # 変換を適用
        transformed_homo = (T @ homo.T).T

        # 3D座標に戻す
        transformed = transformed_homo[:, :3]

        return transformed

    def _project(self, points3D, K):
        """
        3D点を画像平面に投影

        Args:
            points3D: [N, 3] 3D点（カメラ座標系）
            K: [3, 3] 内部パラメータ行列

        Returns:
            projected: [N, 2] 投影された2D点
        """
        # 正規化座標
        normalized = points3D / points3D[:, 2:3]

        # 画像座標に変換
        homo = (K @ normalized.T).T
        projected = homo[:, :2]

        return projected
```

### 損失関数

```python
class AssignmentNLLLoss(nn.Module):
    """Assignment Negative Log-Likelihood Loss"""

    def __init__(self):
        super().__init__()

    def forward(self, pred_assignment, gt_assignment):
        """
        Args:
            pred_assignment: [B, N, M+1] 予測された対応確率（LightGlueの出力）
            gt_assignment: [B, N, M+1] Ground Truth対応（DepthMatcherの出力）

        Returns:
            loss: スカラー損失値
        """
        # Log-softmaxを適用
        log_pred = torch.log_softmax(pred_assignment, dim=-1)

        # Negative Log-Likelihood
        loss = -torch.sum(gt_assignment * log_pred) / gt_assignment.shape[0]

        return loss
```

---

## 実装例とベストプラクティス

### 完全な学習スクリプト例

```python
import torch
from torch.utils.data import DataLoader
import argparse
from pathlib import Path

from datasets.colmap_dataset import COLMAPDataset
from models.depth_matcher import DepthMatcher
from models.loss import AssignmentNLLLoss

def train_epoch(model, dataloader, depth_matcher, criterion, optimizer, device):
    """1エポックの訓練"""
    model.train()
    total_loss = 0.0

    for batch_idx, data in enumerate(dataloader):
        # データをデバイスに転送
        data = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in data.items()}

        # Ground Truthの生成
        with torch.no_grad():
            gt_data = depth_matcher(data)

        # モデルの予測
        pred = model(data)

        # 損失計算
        loss = criterion(pred['assignment'], gt_data['gt_assignment'])

        # バックプロパゲーション
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    # デバイス設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # データセット設定
    config = {
        'min_covisible': 50,
        'image_size': (640, 640),
        'depth_threshold': 5.0,
    }

    train_dataset = COLMAPDataset(args.data_root, split='train', config=config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    # モデル設定
    # ここではLightGlueを使用する例
    from models.lightglue import LightGlue
    model = LightGlue(pretrained=True).to(device)

    # Ground Truthマッチャー
    depth_matcher = DepthMatcher(config).to(device)

    # 損失関数とオプティマイザ
    criterion = AssignmentNLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 訓練ループ
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        avg_loss = train_epoch(
            model, train_loader, depth_matcher, criterion, optimizer, device
        )
        print(f"Average Loss: {avg_loss:.4f}")

        # チェックポイント保存
        if (epoch + 1) % 5 == 0:
            save_path = Path('checkpoints') / f'colmap_epoch_{epoch+1}.pth'
            save_path.parent.mkdir(exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, save_path)
            print(f"Checkpoint saved to {save_path}")

if __name__ == '__main__':
    main()
```

### ベストプラクティス

#### 1. データの前処理

- **画像サイズの統一**: 訓練前に適切なサイズにリサイズ
- **正規化**: ピクセル値を0-1範囲に正規化
- **データ拡張**: 回転、スケーリング、色調変更などを適用（オプション）

#### 2. ハイパーパラメータの調整

- **学習率**: 0.0001から開始し、学習曲線を見て調整
- **バッチサイズ**: GPUメモリに応じて2-8程度
- **深度閾値**: 5ピクセル程度から開始

#### 3. 学習の監視

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/colmap_training')

# 訓練ループ内
writer.add_scalar('Loss/train', avg_loss, epoch)
writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)

# 可視化例
if batch_idx % 100 == 0:
    # マッチング結果の可視化
    visualize_matches(data, pred, writer, epoch * len(dataloader) + batch_idx)
```

#### 4. エラーハンドリング

```python
try:
    reconstruction = pycolmap.Reconstruction(sparse_path)
except RuntimeError as e:
    print(f"Failed to load COLMAP reconstruction: {e}")
    print("Please ensure the sparse reconstruction is complete.")
    sys.exit(1)
```

#### 5. パフォーマンス最適化

- **Mixed Precision Training**: より大きなバッチサイズを使用可能
  ```python
  from torch.cuda.amp import autocast, GradScaler

  scaler = GradScaler()

  with autocast():
      pred = model(data)
      loss = criterion(pred['assignment'], gt_data['gt_assignment'])

  scaler.scale(loss).backward()
  scaler.step(optimizer)
  scaler.update()
  ```

- **データローダーの最適化**:
  ```python
  train_loader = DataLoader(
      train_dataset,
      batch_size=args.batch_size,
      shuffle=True,
      num_workers=4,           # 並列データ読み込み
      pin_memory=True,         # GPU転送の高速化
      prefetch_factor=2,       # プリフェッチバッファ
  )
  ```

---

## トラブルシューティング

### よくある問題と解決方法

#### 1. マッチ可能点数が少ない

**問題**: `num_matchable`が依然として低い（<5）

**解決方法**:
- `min_covisible`パラメータを下げる（50 → 30）
- `depth_threshold`を大きくする（5 → 10ピクセル）
- より多くの画像ペアを生成する

#### 2. メモリ不足エラー

**問題**: CUDA Out of Memory

**解決方法**:
- バッチサイズを減らす
- 画像サイズを小さくする（640 → 480）
- Mixed Precision Trainingを使用
- Gradient Accumulationを使用

```python
# Gradient Accumulation例
accumulation_steps = 4
for batch_idx, data in enumerate(dataloader):
    loss = compute_loss(data)
    loss = loss / accumulation_steps
    loss.backward()

    if (batch_idx + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

#### 3. COLMAPデータの読み込みエラー

**問題**: `pycolmap`がデータを読み込めない

**解決方法**:
- COLMAPのバージョンを確認（3.8以上推奨）
- バイナリ形式（.bin）が正しく生成されているか確認
- テキスト形式からバイナリ形式に変換
  ```bash
  colmap model_converter \
      --input_path data/your_dataset \
      --output_path data/your_dataset/sparse/0 \
      --output_type BIN
  ```

#### 4. 学習が収束しない

**問題**: 損失が減少しない

**解決方法**:
- 学習率を下げる（1e-4 → 1e-5）
- 事前学習済みモデルを使用
- データセットのサイズを増やす
- Depth Matcherのパラメータを調整

---

## まとめ

このガイドでは、MINIMAプロジェクトでCOLMAPデータを使用した学習を実装する方法を詳細に説明しました。

**主要なポイント**:

1. **COLMAPデータ形式の理解** - cameras, images, points3Dの構造
2. **カスタムデータローダの実装** - PyTorchのDatasetクラスを継承
3. **スパース深度の生成** - 3Dポイントから深度値を抽出
4. **Depth Matcherの実装** - Ground Truth教師信号の生成
5. **学習パイプラインの構築** - 完全な訓練スクリプト

**次のステップ**:

1. 独自のCOLMAPデータセットを準備
2. データローダをカスタマイズ
3. 小規模な実験で動作確認（epochs=1）
4. フルスケールで訓練実行
5. 結果の評価と可視化

このガイドを参考に、高品質な画像マッチングモデルの学習を成功させてください。
