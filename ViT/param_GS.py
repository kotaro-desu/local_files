import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms
import timm # Using timm for ViT models
import numpy as np
from sklearn.model_selection import train_test_split, ParameterGrid
from PIL import Image
import glob
import matplotlib.pyplot as plt
import csv
import seaborn as sns
import os
from sklearn import utils
import gc
from collections import Counter
import copy
import psutil
import sys
import random
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR


# --- Configuration for Paths ---
BASE_DATA_DIR = "/home/user/yano/workspace/ViT/plit"
BASE_OUTPUT_DIR = "/home/user/yano/workspace/ViT/param"
# --- End Configuration for Paths ---


def print_flush(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()
    sys.stderr.flush()

print_flush("[INIT] Script starting...")
print_flush(f"[INIT] Base Data Directory: {os.path.abspath(BASE_DATA_DIR)}")
print_flush(f"[INIT] Base Output Directory: {os.path.abspath(BASE_OUTPUT_DIR)}")
print_flush("[INIT] Importing libraries completed")
print_flush("[INIT] Python version:", sys.version)
print_flush("[INIT] PyTorch version:", torch.__version__)
print_flush(f"[INIT] timm version: {timm.__version__}")

# --- Dataset Classes (Adapted from classification version) ---
class ImprovedOnlineAugmentedDataset(Dataset):
    def __init__(self, X, y, augmentation_factor=1, apply_augmentation=True):
        self.X = X
        self.y = y.astype(np.float32)  # 回帰用にfloat32に変換
        self.augmentation_factor = augmentation_factor
        self.apply_augmentation = apply_augmentation
        self.augment_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.RandomRotation(15),
            transforms.RandomAffine(0, translate=(0.05, 0.05)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.basic_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self):
        if len(self.X) == 0: return 0
        return len(self.X) * self.augmentation_factor

    def __getitem__(self, idx):
        if len(self.X) == 0: raise IndexError("Dataset is empty.")
        original_idx = idx % len(self.X)
        img, target = self.X[original_idx], self.y[original_idx]
        if img.dtype == np.float32 or img.dtype == np.float64: img = (img * 255).astype(np.uint8)
        
        if self.apply_augmentation:
            img_tensor = self.augment_transform(img) if self.augmentation_factor == 1 or idx >= len(self.X) else self.basic_transform(img)
        else:
            img_tensor = self.basic_transform(img)
        return img_tensor, torch.tensor(float(target), dtype=torch.float32)

class EffectiveBalancedDataset(Dataset):
    """回帰用の効果的バランス調整データセット"""
    def __init__(self, X, y, augmentation_factor_str="min_1x"):
        self.X, self.y = X, y.astype(np.float32)
        
        if not X.shape[0] == 0:
            self._create_effective_sampling_plan(augmentation_factor_str)
            self.final_sample_count = len(self.sampling_plan)
            print_flush(f"[DATASET - Effective] Strategy: {augmentation_factor_str}, Total samples: {len(self.sampling_plan)}")
        else:
            print_flush(f"[DATASET - Effective] Error: No data.")
            self.sampling_plan = []
        
        self._define_transforms()
    
    def _create_effective_sampling_plan(self, augmentation_factor_str):
        self.sampling_plan = []
        
        # 回帰用の簡単なサンプリング戦略
        aug_multiple = 1
        if augmentation_factor_str.startswith("min_") and augmentation_factor_str.endswith("x"):
            try: aug_multiple = int(augmentation_factor_str.split('_')[1][:-1])
            except: pass
        
        # 全てのサンプルを基本的に含める
        for i in range(len(self.X)):
            self.sampling_plan.append((i, self.y[i], True))
        
        # 追加のサンプリング（augmentation_factor-1倍分）
        if aug_multiple > 1:
            additional_count = len(self.X) * (aug_multiple - 1)
            additional_indices = np.random.choice(len(self.X), size=additional_count, replace=True)
            for idx in additional_indices:
                self.sampling_plan.append((idx, self.y[idx], True))
        
        if self.sampling_plan: np.random.shuffle(self.sampling_plan)

    def _define_transforms(self):
        self.augment_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.RandomRotation(15),
            transforms.RandomAffine(0, translate=(0.05, 0.05)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.basic_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self): return len(self.sampling_plan)
    
    def __getitem__(self, idx):
        if not self.sampling_plan: raise IndexError("Sampling plan is empty.")
        original_idx, target_val, _ = self.sampling_plan[idx]
        img = self.X[original_idx]
        if img.dtype == np.float32 or img.dtype == np.float64: img = (img * 255).astype(np.uint8)
        return self.augment_transform(img), torch.tensor(float(target_val), dtype=torch.float32)

def create_effective_balanced_dataloader(X, y, augmentation_factor_str, batch_size, shuffle_dataset=True, num_workers=2):
    if X.shape[0] == 0: print_flush(f"[LOADER] Input X empty."); return None
    dataset = EffectiveBalancedDataset(X, y, augmentation_factor_str=augmentation_factor_str)
    if len(dataset) == 0: print_flush(f"[LOADER] Dataset empty after init."); return None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=True)

def create_validation_dataloader(X, y, batch_size, num_workers=2):
    if X.shape[0] == 0: return None
    dataset = ImprovedOnlineAugmentedDataset(X, y, augmentation_factor=1, apply_augmentation=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=True)

# --- Model Classes (Adapted from classification version for regression) ---
class OptimalMLPHead(nn.Module):
    """回帰用の最適化されたMLPヘッド"""
    def __init__(self, in_features, num_outputs=1, dropout_rate=0.5):
        super().__init__()
        hidden_features = in_features // 2
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.bn1 = nn.BatchNorm1d(hidden_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_features, num_outputs)
    
    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.bn1(self.fc1(x)))))

class ImprovedViT(nn.Module):
    """回帰用の改良されたViT"""
    def __init__(self, model_name='vit_base_patch16_224.augreg_in21k', num_outputs=1, 
                 dropout_rate=0.5, unfreeze_ratio=0.5, use_mlp_head=True):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=True, num_classes=0)
        num_features = self.vit.num_features
        print_flush(f"[MODEL] Loaded {model_name} with {num_features} features")
        
        self.vit.head = OptimalMLPHead(num_features, num_outputs, dropout_rate) if use_mlp_head else nn.Linear(num_features, num_outputs)
        head_type = "OptimalMLPHead" if use_mlp_head else "nn.Linear"
        print_flush(f"[MODEL] Using {head_type} head" + (f" with dropout {dropout_rate}" if use_mlp_head else ""))
        
        self._progressive_unfreeze(unfreeze_ratio)
            
    def _progressive_unfreeze(self, unfreeze_ratio):
        for param in self.vit.parameters(): param.requires_grad = False
        for param in self.vit.head.parameters(): param.requires_grad = True
        
        if hasattr(self.vit, 'blocks') and unfreeze_ratio > 0:
            total_blocks = len(self.vit.blocks)
            unfreeze_blocks = int(total_blocks * unfreeze_ratio)
            for i in range(total_blocks - unfreeze_blocks, total_blocks):
                if i < total_blocks: 
                    for param in self.vit.blocks[i].parameters(): param.requires_grad = True
            print_flush(f"[MODEL] Unfroze {unfreeze_blocks}/{total_blocks} encoder blocks (last {unfreeze_ratio*100:.0f}%)")
        elif unfreeze_ratio == 0:
            print_flush(f"[MODEL] All encoder blocks frozen. Only head trainable.")
        else:
            print_flush(f"[MODEL] No 'blocks' or unfreeze_ratio<=0. Only head trainable.")
            
    def forward(self, x): return self.vit(x)

# --- Training and Evaluation Functions (Adapted from classification version) ---
def train_model_gs(model, train_loader, valid_loader, device, params, fold_idx, task_name, epochs=100):
    # パラメータからの学習率とその他の設定
    lr_vit = params['lr_vit']
    lr_head = params['lr_head']
    weight_decay = params['weight_decay']
    patience = params['patience']
    min_epochs = params['min_epochs']

    criterion = nn.MSELoss()  # 回帰用の損失関数
    
    vit_params, head_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'head' in name: head_params.append(param)
            else: vit_params.append(param)
    
    param_groups = []
    if vit_params: param_groups.append({'params': vit_params, 'lr': lr_vit})
    if head_params: param_groups.append({'params': head_params, 'lr': lr_head})
    
    if not param_groups:
        print_flush("[ERROR] No parameters to optimize.")
        return model, {}

    optimizer = optim.AdamW(param_groups, weight_decay=weight_decay)
    
    warmup_epochs = 5
    main_scheduler_epochs = max(1, epochs - warmup_epochs)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    main_scheduler = CosineAnnealingLR(optimizer, T_max=main_scheduler_epochs, eta_min=1e-7)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs])
    
    best_val_loss = float('inf'); epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_mse': [], 'val_mse': [], 
               'train_mae': [], 'val_mae': [], 'train_rmse': [], 'val_rmse': []}
    best_model_state = copy.deepcopy(model.state_dict())

    output_scenario_dir = os.path.join(BASE_OUTPUT_DIR, task_name, params['scenario_name_gs'])
    os.makedirs(output_scenario_dir, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss, total = 0.0, 0
        all_targets_train, all_preds_train = [], []
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device).float()
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            
            # バッチサイズが1の場合の次元調整
            if outputs.dim() == 0: outputs = outputs.unsqueeze(0)
            if targets.dim() == 0: targets = targets.unsqueeze(0)
            
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 勾配クリッピング
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            total += targets.size(0)
            all_targets_train.extend(targets.cpu().numpy())
            all_preds_train.extend(outputs.detach().cpu().numpy())
        
        train_loss = running_loss / total if total > 0 else 0
        train_targets = np.array(all_targets_train)
        train_preds = np.array(all_preds_train)
        train_mse = np.mean((train_preds - train_targets) ** 2)
        train_mae = np.mean(np.abs(train_preds - train_targets))
        train_rmse = np.sqrt(train_mse)
        
        model.eval()
        running_loss_val, total_val = 0.0, 0
        all_targets_val, all_preds_val = [], []
        
        if valid_loader:
            with torch.no_grad():
                for inputs, targets in valid_loader:
                    inputs, targets = inputs.to(device), targets.to(device).float()
                    outputs = model(inputs).squeeze()
                    
                    if outputs.dim() == 0: outputs = outputs.unsqueeze(0)
                    if targets.dim() == 0: targets = targets.unsqueeze(0)
                    
                    loss_v = criterion(outputs, targets)
                    running_loss_val += loss_v.item() * inputs.size(0)
                    total_val += targets.size(0)
                    all_targets_val.extend(targets.cpu().numpy())
                    all_preds_val.extend(outputs.cpu().numpy())
            
            val_loss = running_loss_val / total_val if total_val > 0 else float('inf')
            val_targets = np.array(all_targets_val)
            val_preds = np.array(all_preds_val)
            val_mse = np.mean((val_preds - val_targets) ** 2)
            val_mae = np.mean(np.abs(val_preds - val_targets))
            val_rmse = np.sqrt(val_mse)
        else:
            val_loss, val_mse, val_mae, val_rmse = float('inf'), 0, 0, 0

        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
        history['train_mse'].append(train_mse); history['val_mse'].append(val_mse)
        history['train_mae'].append(train_mae); history['val_mae'].append(val_mae)
        history['train_rmse'].append(train_rmse); history['val_rmse'].append(val_rmse)
        
        lr_info = [f"G{i}:{pg['lr']:.1e}" for i, pg in enumerate(optimizer.param_groups)]
        print_flush(f"  Epoch {epoch+1}/{epochs} -> Tr L:{train_loss:.3f} MSE:{train_mse:.3f} MAE:{train_mae:.3f} RMSE:{train_rmse:.3f} | Val L:{val_loss:.3f} MSE:{val_mse:.3f} MAE:{val_mae:.3f} RMSE:{val_rmse:.3f} | LR: {' '.join(lr_info)}")
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss; epochs_no_improve = 0
            best_model_state = copy.deepcopy(model.state_dict())
        elif epoch >= min_epochs:
            epochs_no_improve += 1
            if epochs_no_improve >= patience: print_flush(f"  Early stopping at epoch {epoch+1}"); break
    
    model.load_state_dict(best_model_state)
    plot_learning_curves_gs(history, params, fold_idx, task_name, output_scenario_dir)
    return model

def evaluate_model_gs(model, test_loader, device, params, fold_idx, task_name, output_scenario_dir):
    criterion = nn.MSELoss()
    model.eval()
    running_loss, total = 0.0, 0
    all_targets_test, all_preds_test = [], []
    
    if test_loader is None or len(test_loader.dataset) == 0: 
        return float('nan'), float('nan'), float('nan'), float('nan')
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device).float()
            outputs = model(inputs).squeeze()
            
            if outputs.dim() == 0: outputs = outputs.unsqueeze(0)
            if targets.dim() == 0: targets = targets.unsqueeze(0)
            
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            total += targets.size(0)
            all_targets_test.extend(targets.cpu().numpy())
            all_preds_test.extend(outputs.cpu().numpy())
    
    if total == 0: return float('nan'), float('nan'), float('nan'), float('nan')
    
    test_loss = running_loss / total
    test_targets = np.array(all_targets_test)
    test_preds = np.array(all_preds_test)
    test_mse = np.mean((test_preds - test_targets) ** 2)
    test_mae = np.mean(np.abs(test_preds - test_targets))
    test_rmse = np.sqrt(test_mse)
    
    print_flush(f"  [EVAL Fold {fold_idx}] Test L:{test_loss:.3f}, MSE:{test_mse:.3f}, MAE:{test_mae:.3f}, RMSE:{test_rmse:.3f}")
    plot_regression_results_gs(all_targets_test, all_preds_test, params, fold_idx, task_name, output_scenario_dir)
    return test_loss, test_mse, test_mae, test_rmse

def plot_learning_curves_gs(history, params, fold_idx, task_name, output_dir):
    plt.figure(figsize=(12, 8))
    plt.suptitle(f"Learning Curves - Fold {fold_idx} - Task {task_name}\nParams: BS={params['batch_size']}, WD={params['weight_decay']}, Aug={params['augmentation_count']}", fontsize=10)
    
    metrics = [('Loss', 'loss'), ('MSE', 'mse'), ('MAE', 'mae'), ('RMSE', 'rmse')]
    for i, (title, key) in enumerate(metrics):
        plt.subplot(2, 2, i+1)
        plt.plot(history[f'train_{key}'], label=f'Train {title}')
        plt.plot(history[f'val_{key}'], label=f'Val {title}')
        plt.title(title); plt.xlabel('Epoch'); plt.ylabel(title); plt.legend(); plt.grid(True)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    lc_path = os.path.join(output_dir, f"learning_curves_fold{fold_idx}.png")
    plt.savefig(lc_path); plt.close()
    print_flush(f"  [PLOT] Saved learning curves to {lc_path}")

def plot_regression_results_gs(y_true, y_pred, params, fold_idx, task_name, output_dir):
    if not y_true or not y_pred: print_flush(f"  [PLOT-REG Fold {fold_idx}] Empty true/pred. Skip plot."); return
    
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', lw=2)
    plt.xlabel('True Values'); plt.ylabel('Predicted Values')
    plt.title(f'Regression Results - Fold {fold_idx} - Task {task_name}\nBS={params["batch_size"]}, WD={params["weight_decay"]}, Aug={params["augmentation_count"]}', fontsize=9)
    plt.grid(True, alpha=0.3); plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)  # ディレクトリが存在しない場合は作成
    reg_path = os.path.join(output_dir, f"regression_plot_fold{fold_idx}.png")
    plt.savefig(reg_path); plt.close()
    print_flush(f"  [PLOT] Saved regression plot to {reg_path}")

def comprehensive_cleanup():
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()

# --- Main Grid Search Logic ---
print_flush(f"[INIT] Defining parameter grid for Grid Search...")

# Classification版から適応したパラメータグリッド
param_grid_config = {
    "batch_size": [16],
    "augmentation_count": ["min_1x"],
    "weight_decay": [0.01, 0.05, 0.1],
    # --- 固定パラメータ (classification版から最適値を使用) ---
    "unfreeze_ratio": [0.5],
    "use_mlp_head": [True],
    "dropout_rate": [0.1, 0.3, 0.5],
    "lr_vit": [3e-6, 5e-6, 8e-6],
    "lr_head": [5e-5, 1e-4, 2e-4],
    "model_name": ["vit_base_patch16_224.augreg_in21k"],
    "optimizer": ["adamw"],
    "min_epochs": [20, 30],
    "patience": [5],
}

grid = ParameterGrid(param_grid_config)
param_list_gs = list(grid)

# 各パラメータセットに一意のシナリオ名を付与
for i, params_gs in enumerate(param_list_gs):
    params_gs['scenario_name_gs'] = f"gs_bs{params_gs['batch_size']}_aug{params_gs['augmentation_count']}_wd{params_gs['weight_decay']}"

print_flush(f"[INIT] Parameter grid defined: {len(param_list_gs)} combinations for Grid Search")

# 多レベル回帰用のタスク設定
task_configs = {
    "wni": {
        "levels": [
            {"name": "level_1", "target_range": (1, 2), "class_idx": 0, "rainfall_idx": 6, "description": "0.1-1mm", "use_class_filter": True},
            {"name": "level_2", "target_range": (2, 3), "class_idx": 0, "rainfall_idx": 6, "description": "1-2mm", "use_class_filter": True},
            {"name": "level_3", "target_range": (3, 4), "class_idx": 0, "rainfall_idx": 6, "description": "2-4mm", "use_class_filter": True},
            {"name": "level_4", "target_range": (4, 5), "class_idx": 0, "rainfall_idx": 6, "description": "4-8mm", "use_class_filter": True},
            {"name": "level_5", "target_range": (5, 6), "class_idx": 0, "rainfall_idx": 6, "description": "8mm+", "use_class_filter": True}
        ]
    }
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print_flush(f"[INIT] Using device: {device}")

# --- Main Loop ---
for task_name, config in task_configs.items():
    print_flush(f"\n{'='*80}\n[TASK] Starting task: {task_name.upper()}\n{'='*80}")
    
    levels = config["levels"]
    
    # 各レベルごとに回帰モデルを学習
    for level_info in levels:
        level_name = level_info["name"]
        target_range = level_info["target_range"]
        class_column_index = level_info.get("class_idx")  # nwsの場合はNone
        rainfall_column_index = level_info["rainfall_idx"]
        level_description = level_info["description"]
        use_class_filter = level_info.get("use_class_filter", True)
        
        current_task_name = f"{task_name}_{level_name}"
        print_flush(f"\n[LEVEL] Starting level: {current_task_name} ({level_description})")
        
        level_overall_best_mse = float('inf')
        level_overall_best_params = None
        
        results_summary_path = os.path.join(BASE_OUTPUT_DIR, task_name, f"{current_task_name}_grid_search_summary.csv")
        os.makedirs(os.path.dirname(results_summary_path), exist_ok=True)

        with open(results_summary_path, 'w', newline='') as summary_file:
            csv_writer = csv.writer(summary_file)
            header = ["scenario_name_gs", "batch_size", "augmentation_count", "weight_decay", 
                      "avg_fold_loss", "avg_fold_mse", "avg_fold_mae", "avg_fold_rmse"]
            csv_writer.writerow(header)

            for params_idx, current_params_gs in enumerate(param_list_gs):
                print_flush(f"\n[GRID - Level '{current_task_name}'] Param Set {params_idx+1}/{len(param_list_gs)}: {current_params_gs['scenario_name_gs']}")
                
                fold_losses, fold_mses, fold_maes, fold_rmses = [], [], [], []

                for fold_run_number in range(1, 2):  # Fold 1のみで実行
                    print_flush(f"  [Fold {fold_run_number}] Executing...")
                    
                    # データ読み込みと前処理
                    try:
                        X_train_orig = np.load(os.path.join(BASE_DATA_DIR, f"data{fold_run_number}_X_train.npy"))
                        y_train_orig = np.load(os.path.join(BASE_DATA_DIR, f"data{fold_run_number}_y_train.npy"))
                        X_test_orig = np.load(os.path.join(BASE_DATA_DIR, f"data{fold_run_number}_X_test.npy"))
                        y_test_orig = np.load(os.path.join(BASE_DATA_DIR, f"data{fold_run_number}_y_test.npy"))
                    except FileNotFoundError:
                        print_flush(f"    [ERROR] Data missing for Fold {fold_run_number}. Skipping fold."); continue
                    
                    # レベル別データフィルタリング
                    print_flush(f"    [FILTER DEBUG] Processing {len(X_train_orig)} train samples for {level_description}")
                    print_flush(f"    [FILTER DEBUG] Target range: {target_range}, Use class filter: {use_class_filter}")
                    
                    img_train_filt, rainfall_train_filt = [], []
                    all_rainfall_values = []  # デバッグ用
                    
                    for img, lbl_row in zip(X_train_orig, y_train_orig):
                        rainfall_value = float(lbl_row[rainfall_column_index])
                        all_rainfall_values.append(rainfall_value)
                        
                        if use_class_filter:
                            # jaxaとnoaaの場合：クラス列でフィルタリング
                            class_val = int(lbl_row[class_column_index])
                            if target_range[0] <= class_val < target_range[1]:
                                img_train_filt.append(img)
                                rainfall_train_filt.append(rainfall_value)
                        else:
                            # nwsの場合：直接降水量でフィルタリング
                            if rainfall_value > 0 and target_range[0] <= rainfall_value < target_range[1]:
                                img_train_filt.append(img)
                                rainfall_train_filt.append(rainfall_value)
                    
                    # デバッグ情報出力
                    all_rainfall_values = np.array(all_rainfall_values)
                    positive_values = all_rainfall_values[all_rainfall_values > 0]
                    print_flush(f"    [FILTER DEBUG] Total samples: {len(all_rainfall_values)}, Positive rainfall: {len(positive_values)}")
                    if len(positive_values) > 0:
                        print_flush(f"    [FILTER DEBUG] Rainfall range: [{np.min(positive_values):.3f}, {np.max(positive_values):.3f}]")
                        in_range_count = np.sum((positive_values >= target_range[0]) & (positive_values < target_range[1]))
                        print_flush(f"    [FILTER DEBUG] Samples in target range {target_range}: {in_range_count}")
                    print_flush(f"    [FILTER DEBUG] Filtered train samples: {len(rainfall_train_filt)}")
                    
                    img_test_filt, rainfall_test_filt = [], []
                    for img, lbl_row in zip(X_test_orig, y_test_orig):
                        rainfall_value = float(lbl_row[rainfall_column_index])
                        
                        if use_class_filter:
                            # jaxaとnoaaの場合：クラス列でフィルタリング
                            class_val = int(lbl_row[class_column_index])
                            if target_range[0] <= class_val < target_range[1]:
                                img_test_filt.append(img)
                                rainfall_test_filt.append(rainfall_value)
                        else:
                            # nwsの場合：直接降水量でフィルタリング
                            if rainfall_value > 0 and target_range[0] <= rainfall_value < target_range[1]:
                                img_test_filt.append(img)
                                rainfall_test_filt.append(rainfall_value)
                    
                    print_flush(f"    [FILTER DEBUG] Filtered test samples: {len(rainfall_test_filt)}")
                    
                    X_train_filt, y_train_filt = np.array(img_train_filt), np.array(rainfall_train_filt)
                    X_test_filt, y_test_filt = np.array(img_test_filt), np.array(rainfall_test_filt)

                    if X_train_filt.shape[0] == 0 or X_test_filt.shape[0] == 0:
                        print_flush(f"    [SKIP] Fold {fold_run_number} train or test data empty after filtering."); continue
                    
                    X_train_sp, X_valid_sp, y_train_sp, y_valid_sp = train_test_split(
                        X_train_filt, y_train_filt, test_size=0.125, shuffle=True, random_state=42
                    )
                    print_flush(f"    Data for Fold {fold_run_number}: Train={X_train_sp.shape}, Valid={X_valid_sp.shape}, Test={X_test_filt.shape}")
                    print_flush(f"    Level {level_name} filtering: use_class_filter={use_class_filter}, target_range={target_range}")
                    if len(rainfall_train_filt) > 0:
                        min_target = np.min(rainfall_train_filt)
                        max_target = np.max(rainfall_train_filt)
                        print_flush(f"    Train rainfall range: [{min_target:.3f}, {max_target:.3f}]")
                    if len(rainfall_test_filt) > 0:
                        min_test = np.min(rainfall_test_filt)
                        max_test = np.max(rainfall_test_filt)
                        print_flush(f"    Test rainfall range: [{min_test:.3f}, {max_test:.3f}]")

                    train_dl = create_effective_balanced_dataloader(X_train_sp, y_train_sp, current_params_gs["augmentation_count"], current_params_gs["batch_size"])
                    valid_dl = create_validation_dataloader(X_valid_sp, y_valid_sp, current_params_gs["batch_size"])
                    test_dl = create_validation_dataloader(X_test_filt, y_test_filt, current_params_gs["batch_size"])

                    if not train_dl or not valid_dl or not test_dl:
                        print_flush(f"    [SKIP] Fold {fold_run_number} dataloader creation failed."); comprehensive_cleanup(); continue
                    
                    model = ImprovedViT(
                        model_name=current_params_gs["model_name"], num_outputs=1,
                        dropout_rate=current_params_gs["dropout_rate"], unfreeze_ratio=current_params_gs["unfreeze_ratio"],
                        use_mlp_head=current_params_gs["use_mlp_head"]
                    ).to(device)
                    
                    model_trained = train_model_gs(model, train_dl, valid_dl, device, current_params_gs, 
                                                   fold_run_number, current_task_name, epochs=100)
                    
                    loss, mse, mae, rmse = evaluate_model_gs(model_trained, test_dl, device, current_params_gs, 
                                                            fold_run_number, current_task_name,
                                                            os.path.join(BASE_OUTPUT_DIR, task_name, current_params_gs['scenario_name_gs']))
                    
                    if not np.isnan(mse):
                        fold_losses.append(loss)
                        fold_mses.append(mse)
                        fold_maes.append(mae)
                        fold_rmses.append(rmse)
                    
                    del model, model_trained, train_dl, valid_dl, test_dl; comprehensive_cleanup()
                
                if fold_mses:  # 有効な結果がある場合
                    avg_loss = np.mean(fold_losses)
                    avg_mse = np.mean(fold_mses)
                    avg_mae = np.mean(fold_maes)
                    avg_rmse = np.mean(fold_rmses)
                    print_flush(f"  Param Set {current_params_gs['scenario_name_gs']} Avg Results -> L:{avg_loss:.4f}, MSE:{avg_mse:.4f}, MAE:{avg_mae:.4f}, RMSE:{avg_rmse:.4f}")
                    
                    row_data = [current_params_gs['scenario_name_gs'], current_params_gs['batch_size'], current_params_gs['augmentation_count'], current_params_gs['weight_decay'],
                                f"{avg_loss:.4f}", f"{avg_mse:.4f}", f"{avg_mae:.4f}", f"{avg_rmse:.4f}"]
                    csv_writer.writerow(row_data)
                    
                    if avg_mse < level_overall_best_mse:
                        level_overall_best_mse = avg_mse
                        level_overall_best_params = current_params_gs
                        print_flush(f"    >> New best params for level '{current_task_name}' (MSE): {level_overall_best_params['scenario_name_gs']} with Avg MSE: {level_overall_best_mse:.4f}")
                else:
                    print_flush(f"  Param Set {current_params_gs['scenario_name_gs']}: No valid fold results. Writing N/A.")
                    csv_writer.writerow([current_params_gs['scenario_name_gs'], current_params_gs['batch_size'], current_params_gs['augmentation_count'], current_params_gs['weight_decay'], "N/A", "N/A", "N/A", "N/A"])
                summary_file.flush()
                comprehensive_cleanup()

            csv_writer.writerow([])
            csv_writer.writerow(["Level Best Parameters (based on MSE)", str(level_overall_best_params['scenario_name_gs'] if level_overall_best_params else "N/A")])
            csv_writer.writerow(["Level Best MSE", f"{level_overall_best_mse:.4f}" if level_overall_best_params else "N/A"])

        print_flush(f"\n[LEVEL COMPLETE - '{current_task_name}'] Finished. Overall Best MSE: {level_overall_best_mse:.4f}")
        if level_overall_best_params: print_flush(f"[LEVEL COMPLETE - '{current_task_name}'] Overall Best Parameters: {level_overall_best_params['scenario_name_gs']}")
        else: print_flush(f"[LEVEL COMPLETE - '{current_task_name}'] No best parameters found.")
        comprehensive_cleanup()

print_flush(f"\n{'='*80}\n[ALL TASKS COMPLETED] All multi-level regression tasks processed.\n{'='*80}")