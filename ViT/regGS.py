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
# ユーザーが環境に合わせて変更するベースパス
BASE_DATA_DIR = "/home/user/yano/workspace/ViT/plit"
BASE_OUTPUT_DIR = "/home/user/yano/workspace/ViT/regression"
# --- End Configuration for Paths ---


# 即座に出力されるprint関数（バッファリング対策）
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


class OnlineAugmentedDataset(Dataset):
    """オンライン拡張を行うデータセット（回帰用）"""
    def __init__(self, X, y, augmentation_factor=1, apply_augmentation=True):
        self.X = X
        self.y = y.astype(np.float32)  # 回帰用にfloat32に変換
        self.augmentation_factor = augmentation_factor
        self.apply_augmentation = apply_augmentation
        
        self.augment_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.RandomRotation(30),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.RandomAffine(0, scale=(0.8, 1.2)),
            transforms.RandomHorizontalFlip(p=0.5),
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
        img = self.X[original_idx]
        target = self.y[original_idx]
        if img.dtype == np.float32 or img.dtype == np.float64:
            img = (img * 255).astype(np.uint8)
        
        if self.apply_augmentation:
            if self.augmentation_factor == 1:
                img_tensor = self.augment_transform(img)
            elif idx >= len(self.X):
                img_tensor = self.augment_transform(img)
            else:
                img_tensor = self.basic_transform(img)
        else:
            img_tensor = self.basic_transform(img)
            
        target_tensor = torch.tensor(target, dtype=torch.float32)
        return img_tensor, target_tensor

class BalancedOnlineAugmentedDataset(Dataset):
    """バランス調整を行うオンライン拡張データセット（回帰用）"""
    def __init__(self, X, y, augmentation_factor_str="min_1x", apply_geometric_augment_to_all_in_plan=True):
        self.X = X
        self.y = y.astype(np.float32)  # 回帰用にfloat32に変換
        self.apply_geometric_augment_to_all_in_plan = apply_geometric_augment_to_all_in_plan
        
        # 回帰用のため、バランス調整は簡単にランダムサンプリングで行う
        self.augmentation_factor_str = augmentation_factor_str
        
        if not X.shape[0] == 0:
            if augmentation_factor_str == "min_1x":
                self.sampling_plan = [(i, self.y[i], apply_geometric_augment_to_all_in_plan) for i in range(len(X))]
            elif augmentation_factor_str == "min_3x":
                self.sampling_plan = []
                for i in range(len(X)):
                    self.sampling_plan.append((i, self.y[i], apply_geometric_augment_to_all_in_plan))
                # 追加で2倍分をランダムサンプリング
                additional_indices = np.random.choice(len(X), size=len(X)*2, replace=True)
                for idx in additional_indices:
                    self.sampling_plan.append((idx, self.y[idx], True))
            elif augmentation_factor_str == "min_5x":
                self.sampling_plan = []
                for i in range(len(X)):
                    self.sampling_plan.append((i, self.y[i], apply_geometric_augment_to_all_in_plan))
                # 追加で4倍分をランダムサンプリング
                additional_indices = np.random.choice(len(X), size=len(X)*4, replace=True)
                for idx in additional_indices:
                    self.sampling_plan.append((idx, self.y[idx], True))
            else:
                self.sampling_plan = [(i, self.y[i], apply_geometric_augment_to_all_in_plan) for i in range(len(X))]
        else:
            self.sampling_plan = []
        
        if self.sampling_plan:
            np.random.shuffle(self.sampling_plan)
        
        print_flush(f"[DATASET - Balanced] Strategy: {augmentation_factor_str}, Final Plan Total: {len(self.sampling_plan)}")
        
        self._define_transforms()

    def _define_transforms(self):
        self.augment_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.RandomRotation(30), transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.RandomAffine(0, scale=(0.8, 1.2)), transforms.RandomHorizontalFlip(p=0.5),
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.basic_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self): return len(self.sampling_plan)
    
    def __getitem__(self, idx):
        if not self.sampling_plan: raise IndexError("Sampling plan is empty.")
        original_idx, target_val, use_augment_transform_flag = self.sampling_plan[idx]
        if original_idx >= len(self.X):
            original_idx = original_idx % len(self.X)
        img = self.X[original_idx]
        if img.dtype == np.float32 or img.dtype == np.float64: img = (img * 255).astype(np.uint8)
        
        if use_augment_transform_flag: 
            img_tensor = self.augment_transform(img)
        else:
            img_tensor = self.basic_transform(img)
            
        target_tensor = torch.tensor(target_val, dtype=torch.float32)
        return img_tensor, target_tensor

def create_dataloader_with_balance(X, y, augmentation_factor_str, batch_size, shuffle_dataset=True, num_workers=2):
    if X.shape[0] == 0:
        print_flush(f"[LOADER - Balanced] Input X is empty for factor_str {augmentation_factor_str}, cannot create dataset.")
        return None
    apply_geometric_to_all = True 
    if augmentation_factor_str == "min_1x":
        print_flush(f"[LOADER - Balanced] 'min_1x' strategy: Applying geometric augmentations to all original samples.")
    
    dataset = BalancedOnlineAugmentedDataset(X, y, augmentation_factor_str=augmentation_factor_str, 
                                             apply_geometric_augment_to_all_in_plan=apply_geometric_to_all)
    if len(dataset) == 0:
        print_flush(f"[LOADER - Balanced] Dataset is empty after initialization for factor_str {augmentation_factor_str}. Cannot create DataLoader.")
        return None
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=num_workers,
                            pin_memory=True if torch.cuda.is_available() else False, drop_last=False)
    return dataloader

def create_online_dataloader(X, y, augmentation_setting_str, batch_size, shuffle_dataset=True, num_workers=2):
    apply_augmentation_flag = False; factor = 1
    if X.shape[0] == 0:
        print_flush(f"[LOADER - Online] Input X is empty for setting '{augmentation_setting_str}', cannot create dataset.")
        return None
    if augmentation_setting_str == "1x_no_aug": apply_augmentation_flag = False; factor = 1
    elif augmentation_setting_str == "1x_with_aug": apply_augmentation_flag = True; factor = 1 
    elif augmentation_setting_str == "2x_aug_new": apply_augmentation_flag = True; factor = 2
    else:
        print_flush(f"[LOADER - Online] Unknown augmentation_setting_str '{augmentation_setting_str}'. Defaulting to '1x_no_aug'.")
        apply_augmentation_flag = False; factor = 1
    dataset = OnlineAugmentedDataset(X, y, augmentation_factor=factor, apply_augmentation=apply_augmentation_flag)
    if len(dataset) == 0:
        print_flush(f"[LOADER - Online] Dataset is empty for setting {augmentation_setting_str}. Cannot create DataLoader.")
        return None
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=num_workers,
                            pin_memory=True if torch.cuda.is_available() else False, drop_last=False)
    return dataloader

# ★★★ MLPヘッドの定義 ★★★
class MLPHead(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class ViTAll(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224.augreg_in21k', num_classes=1, num_trainable_blocks=1, mlp_hidden_features=512, mlp_dropout_rate=0.1):
        super(ViTAll, self).__init__()
        # ヘッドなしで特徴抽出器としてロード
        self.vit = timm.create_model(model_name, pretrained=True, num_classes=0) 
        num_features = self.vit.num_features 
        print_flush(f"[MODEL ViTAll - {model_name}] Loaded with timm as feature extractor. Backbone output features: {num_features}")

        # カスタムMLPヘッドを接続
        self.vit.head = MLPHead(num_features, mlp_hidden_features, num_classes, mlp_dropout_rate)
        print_flush(f"[MODEL ViTAll - {model_name}] Attached custom MLP head: Linear({num_features}->{mlp_hidden_features})->GELU->Dropout({mlp_dropout_rate})->Linear({mlp_hidden_features}->{num_classes})")

        for param in self.vit.parameters(): param.requires_grad = False
        
        # 新しいMLPヘッド全体を訓練可能に
        for param in self.vit.head.parameters():
            param.requires_grad = True
        
        # エンコーダの最後のnum_trainable_blocksを訓練可能に
        if hasattr(self.vit, 'blocks') and (isinstance(self.vit.blocks, nn.ModuleList) or isinstance(self.vit.blocks, nn.Sequential)):
            total_blocks = len(self.vit.blocks)
            unfrozen_block_count = 0
            for i in range(num_trainable_blocks):
                block_idx_to_unfreeze = total_blocks - 1 - i
                if block_idx_to_unfreeze >= 0:
                    for param in self.vit.blocks[block_idx_to_unfreeze].parameters(): param.requires_grad = True
                    print_flush(f"[MODEL ViTAll - {model_name}] Unfroze encoder block: {block_idx_to_unfreeze}")
                    unfrozen_block_count += 1
                else: break 
            if unfrozen_block_count == 0 and num_trainable_blocks > 0:
                 print_flush(f"[MODEL ViTAll - {model_name}] WARNING: No encoder blocks were unfrozen (num_trainable_blocks={num_trainable_blocks}, total_blocks={total_blocks}).")
        else: print_flush(f"[MODEL ViTAll - {model_name}] WARNING: self.vit.blocks not found or not of expected type.")
            
    def forward(self, x): return self.vit(x)

class ViTTransfer(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224.augreg_in21k', num_classes=1, mlp_hidden_features=512, mlp_dropout_rate=0.1):
        super(ViTTransfer, self).__init__()
        self.vit = timm.create_model(model_name, pretrained=True, num_classes=0)
        num_features = self.vit.num_features
        
        self.vit.head = MLPHead(num_features, mlp_hidden_features, num_classes, mlp_dropout_rate)
        
        for name, param in self.vit.named_parameters():
            if not name.startswith('head.'): 
                param.requires_grad = False
            else:
                param.requires_grad = True 
            
    def forward(self, x): return self.vit(x)

def train_model(model, train_loader, valid_loader, criterion, optimizer, device, scheduler=None, epochs=100, patience=10, params=None, fold_idx=None, task_name=None):
    print_flush(f"[TRAIN - Fold {fold_idx}, Task {task_name}] Starting training - Epochs: {epochs}, Patience: {patience}")
    best_val_loss = float('inf'); epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_mse': [], 'val_mse': [], 'train_mae': [], 'val_mae': [], 'train_rmse': [], 'val_rmse': [], 'train_maxe': [], 'val_maxe': []}
    
    temp_model_dir = os.path.join(BASE_OUTPUT_DIR, "temp_models", task_name) 
    os.makedirs(temp_model_dir, exist_ok=True)
    param_str_for_filename = f"m_{params.get('model_name','N_A').replace('/','_')}_mode_{params.get('mode','N_A')}_aug_{params.get('augmentation_count','N_A')}_bs_{params.get('batch_size','N_A')}_lr_{params.get('learning_rate','N_A')}"
    best_model_wts_path = os.path.join(temp_model_dir, f"best_fold_{fold_idx}_{param_str_for_filename}.pt")

    MIN_EPOCHS_BEFORE_EARLY_STOPPING = 20

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0; total_train_samples = 0
        all_train_targets_epoch = []; all_train_preds_epoch = []
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device).float()
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            
            # バッチサイズが1の場合の次元調整
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
            if targets.dim() == 0:
                targets = targets.unsqueeze(0)
                
            loss = criterion(outputs, targets)
            loss.backward(); optimizer.step()
            running_train_loss += loss.item() * inputs.size(0); total_train_samples += targets.size(0)
            all_train_targets_epoch.extend(targets.cpu().numpy()); all_train_preds_epoch.extend(outputs.detach().cpu().numpy())
        
        epoch_train_loss = running_train_loss / total_train_samples if total_train_samples > 0 else 0
        train_targets = np.array(all_train_targets_epoch); train_preds = np.array(all_train_preds_epoch)
        train_mse = np.mean((train_preds - train_targets) ** 2)
        train_mae = np.mean(np.abs(train_preds - train_targets))
        train_rmse = np.sqrt(train_mse)
        train_maxe = np.max(np.abs(train_preds - train_targets)) if len(train_preds) > 0 else 0
        history['train_loss'].append(epoch_train_loss); history['train_mse'].append(train_mse)
        history['train_mae'].append(train_mae); history['train_rmse'].append(train_rmse); history['train_maxe'].append(train_maxe)
        
        model.eval()
        running_val_loss = 0.0; total_val_samples = 0
        all_val_targets_epoch = []; all_val_preds_epoch = []
        with torch.no_grad():
            for inputs, targets in valid_loader:
                inputs, targets = inputs.to(device), targets.to(device).float()
                outputs = model(inputs).squeeze()
                
                # バッチサイズが1の場合の次元調整
                if outputs.dim() == 0:
                    outputs = outputs.unsqueeze(0)
                if targets.dim() == 0:
                    targets = targets.unsqueeze(0)
                    
                loss_val = criterion(outputs, targets) 
                running_val_loss += loss_val.item() * inputs.size(0); total_val_samples += targets.size(0)
                all_val_targets_epoch.extend(targets.cpu().numpy()); all_val_preds_epoch.extend(outputs.cpu().numpy())
        
        epoch_val_loss = running_val_loss / total_val_samples if total_val_samples > 0 else 0
        val_targets = np.array(all_val_targets_epoch); val_preds = np.array(all_val_preds_epoch)
        val_mse = np.mean((val_preds - val_targets) ** 2)
        val_mae = np.mean(np.abs(val_preds - val_targets))
        val_rmse = np.sqrt(val_mse)
        val_maxe = np.max(np.abs(val_preds - val_targets)) if len(val_preds) > 0 else 0
        history['val_loss'].append(epoch_val_loss); history['val_mse'].append(val_mse)
        history['val_mae'].append(val_mae); history['val_rmse'].append(val_rmse); history['val_maxe'].append(val_maxe)
        
        print_flush(f"  Epoch {epoch+1}/{epochs} -> Tr L:{epoch_train_loss:.3f} MSE:{train_mse:.3f} MAE:{train_mae:.3f} RMSE:{train_rmse:.3f} MaxE:{train_maxe:.3f} | Val L:{epoch_val_loss:.3f} MSE:{val_mse:.3f} MAE:{val_mae:.3f} RMSE:{val_rmse:.3f} MaxE:{val_maxe:.3f} | LR: {optimizer.param_groups[0]['lr']:.1e}")
        
        if scheduler: 
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(epoch_val_loss) 
            else:
                scheduler.step() 

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss; epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_wts_path)
        elif epoch >= MIN_EPOCHS_BEFORE_EARLY_STOPPING:
            epochs_no_improve += 1
            if epochs_no_improve >= patience: print_flush(f"  Early stopping at epoch {epoch+1} (after {MIN_EPOCHS_BEFORE_EARLY_STOPPING} min epochs)"); break
    
    print_flush(f"[TRAIN - Fold {fold_idx}] Training finished. Loading best model (Val Loss: {best_val_loss:.4f}).")
    if os.path.exists(best_model_wts_path):
        try: model.load_state_dict(torch.load(best_model_wts_path, weights_only=True)); os.remove(best_model_wts_path)
        except Exception as e_load: print_flush(f"  ERROR loading best model: {e_load}.")
    else: print_flush(f"  WARNING: Best model file {best_model_wts_path} not found.")
    if params is not None and fold_idx is not None and task_name is not None: plot_learning_curves(history, params, fold_idx, task_name)
    return model

def _plot_single_metric_curve(train_metric_vals, val_metric_vals, metric_name_title, y_axis_label, metric_file_key, base_plot_dir_task, params, fold_idx, task_name):
    epochs_run = len(train_metric_vals)
    if epochs_run == 0: print_flush(f"[PLOT - {metric_file_key}] No data for Fold {fold_idx}, Task {task_name}."); return
    val_metric_vals_synced = val_metric_vals[:epochs_run]; epoch_range = range(1, epochs_run + 1)
    param_str = f"model_{params.get('model_name', 'N_A').replace('/','_')}_mode_{params.get('mode', 'N_A')}_bs_{params.get('batch_size', 'N_A')}_lr_{params.get('learning_rate', 'N_A')}_aug_{params.get('augmentation_count', 'N_A')}"
    
    plt.figure(figsize=(10, 6)); plt.plot(epoch_range, train_metric_vals, label=f'Training {y_axis_label}', marker='o', linestyle='-')
    plt.plot(epoch_range, val_metric_vals_synced, label=f'Validation {y_axis_label}', marker='x', linestyle='--')
    plt.title(f'{metric_name_title} - Fold {fold_idx}\n{task_name} - {param_str}', fontsize=10)
    plt.xlabel('Epoch'); plt.ylabel(y_axis_label); plt.legend(); plt.grid(True, linestyle='--', alpha=0.7); plt.tight_layout()
    
    save_dir_metric = os.path.join(base_plot_dir_task, metric_file_key) 
    os.makedirs(save_dir_metric, exist_ok=True)
    file_path = os.path.join(save_dir_metric, f"fold_{fold_idx}_{param_str}.png")
    try: plt.savefig(file_path, dpi=300, bbox_inches='tight')
    except Exception as e: print_flush(f"[PLOT - {metric_file_key}] ERROR saving plot to {file_path}: {e}")
    plt.close()

def plot_learning_curves(history, params, fold_idx, task_name): 
    base_plot_dir_for_task = os.path.join(BASE_OUTPUT_DIR,"learning_curves",task_name)
    print_flush(f"[PLOT] Generating learning curves for Fold {fold_idx}, Task {task_name} into {base_plot_dir_for_task}")
    _plot_single_metric_curve(history['train_loss'], history['val_loss'], 'Loss Curves', 'Loss', 'loss', base_plot_dir_for_task, params, fold_idx, task_name)
    _plot_single_metric_curve(history['train_mse'], history['val_mse'], 'MSE Curves', 'MSE', 'mse', base_plot_dir_for_task, params, fold_idx, task_name)
    _plot_single_metric_curve(history['train_mae'], history['val_mae'], 'MAE Curves', 'MAE', 'mae', base_plot_dir_for_task, params, fold_idx, task_name)
    _plot_single_metric_curve(history['train_rmse'], history['val_rmse'], 'RMSE Curves', 'RMSE', 'rmse', base_plot_dir_for_task, params, fold_idx, task_name)
    _plot_single_metric_curve(history['train_maxe'], history['val_maxe'], 'MaxE Curves', 'MaxE', 'maxe', base_plot_dir_for_task, params, fold_idx, task_name)

def evaluate_model(model, test_loader, criterion, device, params=None, fold_idx=None, task_name=None, class_names=None): 
    model.eval(); running_test_loss = 0.0; total_test_samples = 0
    all_predictions_list = []; all_targets_list = []
    if test_loader is None or len(test_loader.dataset) == 0: return float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device).float()
            outputs = model(inputs).squeeze()
            
            # バッチサイズが1の場合の次元調整
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
            if targets.dim() == 0:
                targets = targets.unsqueeze(0)
                
            loss = criterion(outputs, targets)
            running_test_loss += loss.item() * inputs.size(0); total_test_samples += targets.size(0)
            all_predictions_list.extend(outputs.cpu().numpy()); all_targets_list.extend(targets.cpu().numpy())
    if total_test_samples == 0: return float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
    avg_test_loss = running_test_loss / total_test_samples
    predictions = np.array(all_predictions_list); targets = np.array(all_targets_list)
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(mse)
    maxe = np.max(np.abs(predictions - targets)) if len(predictions) > 0 else 0
    print_flush(f"[EVAL - Fold {fold_idx}] Test Results - L: {avg_test_loss:.3f}, MSE: {mse:.3f}, MAE: {mae:.3f}, RMSE: {rmse:.3f}, MaxE: {maxe:.3f}")
    if params is not None and fold_idx is not None and task_name is not None: plot_regression_results(all_targets_list, all_predictions_list, params, fold_idx, task_name)
    return avg_test_loss, mse, mae, rmse, maxe

def plot_regression_results(y_true, y_pred, params, fold_idx, task_name): 
    if not y_true or not y_pred: print_flush(f"[PLOT-REG - Fold {fold_idx}] Empty y_true/y_pred for '{task_name}'. Skip regression plot."); return
    param_str = f"model_{params.get('model_name','N_A').replace('/','_')}_mode_{params.get('mode','N_A')}_bs_{params.get('batch_size','N_A')}_lr_{params.get('learning_rate','N_A')}_aug_{params.get('augmentation_count','N_A')}"
    
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', lw=2)
    plt.xlabel('True Values'); plt.ylabel('Predicted Values')
    plt.title(f'Regression Results - Fold {fold_idx}\n{task_name.upper()} - {param_str}', fontsize=9)
    plt.grid(True, alpha=0.3); plt.tight_layout()
    
    save_dir = os.path.join(BASE_OUTPUT_DIR, "regression_plots", task_name)
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"fold_{fold_idx}_{param_str}.png")
    try: plt.savefig(file_path, dpi=300, bbox_inches='tight')
    except Exception as e: print_flush(f"[PLOT-REG] ERROR saving regression plot to {file_path}: {e}")
    plt.close()

def print_memory_usage(): 
    gpu_memory_alloc, gpu_memory_cached = 0,0 
    if torch.cuda.is_available(): gpu_memory_alloc = torch.cuda.memory_allocated()/1024**3; gpu_memory_cached = torch.cuda.memory_reserved()/1024**3
    process = psutil.Process(os.getpid()); cpu_memory_rss = process.memory_info().rss/1024**3
    print_flush(f"CPU Mem(RSS):{cpu_memory_rss:.2f}GB | GPU Alloc:{gpu_memory_alloc:.2f}GB, Cached:{gpu_memory_cached:.2f}GB" if torch.cuda.is_available() else f"CPU Mem(RSS):{cpu_memory_rss:.2f}GB")

def comprehensive_cleanup(): 
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect() 

print_flush(f"[INIT] Defining parameter grid...")
param_grid = {
    "batch_size": [16, 32], 
    "learning_rate": [1e-5, 5e-5], 
    "optimizer": ["adamw"], 
    "mode": ["all", "transfer"], 
    "model_name": ["vit_base_patch16_224.augreg_in21k"], 
    "augmentation_count": ["min_1x", "min_3x", "min_5x"],
    "mlp_hidden_features": [512], 
    "mlp_dropout_rate": [0.3]  # ドロップアウト率を0.3に設定
}
print_flush(f"[INIT] Parameter grid defined: {len(list(ParameterGrid(param_grid)))} combinations")

# 多レベル回帰用のタスク設定（全タスク対応）
task_configs = {
    # ★★★★★★★★★★★★★★★★★★★★★★★★
    # ★★★ 修正箇所 1: nwsの設定を変更 ★★★
    # ★★★★★★★★★★★★★★★★★★★★★★★★
    "nws": {
        "levels": [
            # class_idxを削除し、実際の降水量範囲をrainfall_rangeとして定義
            {"name": "level_1", "rainfall_range": (0.1, 5.0), "rainfall_idx": 6, "description": "Level 1 (0.1-5mm)"},
            {"name": "level_2", "rainfall_range": (5.0, 10.0), "rainfall_idx": 6, "description": "Level 2 (5-10mm)"},
            {"name": "level_3", "rainfall_range": (10.0, float('inf')), "rainfall_idx": 6, "description": "Level 3 (10mm+)"}
        ]
    },
    "jma": {
        "levels": [
            {"name": "level_1", "target_range": (1, 2), "class_idx": 1, "rainfall_idx": 6, "description": "Level 1 (0.1-1mm)"},
            {"name": "level_2", "target_range": (2, 3), "class_idx": 1, "rainfall_idx": 6, "description": "Level 2 (1-5mm)"},
            {"name": "level_3", "target_range": (3, 4), "class_idx": 1, "rainfall_idx": 6, "description": "Level 3 (5-10mm)"},
            {"name": "level_4", "target_range": (4, 5), "class_idx": 1, "rainfall_idx": 6, "description": "Level 4 (10mm+)"}
        ]
    }
}
print_flush(f"[INIT] Task configurations loaded for {len(task_configs)} tasks.")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print_flush(f"[INIT] Using device: {device}")
if torch.cuda.is_available(): print_flush(f"[INIT] CUDA: {torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else 'N/A'}")

# --- Main Loop ---
for task_name, config in task_configs.items():
    print_flush(f"\n{'='*80}\n[TASK] Starting task: {task_name.upper()}\n{'='*80}")
    
    levels = config["levels"]
    
    # 各レベルごとに回帰モデルを学習
    for level_info in levels:
        level_name = level_info["name"]
        
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        # ★★★ 修正箇所 2: nwsとjmaで変数を取得する方法を分ける ★★★
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        if task_name == "nws":
            rainfall_column_index = level_info["rainfall_idx"]
        else: # jma and other tasks
            target_range = level_info["target_range"]
            class_column_index = level_info["class_idx"]
            rainfall_column_index = level_info["rainfall_idx"]
        
        level_description = level_info["description"]
        current_task_name = f"{task_name}_{level_name}"
        print_flush(f"\n[LEVEL] Starting level: {current_task_name} ({level_description})")
        
        base_data_for_current_level = {}
        # task_nameがnwsの場合、target_rangeは未定義なので、ログ出力を調整
        log_range = level_info.get("rainfall_range", level_info.get("target_range", "N/A"))
        print_flush(f"[DATA PREP - Level '{current_task_name}'] Preparing base data for range {log_range}...")
        
        for fold_iteration_num in range(1, 3):
            try:
                path_X_train_orig = os.path.join(BASE_DATA_DIR, f"data{fold_iteration_num}_X_train.npy")
                path_y_train_orig = os.path.join(BASE_DATA_DIR, f"data{fold_iteration_num}_y_train.npy")
                X_train_original_fold = np.load(path_X_train_orig)
                y_train_original_fold = np.load(path_y_train_orig)
            except FileNotFoundError:
                print_flush(f"    [ERROR] Train data missing Fold {fold_iteration_num} at {path_X_train_orig}. Skip.")
                base_data_for_current_level[fold_iteration_num] = None
                continue
            
            images_for_fold_train, targets_for_fold_train = [], []
            
            for image_sample, label_row_sample in zip(X_train_original_fold, y_train_original_fold):
                # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                # ★★★ 修正箇所 3: 訓練データのフィルタリングロジックを分岐 ★★★
                # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                if task_name == "nws":
                    # nwsの場合: 降水量の実測値で直接フィルタリング
                    rainfall_range = level_info["rainfall_range"]
                    rainfall_value = float(label_row_sample[rainfall_column_index])
                    if rainfall_range[0] <= rainfall_value < rainfall_range[1]:
                        images_for_fold_train.append(image_sample)
                        targets_for_fold_train.append(rainfall_value)
                else:
                    # nws以外 (jmaなど) の場合: 既存のロジック（クラスラベルでフィルタリング）
                    class_value = float(label_row_sample[class_column_index])
                    if target_range[0] <= class_value < target_range[1]:
                        rainfall_value = float(label_row_sample[rainfall_column_index])
                        images_for_fold_train.append(image_sample)
                        targets_for_fold_train.append(rainfall_value)

            X_fold_train_filtered = np.array(images_for_fold_train)
            y_fold_train_filtered = np.array(targets_for_fold_train)
            
            if len(targets_for_fold_train) > 0:
                min_target = np.min(targets_for_fold_train)
                max_target = np.max(targets_for_fold_train)
                print_flush(f"  Fold {fold_iteration_num} Level {level_name} Train Count: {len(targets_for_fold_train)}, Target Range: [{min_target:.2f}, {max_target:.2f}]")
            else:
                print_flush(f"  Fold {fold_iteration_num} Level {level_name} Train Count: {len(targets_for_fold_train)}, Target Range: [N/A, N/A]")

            if X_fold_train_filtered.shape[0] == 0:
                X_train_final_split, X_valid_final_split, y_train_final_split, y_valid_final_split = np.array([]), np.array([]), np.array([]), np.array([])
            else:
                X_train_final_split, X_valid_final_split, y_train_final_split, y_valid_final_split = train_test_split(
                    X_fold_train_filtered, y_fold_train_filtered, test_size=0.125, shuffle=True, random_state=42)
            
            try:
                path_X_test_orig = os.path.join(BASE_DATA_DIR, f"data{fold_iteration_num}_X_test.npy")
                path_y_test_orig = os.path.join(BASE_DATA_DIR, f"data{fold_iteration_num}_y_test.npy")
                X_test_original_fold = np.load(path_X_test_orig)
                y_test_original_fold = np.load(path_y_test_orig)
            except FileNotFoundError:
                X_fold_test_filtered, y_fold_test_filtered = np.array([]), np.array([])
            else:
                images_for_fold_test, targets_for_fold_test = [], []
                for image_sample, label_row_sample in zip(X_test_original_fold, y_test_original_fold):
                    # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                    # ★★★ 修正箇所 4: テストデータのフィルタリングロジックを分岐 ★★★
                    # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                    if task_name == "nws":
                        # nwsの場合: 降水量の実測値で直接フィルタリング
                        rainfall_range = level_info["rainfall_range"]
                        rainfall_value = float(label_row_sample[rainfall_column_index])
                        if rainfall_range[0] <= rainfall_value < rainfall_range[1]:
                            images_for_fold_test.append(image_sample)
                            targets_for_fold_test.append(rainfall_value)
                    else:
                        # nws以外 (jmaなど) の場合: 既存のロジック（クラスラベルでフィルタリング）
                        class_value = float(label_row_sample[class_column_index])
                        if target_range[0] <= class_value < target_range[1]:
                            rainfall_value = float(label_row_sample[rainfall_column_index])
                            images_for_fold_test.append(image_sample)
                            targets_for_fold_test.append(rainfall_value)

                X_fold_test_filtered = np.array(images_for_fold_test)
                y_fold_test_filtered = np.array(targets_for_fold_test)
            
            base_data_for_current_level[fold_iteration_num] = {
                'train_X': X_train_final_split, 'train_y': y_train_final_split,
                'valid_X': X_valid_final_split, 'valid_y': y_valid_final_split,
                'test_X': X_fold_test_filtered, 'test_y': y_fold_test_filtered
            }
            print_flush(f"  Fold {fold_iteration_num} Level {level_name} Data -> Tr: {X_train_final_split.shape}, Vl: {X_valid_final_split.shape}, Ts: {X_fold_test_filtered.shape}")
        
        # --- (以降のグリッドサーチ、学習、評価のループは変更なし) ---
        level_overall_best_metric_value = float('inf')
        level_overall_best_parameters = None
        
        output_regression_dir = os.path.join(BASE_OUTPUT_DIR, task_name)
        os.makedirs(output_regression_dir, exist_ok=True)
        level_results_csv_path = os.path.join(output_regression_dir, f'{current_task_name}_grid_search_results.csv')

        with open(level_results_csv_path, 'w', newline='') as results_csv_file:
            csv_results_writer = csv.writer(results_csv_file)
            csv_results_writer.writerow(["Parameters", "Avg_Fold_Loss", "Avg_Fold_MSE", "Avg_Fold_MAE", "Avg_Fold_RMSE", "Avg_Fold_MaxE"])
            parameter_set_index = 0
            
            for current_parameter_set in ParameterGrid(param_grid):
                parameter_set_index += 1
                print_flush(f"\n[GRID - Level '{current_task_name}'] Param Set {parameter_set_index}/{len(list(ParameterGrid(param_grid)))}: {current_parameter_set}")
                print_memory_usage()
                
                current_batch_size = current_parameter_set["batch_size"]
                current_learning_rate = current_parameter_set["learning_rate"]
                current_optimizer_name = current_parameter_set["optimizer"]
                current_model_mode = current_parameter_set["mode"]
                current_model_timm_name = current_parameter_set["model_name"]
                current_aug_strategy_str = current_parameter_set["augmentation_count"]
                mlp_hidden = current_parameter_set["mlp_hidden_features"]
                mlp_dropout = current_parameter_set["mlp_dropout_rate"]
                
                losses_folds, mses_folds, maes_folds, rmses_folds, maxes_folds = [], [], [], [], []

                for fold_run_number in range(1, 3):
                    print_flush(f"  [Fold {fold_run_number}] Executing for level {current_task_name}")
                    current_fold_data_map = base_data_for_current_level.get(fold_run_number)
                    if current_fold_data_map is None or current_fold_data_map['train_X'].shape[0] == 0:
                        print_flush(f"    [SKIP] Fold {fold_run_number} data missing or empty train data.")
                        continue
                    
                    X_train_fd = current_fold_data_map['train_X']
                    y_train_fd = current_fold_data_map['train_y']
                    X_valid_fd = current_fold_data_map['valid_X']
                    y_valid_fd = current_fold_data_map['valid_y']
                    X_test_fd = current_fold_data_map['test_X']
                    y_test_fd = current_fold_data_map['test_y']
                    
                    if X_valid_fd.shape[0] == 0 or X_test_fd.shape[0] == 0:
                        print_flush(f"    [SKIP] Fold {fold_run_number} validation or test data empty.")
                        continue
                    
                    train_dl = create_dataloader_with_balance(X_train_fd, y_train_fd, current_aug_strategy_str, current_batch_size, shuffle_dataset=True)
                    valid_dl = create_online_dataloader(X_valid_fd, y_valid_fd, "1x_no_aug", current_batch_size, shuffle_dataset=False)
                    test_dl = create_online_dataloader(X_test_fd, y_test_fd, "1x_no_aug", current_batch_size, shuffle_dataset=False)
                    
                    if not train_dl or not valid_dl or not test_dl:
                        print_flush(f"    [SKIP] Fold {fold_run_number} dataloader creation failed.")
                        comprehensive_cleanup()
                        continue
                    
                    criterion_fn = nn.MSELoss()
                    
                    active_model = None
                    if current_model_mode == "all":
                        active_model = ViTAll(model_name=current_model_timm_name, num_classes=1,
                                              num_trainable_blocks=1,
                                              mlp_hidden_features=mlp_hidden, mlp_dropout_rate=mlp_dropout)
                    elif current_model_mode == "transfer":
                        active_model = ViTTransfer(model_name=current_model_timm_name, num_classes=1,
                                                   mlp_hidden_features=mlp_hidden, mlp_dropout_rate=mlp_dropout)
                    active_model.to(device)
                    
                    trainable_p = filter(lambda p: p.requires_grad, active_model.parameters())
                    if current_optimizer_name == "adamw":
                        active_optimizer = optim.AdamW(trainable_p, lr=current_learning_rate, weight_decay=0.01)
                    else:
                        print_flush(f"    [OPTIMIZER] Unsupported optimizer '{current_optimizer_name}'. Defaulting to AdamW.")
                        active_optimizer = optim.AdamW(trainable_p, lr=current_learning_rate, weight_decay=0.01)

                    TOTAL_EPOCHS_REG = 300
                    WARMUP_EPOCHS_REG = 5
                    
                    scheduler1_reg = LinearLR(active_optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS_REG)
                    cosine_t_max_reg = TOTAL_EPOCHS_REG - WARMUP_EPOCHS_REG
                    if cosine_t_max_reg <= 0: cosine_t_max_reg = 1
                    scheduler2_reg = CosineAnnealingLR(active_optimizer, T_max=cosine_t_max_reg, eta_min=1e-7)
                    chained_scheduler_reg = SequentialLR(active_optimizer, schedulers=[scheduler1_reg, scheduler2_reg], milestones=[WARMUP_EPOCHS_REG])
                    
                    model_trained = train_model(active_model, train_dl, valid_dl, criterion_fn, active_optimizer, device,
                                                scheduler=chained_scheduler_reg,
                                                epochs=TOTAL_EPOCHS_REG, patience=10,
                                                params=current_parameter_set, fold_idx=fold_run_number, task_name=current_task_name)
                    
                    loss_t, mse_t, mae_t, rmse_t, maxe_t = evaluate_model(model_trained, test_dl, criterion_fn, device,
                                                                           params=current_parameter_set, fold_idx=fold_run_number,
                                                                           task_name=current_task_name)
                    
                    if not np.isnan(mse_t):
                        losses_folds.append(loss_t if not np.isnan(loss_t) else 0)
                        mses_folds.append(mse_t)
                        maes_folds.append(mae_t if not np.isnan(mae_t) else 0)
                        rmses_folds.append(rmse_t if not np.isnan(rmse_t) else 0)
                        maxes_folds.append(maxe_t if not np.isnan(maxe_t) else 0)
                    
                    del active_model, active_optimizer, criterion_fn, model_trained, scheduler1_reg, scheduler2_reg, chained_scheduler_reg, train_dl, valid_dl, test_dl
                    comprehensive_cleanup()

                if mses_folds:
                    avg_f_loss = np.mean(losses_folds)
                    avg_f_mse = np.mean(mses_folds)
                    avg_f_mae = np.mean(maes_folds)
                    avg_f_rmse = np.mean(rmses_folds)
                    avg_f_maxe = np.mean(maxes_folds)
                    print_flush(f"  Param Set {parameter_set_index} Avg Results -> L:{avg_f_loss:.3f}, MSE:{avg_f_mse:.3f}, MAE:{avg_f_mae:.3f}, RMSE:{avg_f_rmse:.3f}, MaxE:{avg_f_maxe:.3f}")
                    csv_results_writer.writerow([str(current_parameter_set), f"{avg_f_loss:.4f}", f"{avg_f_mse:.4f}", f"{avg_f_mae:.4f}", f"{avg_f_rmse:.4f}", f"{avg_f_maxe:.4f}"])
                    if avg_f_mse < level_overall_best_metric_value:
                        level_overall_best_metric_value = avg_f_mse
                        level_overall_best_parameters = current_parameter_set
                        print_flush(f"    >> New best params for level '{current_task_name}' (MSE): {level_overall_best_parameters} with Avg MSE: {level_overall_best_metric_value:.4f}")
                else:
                    print_flush(f"  Param Set {parameter_set_index}: No valid fold results. Writing N/A.")
                    csv_results_writer.writerow([str(current_parameter_set), "N/A", "N/A", "N/A", "N/A", "N/A"])
                
                results_csv_file.flush()
                comprehensive_cleanup()
                print_memory_usage()
            
            csv_results_writer.writerow([])
            csv_results_writer.writerow(["Level Best Parameters (based on MSE)", str(level_overall_best_parameters if level_overall_best_parameters else "N/A")])
            csv_results_writer.writerow(["Level Best MSE", f"{level_overall_best_metric_value:.4f}" if level_overall_best_metric_value < float('inf') else "N/A"])

        print_flush(f"\n[LEVEL COMPLETE - '{current_task_name}'] Finished. Overall Best MSE: {level_overall_best_metric_value:.4f}")
        if level_overall_best_parameters:
            print_flush(f"[LEVEL COMPLETE - '{current_task_name}'] Overall Best Parameters: {level_overall_best_parameters}")
        else:
            print_flush(f"[LEVEL COMPLETE - '{current_task_name}'] No best parameters found.")
        
        del base_data_for_current_level
        comprehensive_cleanup()

    print_flush(f"\n[TASK COMPLETE - '{task_name}'] All levels finished for task {task_name}.")

print_flush(f"\n{'='*80}\n[ALL TASKS COMPLETED] All multi-level regression tasks processed.\n{'='*80}")