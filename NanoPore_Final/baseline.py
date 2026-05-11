#!/usr/bin/env python3
"""
Baseline 1D-CNN on 8-dim physics features for comparison with XGBoost-Phys.
Uses identical train/test splits and seeds as the main XDPN pipeline.
"""

import json, os, copy, time, warnings
import re

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import sys

warnings.filterwarnings('ignore')

# ---------- Configuration ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = '/Users/fenglongli/Downloads/同步空间/AI4S/UCAS（一）/NanoPoreProject/NanoPore_Final'  # Adjust to your path
OUT_DIR = '/Users/fenglongli/Downloads/同步空间/AI4S/UCAS（一）/NanoPoreProject/NanoPore_Final/baseline_cnn'
SEEDS = [247, 133, 598, 135, 238, 146, 93, 578, 925, 473]  # Same seeds as main experiment
PHYSICS_COLS = ['valley_depth', 'fwhm', 'peak_to_valley_ratio', 'snr',
                'slope_asymmetry', 'area_efficiency', 'rise_slope', 'voltage']
FILL_VOLTAGE = 500.0
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Data Loading (copied from stacking_v3.py) ----------
def parse_feature_string(feature_str):
    """
    从形如：
    "核心形态: 谷深(pA): 123.4；半高宽(μs): 56.7；峰谷比: 1.8 | 动力学: 上升斜率(pA/μs): 0.5 | 信号质量: 信噪比: 12.3 | 高级特征: 斜率不对称性: 0.9；面积效率: 0.8"
    的字符串中提取物理特征。
    返回字典，键为特征名，值为浮点数；解析失败返回 None。
    """
    features = {}
    try:
        # 1. 核心形态
        core_start = feature_str.find("核心形态:")
        if core_start == -1:
            return None
        core_section = feature_str[core_start:].split("|")[0].split("核心形态:")[1].strip()
        core_items = [item.strip() for item in core_section.split("；") if ":" in item]
        core_dict = {}
        for item in core_items:
            key, val = item.split(":", 1)
            core_dict[key.strip()] = val.strip()

        features['valley_depth'] = float(core_dict.get('谷深(pA)', '0'))
        features['fwhm'] = float(core_dict.get('半高宽(μs)', '0'))
        features['peak_to_valley_ratio'] = float(core_dict.get('峰谷比', '1.0'))

        # 2. 动力学（上升斜率）
        dyn_start = feature_str.find("动力学:")
        if dyn_start != -1:
            dyn_section = feature_str[dyn_start:].split("|")[0].split("动力学:")[1].strip()
            dyn_items = [item.strip() for item in dyn_section.split("；") if ":" in item]
            dyn_dict = {}
            for item in dyn_items:
                key, val = item.split(":", 1)
                dyn_dict[key.strip()] = val.strip()
            features['rise_slope'] = float(dyn_dict.get('上升斜率(pA/μs)', '0'))
        else:
            features['rise_slope'] = 0.0

        # 3. 信号质量（信噪比）
        sq_start = feature_str.find("信号质量:")
        if sq_start != -1:
            sq_section = feature_str[sq_start:].split("|")[0].split("信号质量:")[1].strip()
            if "信噪比:" in sq_section:
                features['snr'] = float(sq_section.split("信噪比:")[1].strip())
            else:
                features['snr'] = 0.0
        else:
            features['snr'] = 0.0

        # 4. 高级特征（斜率不对称性、面积效率）
        adv_start = feature_str.find("高级特征:")
        if adv_start != -1:
            adv_section = feature_str[adv_start:].split("|")[0].split("高级特征:")[1].strip()
            adv_items = [item.strip() for item in adv_section.split("；") if ":" in item]
            for item in adv_items:
                key, val = item.split(":", 1)
                key = key.strip()
                if '斜率不对称性' in key:
                    features['slope_asymmetry'] = float(val)
                elif '面积效率' in key:
                    features['area_efficiency'] = float(val)
        else:
            features['slope_asymmetry'] = 0.0
            features['area_efficiency'] = 0.0

        return features
    except Exception:
        return None

def parse_voltage_from_input(input_str):
    if not isinstance(input_str, str): return None
    patterns = [
        r'voltage\s*[=:]\s*(\d+\.?\d*)\s*m?V?',
        r'电压\s*[=:：]\s*(\d+\.?\d*)',
        r'\b(\d+)\s*mV\b',
        r'v\s*[=:]\s*(\d+\.?\d*)',
    ]
    for pat in patterns:
        m = re.search(pat, input_str, re.IGNORECASE)
        if m: return float(m.group(1))
    return None


def extract_recording_id(input_str, item_index=None):
    if isinstance(input_str, str):
        m = re.search(r'recording[_=: ]*(\S+)', input_str, re.IGNORECASE)
        if m: return m.group(1)
    return f"sample_{item_index}"


def parse_mol(output_str):
    """Exact match for known molecules (FIXED)."""
    if not isinstance(output_str, str): return 'other'
    lbl = output_str.strip()
    if lbl.lower() == 'unknown': return 'unknown'
    if lbl.lower() in ('blank', 'kongbai'): return 'blank'
    if lbl == 'GSH': return 'GSH'
    if lbl == 'N_gan': return 'N_gan'
    if lbl == 'JGTD': return 'JGTD'
    if lbl == 'L_Gly_Leu': return 'L-Gly-Leu'
    if lbl == 'L_Gln': return 'L-Gln'
    return 'other'


def load_data():
    with open(os.path.join(DATA_DIR, 'processed_valleys_data_all_train.json')) as f:
        train_data = json.load(f)
    with open(os.path.join(DATA_DIR, 'processed_valleys_data_all_val.json')) as f:
        val_data = json.load(f)

    label_map = {}
    mid = 0
    for item in train_data:
        lbl = item['output'].strip()
        mol = parse_mol(lbl)
        if mol == 'unknown': continue
        if lbl not in label_map:
            label_map[lbl] = mid
            mid += 1

    def process(data_list, is_train=False):
        feats, labels, mols, raws, volts, recs = [], [], [], [], [], []
        for idx, item in enumerate(data_list):
            feat = parse_feature_string(item['input'])
            if feat is None: continue
            lbl = item['output'].strip()
            mol = parse_mol(lbl)
            if is_train:
                if lbl not in label_map: continue
                labels.append(label_map[lbl])
            else:
                if mol == 'unknown': labels.append(-1)
                elif lbl not in label_map: labels.append(-1)
                else: labels.append(label_map[lbl])
            volts.append(parse_voltage_from_input(item.get('input', '')))
            recs.append(extract_recording_id(item.get('input', ''), item_index=idx))
            feats.append(feat)
            mols.append(mol)
            raws.append(lbl)

        X = np.array([[f.get(c, 0) for c in PHYSICS_COLS[:7]] for f in feats], dtype=np.float32)
        v_arr = np.array([v if v is not None else FILL_VOLTAGE for v in volts], dtype=np.float32)[:, None]
        X = np.hstack([X, v_arr])
        y = np.array(labels)
        recs = np.array(recs)
        mols = np.array(mols)
        return X, y, recs, mols, v_arr.flatten()   # 返回5个值

    X_train, y_train, rec_train, mol_train, v_train = process(train_data, is_train=True)
    X_val, y_val, rec_val, mol_val, v_val = process(val_data, is_train=False)
    class_names = [k for k, v in sorted(label_map.items(), key=lambda x: x[1])]
    return (X_train, y_train, rec_train, X_val, y_val, rec_val, class_names)


# ---------- Lightweight 1D-CNN Model ----------
class Light1DCNN(nn.Module):
    """
    Treats the 8 physics features as a 1D sequence of length 8 with 1 channel.
    Architecture: Conv1D -> BN -> ReLU -> Conv1D -> BN -> ReLU -> GlobalAvgPool -> FC.
    """
    def __init__(self, input_dim, num_classes, channels=[16, 32], kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, channels[0], kernel_size=kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(channels[0])
        self.conv2 = nn.Conv1d(channels[0], channels[1], kernel_size=kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(channels[1])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[1], num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # x: (batch, 8) -> reshape to (batch, 1, 8)
        x = x.unsqueeze(1)  # (batch, 1, 8)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)  # (batch, channels[1])
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ---------- Training ----------
def train_cnn(model, train_loader, val_loader, epochs=300, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_acc = 0
    best_state = None
    for ep in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            loss = ce(model(bx), by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if (ep + 1) % 100 == 0:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(DEVICE), by.to(DEVICE)
                    logits = model(bx)
                    pred = logits.argmax(1)
                    total += by.size(0)
                    correct += (pred == by).sum().item()
            acc = correct / total
            if acc > best_acc:
                best_acc = acc
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


# ---------- Main Experiment ----------
def run_baselines():
    X_train_full, y_train_full, rec_train, X_test_all, y_test_all, rec_test, class_names = load_data()
    is_unknown = (y_test_all == -1)
    X_test_known = X_test_all[~is_unknown]
    y_test_known = y_test_all[~is_unknown]
    n_known = len(class_names)

    cnn_accs = []
    xgb_accs = []

    for seed in SEEDS:
        print(f"\nProcessing seed {seed}...")
        # Use same GroupShuffleSplit (20% val) as main paper
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, val_idx = next(gss.split(X_train_full, y_train_full, rec_train))
        X_train = X_train_full[train_idx]
        y_train = y_train_full[train_idx]
        X_val = X_train_full[val_idx]
        y_val = y_train_full[val_idx]

        # Standardization
        scaler = StandardScaler().fit(X_train)
        X_tr_s = scaler.transform(X_train)
        X_va_s = scaler.transform(X_val)
        X_te_s = scaler.transform(X_test_known)

        # ---- 1D-CNN ----
        print("  Training 1D-CNN...")
        cnn = Light1DCNN(input_dim=len(PHYSICS_COLS), num_classes=n_known)
        tr_ds = TensorDataset(torch.FloatTensor(X_tr_s), torch.LongTensor(y_train))
        va_ds = TensorDataset(torch.FloatTensor(X_va_s), torch.LongTensor(y_val))
        tr_ld = DataLoader(tr_ds, batch_size=128, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=128, shuffle=False)
        cnn = train_cnn(cnn, tr_ld, va_ld, epochs=300, lr=1e-3)
        cnn.eval()
        with torch.no_grad():
            logits = cnn(torch.FloatTensor(X_te_s).to(DEVICE))
            pred_cnn = logits.argmax(1).cpu().numpy()
        cnn_acc = accuracy_score(y_test_known, pred_cnn)
        cnn_accs.append(cnn_acc)
        print(f"  1D-CNN Test Acc: {cnn_acc:.4f}")

        # ---- XGBoost-Phys (for reference) ----
        print("  Training XGBoost-Phys...")
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, random_state=seed,
                              eval_metric='logloss', verbosity=0, n_jobs=1)
        xgb.fit(X_tr_s, y_train)
        pred_xgb = xgb.predict(X_te_s)
        xgb_acc = accuracy_score(y_test_known, pred_xgb)
        xgb_accs.append(xgb_acc)
        print(f"  XGBoost-Phys Test Acc: {xgb_acc:.4f}")

        del cnn, xgb
        torch.cuda.empty_cache()

    cnn_mean, cnn_std = np.mean(cnn_accs), np.std(cnn_accs)
    xgb_mean, xgb_std = np.mean(xgb_accs), np.std(xgb_accs)
    print("\n===== Baseline Comparison (10 seeds) =====")
    print(f"1D-CNN (Physics Features): {cnn_mean:.4f} ± {cnn_std:.4f}")
    print(f"XGBoost-Phys (Physics Features): {xgb_mean:.4f} ± {xgb_std:.4f}")

    # Save summary
    with open(os.path.join(OUT_DIR, 'baseline_comparison.txt'), 'w') as f:
        f.write(f"1D-CNN: {cnn_mean:.4f} ± {cnn_std:.4f}\n")
        f.write(f"XGBoost-Phys: {xgb_mean:.4f} ± {xgb_std:.4f}\n")
    print(f"Results saved to {OUT_DIR}")


if __name__ == '__main__':
    run_baselines()