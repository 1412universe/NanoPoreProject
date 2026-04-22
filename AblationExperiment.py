import json
import warnings
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from scipy.stats import ttest_rel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import copy
import joblib

# 传统机器学习模型
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not available")

# XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️ XGBoost not available")

warnings.filterwarnings('ignore')

# ==========================================
# 全局配置
# ==========================================
BASIC_FEATURES = ['valley_depth', 'fwhm',
                  'rise_slope','snr']

PHYSICS_FEATURES = ['valley_depth', 'fwhm', 'peak_to_valley_ratio', 'snr', 'slope_asymmetry', 'area_efficiency']

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ==========================================
# 数据解析
# ==========================================
def parse_feature_string(feature_str):
    features = {}
    try:
        if "分类特征:" in feature_str and "核心形态:" in feature_str:
            core_start = feature_str.find("核心形态:")
            feature_str = feature_str[core_start:]
        if "核心形态:" not in feature_str:
            raise ValueError("缺少 '核心形态' 字段")

        core_part = feature_str.split("核心形态:")[1].split("|")[0].strip()
        core_items = core_part.split("；")
        core_dict = {}
        for item in core_items:
            if ":" not in item: continue
            key, val = item.split(":", 1)
            core_dict[key.strip()] = val.strip()
        features['valley_depth'] = float(core_dict.get('谷深(pA)', '0'))
        features['curve_area'] = float(core_dict.get('曲线面积(pA·μs)', '0'))
        features['fwhm'] = float(core_dict.get('半高宽(μs)', '0'))
        features['current_extreme'] = float(core_dict.get('电流极值(pA)', '0'))
        features['peak_to_valley_ratio'] = float(core_dict.get('峰谷比', '1.0'))

        if "| 动力学:" in feature_str:
            dyn_part = feature_str.split("| 动力学:")[1].split("|")[0].strip()
            dyn_items = dyn_part.split("；")
            dyn_dict = {}
            for item in dyn_items:
                if ":" not in item: continue
                k, v = item.split(":", 1)
                dyn_dict[k.strip()] = v.strip()
            features['rise_slope'] = float(dyn_dict.get('上升斜率(pA/μs)', '0'))
            features['fall_slope'] = float(dyn_dict.get('下降斜率(pA/μs)', '0'))
        else:
            features['rise_slope'] = 0.0
            features['fall_slope'] = 0.0

        if "| 信号质量:" in feature_str:
            sq_part = feature_str.split("| 信号质量:")[1].split("|")[0].strip()
            if "信噪比:" in sq_part:
                features['snr'] = float(sq_part.split("信噪比:")[1].strip())
            else:
                features['snr'] = 0.0
        else:
            features['snr'] = 0.0

        if "| 高级特征:" in feature_str:
            adv_part = feature_str.split("| 高级特征:")[1].strip()
            adv_items = adv_part.split("；")
            for item in adv_items:
                if ":" not in item: continue
                k, v = item.split(":", 1)
                if '斜率不对称性' in k: features['slope_asymmetry'] = float(v)
                elif '信号锐度' in k: features['signal_sharpness'] = float(v)
                elif '面积效率' in k: features['area_efficiency'] = float(v)
        else:
            features['slope_asymmetry'] = 0.0
            features['signal_sharpness'] = 0.0
            features['area_efficiency'] = 0.0

        if 'energy_efficiency' not in features:
            features['energy_efficiency'] = features['curve_area'] / (features['fwhm'] + 1e-8)

        return features
    except:
        return None

def extract_metadata_from_label(label_str):
    import re
    label_str = label_str.strip()
    meta = {'molecule': 'unknown', 'voltage': 0.0, 'concentration': 0.0, 'is_blank': 0}
    if 'kongbai' in label_str or 'blank' in label_str.lower():
        meta['is_blank'] = 1
        meta['molecule'] = 'blank'
        volt_match = re.search(r'(\d+)\s*mV', label_str)
        if volt_match:
            meta['voltage'] = float(volt_match.group(1))
        return meta

    if 'GSH' in label_str:
        meta['molecule'] = 'GSH'
    elif 'N gan' in label_str or 'Ngan' in label_str:
        meta['molecule'] = 'N_gan'
    elif 'jing gan tiandong' in label_str:
        meta['molecule'] = 'JGTD'
    elif 'L-甘-白-二肽' in label_str:
        meta['molecule'] = 'Dipeptide'
    else:
        meta['molecule'] = 'other'

    conc_match = re.search(r'(\d+)\s*uM', label_str)
    if conc_match:
        meta['concentration'] = float(conc_match.group(1))
    volt_match = re.search(r'(\d+)\s*mV', label_str)
    if volt_match:
        meta['voltage'] = float(volt_match.group(1))

    return meta

def load_and_preprocess_data(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features_list = []
    labels = []
    meta_list = []
    label_mapping = {}
    current_label_id = 0
    skipped = 0
    for item in data:
        feat = parse_feature_string(item['input'])
        if feat is None:
            skipped += 1
            continue
        features_list.append(feat)
        label_str = item['output'].strip()
        if label_str not in label_mapping:
            label_mapping[label_str] = current_label_id
            current_label_id += 1
        labels.append(label_mapping[label_str])
        meta = extract_metadata_from_label(label_str)
        meta_list.append(meta)
    if skipped > 0:
        print(f"⚠️ 跳过 {skipped} 条数据")
    df = pd.DataFrame(features_list)
    labels = np.array(labels)
    meta_df = pd.DataFrame(meta_list)
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    class_names = [reverse_mapping[i] for i in range(len(reverse_mapping))]
    print(f"\n🎯 加载 {len(class_names)} 个类别, {len(labels)} 条数据")
    return df, labels, class_names, meta_df

# ==========================================
# 特征工程Pipeline
# ==========================================
class PhysicsFeaturePipeline:
    def __init__(self, feature_list=PHYSICS_FEATURES):
        self.feature_list = feature_list
        self.scaler = StandardScaler()

    def fit(self, X_df, y=None):
        available = [f for f in self.feature_list if f in X_df.columns]
        if len(available) != len(self.feature_list):
            missing = set(self.feature_list) - set(available)
            print(f"⚠️ 缺失特征: {missing}，使用可用特征")
            self.feature_list = available
        self.scaler.fit(X_df[self.feature_list])
        return self

    def transform(self, X_df):
        return self.scaler.transform(X_df[self.feature_list])

# ==========================================
# 基础深度学习模型定义（6个）
# ==========================================
class SimpleMLP(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Linear(hidden_size//2, num_classes)
        )
    def forward(self, x):
        return self.net(x)

class DeepMLP(nn.Module):
    def __init__(self, input_size, num_classes, hidden_sizes=[128, 64, 32]):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class WideMLP(nn.Module):
    def __init__(self, input_size, num_classes, width=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, width),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(width, width//2),
            nn.ReLU(),
            nn.Linear(width//2, num_classes)
        )
    def forward(self, x):
        return self.net(x)

class ResidualMLP(nn.Module):
    def __init__(self, input_size, num_classes, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        out = self.relu(self.bn1(self.fc1(x)))
        residual = out
        out = self.relu(self.bn2(self.fc2(out)))
        out = self.dropout(out + residual)
        out = self.fc3(out)
        return out

class Conv1DResNet(nn.Module):
    """1D卷积残差网络，模拟文献中的ResNet风格"""
    def __init__(self, input_size, num_classes, seq_len=100):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x).squeeze(-1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# ==========================================
# 训练基础深度学习模型的函数（epochs=150）
# ==========================================
def train_basic_dl_model(model, train_loader, val_loader, epochs=150, lr=0.001, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            X_batch, y_batch = batch
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                X_batch, y_batch = batch
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        val_acc = correct / total
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
        if (epoch+1) % 100 == 0:
            print(f"      Epoch {epoch+1}/{epochs}, Val Acc: {val_acc:.4f}")
    model.load_state_dict(best_state)
    return model, best_acc

# ==========================================
# XDPN 模型定义（保持不变）
# ==========================================
class ResistivePulseLayer(nn.Module):
    def __init__(self, num_classes, sigma_solution=0.1, sigma_molecule=0.01, L_eff=100e-9):
        super().__init__()
        self.r_molecule = nn.Parameter(torch.randn(num_classes) * 0.5e-9 + 1e-9)
        self.sigma_solution = sigma_solution
        self.sigma_molecule = sigma_molecule
        self.L_eff = L_eff

    def forward(self, voltage, molecule_logits):
        probs = F.softmax(molecule_logits, dim=1)
        r_eff = (probs * self.r_molecule.unsqueeze(0)).sum(dim=1)
        delta_I = (np.pi * r_eff**2) * (self.sigma_solution - self.sigma_molecule) * voltage / self.L_eff
        return delta_I

class XDPN(nn.Module):
    def __init__(self, input_size, num_classes, valley_std=1.0, dropout_rate=0.2, with_regression=True):
        super().__init__()
        self.num_classes = num_classes
        self.with_regression = with_regression
        self.valley_std = valley_std
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout_rate*0.5),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.classifier = nn.Linear(32, num_classes)
        if with_regression:
            self.voltage_head = nn.Linear(32, 1)
            self.concentration_head = nn.Linear(32, 1)
            self.blank_head = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())
            self.phys_layer = ResistivePulseLayer(num_classes=num_classes)
        else:
            self.voltage_head = None
            self.concentration_head = None
            self.blank_head = None
            self.phys_layer = None

    def forward(self, x, return_latent=False):
        latent = self.encoder(x)
        logits = self.classifier(latent)
        if self.with_regression:
            voltage = self.voltage_head(latent).squeeze(1)
            concentration = self.concentration_head(latent).squeeze(1)
            blank = self.blank_head(latent).squeeze(1)
        else:
            voltage, concentration, blank = None, None, None
        if return_latent and self.with_regression:
            return logits, voltage, concentration, blank, latent
        elif return_latent:
            return logits, None, None, None, latent
        else:
            if self.with_regression:
                return logits, voltage, concentration, blank
            else:
                return logits, None, None, None

# ==========================================
# 训练XDPN函数（epochs=150）
# ==========================================
def train_xdpn(model, train_loader, val_loader, xgb_teacher=None,
               volt_mean=0, volt_std=1, conc_mean=0, conc_std=1, valley_std=1,
               epochs=150, lr=0.001, lambda_phys=0.05, temp=2.0, use_distill=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)

    criterion_reg = nn.SmoothL1Loss(beta=0.5)
    criterion_blank = nn.BCELoss()
    if use_distill and xgb_teacher is not None:
        criterion_distill = nn.KLDivLoss(reduction='batchmean')
        # 获取教师模型期望的输入特征数（物理特征数）
        teacher_n_features = xgb_teacher.n_features_in_
    else:
        criterion_cls = nn.CrossEntropyLoss()
        teacher_n_features = None

    def physics_loss(logits, voltage_raw, valley_true):
        if model.phys_layer is None:
            return torch.tensor(0.0, device=device)
        probs = F.softmax(logits, dim=1)
        theo_raw = model.phys_layer(voltage_raw, logits)
        theo = theo_raw / valley_std
        return F.mse_loss(theo, valley_true)

    best_val_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            if model.with_regression and use_distill:
                bx, by_volt, by_conc, by_blank, by_true = batch
                bx = bx.to(device)
                by_volt = by_volt.to(device)
                by_conc = by_conc.to(device)
                by_blank = by_blank.to(device)
                by_true = by_true.to(device)

                # 蒸馏：使用教师模型生成软标签
                if xgb_teacher is not None:
                    # 提取前 teacher_n_features 列作为 XGBoost 输入（物理特征部分）
                    xgb_input = bx[:, :teacher_n_features].cpu().numpy()
                    with torch.no_grad():
                        xgb_probs = torch.FloatTensor(xgb_teacher.predict_proba(xgb_input)).to(device)
                        soft_targets = F.softmax(xgb_probs / temp, dim=1)
                else:
                    # 如果没有教师模型，则使用模型自身的预测作为软标签（退化为自蒸馏）
                    with torch.no_grad():
                        logits_dummy, _, _, _ = model(bx)
                        soft_targets = F.softmax(logits_dummy / temp, dim=1)

                optimizer.zero_grad()
                logits, volt_pred, conc_pred, blank_pred = model(bx)

                # 蒸馏损失
                loss_distill = criterion_distill(F.log_softmax(logits / temp, dim=1), soft_targets) * (temp**2)

                # 回归损失
                loss_volt = criterion_reg(volt_pred, by_volt)
                loss_conc = criterion_reg(conc_pred, by_conc)
                loss_blank = criterion_blank(blank_pred, by_blank)

                # 物理正则化损失
                valley_true = bx[:, 0]  # 第一个特征是 valley_depth
                voltage_raw = by_volt * volt_std + volt_mean
                voltage_v = voltage_raw / 1000.0  # 转换为伏特
                loss_phys = physics_loss(logits, voltage_v, valley_true)

                loss = loss_distill + loss_volt + loss_conc + loss_blank + lambda_phys * loss_phys

            elif model.with_regression and not use_distill:
                bx, by_volt, by_conc, by_blank, by_true = batch
                bx = bx.to(device)
                by_volt = by_volt.to(device)
                by_conc = by_conc.to(device)
                by_blank = by_blank.to(device)
                by_true = by_true.to(device)

                optimizer.zero_grad()
                logits, volt_pred, conc_pred, blank_pred = model(bx)

                loss_cls = F.cross_entropy(logits, by_true)
                loss_volt = criterion_reg(volt_pred, by_volt)
                loss_conc = criterion_reg(conc_pred, by_conc)
                loss_blank = criterion_blank(blank_pred, by_blank)

                valley_true = bx[:, 0]
                voltage_raw = by_volt * volt_std + volt_mean
                voltage_v = voltage_raw / 1000.0
                loss_phys = physics_loss(logits, voltage_v, valley_true)

                loss = loss_cls + loss_volt + loss_conc + loss_blank + lambda_phys * loss_phys

            else:  # 仅分类模式（无回归头）
                bx, by_true = batch
                bx = bx.to(device)
                by_true = by_true.to(device)

                optimizer.zero_grad()
                logits, _, _, _ = model(bx)
                loss = F.cross_entropy(logits, by_true)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if model.with_regression:
                    bx, by_volt, by_conc, by_blank, by_true = batch
                    bx = bx.to(device)
                    by_volt = by_volt.to(device)
                    by_conc = by_conc.to(device)
                    by_blank = by_blank.to(device)
                    logits, volt_pred, conc_pred, blank_pred = model(bx)
                    loss = (criterion_reg(volt_pred, by_volt) +
                            criterion_reg(conc_pred, by_conc) +
                            criterion_blank(blank_pred, by_blank))
                else:
                    bx, by_true = batch
                    bx = bx.to(device)
                    by_true = by_true.to(device)
                    logits, _, _, _ = model(bx)
                    loss = F.cross_entropy(logits, by_true)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 100 == 0:
            print(f"    Epoch {epoch+1}: Train Loss={total_loss/len(train_loader):.4f}, Val Loss={val_loss:.4f}")

    model.load_state_dict(best_state)
    return model
# ==========================================
# XGBoost 训练
# ==========================================
def train_xgboost(X_train, y_train, X_val, y_val):
    model = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.7,
                              colsample_bytree=0.6, reg_alpha=1.5, reg_lambda=2.0, min_child_weight=3,
                              random_state=42, use_label_encoder=False, eval_metric='mlogloss',
                              early_stopping_rounds=25, verbosity=0)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

# ==========================================
# 消融实验主函数
# ==========================================
def run_ablation_with_stats(n_runs=3):
    print("=" * 60)
    print(f"🔬 消融实验（{n_runs} 次独立重复，报告均值±标准差）")
    print("   对比组：A(基础+XGB) B(基础+ML最优) C(基础+DL最优) D(物理+XGB) E(完整XDPN) F(无物理) G(无蒸馏) H(仅分类)")
    print("=" * 60)

    train_file = 'processed_valleys_data_all_train.json'
    if not os.path.exists(train_file):
        print("❌ 数据文件不存在")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 存储指标
    results = {
        'A': {'acc': [], 'f1': []},
        'B': {'acc': [], 'f1': []},   # 基础7特征 + 基础ML模型（最优）
        'C': {'acc': [], 'f1': []},   # 基础7特征 + 基础DL模型（最优）
        'D': {'acc': [], 'f1': []},
        'E': {'acc': [], 'f1': [], 'volt_mae': [], 'volt_r2': [], 'conc_mae': [], 'conc_r2': [], 'blank_acc': []},
        'F': {'acc': [], 'f1': [], 'volt_mae': [], 'volt_r2': [], 'conc_mae': [], 'conc_r2': [], 'blank_acc': []},
        'G': {'acc': [], 'f1': [], 'volt_mae': [], 'volt_r2': [], 'conc_mae': [], 'conc_r2': [], 'blank_acc': []},
        'H': {'acc': [], 'f1': []}
    }

    # 存储所有子模型的性能（用于绘图）
    all_models_performance = {
        'A': {'names': [], 'acc_means': [], 'acc_stds': []},
        'B': {'names': [], 'acc_means': [], 'acc_stds': []},
        'C': {'names': [], 'acc_means': [], 'acc_stds': []},
        'D': {'names': [], 'acc_means': [], 'acc_stds': []},
        'E': {'names': [], 'acc_means': [], 'acc_stds': []},
        'F': {'names': [], 'acc_means': [], 'acc_stds': []},
        'G': {'names': [], 'acc_means': [], 'acc_stds': []},
        'H': {'names': [], 'acc_means': [], 'acc_stds': []}
    }

    for run_id in range(n_runs):
        seed = 42 + run_id
        set_seed(seed)
        print(f"\n🔁 第 {run_id+1}/{n_runs} 次运行 (seed={seed})")

        df, labels, class_names, meta_df = load_and_preprocess_data(train_file)
        X_raw, y = df.values, labels
        feature_names = df.columns.tolist()
        num_classes = len(class_names)

        # 划分训练/测试集
        X_dev_raw, X_test_raw, y_dev, y_test, meta_dev, meta_test = train_test_split(
            X_raw, y, meta_df, test_size=0.15, random_state=seed, stratify=y)

        # 回归目标
        volt_train_raw = meta_dev['voltage'].values.astype(np.float32)
        conc_train_raw = meta_dev['concentration'].values.astype(np.float32)
        volt_test_raw = meta_test['voltage'].values.astype(np.float32)
        conc_test_raw = meta_test['concentration'].values.astype(np.float32)
        blank_train = meta_dev['is_blank'].values.astype(np.float32)
        blank_test = meta_test['is_blank'].values.astype(np.float32)

        # 数据准备
        df_dev = pd.DataFrame(X_dev_raw, columns=feature_names)
        df_test = pd.DataFrame(X_test_raw, columns=feature_names)

        X_train_basic = df_dev[BASIC_FEATURES].values
        X_test_basic = df_test[BASIC_FEATURES].values
        scaler_basic = StandardScaler()
        X_train_basic_std = scaler_basic.fit_transform(X_train_basic)
        X_test_basic_std = scaler_basic.transform(X_test_basic)

        pipeline_phys = PhysicsFeaturePipeline()
        pipeline_phys.fit(df_dev)
        X_train_phys = pipeline_phys.transform(df_dev)
        X_test_phys = pipeline_phys.transform(df_test)

        # ---------- A组：基础4特征 + XGBoost ----------
        if XGB_AVAILABLE:
            print("\n🔹 A组：基础4特征 + XGBoost")
            X_tr_a, X_val_a, y_tr_a, y_val_a = train_test_split(
                X_train_basic_std, y_dev, test_size=0.15, random_state=seed, stratify=y_dev)
            model_a = train_xgboost(X_tr_a, y_tr_a, X_val_a, y_val_a)
            y_pred_a = model_a.predict(X_test_basic_std)
            acc_a = accuracy_score(y_test, y_pred_a)
            f1_a = f1_score(y_test, y_pred_a, average='macro')
            results['A']['acc'].append(acc_a)
            results['A']['f1'].append(f1_a)
            # 记录子模型性能
            if run_id == 0:
                all_models_performance['A']['names'].append('XGBoost')
            # 需要跨run收集acc列表，暂存，最后统一计算
            if 'A_acc_list' not in all_models_performance:
                all_models_performance['A_acc_list'] = []
            all_models_performance['A_acc_list'].append(acc_a)
            print(f"  A组 Test Acc: {acc_a:.4f}, Macro F1: {f1_a:.4f}")

        # ---------- B组：基础4特征 + 基础ML模型（5个，取最优作为组结果，但记录所有子模型）----------
        print("\n🔹 B组：基础4特征 + 基础ML模型")
        ml_models = {
            'LogisticRegression': LogisticRegression(max_iter=1000, random_state=seed),
            'SVM': SVC(kernel='rbf', random_state=seed),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=seed),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=seed)
        }
        best_ml_acc = 0
        best_ml_f1 = 0
        best_ml_acc_test = 0
        # 存储本轮各子模型测试准确率
        sub_accs = {}
        for name, model in ml_models.items():
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train_basic_std, y_dev, test_size=0.15, random_state=seed, stratify=y_dev)
            model.fit(X_tr, y_tr)
            y_val_pred = model.predict(X_val)
            val_acc = accuracy_score(y_val, y_val_pred)
            y_pred_test = model.predict(X_test_basic_std)
            test_acc = accuracy_score(y_test, y_pred_test)
            test_f1 = f1_score(y_test, y_pred_test, average='macro')
            sub_accs[name] = test_acc
            if val_acc > best_ml_acc:
                best_ml_acc = val_acc
                best_ml_acc_test = test_acc
                best_ml_f1 = test_f1
            # 记录子模型名称和性能（跨run收集）
            if run_id == 0:
                all_models_performance['B']['names'].append(name)
        # 记录本轮所有子模型acc（用于后续统计均值和标准差）
        if 'B_acc_lists' not in all_models_performance:
            all_models_performance['B_acc_lists'] = {name: [] for name in ml_models.keys()}
        for name, acc in sub_accs.items():
            all_models_performance['B_acc_lists'][name].append(acc)
        results['B']['acc'].append(best_ml_acc_test)
        results['B']['f1'].append(best_ml_f1)
        print(f"  B组最优 Test Acc: {best_ml_acc_test:.4f}, Macro F1: {best_ml_f1:.4f}")

        # ---------- C组：基础4特征 + 基础DL模型（6个，取最优作为组结果，但记录所有子模型）----------
        if TORCH_AVAILABLE:
            print("\n🔹 C组：基础4特征 + 基础DL模型")
            X_tr_c, X_val_c, y_tr_c, y_val_c = train_test_split(
                X_train_basic_std, y_dev, test_size=0.15, random_state=seed, stratify=y_dev)
            train_dataset = TensorDataset(torch.FloatTensor(X_tr_c), torch.LongTensor(y_tr_c))
            val_dataset = TensorDataset(torch.FloatTensor(X_val_c), torch.LongTensor(y_val_c))
            train_loader_c = DataLoader(train_dataset, batch_size=64, shuffle=True)
            val_loader_c = DataLoader(val_dataset, batch_size=128, shuffle=False)
            test_dataset = TensorDataset(torch.FloatTensor(X_test_basic_std), torch.LongTensor(y_test))
            test_loader_c = DataLoader(test_dataset, batch_size=128, shuffle=False)

            dl_models = {
                'SimpleMLP': SimpleMLP(input_size=len(BASIC_FEATURES), num_classes=num_classes, hidden_size=64),
                'DeepMLP': DeepMLP(input_size=len(BASIC_FEATURES), num_classes=num_classes, hidden_sizes=[128,64,32]),
                'WideMLP': WideMLP(input_size=len(BASIC_FEATURES), num_classes=num_classes, width=256),
                'ResidualMLP': ResidualMLP(input_size=len(BASIC_FEATURES), num_classes=num_classes, hidden=64),
                'Conv1DResNet': Conv1DResNet(input_size=len(BASIC_FEATURES), num_classes=num_classes)
            }
            best_dl_acc = 0
            best_dl_f1 = 0
            best_dl_acc_test = 0
            sub_accs_dl = {}
            for name, model in dl_models.items():
                print(f"    训练 {name}...")
                trained_model, val_acc = train_basic_dl_model(model, train_loader_c, val_loader_c, epochs=150, lr=0.001, device=device)
                # 测试
                trained_model.eval()
                all_preds = []
                with torch.no_grad():
                    for X_batch, _ in test_loader_c:
                        X_batch = X_batch.to(device)
                        outputs = trained_model(X_batch)
                        _, preds = torch.max(outputs, 1)
                        all_preds.extend(preds.cpu().numpy())
                test_acc = accuracy_score(y_test, all_preds)
                test_f1 = f1_score(y_test, all_preds, average='macro')
                sub_accs_dl[name] = test_acc
                if val_acc > best_dl_acc:
                    best_dl_acc = val_acc
                    best_dl_acc_test = test_acc
                    best_dl_f1 = test_f1
                if run_id == 0:
                    all_models_performance['C']['names'].append(name)
            if 'C_acc_lists' not in all_models_performance:
                all_models_performance['C_acc_lists'] = {name: [] for name in dl_models.keys()}
            for name, acc in sub_accs_dl.items():
                all_models_performance['C_acc_lists'][name].append(acc)
            results['C']['acc'].append(best_dl_acc_test)
            results['C']['f1'].append(best_dl_f1)
            print(f"  C组最优 Test Acc: {best_dl_acc_test:.4f}, Macro F1: {best_dl_f1:.4f}")

        # ---------- D组：物理特征 + XGBoost ----------
        if XGB_AVAILABLE:
            print("\n🔹 D组：物理特征 + XGBoost")
            X_tr_d, X_val_d, y_tr_d, y_val_d = train_test_split(
                X_train_phys, y_dev, test_size=0.15, random_state=seed, stratify=y_dev)
            model_d = train_xgboost(X_tr_d, y_tr_d, X_val_d, y_val_d)
            y_pred_d = model_d.predict(X_test_phys)
            acc_d = accuracy_score(y_test, y_pred_d)
            f1_d = f1_score(y_test, y_pred_d, average='macro')
            results['D']['acc'].append(acc_d)
            results['D']['f1'].append(f1_d)
            if run_id == 0:
                all_models_performance['D']['names'].append('XGBoost_Physics')
            if 'D_acc_list' not in all_models_performance:
                all_models_performance['D_acc_list'] = []
            all_models_performance['D_acc_list'].append(acc_d)
            print(f"  D组 Test Acc: {acc_d:.4f}, Macro F1: {f1_d:.4f}")

        # ---------- 准备XDPN数据 ----------
        xgb_teacher = train_xgboost(X_train_phys, y_dev, X_train_phys, y_dev)
        xgb_proba_train = xgb_teacher.predict_proba(X_train_phys)
        xgb_proba_test = xgb_teacher.predict_proba(X_test_phys)
        X_student_train = np.concatenate([X_train_phys, xgb_proba_train], axis=1)
        X_student_test = np.concatenate([X_test_phys, xgb_proba_test], axis=1)

        volt_mean, volt_std = volt_train_raw.mean(), max(volt_train_raw.std(), 1e-5)
        conc_mean, conc_std = conc_train_raw.mean(), max(conc_train_raw.std(), 1e-5)
        volt_train_norm = (volt_train_raw - volt_mean) / volt_std
        conc_train_norm = (conc_train_raw - conc_mean) / conc_std
        volt_test_norm = (volt_test_raw - volt_mean) / volt_std
        conc_test_norm = (conc_test_raw - conc_mean) / conc_std
        valley_std = X_train_phys[:, 0].std()

        X_tr, X_val, y_tr, y_val, v_tr, v_val, c_tr, c_val, b_tr, b_val = train_test_split(
            X_student_train, y_dev, volt_train_norm, conc_train_norm, blank_train,
            test_size=0.15, random_state=seed, stratify=y_dev)

        train_dataset_full = TensorDataset(
            torch.FloatTensor(X_tr), torch.FloatTensor(v_tr), torch.FloatTensor(c_tr),
            torch.FloatTensor(b_tr), torch.LongTensor(y_tr))
        val_dataset_full = TensorDataset(
            torch.FloatTensor(X_val), torch.FloatTensor(v_val), torch.FloatTensor(c_val),
            torch.FloatTensor(b_val), torch.LongTensor(y_val))
        train_loader_full = DataLoader(train_dataset_full, batch_size=128, shuffle=True, drop_last=True)
        val_loader_full = DataLoader(val_dataset_full, batch_size=256, shuffle=False)

        train_dataset_cls = TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr))
        val_dataset_cls = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        train_loader_cls = DataLoader(train_dataset_cls, batch_size=128, shuffle=True, drop_last=True)
        val_loader_cls = DataLoader(val_dataset_cls, batch_size=256, shuffle=False)

        if TORCH_AVAILABLE:
            # ---------- E组：完整XDPN ----------
            print("\n🔹 E组：XDPN 完整（蒸馏 + 物理正则化）")
            model_e = XDPN(input_size=X_student_train.shape[1], num_classes=num_classes,
                           valley_std=valley_std, with_regression=True)
            model_e = train_xdpn(model_e, train_loader_full, val_loader_full,
                                 xgb_teacher=xgb_teacher,
                                 volt_mean=volt_mean, volt_std=volt_std,
                                 conc_mean=conc_mean, conc_std=conc_std,
                                 valley_std=valley_std,
                                 epochs=150, lr=0.001, lambda_phys=0.05, temp=2.0, use_distill=True)
            model_e.eval()
            X_test_t = torch.FloatTensor(X_student_test).to(device)
            with torch.no_grad():
                logits, volt_pred_norm, conc_pred_norm, blank_pred = model_e(X_test_t)
                y_pred = torch.max(logits, 1)[1].cpu().numpy()
                volt_pred = volt_pred_norm.cpu().numpy() * volt_std + volt_mean
                conc_pred = conc_pred_norm.cpu().numpy() * conc_std + conc_mean
                blank_pred = blank_pred.cpu().numpy()
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            mae_volt = mean_absolute_error(volt_test_raw, volt_pred)
            r2_volt = r2_score(volt_test_raw, volt_pred)
            mae_conc = mean_absolute_error(conc_test_raw, conc_pred)
            r2_conc = r2_score(conc_test_raw, conc_pred)
            blank_acc = accuracy_score(blank_test, (blank_pred > 0.5).astype(int))
            results['E']['acc'].append(acc)
            results['E']['f1'].append(f1)
            results['E']['volt_mae'].append(mae_volt)
            results['E']['volt_r2'].append(r2_volt)
            results['E']['conc_mae'].append(mae_conc)
            results['E']['conc_r2'].append(r2_conc)
            results['E']['blank_acc'].append(blank_acc)
            if run_id == 0:
                all_models_performance['E']['names'].append('XDPN_Full')
            if 'E_acc_list' not in all_models_performance:
                all_models_performance['E_acc_list'] = []
            all_models_performance['E_acc_list'].append(acc)
            print(f"  E组 Test Acc: {acc:.4f}, F1: {f1:.4f}, Volt MAE: {mae_volt:.2f}, Conc MAE: {mae_conc:.2f}")

            # ---------- F组：XDPN 无物理 ----------
            print("\n🔹 F组：XDPN 无物理正则化")
            model_f = XDPN(input_size=X_student_train.shape[1], num_classes=num_classes,
                           valley_std=valley_std, with_regression=True)
            model_f = train_xdpn(model_f, train_loader_full, val_loader_full,
                                 xgb_teacher=xgb_teacher,
                                 volt_mean=volt_mean, volt_std=volt_std,
                                 conc_mean=conc_mean, conc_std=conc_std,
                                 valley_std=valley_std,
                                 epochs=150, lr=0.001, lambda_phys=0.0, temp=2.0, use_distill=True)
            model_f.eval()
            with torch.no_grad():
                logits, volt_pred_norm, conc_pred_norm, blank_pred = model_f(X_test_t)
                y_pred = torch.max(logits, 1)[1].cpu().numpy()
                volt_pred = volt_pred_norm.cpu().numpy() * volt_std + volt_mean
                conc_pred = conc_pred_norm.cpu().numpy() * conc_std + conc_mean
                blank_pred = blank_pred.cpu().numpy()
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            mae_volt = mean_absolute_error(volt_test_raw, volt_pred)
            r2_volt = r2_score(volt_test_raw, volt_pred)
            mae_conc = mean_absolute_error(conc_test_raw, conc_pred)
            r2_conc = r2_score(conc_test_raw, conc_pred)
            blank_acc = accuracy_score(blank_test, (blank_pred > 0.5).astype(int))
            results['F']['acc'].append(acc)
            results['F']['f1'].append(f1)
            results['F']['volt_mae'].append(mae_volt)
            results['F']['volt_r2'].append(r2_volt)
            results['F']['conc_mae'].append(mae_conc)
            results['F']['conc_r2'].append(r2_conc)
            results['F']['blank_acc'].append(blank_acc)
            if run_id == 0:
                all_models_performance['F']['names'].append('XDPN_NoPhys')
            if 'F_acc_list' not in all_models_performance:
                all_models_performance['F_acc_list'] = []
            all_models_performance['F_acc_list'].append(acc)
            print(f"  F组 Test Acc: {acc:.4f}, F1: {f1:.4f}, Volt MAE: {mae_volt:.2f}, Conc MAE: {mae_conc:.2f}")

            # ---------- G组：XDPN 无蒸馏 ----------
            print("\n🔹 G组：XDPN 无蒸馏")
            model_g = XDPN(input_size=X_student_train.shape[1], num_classes=num_classes,
                           valley_std=valley_std, with_regression=True)
            model_g = train_xdpn(model_g, train_loader_full, val_loader_full,
                                 xgb_teacher=None,
                                 volt_mean=volt_mean, volt_std=volt_std,
                                 conc_mean=conc_mean, conc_std=conc_std,
                                 valley_std=valley_std,
                                 epochs=150, lr=0.001, lambda_phys=0.05, temp=2.0, use_distill=False)
            model_g.eval()
            with torch.no_grad():
                logits, volt_pred_norm, conc_pred_norm, blank_pred = model_g(X_test_t)
                y_pred = torch.max(logits, 1)[1].cpu().numpy()
                volt_pred = volt_pred_norm.cpu().numpy() * volt_std + volt_mean
                conc_pred = conc_pred_norm.cpu().numpy() * conc_std + conc_mean
                blank_pred = blank_pred.cpu().numpy()
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            mae_volt = mean_absolute_error(volt_test_raw, volt_pred)
            r2_volt = r2_score(volt_test_raw, volt_pred)
            mae_conc = mean_absolute_error(conc_test_raw, conc_pred)
            r2_conc = r2_score(conc_test_raw, conc_pred)
            blank_acc = accuracy_score(blank_test, (blank_pred > 0.5).astype(int))
            results['G']['acc'].append(acc)
            results['G']['f1'].append(f1)
            results['G']['volt_mae'].append(mae_volt)
            results['G']['volt_r2'].append(r2_volt)
            results['G']['conc_mae'].append(mae_conc)
            results['G']['conc_r2'].append(r2_conc)
            results['G']['blank_acc'].append(blank_acc)
            if run_id == 0:
                all_models_performance['G']['names'].append('XDPN_NoDistill')
            if 'G_acc_list' not in all_models_performance:
                all_models_performance['G_acc_list'] = []
            all_models_performance['G_acc_list'].append(acc)
            print(f"  G组 Test Acc: {acc:.4f}, F1: {f1:.4f}, Volt MAE: {mae_volt:.2f}, Conc MAE: {mae_conc:.2f}")

            # ---------- H组：XDPN 仅分类 ----------
            print("\n🔹 H组：XDPN 仅分类")
            model_h = XDPN(input_size=X_student_train.shape[1], num_classes=num_classes,
                           valley_std=valley_std, with_regression=False)
            model_h = train_xdpn(model_h, train_loader_cls, val_loader_cls,
                                 xgb_teacher=None,
                                 volt_mean=volt_mean, volt_std=volt_std,
                                 conc_mean=conc_mean, conc_std=conc_std,
                                 valley_std=valley_std,
                                 epochs=150, lr=0.001, lambda_phys=0.0, temp=2.0, use_distill=False)
            model_h.eval()
            with torch.no_grad():
                logits, _, _, _ = model_h(X_test_t)
                y_pred = torch.max(logits, 1)[1].cpu().numpy()
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            results['H']['acc'].append(acc)
            results['H']['f1'].append(f1)
            if run_id == 0:
                all_models_performance['H']['names'].append('XDPN_ClassifyOnly')
            if 'H_acc_list' not in all_models_performance:
                all_models_performance['H_acc_list'] = []
            all_models_performance['H_acc_list'].append(acc)
            print(f"  H组 Test Acc: {acc:.4f}, F1: {f1:.4f}")

    # 汇总统计（组结果）
    print("\n" + "=" * 80)
    print("📊 最终统计结果 (均值 ± 标准差)")
    print("=" * 80)
    summary = []
    for g in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']:
        accs = results[g]['acc']
        f1s = results[g]['f1']
        if accs:
            summary.append({
                'Group': g,
                'Accuracy': f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",
                'Macro F1': f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}"
            })
    df_cls = pd.DataFrame(summary)
    print("\n【分类性能】")
    print(df_cls.to_string(index=False))

    reg_summary = []
    for g in ['E', 'F', 'G']:
        if results[g]['volt_mae']:
            reg_summary.append({
                'Group': g,
                'Volt MAE (mV)': f"{np.mean(results[g]['volt_mae']):.2f} ± {np.std(results[g]['volt_mae']):.2f}",
                'Volt R²': f"{np.mean(results[g]['volt_r2']):.4f} ± {np.std(results[g]['volt_r2']):.4f}",
                'Conc MAE (µM)': f"{np.mean(results[g]['conc_mae']):.2f} ± {np.std(results[g]['conc_mae']):.2f}",
                'Conc R²': f"{np.mean(results[g]['conc_r2']):.4f} ± {np.std(results[g]['conc_r2']):.4f}",
                'Blank Acc': f"{np.mean(results[g]['blank_acc']):.4f} ± {np.std(results[g]['blank_acc']):.4f}"
            })
    df_reg = pd.DataFrame(reg_summary)
    print("\n【回归性能】")
    print(df_reg.to_string(index=False))

    # 显著性检验
    if len(results['E']['volt_mae']) >= 3 and len(results['F']['volt_mae']) >= 3:
        t_volt, p_volt = ttest_rel(results['E']['volt_mae'], results['F']['volt_mae'])
        t_conc, p_conc = ttest_rel(results['E']['conc_mae'], results['F']['conc_mae'])
        print(f"\n📈 物理正则化贡献 (E vs F): 电压MAE降低 {np.mean(results['F']['volt_mae'])-np.mean(results['E']['volt_mae']):.2f} mV, p={p_volt:.4f}; 浓度MAE降低 {np.mean(results['F']['conc_mae'])-np.mean(results['E']['conc_mae']):.2f} µM, p={p_conc:.4f}")
    if len(results['E']['volt_mae']) >= 3 and len(results['G']['volt_mae']) >= 3:
        t_volt, p_volt = ttest_rel(results['E']['volt_mae'], results['G']['volt_mae'])
        t_conc, p_conc = ttest_rel(results['E']['conc_mae'], results['G']['conc_mae'])
        print(f"📈 蒸馏贡献 (E vs G): 电压MAE差异 {np.mean(results['G']['volt_mae'])-np.mean(results['E']['volt_mae']):.2f} mV, p={p_volt:.4f}; 浓度MAE差异 {np.mean(results['G']['conc_mae'])-np.mean(results['E']['conc_mae']):.2f} µM, p={p_conc:.4f}")

    # 保存CSV
    df_cls.to_csv('ablation_classification.csv', index=False)
    df_reg.to_csv('ablation_regression.csv', index=False)

    # 绘制所有子模型的对比图
    plot_all_models(all_models_performance, n_runs)
    print("\n✅ 消融实验完成，结果已保存。")

# ==========================================
# Nature风格绘图：展示全部17个模型
# ==========================================
def plot_all_models(perf, n_runs):
    # 构建模型列表：顺序 A, B(5个), C(6个), D, E, F, G, H
    model_names = []
    acc_means = []
    acc_stds = []
    group_labels = []  # 用于分组着色

    # A组
    if perf['A']['names']:
        model_names.append(perf['A']['names'][0])
        acc_means.append(np.mean(perf['A_acc_list']))
        acc_stds.append(np.std(perf['A_acc_list']))
        group_labels.append('A')
    # B组
    b_names = perf['B']['names']
    b_acc_lists = perf['B_acc_lists']
    for name in b_names:
        model_names.append(name)
        acc_means.append(np.mean(b_acc_lists[name]))
        acc_stds.append(np.std(b_acc_lists[name]))
        group_labels.append('B')
    # C组
    c_names = perf['C']['names']
    c_acc_lists = perf['C_acc_lists']
    for name in c_names:
        model_names.append(name)
        acc_means.append(np.mean(c_acc_lists[name]))
        acc_stds.append(np.std(c_acc_lists[name]))
        group_labels.append('C')
    # D组
    if perf['D']['names']:
        model_names.append(perf['D']['names'][0])
        acc_means.append(np.mean(perf['D_acc_list']))
        acc_stds.append(np.std(perf['D_acc_list']))
        group_labels.append('D')
    # E组
    if perf['E']['names']:
        model_names.append(perf['E']['names'][0])
        acc_means.append(np.mean(perf['E_acc_list']))
        acc_stds.append(np.std(perf['E_acc_list']))
        group_labels.append('E')
    # F组
    if perf['F']['names']:
        model_names.append(perf['F']['names'][0])
        acc_means.append(np.mean(perf['F_acc_list']))
        acc_stds.append(np.std(perf['F_acc_list']))
        group_labels.append('F')
    # G组
    if perf['G']['names']:
        model_names.append(perf['G']['names'][0])
        acc_means.append(np.mean(perf['G_acc_list']))
        acc_stds.append(np.std(perf['G_acc_list']))
        group_labels.append('G')
    # H组
    if perf['H']['names']:
        model_names.append(perf['H']['names'][0])
        acc_means.append(np.mean(perf['H_acc_list']))
        acc_stds.append(np.std(perf['H_acc_list']))
        group_labels.append('H')

    # 颜色映射：每组不同色系
    group_colors = {
        'A': '#1f77b4',  # 蓝色
        'B': '#ff7f0e',  # 橙色
        'C': '#2ca02c',  # 绿色
        'D': '#d62728',  # 红色
        'E': '#9467bd',  # 紫色
        'F': '#8c564b',  # 棕色
        'G': '#e377c2',  # 粉色
        'H': '#7f7f7f'   # 灰色
    }
    bar_colors = [group_colors[g] for g in group_labels]

    # Nature风格设置
    plt.figure(figsize=(14, 7))
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.linewidth'] = 0.8

    x = np.arange(len(model_names))
    bars = plt.bar(x, acc_means, yerr=acc_stds, capsize=3, color=bar_colors, edgecolor='black', linewidth=0.5,
                   error_kw={'elinewidth': 1, 'capthick': 1})
    plt.xticks(x, model_names, rotation=45, ha='right', fontsize=9)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Classification Accuracy of All Models (Mean ± SD over 3 runs)', fontsize=14, fontweight='bold')
    plt.ylim(0, 1.05)

    # 标注每组最佳模型（在柱子上方加星号）
    # 找出每组内acc_means最大的索引
    group_indices = {}
    for i, g in enumerate(group_labels):
        if g not in group_indices:
            group_indices[g] = []
        group_indices[g].append(i)
    for g, indices in group_indices.items():
        if len(indices) > 1:
            best_idx = indices[np.argmax([acc_means[i] for i in indices])]
            plt.text(best_idx, acc_means[best_idx] + acc_stds[best_idx] + 0.02, '*', ha='center', fontsize=14, color='red')
        else:
            # 单模型组不加星号
            pass

    # 添加图例说明
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=group_colors[g], edgecolor='black', label=f'Group {g}') for g in group_colors]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig('ablation_all_models_nature_style.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 已生成全部模型对比图: ablation_all_models_nature_style.png")

if __name__ == "__main__":
    run_ablation_with_stats(n_runs=3)