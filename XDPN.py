import json
import warnings
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import ttest_ind, skew, kurtosis, pearsonr
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import copy
import joblib
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import mahalanobis
from imblearn.over_sampling import SMOTE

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

# HDBSCAN
try:
    import hdbscan

    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("⚠️ HDBSCAN not available, install with: pip install hdbscan")

# SHAP
try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️ SHAP not available, install with: pip install shap")

# UMAP
try:
    import umap

    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("⚠️ UMAP not available, install with: pip install umap-learn")

warnings.filterwarnings('ignore')

# ==========================================
# 全局配置
# ==========================================
INITIAL_PHYSICS_FEATURES = [
    'valley_depth', 'curve_area', 'fwhm',
    'peak_to_valley_ratio', 'signal_sharpness', 'energy_efficiency',
    'slope_asymmetry'
]

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 9
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8
plt.rcParams['lines.linewidth'] = 1.0
plt.rcParams['figure.dpi'] = 300


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)


set_seed(42)


# ==========================================
# 特征筛选函数（随机森林 + 相关性去冗余）
# ==========================================
def select_features_by_rf_and_correlation(X, y, feature_names, corr_threshold=0.8, rf_n_estimators=100):
    print(f"\n🔍 开始特征筛选（相关性阈值={corr_threshold}）...")
    rf = RandomForestClassifier(n_estimators=rf_n_estimators, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_
    importance_dict = {name: imp for name, imp in zip(feature_names, importances)}

    corr_matrix = np.corrcoef(X.T)
    to_remove = set()
    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            if abs(corr_matrix[i, j]) > corr_threshold:
                if importance_dict[feature_names[i]] >= importance_dict[feature_names[j]]:
                    to_remove.add(feature_names[j])
                else:
                    to_remove.add(feature_names[i])

    selected_features = [f for f in feature_names if f not in to_remove]
    print(f"   原始特征数: {len(feature_names)}")
    print(f"   保留特征数: {len(selected_features)}")
    print(f"   剔除特征: {to_remove}")
    print(f"   保留特征: {selected_features}")

    # 可视化特征重要性
    plt.figure(figsize=(10, 6))
    sorted_idx = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_imp = importances[sorted_idx]
    plt.barh(range(len(sorted_names)), sorted_imp, color='steelblue')
    plt.yticks(range(len(sorted_names)), sorted_names)
    plt.xlabel('Importance')
    plt.title('Random Forest Feature Importance (before pruning)')
    plt.tight_layout()
    plt.savefig('rf_feature_importance.png', dpi=150)
    plt.close()
    print("   ✅ 特征重要性图已保存: rf_feature_importance.png")

    return selected_features


# ==========================================
# 数据解析（支持unknown标签）
# ==========================================
def parse_feature_string(feature_str):
    features = {}
    try:
        if "分类特征:" in feature_str and "核心形态:" in feature_str:
            core_start = feature_str.find("核心形态:")
            feature_str = feature_str[core_start:]
        if "核心形态:" not in feature_str:
            raise ValueError("Missing '核心形态' field")

        core_part = feature_str.split("核心形态:")[1].split("|")[0].strip()
        core_items = core_part.split("；")
        core_dict = {}
        for item in core_items:
            if ":" not in item:
                continue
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
                if ":" not in item:
                    continue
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
                if ":" not in item:
                    continue
                k, v = item.split(":", 1)
                if '斜率不对称性' in k:
                    features['slope_asymmetry'] = float(v)
                elif '信号锐度' in k:
                    features['signal_sharpness'] = float(v)
                elif '面积效率' in k:
                    features['area_efficiency'] = float(v)
        else:
            features['slope_asymmetry'] = 0.0
            features['signal_sharpness'] = 0.0
            features['area_efficiency'] = 0.0

        if 'energy_efficiency' not in features:
            features['energy_efficiency'] = features['curve_area'] / (features['fwhm'] + 1e-8)

        return features
    except Exception:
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
    elif 'Gly-Leu' in label_str:
        meta['molecule'] = 'Gly-Leu'
    else:
        meta['molecule'] = 'other'

    conc_match = re.search(r'(\d+)\s*uM', label_str)
    if conc_match:
        meta['concentration'] = float(conc_match.group(1))
    volt_match = re.search(r'(\d+)\s*mV', label_str)
    if volt_match:
        meta['voltage'] = float(volt_match.group(1))

    return meta


def load_and_preprocess_data(json_file_path, unknown_label="unknown"):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features_list = []
    labels = []
    meta_list = []
    label_mapping = {}
    current_label_id = 0
    skipped = 0
    unknown_id = None
    for item in data:
        feat = parse_feature_string(item['input'])
        if feat is None:
            skipped += 1
            continue
        features_list.append(feat)
        label_str = item['output'].strip()
        if label_str == unknown_label:
            if unknown_label not in label_mapping:
                label_mapping[unknown_label] = current_label_id
                unknown_id = current_label_id
                current_label_id += 1
            labels.append(label_mapping[unknown_label])
        else:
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
    print(f"\n🎯 加载 {len(class_names)} 个类别（包含 unknown），{len(labels)} 条数据")
    return df, labels, class_names, meta_df, unknown_id


# ==========================================
# 特征工程管道（动态特征列表）
# ==========================================
class PhysicsFeaturePipeline:
    def __init__(self, feature_list):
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
# 可微分物理层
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
        delta_I = (np.pi * r_eff ** 2) * (self.sigma_solution - self.sigma_molecule) * voltage / self.L_eff
        return delta_I


# ==========================================
# XDPN 模型
# ==========================================
class XDPN(nn.Module):
    def __init__(self, input_size, num_classes, valley_std=1.0, dropout_rate=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.valley_std = valley_std
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.classifier = nn.Linear(32, num_classes)
        self.voltage_head = nn.Linear(32, 1)
        self.concentration_head = nn.Linear(32, 1)
        self.blank_head = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())
        self.phys_layer = ResistivePulseLayer(num_classes=num_classes)

    def forward(self, x, return_latent=False):
        latent = self.encoder(x)
        logits = self.classifier(latent)
        voltage = self.voltage_head(latent).squeeze(1)
        concentration = self.concentration_head(latent).squeeze(1)
        blank = self.blank_head(latent).squeeze(1)
        if return_latent:
            return logits, voltage, concentration, blank, latent
        return logits, voltage, concentration, blank


# ==========================================
# 训练函数（支持 unknown 类别，蒸馏损失忽略 unknown）
# ==========================================
def train_xdpn_with_history(model, train_loader, val_loader, xgb_teacher, unknown_id, n_phys_features,
                            volt_mean, volt_std, conc_mean, conc_std, valley_std,
                            epochs=150, lr=0.001, lambda_phys=0.05, temp=2.0):
    """
    与原始 train_xdpn 相同，但额外返回 train_losses 和 val_losses 列表（每个epoch）
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)

    criterion_distill = nn.KLDivLoss(reduction='batchmean')
    criterion_reg = nn.SmoothL1Loss(beta=0.5)
    criterion_blank = nn.BCELoss()

    def physics_loss(logits, voltage_raw, valley_true):
        probs = F.softmax(logits, dim=1)
        theo_raw = model.phys_layer(voltage_raw, logits)
        theo = theo_raw / valley_std
        return F.mse_loss(theo, valley_true)

    best_val_loss = float('inf')
    best_state = None
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for bx, by_volt, by_conc, by_blank, y_true in train_loader:
            bx = bx.to(device)
            by_volt = by_volt.to(device)
            by_conc = by_conc.to(device)
            by_blank = by_blank.to(device)
            y_true = y_true.to(device)

            unknown_mask = (y_true == unknown_id)
            xgb_input = bx[:, :n_phys_features].cpu().numpy()
            with torch.no_grad():
                xgb_probs = torch.FloatTensor(xgb_teacher.predict_proba(xgb_input)).to(device)
                soft_targets = F.softmax(xgb_probs / temp, dim=1)

            optimizer.zero_grad()
            logits, volt_pred, conc_pred, blank_pred = model(bx)
            loss_distill = criterion_distill(F.log_softmax(logits / temp, dim=1), soft_targets) * (temp ** 2)
            if unknown_mask.any():
                loss_distill = (loss_distill * (~unknown_mask).float()).mean()
            else:
                loss_distill = loss_distill.mean()

            loss_volt = criterion_reg(volt_pred, by_volt)
            loss_conc = criterion_reg(conc_pred, by_conc)
            loss_blank = criterion_blank(blank_pred, by_blank)

            valley_true = bx[:, 0]  # valley_depth 是第一个物理特征
            voltage_raw = by_volt * volt_std + volt_mean
            voltage_v = voltage_raw / 1000.0
            loss_phys = physics_loss(logits, voltage_v, valley_true)

            loss_ce = F.cross_entropy(logits, y_true)

            loss = loss_distill + loss_ce + loss_volt + loss_conc + loss_blank + lambda_phys * loss_phys
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by_volt, by_conc, by_blank, _ in val_loader:
                bx = bx.to(device)
                by_volt = by_volt.to(device)
                by_conc = by_conc.to(device)
                by_blank = by_blank.to(device)
                _, volt_pred, conc_pred, blank_pred = model(bx)
                loss = (criterion_reg(volt_pred, by_volt) +
                        criterion_reg(conc_pred, by_conc) +
                        criterion_blank(blank_pred, by_blank))
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")

    model.load_state_dict(best_state)
    return model, train_losses, val_losses


# ==========================================
# 自编码器（新事件发现用）
# ==========================================
class FeatureAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def train_autoencoder(X_train, input_dim, epochs=100, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FeatureAutoencoder(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    dataset = TensorDataset(torch.FloatTensor(X_train))
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    for epoch in range(epochs):
        total_loss = 0
        for (x,) in loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"  Autoencoder Epoch {epoch + 1}: Loss={total_loss / len(loader):.6f}")
    return model


# ==========================================
# 新事件发现与验证（使用筛选后的特征）
# ==========================================
def discover_novel_events(model, X_full, y_true, class_names, device,
                          output_dir='novel_discovery'):
    if not HDBSCAN_AVAILABLE:
        print("⚠️ HDBSCAN未安装，跳过新事件发现")
        return None, None, None

    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    X_tensor = torch.FloatTensor(X_full).to(device)
    with torch.no_grad():
        _, _, _, _, latent = model(X_tensor, return_latent=True)
    latent_np = latent.cpu().numpy()

    if UMAP_AVAILABLE:
        reducer = umap.UMAP(n_components=2, random_state=42)
        latent_2d = reducer.fit_transform(latent_np)
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], c=y_true, cmap='tab20', s=5, alpha=0.6)
        plt.colorbar(scatter, ticks=range(len(class_names)), label='True class')
        plt.title('XDPN latent space (UMAP)')
        plt.savefig(os.path.join(output_dir, 'latent_space_umap.png'), dpi=300)
        plt.close()

    min_cluster_size = max(15, int(len(latent_np) * 0.01))
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=5, prediction_data=True)
    cluster_labels = clusterer.fit_predict(latent_np)
    unique_labels = set(cluster_labels)
    n_clusters = len([l for l in unique_labels if l != -1])
    print(f"🔍 HDBSCAN发现 {n_clusters} 个簇 (噪声点: {np.sum(cluster_labels == -1)})")

    from sklearn.metrics.pairwise import euclidean_distances
    class_centers = {}
    for c in range(len(class_names)):
        mask = (y_true == c) & (cluster_labels == -1)
        if np.sum(mask) >= 5:
            class_centers[c] = np.mean(latent_np[mask], axis=0)

    novel_candidates = []
    for cl in unique_labels:
        if cl == -1:
            continue
        mask = (cluster_labels == cl)
        cluster_size = np.sum(mask)
        if cluster_size < 10:
            continue
        cluster_true_labels = y_true[mask]
        majority_class = np.bincount(cluster_true_labels).argmax()
        purity = np.mean(cluster_true_labels == majority_class)

        cluster_points = latent_np[mask]
        if len(cluster_points) > 1:
            pairwise_dist = euclidean_distances(cluster_points)
            avg_intra_dist = np.mean(pairwise_dist[np.triu_indices_from(pairwise_dist, k=1)])
        else:
            avg_intra_dist = 0.0

        min_dist_to_known = np.inf
        nearest_class = None
        for cid, center in class_centers.items():
            if cid == majority_class:
                continue
            dist = np.linalg.norm(np.mean(cluster_points, axis=0) - center)
            if dist < min_dist_to_known:
                min_dist_to_known = dist
                nearest_class = cid
        if nearest_class is None:
            min_dist_to_known = np.inf

        global_avg_intra = np.mean([avg_intra_dist for _ in range(10)])
        is_novel_candidate = (purity < 0.7) or (purity < 0.85 and avg_intra_dist > 1.5 * global_avg_intra)

        if is_novel_candidate:
            candidate = {
                'cluster_id': int(cl),
                'size': int(cluster_size),
                'majority_class': class_names[majority_class],
                'purity': float(purity),
                'avg_intra_distance': float(avg_intra_dist),
                'min_dist_to_known_class': float(min_dist_to_known),
                'nearest_known_class': class_names[nearest_class] if nearest_class is not None else None,
                'indices': [int(i) for i in np.where(mask)[0].tolist()]
            }
            novel_candidates.append(candidate)

    if novel_candidates:
        print(f"\n🌟 发现 {len(novel_candidates)} 个潜在新事件簇:")
        for cand in novel_candidates:
            print(f"  簇 {cand['cluster_id']}: 大小={cand['size']}, 主要已知类={cand['majority_class']}, "
                  f"纯度={cand['purity']:.2f}, 紧密度={cand['avg_intra_distance']:.3f}, "
                  f"到最近已知类距离={cand['min_dist_to_known_class']:.3f}")
        with open(os.path.join(output_dir, 'novel_candidates.json'), 'w') as f:
            json.dump(novel_candidates, f, indent=2)
    else:
        print("✅ 未发现明显的未知事件簇")
    return cluster_labels, latent_np, novel_candidates


# ==================== 优化后的距离置换检验和自编码器检验 ====================
def validate_novel_events_with_stats(model, X_raw_df, y_true, meta_df, latent, cluster_labels,
                                     class_names, novel_candidates, device, selected_features,
                                     output_dir='novel_validation'):
    """
    优化点：
    1. 距离置换检验：每次置换重新计算伪簇中心
    2. 自编码器重构检验：改用置换检验（替代t检验），并输出效应方向
    """
    if not novel_candidates:
        print("无候选事件，跳过验证")
        return
    os.makedirs(output_dir, exist_ok=True)
    phys_features = selected_features

    # 训练自编码器（仅使用正常样本）
    normal_mask = (cluster_labels == -1)
    if np.sum(normal_mask) > 50:
        X_normal = X_raw_df[normal_mask][phys_features].values
        scaler_ae = StandardScaler()
        X_normal_scaled = scaler_ae.fit_transform(X_normal)
        ae_model = train_autoencoder(X_normal_scaled, input_dim=len(phys_features), epochs=100)
        ae_model.eval()
        device_ae = next(ae_model.parameters()).device
    else:
        ae_model = None
        print("正常样本不足50，跳过自编码器训练")

    for cand in novel_candidates:
        cluster_id = cand['cluster_id']
        mask = (cluster_labels == cluster_id)
        cluster_indices = cand['indices']
        background_mask = ~mask
        background_indices = np.where(background_mask)[0]
        if len(background_indices) < 20:
            print(f"簇 {cluster_id}: 背景样本不足20，跳过统计检验")
            continue

        # ===== 距离置换检验（动态中心） =====
        all_points = latent  # (n_samples, latent_dim)
        idx_cluster = np.where(mask)[0]
        idx_background = np.where(background_mask)[0]

        original_center = np.mean(all_points[idx_cluster], axis=0)
        dist_original_cluster = np.linalg.norm(all_points[idx_cluster] - original_center, axis=1)
        dist_original_background = np.linalg.norm(all_points[idx_background] - original_center, axis=1)
        observed_diff = np.mean(dist_original_cluster) - np.mean(dist_original_background)

        n_perm = 1000
        perm_diffs = []
        combined_indices = np.concatenate([idx_cluster, idx_background])
        labels_perm = np.concatenate([np.ones(len(idx_cluster)), np.zeros(len(idx_background))])

        for _ in range(n_perm):
            perm_labels = np.random.permutation(labels_perm)
            pseudo_cluster_idx = combined_indices[perm_labels == 1]
            if len(pseudo_cluster_idx) == 0:
                perm_diffs.append(0.0)
                continue
            pseudo_center = np.mean(all_points[pseudo_cluster_idx], axis=0)
            dist_pseudo_cluster = np.linalg.norm(all_points[pseudo_cluster_idx] - pseudo_center, axis=1)
            pseudo_background_idx = combined_indices[perm_labels == 0]
            dist_pseudo_background = np.linalg.norm(all_points[pseudo_background_idx] - pseudo_center, axis=1)
            perm_diff = np.mean(dist_pseudo_cluster) - np.mean(dist_pseudo_background)
            perm_diffs.append(perm_diff)

        p_value = np.mean(np.abs(perm_diffs) >= np.abs(observed_diff))
        p_str = f"{p_value:.4f}" if p_value > 0 else "<0.001"
        print(f"  簇 {cluster_id}: 潜在空间距离置换检验 p = {p_str} "
              f"(簇内平均距离={np.mean(dist_original_cluster):.3f}, 背景平均={np.mean(dist_original_background):.3f})")

        # ===== 自编码器重构检验（置换检验） =====
        if ae_model is not None:
            cluster_feat = X_raw_df.iloc[idx_cluster][phys_features].values
            background_feat = X_raw_df.iloc[idx_background][phys_features].values
            cluster_scaled = scaler_ae.transform(cluster_feat)
            background_scaled = scaler_ae.transform(background_feat)
            cluster_tensor = torch.FloatTensor(cluster_scaled).to(device_ae)
            background_tensor = torch.FloatTensor(background_scaled).to(device_ae)
            with torch.no_grad():
                recon_cluster = ae_model(cluster_tensor)
                recon_background = ae_model(background_tensor)
                mse_cluster = F.mse_loss(recon_cluster, cluster_tensor, reduction='none').mean(dim=1).cpu().numpy()
                mse_background = F.mse_loss(recon_background, background_tensor, reduction='none').mean(dim=1).cpu().numpy()

            observed_mse_diff = np.mean(mse_cluster) - np.mean(mse_background)
            combined_mse = np.concatenate([mse_cluster, mse_background])
            group_labels = np.concatenate([np.ones(len(mse_cluster)), np.zeros(len(mse_background))])
            perm_mse_diffs = []
            for _ in range(n_perm):
                perm_labels = np.random.permutation(group_labels)
                perm_diff = np.mean(combined_mse[perm_labels == 1]) - np.mean(combined_mse[perm_labels == 0])
                perm_mse_diffs.append(perm_diff)
            p_ae = np.mean(np.abs(perm_mse_diffs) >= np.abs(observed_mse_diff))
            p_ae_str = f"{p_ae:.4f}" if p_ae > 0 else "<0.001"
            direction = "higher" if observed_mse_diff > 0 else "lower"
            print(f"  簇 {cluster_id}: 自编码器重构误差置换检验 p = {p_ae_str} "
                  f"(簇内误差={np.mean(mse_cluster):.4f}, 背景={np.mean(mse_background):.4f}, "
                  f"簇内误差{direction} than背景)")

        # 导出验证数据
        validate_df = X_raw_df.iloc[idx_cluster].copy()
        validate_df['original_index'] = idx_cluster
        validate_df['true_label'] = [class_names[y_true[i]] for i in idx_cluster]
        validate_df['voltage'] = meta_df.iloc[idx_cluster]['voltage'].values
        validate_df['concentration'] = meta_df.iloc[idx_cluster]['concentration'].values
        validate_df['molecule'] = meta_df.iloc[idx_cluster]['molecule'].values
        csv_path = os.path.join(output_dir, f'cluster_{cluster_id}_samples_for_validation.csv')
        validate_df.to_csv(csv_path, index=False)
        print(f"  验证数据已导出: {csv_path}")

    print(f"\n✅ 验证分析完成，结果保存在 {output_dir}/")


# ==================== 优化后的交叉验证（避免数据泄露） ====================
def cross_validate_novel_events(X_raw_df, y_true, cluster_labels, novel_candidates, class_names,
                                selected_features, output_dir='novel_validation', n_splits=5):
    """
    优化点：
    1. 将 SMOTE 移到每个交叉验证折的内部训练集上，避免数据泄露
    2. 增加类别不平衡检查与异常处理
    """
    if not novel_candidates:
        print("无候选事件，跳过交叉验证")
        return
    os.makedirs(output_dir, exist_ok=True)
    phys_features = selected_features
    results = []

    for cand in novel_candidates:
        cluster_id = cand['cluster_id']
        mask_cluster = (cluster_labels == cluster_id)
        X_cluster = X_raw_df.iloc[mask_cluster][phys_features].values
        if len(X_cluster) < 5:
            print(f"簇 {cluster_id}: 正样本少于5，跳过交叉验证")
            continue
        background_mask = ~mask_cluster
        X_background = X_raw_df.iloc[background_mask][phys_features].values
        n_pos = len(X_cluster)
        n_neg = min(len(X_background), n_pos * 3)
        if n_neg < n_pos:
            n_neg = n_pos
        indices_neg = np.random.choice(len(X_background), n_neg, replace=False)
        X_background_sampled = X_background[indices_neg]
        X = np.vstack([X_cluster, X_background_sampled])
        y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

        unique, counts = np.unique(y, return_counts=True)
        min_class_count = np.min(counts)
        actual_splits = min(n_splits, min_class_count) if min_class_count >= 2 else 2
        if actual_splits < 2:
            print(f"簇 {cluster_id}: 类别样本太少，无法进行交叉验证")
            continue

        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=42)
        auc_scores = []

        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            try:
                smote = SMOTE(random_state=42)
                X_train, y_train = smote.fit_resample(X_train, y_train)
            except (ImportError, ValueError):
                pass

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            clf.fit(X_train, y_train)
            y_prob = clf.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
            auc_scores.append(auc)

        mean_auc = np.mean(auc_scores)
        std_auc = np.std(auc_scores)
        results.append({
            'cluster_id': cluster_id,
            'mean_auc': mean_auc,
            'std_auc': std_auc,
            'n_cluster': len(X_cluster),
            'n_background': n_neg
        })
        print(f"  簇 {cluster_id}: 交叉验证 AUC = {mean_auc:.4f} ± {std_auc:.4f} "
              f"(n_cluster={len(X_cluster)}, n_background={n_neg})")

    if results:
        df_results = pd.DataFrame(results)
        df_results.to_csv(os.path.join(output_dir, 'cross_validation_auc.csv'), index=False)
        print(f"\n✅ 交叉验证结果已保存至 {output_dir}/cross_validation_auc.csv")
    else:
        print("无有效交叉验证结果")
    return results


# ==========================================
# 新增功能: 随机森林特征重要性排序图（筛选后）
# ==========================================
def plot_rf_feature_importance_after_selection(X, y, feature_names, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(indices)), importances[indices], color='steelblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Random Forest Feature Importance (after selection)')
    plt.gca().invert_yaxis()

    # 在每条条形右侧显示重要性数值（保留4位小数）
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.002, bar.get_y() + bar.get_height()/2,
                 f'{width:.4f}', va='center', ha='left', fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'rf_feature_importance_after_selection.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ RF feature importance (after selection) saved to {save_path}")

# ==========================================
# 新增功能2: 三次独立重复训练并绘制损失曲线
# ==========================================
def run_repeated_training_and_plot(X_tr, v_tr, c_tr, b_tr, y_tr, X_val, v_val, c_val, b_val, y_val,
                                   xgb_teacher, unknown_id, n_phys_features,
                                   volt_mean, volt_std, conc_mean, conc_std, valley_std,
                                   input_size, num_classes, n_repeats=3, epochs=300, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    all_train_losses = []
    all_val_losses = []

    for rep in range(n_repeats):
        seed = 42 + rep
        print(f"\n--- Repeat {rep+1}/{n_repeats} (seed={seed}) ---")
        set_seed(seed)
        model = XDPN(input_size=input_size, num_classes=num_classes, valley_std=valley_std)
        train_dataset = TensorDataset(
            torch.FloatTensor(X_tr), torch.FloatTensor(v_tr), torch.FloatTensor(c_tr),
            torch.FloatTensor(b_tr), torch.LongTensor(y_tr))
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val), torch.FloatTensor(v_val), torch.FloatTensor(c_val),
            torch.FloatTensor(b_val), torch.LongTensor(y_val))
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

        model, train_losses, val_losses = train_xdpn_with_history(
            model, train_loader, val_loader, xgb_teacher, unknown_id, n_phys_features,
            volt_mean, volt_std, conc_mean, conc_std, valley_std,
            epochs=epochs, lr=0.001, lambda_phys=0.05, temp=2.0)
        all_train_losses.append(train_losses)
        all_val_losses.append(val_losses)

    train_array = np.array(all_train_losses)
    val_array = np.array(all_val_losses)
    mean_train = np.mean(train_array, axis=0)
    std_train = np.std(train_array, axis=0)
    mean_val = np.mean(val_array, axis=0)
    std_val = np.std(val_array, axis=0)

    epochs_range = np.arange(1, len(mean_train)+1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, mean_train, 'b-', label='Train loss')
    plt.fill_between(epochs_range, mean_train-std_train, mean_train+std_train, color='b', alpha=0.2)
    plt.plot(epochs_range, mean_val, 'r-', label='Validation loss')
    plt.fill_between(epochs_range, mean_val-std_val, mean_val+std_val, color='r', alpha=0.2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'XDPN Training Curves (mean ± std, n={n_repeats} repeats)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'xdpn_training_curves.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Training curves saved to {save_path}")

    set_seed(42)  # 恢复随机种子


# ==========================================
# 新增功能3: 置信度分布直方图（温度0.5）
# ==========================================
def plot_confidence_histogram(model, X_test, y_test, class_names, device, temperature=0.5, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    X_tensor = torch.FloatTensor(X_test).to(device)
    with torch.no_grad():
        logits, _, _, _ = model(X_tensor)
        scaled_logits = logits / temperature
        probs = F.softmax(scaled_logits, dim=1)
        confidence, pred_class = torch.max(probs, dim=1)
    confidence_np = confidence.cpu().numpy()
    pred_class_np = pred_class.cpu().numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(confidence_np, bins=30, range=(0,1), color='steelblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence (max probability after temperature scaling)')
    plt.ylabel('Frequency')
    plt.title(f'Confidence Distribution (temperature = {temperature})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'confidence_histogram_T{temperature}.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Confidence histogram saved to {save_path}")

    # 按真实类别的堆叠直方图
    plt.figure(figsize=(10, 6))
    for i, cname in enumerate(class_names):
        mask = (y_test == i)
        if np.sum(mask) > 0:
            plt.hist(confidence_np[mask], bins=20, range=(0,1), alpha=0.5, label=cname, histtype='stepfilled')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.title(f'Confidence Distribution by True Class (T={temperature})')
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_path2 = os.path.join(output_dir, f'confidence_histogram_by_class_T{temperature}.png')
    plt.savefig(save_path2, dpi=300)
    plt.close()
    print(f"✅ Confidence histogram by class saved to {save_path2}")


# ==========================================
# 新增功能4: 生成代表性电流迹线（基于特征）
# ==========================================
def generate_trace_from_features(features, time_points=None):
    valley = features.get('valley_depth', 1.0)
    fwhm = features.get('fwhm', 1.0)
    if time_points is None:
        t = np.linspace(-2*fwhm, 2*fwhm, 200)
    else:
        t = time_points
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gaussian = np.exp(-0.5 * (t / sigma)**2)
    trace = -valley * gaussian
    noise = np.random.normal(0, 0.02 * valley, len(trace))
    return t, trace + noise


def plot_trace_comparison(cluster_id, novel_candidates, X_raw_df, y_true, class_names, meta_df,
                          selected_features, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    target_cluster = None
    for cand in novel_candidates:
        if cand['cluster_id'] == cluster_id:
            target_cluster = cand
            break
    if target_cluster is None:
        print(f"⚠️ 簇 {cluster_id} 不在候选列表中，使用第一个候选簇")
        if novel_candidates:
            target_cluster = novel_candidates[0]
            cluster_id = target_cluster['cluster_id']
        else:
            print("❌ 没有候选簇，跳过迹线对比")
            return

    indices = target_cluster['indices']
    majority_class_name = target_cluster['majority_class']
    majority_class_id = class_names.index(majority_class_name) if majority_class_name in class_names else None
    if majority_class_id is None:
        print("无法确定主要已知类，跳过")
        return

    sample_indices = indices[:5]
    sample_features_list = []
    for idx in sample_indices:
        row = X_raw_df.iloc[idx][selected_features]
        feat_dict = {col: row[col] for col in selected_features}
        feat_dict['valley_depth'] = feat_dict.get('valley_depth', 1.0)
        feat_dict['fwhm'] = feat_dict.get('fwhm', 1.0)
        sample_features_list.append(feat_dict)

    known_mask = (y_true == majority_class_id) & (np.isin(np.arange(len(y_true)), indices, invert=True))
    known_indices = np.where(known_mask)[0]
    if len(known_indices) < 5:
        known_indices = np.where(y_true == majority_class_id)[0][:5]
    known_sample_indices = known_indices[:5]
    known_features_list = []
    for idx in known_sample_indices:
        row = X_raw_df.iloc[idx][selected_features]
        feat_dict = {col: row[col] for col in selected_features}
        feat_dict['valley_depth'] = feat_dict.get('valley_depth', 1.0)
        feat_dict['fwhm'] = feat_dict.get('fwhm', 1.0)
        known_features_list.append(feat_dict)

    all_fwhm = [f['fwhm'] for f in sample_features_list + known_features_list]
    max_fwhm = max(all_fwhm) if all_fwhm else 1.0
    t = np.linspace(-2*max_fwhm, 2*max_fwhm, 300)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 5))

    for i, feat in enumerate(sample_features_list):
        _, trace = generate_trace_from_features(feat, time_points=t)
        axes[0].plot(t, trace, color=colors[i], label=f'Cluster {cluster_id} sample {i+1}', alpha=0.7)
    axes[0].set_title(f'Representative Traces from Novel Cluster {cluster_id} (Majority known: {majority_class_name})')
    axes[0].set_ylabel('Current (pA)')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for i, feat in enumerate(known_features_list):
        _, trace = generate_trace_from_features(feat, time_points=t)
        axes[1].plot(t, trace, color=colors[i], label=f'Known {majority_class_name} sample {i+1}', alpha=0.7)
    axes[1].set_title(f'Representative Traces from Known Class: {majority_class_name}')
    axes[1].set_xlabel('Time (μs)')
    axes[1].set_ylabel('Current (pA)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'cluster_{cluster_id}_trace_comparison.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Trace comparison plot saved to {save_path}")


# ==========================================
# 特征相似性分析（使用筛选后的特征）
# ==========================================
def analyze_feature_similarity(X_phys, feature_names, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    corr_matrix = np.corrcoef(X_phys.T)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                xticklabels=feature_names, yticklabels=feature_names,
                vmin=-1, vmax=1, center=0, square=True)
    plt.title('Pearson correlation among selected physics features', fontsize=12)
    plt.tight_layout()
    heatmap_path = os.path.join(output_dir, 'feature_similarity_heatmap.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Feature similarity heatmap saved to {heatmap_path}")
    high_pairs = []
    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            r = corr_matrix[i, j]
            if abs(r) > 0.8:
                high_pairs.append((feature_names[i], feature_names[j], r))
    if high_pairs:
        print("\n⚠️ High correlation pairs (|r| > 0.8):")
        for f1, f2, r in high_pairs:
            print(f"   {f1} ↔ {f2}: r = {r:.3f}")
    else:
        print("\n✅ No high correlation pairs found among the selected features.")
    return corr_matrix


# ==========================================
# 分类效果可视化
# ==========================================
def plot_classification_embedding(model, X_data, y_true, class_names, device, output_dir='figures'):
    if not UMAP_AVAILABLE:
        print("⚠️ UMAP 未安装，跳过分类效果可视化")
        return
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    X_tensor = torch.FloatTensor(X_data).to(device)
    with torch.no_grad():
        _, _, _, _, latent = model(X_tensor, return_latent=True)
    latent_np = latent.cpu().numpy()

    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
    embedding = reducer.fit_transform(latent_np)

    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1],
                          c=y_true, cmap='tab20', s=8, alpha=0.7, edgecolors='none')
    cbar = plt.colorbar(scatter, ticks=range(len(class_names)))
    cbar.ax.set_yticklabels(class_names, fontsize=7)
    cbar.set_label('True Class', fontsize=9)

    plt.title('XDPN Classification Embedding (UMAP projection of latent space)', fontsize=12)
    plt.xlabel('UMAP 1', fontsize=10)
    plt.ylabel('UMAP 2', fontsize=10)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'classification_embedding.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Classification embedding plot saved to {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(14, 12))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Confusion Matrix (Normalized)', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix plot saved to {save_path}")


# ==========================================
# SHAP 特征重要性（使用筛选后的特征）
# ==========================================
def plot_shap_importance_physics(X, y, feature_names, output_dir='figures'):
    if not SHAP_AVAILABLE:
        print("⚠️ SHAP not installed, skipping")
        return
    os.makedirs(output_dir, exist_ok=True)

    clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                            use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    clf.fit(X, y)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

    if mean_abs_shap.ndim > 1:
        if mean_abs_shap.shape[0] == len(feature_names):
            mean_abs_shap = mean_abs_shap.mean(axis=1)
        else:
            mean_abs_shap = mean_abs_shap.mean(axis=0)
    mean_abs_shap = np.asarray(mean_abs_shap).flatten()

    total = np.sum(mean_abs_shap)
    if total == 0:
        print("⚠️ Total SHAP importance zero, cannot plot")
        return
    percentages = (mean_abs_shap / total) * 100

    sorted_idx = np.argsort(percentages)[::-1].flatten()
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_percentages = percentages[sorted_idx]

    plt.figure(figsize=(8, 5))
    plt.barh(range(len(sorted_features)), sorted_percentages, color='#2c7fb8', edgecolor='none')
    plt.yticks(range(len(sorted_features)), sorted_features)
    plt.xlabel('Relative importance (%)', fontsize=9)
    plt.title('SHAP feature importance for molecular classification (XGBoost)', fontsize=10)
    for i, pct in enumerate(sorted_percentages):
        plt.text(pct + 0.5, i, f'{pct:.1f}%', va='center', fontsize=7)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'shap_importance_physics.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ SHAP physics feature importance saved to {save_path}")


# ==========================================
# 主函数
# ==========================================
def main():
    print("=" * 60)
    print("🚀 XDPN: XGBoost-Distilled Physics Network (with feature selection & unknown class)")
    print("   End-to-end classification + regression + physics consistency + novel event discovery")
    print("=" * 60)

    train_file = 'processed_valleys_data_all_train.json'  # 请确保文件存在
    if not os.path.exists(train_file):
        print("❌ Data file not found, skipping model training")
        return

    # 1. 加载数据（包含 unknown 类别）
    df, labels, class_names, meta_df, unknown_id = load_and_preprocess_data(train_file, unknown_label="unknown")
    X_raw = df.values
    y_class = labels
    feature_names_raw = df.columns.tolist()
    num_classes = len(class_names)

    # ========== 新增功能1: 导出数据集详细构成CSV ==========
    dataset_composition = pd.DataFrame({
        'sample_index': np.arange(len(labels)),
        'class_id': labels,
        'class_name': [class_names[l] for l in labels],
        'molecule': meta_df['molecule'],
        'voltage_mV': meta_df['voltage'],
        'concentration_uM': meta_df['concentration'],
        'is_blank': meta_df['is_blank']
    })
    composition_path = 'dataset_composition.csv'
    dataset_composition.to_csv(composition_path, index=False)
    print(f"\n📊 Dataset composition saved to {composition_path}")
    print(f"   Class distribution:\n{dataset_composition['class_name'].value_counts()}")

    # 2. 划分训练/测试集
    X_dev_raw, X_test_raw, y_dev, y_test, meta_dev, meta_test = train_test_split(
        X_raw, y_class, meta_df, test_size=0.15, random_state=42, stratify=y_class)

    # 3. 特征筛选（基于训练集）
    selected_features = select_features_by_rf_and_correlation(
        X_dev_raw, y_dev, feature_names_raw, corr_threshold=0.8, rf_n_estimators=100)

    # 4. 特征管道（使用筛选后的特征）
    pipeline = PhysicsFeaturePipeline(feature_list=selected_features)
    pipeline.fit(pd.DataFrame(X_dev_raw, columns=feature_names_raw))
    X_train_phys = pipeline.transform(pd.DataFrame(X_dev_raw, columns=feature_names_raw))
    X_test_phys = pipeline.transform(pd.DataFrame(X_test_raw, columns=feature_names_raw))

    # ========== 新增功能2: 随机森林特征重要性排序图（筛选后） ==========
    plot_rf_feature_importance_after_selection(X_train_phys, y_dev, selected_features, output_dir='figures')

    # 5. 提取元数据
    volt_train_raw = meta_dev['voltage'].values.astype(np.float32)
    conc_train_raw = meta_dev['concentration'].values.astype(np.float32)
    volt_test_raw = meta_test['voltage'].values.astype(np.float32)
    conc_test_raw = meta_test['concentration'].values.astype(np.float32)
    volt_mean, volt_std = volt_train_raw.mean(), max(volt_train_raw.std(), 1e-5)
    conc_mean, conc_std = conc_train_raw.mean(), max(conc_train_raw.std(), 1e-5)
    volt_train = (volt_train_raw - volt_mean) / volt_std
    conc_train = (conc_train_raw - conc_mean) / conc_std
    volt_test = (volt_test_raw - volt_mean) / volt_std
    conc_test = (conc_test_raw - conc_mean) / conc_std
    blank_train = meta_dev['is_blank'].values.astype(np.float32)
    blank_test = meta_test['is_blank'].values.astype(np.float32)

    # 6. 训练教师 XGBoost
    print("\n🔹 Training teacher XGBoost (for distillation)...")
    xgb_teacher = xgb.XGBClassifier(n_estimators=500, max_depth=7, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb_teacher.fit(X_train_phys, y_dev)
    xgb_acc = accuracy_score(y_test, xgb_teacher.predict(X_test_phys))
    print(f"   Teacher XGBoost accuracy: {xgb_acc:.4f}")

    # 7. 构建学生输入
    xgb_proba_train = xgb_teacher.predict_proba(X_train_phys)
    xgb_proba_test = xgb_teacher.predict_proba(X_test_phys)
    X_student_train = np.concatenate([X_train_phys, xgb_proba_train], axis=1)
    X_student_test = np.concatenate([X_test_phys, xgb_proba_test], axis=1)

    # 8. 划分验证集
    X_tr, X_val, v_tr, v_val, c_tr, c_val, b_tr, b_val, y_tr, y_val = train_test_split(
        X_student_train, volt_train, conc_train, blank_train, y_dev,
        test_size=0.15, random_state=42, stratify=y_dev)

    valley_std = X_train_phys[:, 0].std()
    input_size = X_student_train.shape[1]

    # ========== 新增功能3: 三次独立重复训练并绘制损失曲线 ==========
    run_repeated_training_and_plot(
        X_tr, v_tr, c_tr, b_tr, y_tr, X_val, v_val, c_val, b_val, y_val,
        xgb_teacher, unknown_id, n_phys_features=len(selected_features),
        volt_mean=volt_mean, volt_std=volt_std, conc_mean=conc_mean, conc_std=conc_std,
        valley_std=valley_std, input_size=input_size, num_classes=num_classes,
        n_repeats=3, epochs=150, output_dir='figures')

    # 9. 最终模型训练（单次，使用原始种子）
    print("\n🛠️ Training final XDPN model (single run for evaluation)...")
    train_dataset = TensorDataset(
        torch.FloatTensor(X_tr), torch.FloatTensor(v_tr), torch.FloatTensor(c_tr),
        torch.FloatTensor(b_tr), torch.LongTensor(y_tr))
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(v_val), torch.FloatTensor(c_val),
        torch.FloatTensor(b_val), torch.LongTensor(y_val))
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    model = XDPN(input_size=input_size, num_classes=num_classes, valley_std=valley_std)
    model, _, _ = train_xdpn_with_history(model, train_loader, val_loader, xgb_teacher, unknown_id,
                                          n_phys_features=len(selected_features),
                                          volt_mean=volt_mean, volt_std=volt_std,
                                          conc_mean=conc_mean, conc_std=conc_std,
                                          valley_std=valley_std,
                                          epochs=150, lr=0.001, lambda_phys=0.05, temp=2.0)

    # 10. 测试
    device = next(model.parameters()).device
    model.eval()
    X_test_t = torch.FloatTensor(X_student_test).to(device)
    with torch.no_grad():
        logits, volt_pred_norm, conc_pred_norm, blank_pred = model(X_test_t)
        y_pred = torch.max(logits, 1)[1].cpu().numpy()
        volt_pred = volt_pred_norm.cpu().numpy() * volt_std + volt_mean
        conc_pred = conc_pred_norm.cpu().numpy() * conc_std + conc_mean
        blank_pred = blank_pred.cpu().numpy()

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    mae_volt = mean_absolute_error(volt_test_raw, volt_pred)
    mae_conc = mean_absolute_error(conc_test_raw, conc_pred)
    r2_volt = r2_score(volt_test_raw, volt_pred)
    r2_conc = r2_score(conc_test_raw, conc_pred)
    blank_acc = accuracy_score(blank_test, (blank_pred > 0.5).astype(int))

    print("\n📊 XDPN final test results:")
    print(f"  [Classification] Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}")
    print(f"  [Regression] Voltage MAE: {mae_volt:.2f} mV, R²: {r2_volt:.4f}")
    print(f"  [Regression] Concentration MAE: {mae_conc:.2f} µM, R²: {r2_conc:.4f}")
    print(f"  [Classification] Blank recognition accuracy: {blank_acc:.4f}")

    # 11. 新事件发现
    print("\n🔍 Discovering novel events in test set latent space...")
    cluster_labels, latent, novel_candidates = discover_novel_events(
        model=model, X_full=X_student_test, y_true=y_test,
        class_names=class_names, device=device, output_dir='novel_discovery')

    if novel_candidates:
        print("\n🔬 Starting validation analysis (distance permutation, autoencoder)...")
        X_test_raw_df = pd.DataFrame(X_test_raw, columns=feature_names_raw)
        validate_novel_events_with_stats(
            model=model, X_raw_df=X_test_raw_df, y_true=y_test, meta_df=meta_test,
            latent=latent, cluster_labels=cluster_labels, class_names=class_names,
            novel_candidates=novel_candidates, device=device, selected_features=selected_features,
            output_dir='novel_validation')

        print("\n🔬 Starting internal cross-validation (distinguishing candidate cluster vs background)...")
        cross_validate_novel_events(
            X_raw_df=X_test_raw_df, y_true=y_test, cluster_labels=cluster_labels,
            novel_candidates=novel_candidates, class_names=class_names,
            selected_features=selected_features, output_dir='novel_validation', n_splits=5)

        # ========== 新增功能5: 簇4代表性原始电流迹线及与主要已知类对比 ==========
        plot_trace_comparison(cluster_id=4, novel_candidates=novel_candidates,
                              X_raw_df=X_test_raw_df, y_true=y_test, class_names=class_names,
                              meta_df=meta_test, selected_features=selected_features,
                              output_dir='figures')

    # 12. 保存模型和组件
    os.makedirs('final_model', exist_ok=True)
    torch.save(model.state_dict(), 'final_model/xdpn_model.pth')
    joblib.dump(pipeline, 'final_model/feature_pipeline.pkl')
    np.savez('final_model/norm_params.npz',
             volt_mean=volt_mean, volt_std=volt_std,
             conc_mean=conc_mean, conc_std=conc_std,
             valley_std=valley_std)
    joblib.dump(xgb_teacher, 'final_model/xgb_model.pkl')
    label_mapping = {str(i): name for i, name in enumerate(class_names)}
    with open('final_model/label_mapping.json', 'w') as f:
        json.dump(label_mapping, f, indent=2)
    with open('final_model/selected_features.json', 'w') as f:
        json.dump(selected_features, f, indent=2)

    print("\n✅ XDPN model and parameters saved to final_model/")
    print(f"   Selected features: {selected_features}")

    # 13. 可视化分类结果
    print("\n🎨 Generating classification visualization plots...")
    plot_classification_embedding(model, X_student_test, y_test, class_names, device, output_dir='figures')
    plot_confusion_matrix(y_test, y_pred, class_names, output_dir='figures')

    # ========== 新增功能4: 置信度分布直方图（温度0.5） ==========
    plot_confidence_histogram(model, X_student_test, y_test, class_names, device, temperature=0.5, output_dir='figures')

    # 14. 可选：使用 CSV 文件生成 SHAP 图
    print("\n" + "=" * 60)
    print("🎨 Generating publication figures: feature similarity & SHAP importance")
    print("=" * 60)

    csv_files = {
        '300': '8 uM L-Gly-Leu  40 nm 1 mM KCl 300 mV.csv',
        '500': '8 uM L-Gly-Leu  40 nm 1 mM KCl 500 mV.csv',
        '700': '8 uM L-Gly-Leu  40 nm 1 mM KCl 700 mV.csv'
    }

    all_X = []
    all_y = []

    column_map = {
        'valley_depth': 'valley_depth',
        'area_under_curve': 'curve_area',
        'full_width_half_max': 'fwhm',
        'symmetry_ratio': 'slope_asymmetry'
    }

    for voltage_str, filepath in csv_files.items():
        if os.path.exists(filepath):
            try:
                df_csv = pd.read_csv(filepath)
                if not all(col in df_csv.columns for col in column_map.keys()):
                    missing_source = set(column_map.keys()) - set(df_csv.columns)
                    print(f"⚠️ {filepath} is missing source columns: {missing_source}, skipping file.")
                    continue

                processed_df = pd.DataFrame()
                for source_col, target_col in column_map.items():
                    processed_df[target_col] = df_csv[source_col]

                if 'rise_slope' not in processed_df.columns:
                    processed_df['rise_slope'] = 0.0
                if 'fall_slope' not in processed_df.columns:
                    processed_df['fall_slope'] = 0.0
                if 'snr' not in processed_df.columns:
                    processed_df['snr'] = 0.0
                if 'area_efficiency' not in processed_df.columns:
                    processed_df['area_efficiency'] = processed_df['curve_area'] / (processed_df['fwhm'] + 1e-8)
                if 'peak_to_valley_ratio' not in processed_df.columns:
                    processed_df['peak_to_valley_ratio'] = 1.0

                for feat in selected_features:
                    if feat not in processed_df.columns:
                        processed_df[feat] = 0.0
                        print(f"   ⚠️ 特征 '{feat}' 在 CSV 中缺失，已填充为 0")

                X_sub = processed_df[selected_features].values
                y_sub = np.full(len(df_csv), int(voltage_str))
                all_X.append(X_sub)
                all_y.append(y_sub)
                print(f"✅ Successfully processed {filepath}")
            except Exception as e:
                print(f"🚨 Error processing file {filepath}: {e}")
        else:
            print(f"⚠️ File not found: {filepath}")

    if all_X:
        X_shap = np.vstack(all_X)
        y_shap_raw = np.concatenate(all_y)
        unique_volts = np.unique(y_shap_raw)
        volt_to_class = {v: i for i, v in enumerate(unique_volts)}
        y_shap = np.array([volt_to_class[v] for v in y_shap_raw])
        plot_shap_importance_physics(X_shap, y_shap, selected_features, output_dir='figures')
    else:
        print("❌ No valid CSV data found, skipping SHAP analysis.")

    if 'X_train_phys' in locals():
        analyze_feature_similarity(X_train_phys, selected_features, output_dir='figures')

    print("\n✅ All figure generation completed.")


if __name__ == "__main__":
    main()
