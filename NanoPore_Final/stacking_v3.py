#!/usr/bin/env python3
"""
Final Comprehensive Analysis: Open-Set Recognition + Ablation + Multi-Seed + CPU Benchmark
Fixed:
- Energy score polarity: logsumexp without negation (higher = known)
- CPU single-sample latency benchmark for edge deployment
- enhanced_gsh_jgtd now receives seed parameter
- Mahalanobis score now uses per-class covariance (matches paper description)
- Cross-seed SHAP aggregation with mean/std and reliability curve
"""

import json, os, warnings, copy, time, sys, re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, roc_curve, silhouette_score,
                             confusion_matrix, classification_report)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
from scipy.spatial.distance import mahalanobis
from scipy.special import logsumexp
from scipy.stats import weibull_min, spearmanr
from scipy.stats import ttest_rel
from scipy.stats import wilcoxon
import umap
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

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

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

warnings.filterwarnings('ignore')

sys.path.insert(0, 'NanoPore_Final')
# ==========================================
# ---------- Configuration ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = 'NanoPore_Final/'
OUT_DIR = 'NanoPore_Final/'
np.random.seed(2026)
SEEDS = np.random.choice(range(1, 1001), size=10, replace=False).tolist()
PHYSICS_COLS = ['valley_depth', 'fwhm', 'peak_to_valley_ratio', 'snr',
                'slope_asymmetry', 'area_efficiency', 'rise_slope', 'voltage']
FILL_VOLTAGE = 500.0
OPENMAX_TAIL_SIZE = 20
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# Utility Functions
# ============================================================
def set_seed(seed):
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def parse_feature_string(feature_str):
    features = {}
    try:
        if "分类特征:" in feature_str and "核心形态:" in feature_str:
            feature_str = feature_str[feature_str.find("核心形态:"):]
        if "核心形态:" not in feature_str:
            return None
        core_part = feature_str.split("核心形态:")[1].split("|")[0].strip()
        core_items = core_part.split("；")
        core_dict = {}
        for item in core_items:
            if ":" not in item: continue
            k, v = item.split(":", 1)
            core_dict[k.strip()] = v.strip()
        features['valley_depth'] = float(core_dict.get('谷深(pA)', '0'))
        features['fwhm']          = float(core_dict.get('半高宽(μs)', '0'))
        features['peak_to_valley_ratio'] = float(core_dict.get('峰谷比', '1.0'))

        if "| 动力学:" in feature_str:
            dyn_part = feature_str.split("| 动力学:")[1].split("|")[0].strip()
            dyn_items = dyn_part.split("；")
            for item in dyn_items:
                if ":" not in item: continue
                k, v = item.split(":", 1)
                k = k.strip()
                if '上升斜率' in k: features['rise_slope'] = float(v)
        else:
            features['rise_slope'] = 0.0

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
                k = k.strip()
                if '斜率不对称性' in k: features['slope_asymmetry'] = float(v)
                elif '面积效率' in k: features['area_efficiency'] = float(v)
        else:
            features['slope_asymmetry'] = 0.0
            features['area_efficiency'] = 0.0

        return features
    except:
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


def safe_float(x):
    if isinstance(x, (np.floating, float)): return float(x)
    if isinstance(x, (np.integer, int)): return int(x)
    return x


# ============================================================
# Data Loading
# ============================================================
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
                if mol == 'unknown':
                    labels.append(-1)
                elif lbl not in label_map:
                    labels.append(-1)
                else:
                    labels.append(label_map[lbl])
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
        return X, y, recs, mols, v_arr.flatten()

    X_train, y_train, rec_train, mol_train, v_train = process(train_data, is_train=True)
    X_val, y_val, rec_val, mol_val, v_val = process(val_data, is_train=False)
    class_names = [k for k, v in sorted(label_map.items(), key=lambda x: x[1])]
    print(f"Train (known): {len(X_train)} samples, {len(class_names)} classes")
    print(f"Test  (independent): {len(X_val)} samples (incl. unknown)")
    return (X_train, y_train, rec_train, mol_train, v_train,
            X_val, y_val, rec_val, mol_val, v_val,
            class_names, label_map)


# ============================================================
# Models
# ============================================================
class XDPN_phys_only(nn.Module):
    def __init__(self, inp, n_cls, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(inp, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, 32), nn.GELU())
        self.clf = nn.Linear(32, n_cls)

    def forward(self, x, ret_lat=False):
        z = self.enc(x)
        logits = self.clf(z)
        return (logits, z) if ret_lat else logits


class XDPN_teacher_only(nn.Module):
    def __init__(self, inp, n_cls, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(inp, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, 32), nn.GELU())
        self.clf = nn.Linear(32, n_cls)

    def forward(self, x, ret_lat=False):
        z = self.enc(x)
        logits = self.clf(z)
        return (logits, z) if ret_lat else logits


class XDPN_stacking(nn.Module):
    def __init__(self, inp, n_cls, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(inp, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Linear(64, 32))
        self.clf = nn.Linear(32, n_cls)

    def forward(self, x, ret_lat=False):
        z = self.enc(x)
        logits = self.clf(z)
        return (logits, z) if ret_lat else logits

class XDPN_stacking_narrow(nn.Module):
    def __init__(self, inp, n_cls, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(inp, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, 32), nn.GELU())
        self.clf = nn.Linear(32, n_cls)

    def forward(self, x, ret_lat=False):
        z = self.enc(x)
        logits = self.clf(z)
        return (logits, z) if ret_lat else logits

# ============================================================
# Training
# ============================================================
def train_model(model, tr_ld, va_ld, epochs=300, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_acc, best_st = 0, None
    for ep in range(epochs):
        model.train()
        for bx, by in tr_ld:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            loss = ce(model(bx), by)
            opt.zero_grad();
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if (ep + 1) % 100 == 0:
            model.eval();
            ps, ts = [], []
            with torch.no_grad():
                for bx, by in va_ld:
                    ps.extend(model(bx.to(DEVICE)).argmax(1).cpu().numpy())
                    ts.extend(by.numpy())
            acc = accuracy_score(ts, ps)
            if acc > best_acc:
                best_acc = acc;
                best_st = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_st)
    return model


def get_teacher_probs_oof(X, y, groups, n_classes, seed):
    probs = np.zeros((len(X), n_classes), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    for ti, vi in gkf.split(X, y, groups):
        teacher = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                eval_metric='logloss', verbosity=0, n_jobs=1)
        teacher.fit(X[ti], y[ti])
        p = teacher.predict_proba(X[vi])
        if p.shape[1] == n_classes:
            probs[vi] = p
        else:
            for ci, c in enumerate(teacher.classes_):
                probs[vi, int(c)] = p[:, ci]
        probs[vi] /= probs[vi].sum(axis=1, keepdims=True)
    full_teacher = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                 eval_metric='logloss', verbosity=0, n_jobs=1)
    full_teacher.fit(X, y)
    return probs, full_teacher


def build_stacking_input(X_raw, teacher_probs):
    return np.hstack([X_raw, teacher_probs]).astype(np.float32)


# ============================================================
# Open-Set Detectors
# ============================================================
class OpenSetDetector:
    def __init__(self, model, device):
        self.model = model;
        self.device = device

    def get_logits_latents(self, X_tensor):
        self.model.eval()
        with torch.no_grad():
            logits, latents = self.model(X_tensor.to(self.device), ret_lat=True)
        return logits.cpu().numpy(), latents.cpu().numpy()

    def softmax_score(self, logits):
        probs = F.softmax(torch.from_numpy(logits).float(), dim=1).numpy()
        return probs.max(axis=1)

    def energy_score(self, logits, T=1.0):
        return T * logsumexp(logits / T, axis=1)

    def odin_score(self, X_tensor, T=1000, eps=0.0014):
        self.model.eval()
        X_adv = X_tensor.clone().detach().requires_grad_(True).to(self.device)
        logits = self.model(X_adv);
        scaled = logits / T
        probs = F.softmax(scaled, dim=1)
        max_prob, pred = probs.max(dim=1)
        loss = F.cross_entropy(scaled, pred)
        grad = torch.autograd.grad(loss, X_adv, retain_graph=False)[0]
        if grad is None: return probs.max(dim=1)[0].detach().cpu().numpy()
        perturbed = X_adv.data - eps * grad.sign()
        with torch.no_grad():
            logits_pert = self.model(perturbed)
            probs_pert = F.softmax(logits_pert / T, dim=1)
        return probs_pert.max(dim=1)[0].cpu().numpy()

    def mahalanobis_score(self, latents_train, y_train, latents_test):
        """Per-class Gaussian Mahalanobis distance (negative minimum distance)."""
        classes = np.unique(y_train)
        centroids = {}
        inv_covs = {}
        for c in classes:
            class_latents = latents_train[y_train == c]
            centroids[c] = class_latents.mean(axis=0)
            cov = np.cov(class_latents.T)
            # Adaptive damping based on eigenvalue range
            eigvals = np.linalg.eigvalsh(cov)
            damp = max(1e-4, abs(eigvals.min()) * 1e-3) if eigvals.min() > 0 else 1e-4
            cov_reg = cov + np.eye(cov.shape[0]) * damp
            inv_covs[c] = np.linalg.pinv(cov_reg)
        scores = np.full(len(latents_test), np.inf)
        for c in classes:
            d = np.array([mahalanobis(x, centroids[c], inv_covs[c]) for x in latents_test])
            scores = np.minimum(scores, d)
        return -scores  # higher = more in-distribution


def fit_openmax(logits, labels, n_classes, tail_size=20):
    means, params = [], []
    for c in range(n_classes):
        mask = labels == c
        cls_logits = logits[mask]
        if len(cls_logits) == 0:
            means.append(np.zeros(logits.shape[1]));
            params.append((1.0, 1.0));
            continue
        pred = cls_logits.argmax(1)
        correct = cls_logits[pred == c]
        if len(correct) < 5: correct = cls_logits
        mean_act = correct.mean(0);
        means.append(mean_act)
        dists = np.linalg.norm(correct - mean_act, axis=1)
        adapt_tail = min(tail_size, max(5, len(correct) // 5))
        tail_dists = np.sort(dists)[-adapt_tail:] if len(dists) >= adapt_tail else dists
        try:
            shape, _, scale = weibull_min.fit(tail_dists, floc=0)
        except:
            shape, scale = 1.0, 1.0
        params.append((shape, scale))
    return np.array(means), params


def openmax_score(logits, means, params):
    scores = np.zeros(len(logits), dtype=np.float32)
    for i, act in enumerate(logits):
        dists = np.linalg.norm(means - act, axis=1)
        w = np.array([np.exp(-((d / s) ** sh)) if s > 0 else 0.0
                      for (sh, s), d in zip(params, dists)])
        scores[i] = np.max(w)
    return scores


# ============================================================
# Evaluation Metrics
# ============================================================
def compute_oscr_correct(y_true_known, y_pred_known, scores_known, scores_unknown):
    correct = (y_true_known == y_pred_known).astype(float)
    all_scores = np.concatenate([scores_known, scores_unknown])
    thresholds = np.sort(np.unique(all_scores))
    fpr_list, ccr_list = [], []
    for t in thresholds:
        acc_known = scores_known >= t;
        rej_unknown = scores_unknown < t
        if acc_known.sum() == 0: continue
        ccr = correct[acc_known].mean()
        fpr = 1.0 - rej_unknown.mean()
        fpr_list.append(fpr);
        ccr_list.append(ccr)
    if len(fpr_list) < 2: return 0.0
    sorted_idx = np.argsort(fpr_list)
    fpr_arr = np.array(fpr_list)[sorted_idx]
    ccr_arr = np.array(ccr_list)[sorted_idx]
    return safe_float(np.trapz(ccr_arr, fpr_arr))


def fpr_at_95tpr(scores_known, scores_unknown):
    y = np.concatenate([np.ones(len(scores_known)), np.zeros(len(scores_unknown))])
    s = np.concatenate([scores_known, scores_unknown])
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.argmin(np.abs(tpr - 0.95))
    return safe_float(fpr[idx]), safe_float(roc_auc_score(y, s))


# ============================================================
# SHAP / Interpretability (now returns importance array)
# ============================================================
def shap_analysis(model, X_train_stack, y_train, class_names, seed, OUT_DIR):
    """Returns shap importance array for the GSH vs JGTD binary classification."""
    print("\n===== SHAP Analysis (GSH vs JGTD) =====")
    gsh_idx = jgtd_idx = None
    for i, n in enumerate(class_names):
        if 'gsh' in n.lower(): gsh_idx = i
        if 'jgtd' in n.lower() or 'jing gan' in n.lower(): jgtd_idx = i
    if gsh_idx is None or jgtd_idx is None: return None
    mask = (y_train == gsh_idx) | (y_train == jgtd_idx)
    X_bin = X_train_stack[mask];
    y_bin = (y_train[mask] == jgtd_idx).astype(int)
    X_bin_phys = X_bin[:, :len(PHYSICS_COLS)]
    xgb_model = XGBClassifier(n_estimators=200, max_depth=6, random_state=seed, verbosity=0)
    xgb_model.fit(X_bin_phys, y_bin)
    try:
        import shap
        explainer = shap.TreeExplainer(xgb_model)
        n_sample = min(200, len(X_bin_phys))
        rng = np.random.RandomState(seed)
        sample_idx = rng.choice(len(X_bin_phys), n_sample, replace=False)
        X_sample = X_bin_phys[sample_idx]
        shap_values = explainer.shap_values(X_sample)
        plt.figure(figsize=(8, 5))
        shap.summary_plot(shap_values, X_sample, feature_names=PHYSICS_COLS, show=False, color_bar=True)
        plt.title('SHAP Feature Importance: GSH vs JGTD', fontsize=14, pad=20)
        plt.tight_layout();
        plt.savefig(os.path.join(OUT_DIR, 'fig_shap_summary.png'), dpi=300);
        plt.close()
        imp = np.abs(shap_values).mean(0)
        top2_idx = np.argsort(imp)[-2:][::-1]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, fi in zip(axes, top2_idx):
            shap.dependence_plot(fi, shap_values, X_sample, feature_names=PHYSICS_COLS, ax=ax, show=False)
            ax.set_title(PHYSICS_COLS[fi])
        plt.tight_layout();
        plt.savefig(os.path.join(OUT_DIR, 'fig_shap_dependence.png'), dpi=300);
        plt.close()
        return imp  # array of shape (n_features,)
    except ImportError:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(xgb_model, X_bin_phys, y_bin, n_repeats=20, random_state=seed)
        imp, std = r.importances_mean, r.importances_std
        order = np.argsort(imp)[::-1]
        plt.figure(figsize=(8, 5))
        plt.barh([PHYSICS_COLS[i] for i in order], imp[order], xerr=std[order], color='steelblue')
        plt.xlabel('Permutation Importance');
        plt.title('Feature Importance (GSH vs JGTD)')
        plt.tight_layout();
        plt.savefig(os.path.join(OUT_DIR, 'fig_permutation_importance.png'), dpi=300);
        plt.close()
        return imp


def plot_score_distributions(scores_dict, OUT_DIR):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for ax, (method, (sk, su)) in zip(axes, scores_dict.items()):
        bins = 50
        ax.hist(sk, bins=bins, alpha=0.6, label='Known', density=True, color='#2ecc71')
        ax.hist(su, bins=bins, alpha=0.6, label='Unknown', density=True, color='#e74c3c')
        ax.set_title(method)
        ax.legend()
    plt.suptitle('Score Distributions: Known vs Unknown', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_score_distributions.png'), dpi=300)
    plt.close()


def plot_oscr_curves(scores_dict, y_test_known, pred_test_known, OUT_DIR):
    plt.figure(figsize=(8, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(scores_dict)))
    for (method, (sk, su)), c in zip(scores_dict.items(), colors):
        correct = (y_test_known == pred_test_known).astype(float)
        all_scores = np.concatenate([sk, su])
        thrs = np.sort(np.unique(all_scores))
        fpr_list, ccr_list = [], []
        for t in thrs:
            acc_known = sk >= t;
            rej_unknown = su < t
            if acc_known.sum() == 0: continue
            ccr = correct[acc_known].mean()
            fpr = 1.0 - rej_unknown.mean()
            fpr_list.append(fpr);
            ccr_list.append(ccr)
        if len(fpr_list) < 2: continue
        sort_idx = np.argsort(fpr_list)
        fpr_arr = np.array(fpr_list)[sort_idx]
        ccr_arr = np.array(ccr_list)[sort_idx]
        plt.plot(fpr_arr, ccr_arr, lw=2, label=method, color=c)
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate');
    plt.ylabel('Correct Classification Rate')
    plt.title('Open Set Classification Rate (OSCR)')
    plt.legend();
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_oscr_curves.png'), dpi=300)
    plt.close()


def plot_umap(latents_known, y_known, latents_unknown, class_names, OUT_DIR):
    print("  Computing UMAP projection...")
    combined = np.concatenate([latents_known, latents_unknown])
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=SEEDS[0])
    emb = reducer.fit_transform(combined)
    n_known = len(latents_known)
    plt.figure(figsize=(10, 8))
    unique_classes = np.unique(y_known)
    colors = sns.color_palette("husl", len(unique_classes))
    for i, cls in enumerate(unique_classes):
        mask = y_known == cls
        plt.scatter(emb[:n_known][mask, 0], emb[:n_known][mask, 1],
                    c=[colors[i]], label=class_names[cls], alpha=0.7, s=10)
    plt.scatter(emb[n_known:, 0], emb[n_known:, 1], c='gray', marker='x', alpha=0.3, s=10, label='Unknown')
    plt.legend(markerscale=2, fontsize=8)
    plt.title('UMAP Projection of Latent Space')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_umap.png'), dpi=300)
    plt.close()


def enhanced_gsh_jgtd(model, X_test_stack, y_test, class_names, seed, OUT_DIR):
    print("\n===== GSH vs JGTD Enhanced Analysis =====")
    gsh_idx = jgtd_idx = None
    for i, n in enumerate(class_names):
        if 'gsh' in n.lower(): gsh_idx = i
        if 'jgtd' in n.lower() or 'jing gan' in n.lower(): jgtd_idx = i
    if gsh_idx is None or jgtd_idx is None: return
    mask_g = y_test == gsh_idx
    mask_j = y_test == jgtd_idx
    if mask_g.sum() < 2 or mask_j.sum() < 2: return

    # --- 原有全局箱线图 ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, feat_idx in enumerate(range(min(4, len(PHYSICS_COLS)))):
        g_data = X_test_stack[mask_g, feat_idx]
        j_data = X_test_stack[mask_j, feat_idx]
        bp = axes[i].boxplot([g_data, j_data], labels=['GSH', 'JGTD'], patch_artist=True)
        bp['boxes'][0].set_facecolor('#3498db');
        bp['boxes'][1].set_facecolor('#e74c3c')
        axes[i].set_title(PHYSICS_COLS[feat_idx])
    plt.suptitle('GSH vs JGTD: Feature Distributions', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gsh_jgtd_boxplots.png'), dpi=300)
    plt.close()

    # --- 新增：峰谷比按电压分组分布 ---
    # 电压位于 PHYSICS_COLS 索引 7
    volt_idx = PHYSICS_COLS.index('voltage')
    pvr_idx = PHYSICS_COLS.index('peak_to_valley_ratio')
    g_volt = X_test_stack[mask_g, volt_idx]
    j_volt = X_test_stack[mask_j, volt_idx]
    g_pvr = X_test_stack[mask_g, pvr_idx]
    j_pvr = X_test_stack[mask_j, pvr_idx]
    # 将电压离散化到 300, 500, 700 mV（±100 mV 容差）
    volt_bins = [300, 500, 700]
    fig, ax = plt.subplots(figsize=(8, 6))
    width = 0.35
    x = np.arange(len(volt_bins))
    for i, v_center in enumerate(volt_bins):
        # GSH
        mask_gv = np.abs(g_volt - v_center) <= 100
        g_vals = g_pvr[mask_gv]
        bp_g = ax.boxplot(g_vals, positions=[i - width / 2], widths=width * 0.8,
                          patch_artist=True, showfliers=True, manage_ticks=False)
        for patch in bp_g['boxes']: patch.set_facecolor('#3498db')
        # JGTD
        mask_jv = np.abs(j_volt - v_center) <= 100
        j_vals = j_pvr[mask_jv]
        bp_j = ax.boxplot(j_vals, positions=[i + width / 2], widths=width * 0.8,
                          patch_artist=True, showfliers=True, manage_ticks=False)
        for patch in bp_j['boxes']: patch.set_facecolor('#e74c3c')
        if len(g_vals) > 0:
            ax.text(i - width / 2, np.median(g_vals), f'n={len(g_vals)}', ha='center', va='bottom', fontsize=8)
        if len(j_vals) > 0:
            ax.text(i + width / 2, np.median(j_vals), f'n={len(j_vals)}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{v} mV' for v in volt_bins])
    ax.set_ylabel('Peak-to-Valley Ratio')
    ax.set_title('Peak-to-Valley Ratio by Voltage: GSH vs JGTD')
    # 添加图例
    ax.legend([bp_g["boxes"][0], bp_j["boxes"][0]], ['GSH', 'JGTD'], loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gsh_jgtd_pvr_by_voltage.png'), dpi=300)
    plt.close()

    # --- 原有散点图 ---
    X_bin = np.vstack([X_test_stack[mask_g], X_test_stack[mask_j]])
    y_bin = np.array([0] * mask_g.sum() + [1] * mask_j.sum())
    X_bin_phys = X_bin[:, :len(PHYSICS_COLS)]
    tmp_model = XGBClassifier(n_estimators=100, max_depth=4, random_state=seed, verbosity=0)
    tmp_model.fit(X_bin_phys, y_bin)
    imp = tmp_model.feature_importances_
    top2_idx = np.argsort(imp)[-2:][::-1]
    plt.figure(figsize=(8, 6))
    plt.scatter(X_test_stack[mask_g, top2_idx[0]], X_test_stack[mask_g, top2_idx[1]],
                c='#3498db', alpha=0.5, label='GSH')
    plt.scatter(X_test_stack[mask_j, top2_idx[0]], X_test_stack[mask_j, top2_idx[1]],
                c='#e74c3c', alpha=0.5, label='JGTD')
    plt.xlabel(PHYSICS_COLS[top2_idx[0]]);
    plt.ylabel(PHYSICS_COLS[top2_idx[1]])
    plt.legend();
    plt.title('GSH vs JGTD: Top-2 Features')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gsh_jgtd_scatter.png'), dpi=300)
    plt.close()


def model_compression_report(n_known, OUT_DIR):
    print("\n===== Model Compression Metrics =====")
    student = XDPN_stacking(8 + n_known, n_known)
    s_params = sum(p.numel() for p in student.parameters())
    xgb_trees = 200;
    xgb_depth = 6
    xgb_nodes = 2 ** (xgb_depth + 1) - 1;
    xgb_leaves = 2 ** xgb_depth
    xgb_total = xgb_trees * (xgb_nodes * 4 + xgb_leaves * n_known)
    xgb_size_mb = xgb_total * 4 / 1e6
    s_size_mb = s_params * 4 / 1e6
    s_size_int8 = s_params * 1 / 1e6
    report = f"""
Model Compression Metrics:
  XGBoost model size:   {xgb_size_mb:.2f} MB
  XDPN student (fp32):  {s_size_mb:.2f} MB
  XDPN student (int8):  {s_size_int8:.2f} MB
  Compression ratio:    {xgb_size_mb / s_size_mb:.1f}x (fp32) / {xgb_size_mb / s_size_int8:.1f}x (int8)
"""
    print(report)
    with open(os.path.join(OUT_DIR, 'compression_report.txt'), 'w') as f:
        f.write(report)


# ============================================================
# Ablation Study
# ============================================================
def run_ablation(X_train, y_train, X_val, y_val, X_test_known, y_test_known, X_test_unknown,
                 n_known, rec_train_sub, seed, OUT_DIR):
    results = {}
    scaler = StandardScaler().fit(X_train)
    X_tr_s = scaler.transform(X_train);
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test_known);
    X_te_unk_s = scaler.transform(X_test_unknown)

    tp_tr, full_teacher = get_teacher_probs_oof(X_tr_s, y_train, rec_train_sub, n_known, seed)
    tp_va = full_teacher.predict_proba(X_va_s);
    tp_te = full_teacher.predict_proba(X_te_s)

    def align(probs, model, nc):
        if probs.shape[1] == nc: return probs
        out = np.zeros((len(probs), nc))
        for i, c in enumerate(model.classes_):
            out[:, int(c)] = probs[:, i]
        return out

    tp_va = align(tp_va, full_teacher, n_known);
    tp_te = align(tp_te, full_teacher, n_known)

    # -------------------- 新增：XGBoost 直接使用物理特征（无教师） --------------------
    xgb_phys = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed,
                             eval_metric='logloss', verbosity=0, n_jobs=1)
    xgb_phys.fit(X_tr_s, y_train)
    pred_xgb_phys = xgb_phys.predict(X_te_s)
    acc_xgb_phys = accuracy_score(y_test_known, pred_xgb_phys)
    results['XGBoost-Phys'] = {'acc': safe_float(acc_xgb_phys)}

    # Phys-only (MLP)
    print("  Training Phys-only...")
    model_phys = XDPN_phys_only(8, n_known)
    tr_ds = TensorDataset(torch.FloatTensor(X_tr_s), torch.LongTensor(y_train))
    va_ds = TensorDataset(torch.FloatTensor(X_va_s), torch.LongTensor(y_val))
    model_phys = train_model(model_phys, DataLoader(tr_ds, 128, True), DataLoader(va_ds, 128, False), epochs=300,
                             lr=1e-3)
    model_phys.eval()
    with torch.no_grad():
        logits = model_phys(torch.FloatTensor(X_te_s).to(DEVICE))
        pred_phys = logits.argmax(1).cpu().numpy()
    acc_phys = accuracy_score(y_test_known, pred_phys)
    results['Phys-only'] = {'acc': safe_float(acc_phys)}

    # Teacher-only (MLP)
    print("  Training Teacher-only...")
    model_teach = XDPN_teacher_only(n_known, n_known)
    tr_ds = TensorDataset(torch.FloatTensor(tp_tr), torch.LongTensor(y_train))
    va_ds = TensorDataset(torch.FloatTensor(tp_va), torch.LongTensor(y_val))
    model_teach = train_model(model_teach, DataLoader(tr_ds, 128, True), DataLoader(va_ds, 128, False), epochs=300,
                              lr=1e-3)
    model_teach.eval()
    with torch.no_grad():
        logits = model_teach(torch.FloatTensor(tp_te).to(DEVICE))
        pred_teach = logits.argmax(1).cpu().numpy()
    acc_teach = accuracy_score(y_test_known, pred_teach)
    results['Teacher-only'] = {'acc': safe_float(acc_teach)}

    # Stacking (MLP, 原 XDPN 学生)
    print("  Training Stacking...")
    X_tr_stack = build_stacking_input(X_tr_s, tp_tr)
    X_va_stack = build_stacking_input(X_va_s, tp_va)
    X_te_stack = build_stacking_input(X_te_s, tp_te)
    model_stack = XDPN_stacking(8 + n_known, n_known)
    tr_ds = TensorDataset(torch.FloatTensor(X_tr_stack), torch.LongTensor(y_train))
    va_ds = TensorDataset(torch.FloatTensor(X_va_stack), torch.LongTensor(y_val))
    model_stack = train_model(model_stack, DataLoader(tr_ds, 128, True), DataLoader(va_ds, 128, False), epochs=300,
                              lr=1e-3)
    model_stack.eval()
    with torch.no_grad():
        logits = model_stack(torch.FloatTensor(X_te_stack).to(DEVICE))
        pred_stack = logits.argmax(1).cpu().numpy()
    acc_stack = accuracy_score(y_test_known, pred_stack)
    results['Stacking'] = {'acc': safe_float(acc_stack)}

    # Stacking-narrow (14->128->64->32->6)
    print("  Training Stacking-narrow...")
    model_stack_narrow = XDPN_stacking_narrow(8 + n_known, n_known)
    tr_ds_narrow = TensorDataset(torch.FloatTensor(X_tr_stack), torch.LongTensor(y_train))
    va_ds_narrow = TensorDataset(torch.FloatTensor(X_va_stack), torch.LongTensor(y_val))
    model_stack_narrow = train_model(
        model_stack_narrow,
        DataLoader(tr_ds_narrow, 128, True),
        DataLoader(va_ds_narrow, 128, False),
        epochs=300, lr=1e-3
    )
    model_stack_narrow.eval()
    with torch.no_grad():
        logits_narrow = model_stack_narrow(torch.FloatTensor(X_te_stack).to(DEVICE))
        pred_stack_narrow = logits_narrow.argmax(1).cpu().numpy()
    acc_stack_narrow = accuracy_score(y_test_known, pred_stack_narrow)
    results['Stacking-narrow'] = {'acc': safe_float(acc_stack_narrow)}
    del model_stack_narrow

    del model_phys, model_teach, model_stack
    torch.cuda.empty_cache()
    return results


# ============================================================
# CPU single-sample latency benchmark
# ============================================================
def benchmark_cpu_latency(model, single_input, n_runs=200):
    model_cpu = copy.deepcopy(model).cpu().eval()
    x = torch.FloatTensor(single_input).unsqueeze(0)
    for _ in range(20):
        with torch.no_grad(): _ = model_cpu(x)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad(): _ = model_cpu(x)
        times.append(time.perf_counter() - t0)
    return np.mean(times) * 1000  # ms


# ============================================================
# Run single seed experiment
# ============================================================
def run_seed(seed, OUT_DIR_SEED):
    set_seed(seed)
    print(f"\n{'=' * 60}\nRunning with SEED={seed}\n{'=' * 60}")

    (X_train_full, y_train_full, rec_train, mol_train, v_train,
     X_test_all, y_test_all, rec_test, mol_test, v_test,
     class_names, label_map) = load_data()

    is_unknown = (y_test_all == -1)
    X_test_known = X_test_all[~is_unknown];
    y_test_known = y_test_all[~is_unknown]
    X_test_unknown = X_test_all[is_unknown]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(gss.split(X_train_full, y_train_full, rec_train))
    X_train = X_train_full[train_idx];
    y_train = y_train_full[train_idx];
    rec_sub = rec_train[train_idx]
    X_val = X_train_full[val_idx];
    y_val = y_train_full[val_idx]

    n_known = len(class_names)
    ablation = run_ablation(X_train, y_train, X_val, y_val, X_test_known, y_test_known, X_test_unknown,
                            n_known, rec_sub, seed, OUT_DIR_SEED)

    scaler = StandardScaler().fit(X_train)
    X_tr_s = scaler.transform(X_train);
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test_known);
    X_te_unk_s = scaler.transform(X_test_unknown)

    tp_tr, full_teacher = get_teacher_probs_oof(X_tr_s, y_train, rec_sub, n_known, seed)

    def align(probs, model, nc):
        if probs.shape[1] == nc: return probs
        out = np.zeros((len(probs), nc))
        for i, c in enumerate(model.classes_):
            out[:, int(c)] = probs[:, i]
        return out

    tp_va = align(full_teacher.predict_proba(X_va_s), full_teacher, n_known)
    tp_te = align(full_teacher.predict_proba(X_te_s), full_teacher, n_known)
    tp_te_unk = align(full_teacher.predict_proba(X_te_unk_s), full_teacher, n_known)

    X_tr_stack = build_stacking_input(X_tr_s, tp_tr)
    X_va_stack = build_stacking_input(X_va_s, tp_va)
    X_te_stack = build_stacking_input(X_te_s, tp_te)
    X_te_unk_stack = build_stacking_input(X_te_unk_s, tp_te_unk)

    model = XDPN_stacking(8 + n_known, n_known)
    tr_ds = TensorDataset(torch.FloatTensor(X_tr_stack), torch.LongTensor(y_train))
    va_ds = TensorDataset(torch.FloatTensor(X_va_stack), torch.LongTensor(y_val))
    model = train_model(model, DataLoader(tr_ds, 128, True), DataLoader(va_ds, 128, False))

    model.eval()
    # INT8 quantization evaluation (before moving to device for other inference)
    model_cpu = copy.deepcopy(model).cpu().eval()
    # Dynamic quantization: convert Linear and LSTM layers to int8
    try:
        quantized_model = torch.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )
        with torch.no_grad():
            logits_int8 = quantized_model(torch.FloatTensor(X_te_stack))
            pred_int8 = logits_int8.argmax(1).numpy()
        int8_acc = accuracy_score(y_test_known, pred_int8)
    except Exception as e:
        print(f"  INT8 quantization failed: {e}, falling back to FP32 on CPU")
        with torch.no_grad():
            logits_int8 = model_cpu(torch.FloatTensor(X_te_stack))
            pred_int8 = logits_int8.argmax(1).numpy()
        int8_acc = accuracy_score(y_test_known, pred_int8)
    print(f"  INT8 closed-set accuracy: {int8_acc:.4f}")

    # Continue with normal FP32 evaluation on original device
    model = model.to(DEVICE)
    with torch.no_grad():
        logits_test, _ = model(torch.FloatTensor(X_te_stack).to(DEVICE), ret_lat=True)
        pred_test = logits_test.argmax(1).cpu().numpy()
    acc = accuracy_score(y_test_known, pred_test)
    bal_acc = balanced_accuracy_score(y_test_known, pred_test)
    print(f"Balanced accuracy (macro recall): {bal_acc:.4f}")

    cm = confusion_matrix(y_test_known, pred_test)
    target_names = [class_names[i] for i in range(n_known)]
    report = classification_report(y_test_known, pred_test, target_names=target_names, digits=4)
    print("Confusion matrix:\n", cm)
    print(report)

    detector = OpenSetDetector(model, DEVICE)
    logits_known, latents_known = detector.get_logits_latents(torch.FloatTensor(X_te_stack))
    logits_unknown, latents_unknown = detector.get_logits_latents(torch.FloatTensor(X_te_unk_stack))

    scores = {}
    scores['Softmax'] = (detector.softmax_score(logits_known), detector.softmax_score(logits_unknown))
    scores['Energy'] = (detector.energy_score(logits_known), detector.energy_score(logits_unknown))
    scores['ODIN'] = (detector.odin_score(torch.FloatTensor(X_te_stack)),
                      detector.odin_score(torch.FloatTensor(X_te_unk_stack)))
    with torch.no_grad():
        _, latents_train = model(torch.FloatTensor(X_tr_stack).to(DEVICE), ret_lat=True)
        latents_train_np = latents_train.cpu().numpy()
    scores['Mahalanobis'] = (detector.mahalanobis_score(latents_train_np, y_train, latents_known),
                             detector.mahalanobis_score(latents_train_np, y_train, latents_unknown))
    with torch.no_grad():
        logits_train, _ = model(torch.FloatTensor(X_tr_stack).to(DEVICE), ret_lat=True)
        logits_train_np = logits_train.cpu().numpy()
    openmax_means, openmax_params = fit_openmax(logits_train_np, y_train, n_known)
    openmax_known = openmax_score(logits_known, openmax_means, openmax_params)
    openmax_unknown = openmax_score(logits_unknown, openmax_means, openmax_params)
    scores['OpenMax'] = (openmax_known, openmax_unknown)

    openset = {}
    for method, (sk, su) in scores.items():
        oscr = compute_oscr_correct(y_test_known, pred_test, sk, su)
        fpr95, auc = fpr_at_95tpr(sk, su)
        openset[method] = {'OSCR': oscr, 'FPR@95': fpr95, 'AUROC': auc}
        print(f"  {method}: OSCR={oscr:.4f} FPR@95={fpr95:.4f} AUROC={auc:.4f}")

    # ---- Generate all interpretability figures ----
    shap_imp = shap_analysis(model, X_tr_stack, y_train, class_names, seed, OUT_DIR_SEED)
    plot_score_distributions(scores, OUT_DIR_SEED)
    plot_oscr_curves(scores, y_test_known, pred_test, OUT_DIR_SEED)
    plot_umap(latents_known, y_test_known, latents_unknown, class_names, OUT_DIR_SEED)
    enhanced_gsh_jgtd(model, X_te_stack, y_test_known, class_names, seed, OUT_DIR_SEED)
    model_compression_report(n_known, OUT_DIR_SEED)

    single_input = X_te_stack[0]
    cpu_lat = benchmark_cpu_latency(model, single_input, n_runs=200)
    print(f"  CPU single-sample latency: {cpu_lat:.4f} ms")

    return {'acc': safe_float(acc),
            'bal_acc': safe_float(bal_acc),
            'ablation': ablation,
            'openset': openset,
            'cm': cm.tolist(),
            'report': report,
            'cpu_latency_ms': float(cpu_lat),
            'shap_importance': shap_imp,
            'teacher_probs_test': tp_te,
            'y_test_known': y_test_known,
            'int8_acc': safe_float(int8_acc)}


# ============================================================
# Main Pipeline (multi-seed aggregation)
# ============================================================
def main():
    all_results = {}
    for seed in SEEDS:
        out_seed = os.path.join(OUT_DIR, f'seed{seed}')
        os.makedirs(out_seed, exist_ok=True)
        res = run_seed(seed, out_seed)
        all_results[seed] = res

    accs = [res['acc'] for res in all_results.values()]  # Stacking FP32
    int8_accs = [res['int8_acc'] for res in all_results.values()]
    print("\n===== Multi-Seed Summary =====")
    print(f"Closed-set Acc (Stacking FP32): {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    for model_type in ['XGBoost-Phys', 'Phys-only', 'Teacher-only', 'Stacking', 'Stacking-narrow']:
        vals = [all_results[s]['ablation'][model_type]['acc'] for s in SEEDS]
        print(f"{model_type}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    for method in ['Softmax', 'Energy', 'ODIN', 'Mahalanobis', 'OpenMax']:
        for metric in ['AUROC', 'OSCR', 'FPR@95']:
            vals = [all_results[s]['openset'][method][metric] for s in SEEDS]
            if np.isnan(np.mean(vals)): continue
            print(f"{method} {metric}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    cpu_lats = [res['cpu_latency_ms'] for res in all_results.values()]
    print(f"CPU single‑sample latency: {np.mean(cpu_lats):.4f} ± {np.std(cpu_lats):.4f} ms")

    # ---- INT8 vs FP32 闭集准确率配对 t 检验 ----
    print("\n===== INT8 Quantization Accuracy Test =====")
    int8_mean = np.mean(int8_accs)
    fp32_mean = np.mean(accs)
    print(f"INT8 closed-set Acc: {int8_mean:.4f} ± {np.std(int8_accs):.4f}")
    print(f"FP32 closed-set Acc: {fp32_mean:.4f} ± {np.std(accs):.4f}")
    if len(accs) > 1:
        t_int8, p_int8 = ttest_rel(int8_accs, accs)
        print(f"Paired t-test (INT8 vs FP32): t = {t_int8:.4f}, p = {p_int8:.4f}")
    else:
        print("Insufficient seeds for t-test.")

    # ---- Ablation Paired Wilcoxon tests ----
    print("\n===== Ablation Paired Wilcoxon Tests =====")
    xgb_phys_vals = [all_results[s]['ablation']['XGBoost-Phys']['acc'] for s in SEEDS]
    phys_only_vals = [all_results[s]['ablation']['Phys-only']['acc'] for s in SEEDS]
    teacher_vals = [all_results[s]['ablation']['Teacher-only']['acc'] for s in SEEDS]
    stack_vals = [all_results[s]['ablation']['Stacking']['acc'] for s in SEEDS]

    def print_wilcoxon(label, group_vals, ref_vals=stack_vals):
        # Wilcoxon signed-rank test requires paired arrays
        stat, p = wilcoxon(group_vals, ref_vals, zero_method='wilcox', correction=False)
        print(f"{label} vs Stacking: statistic = {stat:.4f}, p = {p:.4f}")

    print_wilcoxon('XGBoost-Phys', xgb_phys_vals)
    print_wilcoxon('Phys-only', phys_only_vals)
    print_wilcoxon('Teacher-only', teacher_vals)

    # ---- Cross-seed SHAP Aggregation ----
    print("\n===== Cross-seed SHAP Aggregation =====")
    shap_list = [all_results[s]['shap_importance'] for s in SEEDS
                 if all_results[s]['shap_importance'] is not None]
    if len(shap_list) == len(SEEDS):
        shap_mean = np.mean(shap_list, axis=0)
        shap_std = np.std(shap_list, axis=0)
        with open(os.path.join(DATA_DIR, 'processed_valleys_data_all_train.json')) as f:
            train_data = json.load(f)
        feats = []
        for item in train_data:
            feat = parse_feature_string(item['input'])
            if feat is None: continue
            feats.append([feat.get(c, 0) for c in PHYSICS_COLS[:7]])
        X_phys_all = np.array(feats)
        corr_matrix = np.corrcoef(X_phys_all.T)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(PHYSICS_COLS))
        axes[0].bar(x - 0.2, shap_mean, 0.4, yerr=shap_std, capsize=4, label='SHAP importance')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(PHYSICS_COLS, rotation=45, ha='right')
        axes[0].set_ylabel('Mean |SHAP|')
        axes[0].set_title('Cross-seed SHAP Importance (GSH vs JGTD)')
        axes[0].legend()
        sp_corr = spearmanr(X_phys_all).correlation
        sns.heatmap(sp_corr, annot=True, fmt=".2f", cmap='coolwarm',
                    xticklabels=PHYSICS_COLS, yticklabels=PHYSICS_COLS,
                    ax=axes[1])
        axes[1].set_title('Spearman Correlation Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'cross_seed_shap_corr.png'), dpi=300)
        plt.close()
        np.savez(os.path.join(OUT_DIR, 'shap_corr_data.npz'),
                 shap_mean=shap_mean, shap_std=shap_std,
                 corr=corr_matrix, sp_corr=sp_corr)

    # ---- Reliability Diagram ----
    print("\n===== Reliability Diagram =====")
    plt.figure(figsize=(8, 6))
    all_probs = []
    all_labels = []
    for seed in SEEDS:
        probs = all_results[seed]['teacher_probs_test']
        labels = all_results[seed]['y_test_known']
        all_probs.append(probs.max(axis=1))
        all_labels.append(labels)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    pred_label = np.argmax(np.concatenate([all_results[s]['teacher_probs_test'] for s in SEEDS]), axis=1)
    correct = (pred_label == all_labels).astype(int)
    prob_true, prob_pred = calibration_curve(correct, all_probs, n_bins=10, strategy='uniform')
    plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label='XGBoost Teacher')
    plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Reliability Curve (XGBoost Teacher)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_reliability_curve.png'), dpi=300)
    plt.close()

    # ---- Save Summary ----
    summary = {
        'closed_set_acc_mean_std': [np.mean(accs), np.std(accs)],
        'ablation': {},
        'openset': {},
        'cpu_latency_ms_mean_std': [np.mean(cpu_lats), np.std(cpu_lats)],
        'int8_acc_mean_std': [np.mean(int8_accs), np.std(int8_accs)],
        'int8_vs_fp32_ttest_p': p_int8 if len(accs) > 1 else None,
        'ablation_ttest': {
            'xgb_phys_vs_stacking_p': ttest_rel(xgb_phys_vals, stack_vals)[1],
            'phys_only_vs_stacking_p': ttest_rel(phys_only_vals, stack_vals)[1],
            'teacher_vs_stacking_p': ttest_rel(teacher_vals, stack_vals)[1]
        }
    }
    for model_type in ['XGBoost-Phys', 'Phys-only', 'Teacher-only', 'Stacking', 'Stacking-narrow']:
        vals = [all_results[s]['ablation'][model_type]['acc'] for s in SEEDS]
        summary['ablation'][model_type] = [np.mean(vals), np.std(vals)]
    for method in ['Softmax', 'Energy', 'ODIN', 'Mahalanobis', 'OpenMax']:
        summary['openset'][method] = {}
        for metric in ['AUROC', 'OSCR', 'FPR@95']:
            vals = [all_results[s]['openset'][method][metric] for s in SEEDS]
            summary['openset'][method][metric] = [np.mean(vals), np.std(vals)]
    with open(os.path.join(OUT_DIR, 'multi_seed_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"All results saved to {OUT_DIR}")


if __name__ == '__main__':
    main()