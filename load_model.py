import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import os
import argparse
import re

warnings.filterwarnings('ignore')

# ==========================================
# 物理特征管道（动态特征列表）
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
# 数据解析函数（增强标签标准化）
# ==========================================
def normalize_label(label):
    if label is None:
        return None
    label = label.strip()
    label = re.sub(r'\s+', ' ', label)
    return label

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

def load_data(json_path, selected_features):
    """加载数据，只保留筛选后的特征"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    rows = []
    labels = []
    skipped = 0
    for item in data:
        feat = parse_feature_string(item['input'])
        if feat is None:
            skipped += 1
            continue
        # 只保留筛选后的特征
        row = {k: feat.get(k, 0.0) for k in selected_features}
        rows.append(row)

        if 'output' in item and item['output']:
            labels.append(normalize_label(item['output'].strip()))
        else:
            labels.append(None)

    if skipped > 0:
        print(f"⚠️ 跳过 {skipped} 条无法解析的数据")
    df = pd.DataFrame(rows)
    print(f"📊 成功加载 {len(df)} 条有效数据")
    return df, labels

# ==========================================
# XDPN 预测器（带温度缩放和置信度阈值）
# ==========================================
class XDPNPredictor:
    def __init__(self, model_dir='final_model', temperature=0.05):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = model_dir
        self.temperature = temperature

        # 1. 加载筛选后的特征列表
        selected_features_path = os.path.join(model_dir, 'selected_features.json')
        if not os.path.exists(selected_features_path):
            raise FileNotFoundError(f"筛选特征文件不存在: {selected_features_path}")
        with open(selected_features_path, 'r') as f:
            self.selected_features = json.load(f)

        # 2. 加载特征管道（使用筛选后的特征）
        pipeline_path = os.path.join(model_dir, 'feature_pipeline.pkl')
        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"特征管道文件不存在: {pipeline_path}")
        self.pipeline = joblib.load(pipeline_path)
        # 确保管道中的特征列表与筛选结果一致（训练时已一致）
        if set(self.pipeline.feature_list) != set(self.selected_features):
            print(f"⚠️ 管道特征与筛选特征不一致，使用筛选特征")
            self.pipeline.feature_list = self.selected_features
        self.phys_features = self.pipeline.feature_list

        # 3. 加载 XGBoost 教师模型
        xgb_path = os.path.join(model_dir, 'xgb_model.pkl')
        if not os.path.exists(xgb_path):
            raise FileNotFoundError(f"XGBoost 模型不存在: {xgb_path}")
        self.xgb_model = joblib.load(xgb_path)

        # 4. 加载标签映射
        label_path = os.path.join(model_dir, 'label_mapping.json')
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"标签映射文件不存在: {label_path}")
        with open(label_path, 'r') as f:
            label_mapping = json.load(f)
        self.idx2label = {int(k): normalize_label(v) for k, v in label_mapping.items()}
        self.label2idx = {normalize_label(v): int(k) for k, v in label_mapping.items()}
        self.num_classes = len(self.idx2label)

        # 5. 加载归一化参数
        norm_path = os.path.join(model_dir, 'norm_params.npz')
        if not os.path.exists(norm_path):
            raise FileNotFoundError(f"归一化参数文件不存在: {norm_path}")
        norm = np.load(norm_path)
        self.valley_std = norm['valley_std']

        # 6. 加载 XDPN 模型
        model_path = os.path.join(model_dir, 'xdpn_model.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"XDPN 模型文件不存在: {model_path}")
        input_size = len(self.phys_features) + self.num_classes
        self.model = XDPN(input_size=input_size, num_classes=self.num_classes, valley_std=self.valley_std)
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print(f"✅ XDPN 模型加载成功")
        print(f"   类别数: {self.num_classes}")
        print(f"   物理特征: {self.phys_features}")
        print(f"   输入维度: {input_size}")
        print(f"   温度缩放系数: {self.temperature}")
        print(f"   设备: {self.device}")

    def predict(self, df_features):
        # 确保输入特征顺序与筛选特征一致
        df_features = df_features[self.phys_features]
        X_phys = self.pipeline.transform(df_features)
        xgb_proba = self.xgb_model.predict_proba(X_phys)
        X_student = np.concatenate([X_phys, xgb_proba], axis=1)
        X_tensor = torch.FloatTensor(X_student).to(self.device)
        with torch.no_grad():
            logits, _, _, _ = self.model(X_tensor)
            scaled_logits = logits / self.temperature
            probs = F.softmax(scaled_logits, dim=1).cpu().numpy()
        pred_indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        pred_labels = [self.idx2label[idx] for idx in pred_indices]
        return pred_indices, pred_labels, confidences, probs

# ==========================================
# 主函数
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='XDPN 预测脚本（带温度缩放和置信度过滤）')
    parser.add_argument('--temperature', type=float, default=0.5,
                        help='温度缩放系数，默认0.05（与训练时蒸馏温度配合）')
    parser.add_argument('--conf_threshold', type=float, default=0.9,
                        help='置信度阈值，低于此值的样本将被标记为 unknown，默认0.9')
    parser.add_argument('--calibrate', action='store_true',
                        help='是否在验证集上自动校准温度（需要提供验证集文件）')
    parser.add_argument('--val_json', type=str, default='processed_valleys_data_all_val.json',
                        help='用于温度校准的验证集 JSON 文件')
    args = parser.parse_args()

    print("=" * 60)
    print("🔬 XDPN 模型预测系统（带特征筛选 + 温度缩放 + 置信度过滤）")
    print("=" * 60)

    model_dir = "final_model"
    data_path = "processed_valleys_data_all_val.json"

    if not os.path.exists(model_dir):
        print(f"❌ 模型目录不存在: {model_dir}")
        return
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return

    try:
        predictor = XDPNPredictor(model_dir, temperature=args.temperature)
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 温度校准（可选）
    if args.calibrate and os.path.exists(args.val_json):
        print(f"\n🔧 在验证集上校准温度...")
        val_df, val_labels_raw = load_data(args.val_json, predictor.selected_features)
        valid_mask = [lbl is not None for lbl in val_labels_raw]
        val_df_valid = val_df[valid_mask]
        val_labels_valid = [val_labels_raw[i] for i in range(len(val_labels_raw)) if valid_mask[i]]
        if len(val_df_valid) > 0:
            best_temp = args.temperature
            best_score = -np.inf
            for temp in np.arange(0.01, 0.2, 0.01):
                predictor.temperature = temp
                _, pred_labels, confs, _ = predictor.predict(val_df_valid)
                acc = accuracy_score(val_labels_valid, pred_labels)
                mean_conf = confs.mean()
                score = acc * mean_conf - abs(acc - mean_conf)
                if score > best_score:
                    best_score = score
                    best_temp = temp
            print(f"✅ 最优温度: {best_temp:.3f}")
            predictor.temperature = best_temp

    # 加载数据
    df_features, true_labels_raw = load_data(data_path, predictor.selected_features)

    # 预测
    print("\n🔍 开始预测...")
    pred_indices, pred_labels_raw, confidences, probabilities = predictor.predict(df_features)

    # 应用置信度阈值
    unknown_mask = confidences < args.conf_threshold
    final_pred_labels = np.array(pred_labels_raw, dtype=object)
    final_pred_labels[unknown_mask] = "unknown"

    # 统计
    print(f"\n📊 预测结果统计:")
    print(f"   总样本数: {len(final_pred_labels)}")
    n_high = np.sum(~unknown_mask)
    n_low = np.sum(unknown_mask)
    print(f"   高置信度样本 (≥{args.conf_threshold}): {n_high} ({n_high/len(final_pred_labels)*100:.1f}%)")
    print(f"   低置信度样本 (<{args.conf_threshold}): {n_low} ({n_low/len(final_pred_labels)*100:.1f}%)")
    if n_high > 0:
        print(f"   高置信度样本平均置信度: {confidences[~unknown_mask].mean():.4f}")
    if n_low > 0:
        print(f"   低置信度样本平均置信度: {confidences[unknown_mask].mean():.4f}")

    # 调试信息
    unique_true = set([lbl for lbl in true_labels_raw if lbl is not None])
    unique_pred = set(final_pred_labels)
    print(f"\n🔍 调试信息：")
    print(f"   真实标签中的唯一值（前10个）: {list(unique_true)[:10]}")
    print(f"   预测标签中的唯一值（前10个）: {list(unique_pred)[:10]}")

    # 评估（如果有真实标签）
    has_labels = any(lbl is not None for lbl in true_labels_raw)
    if has_labels:
        known_classes = set(predictor.idx2label.values())
        true_labels_processed = []
        unknown_true_count = 0
        for lbl in true_labels_raw:
            if lbl is None:
                true_labels_processed.append("unknown")
                unknown_true_count += 1
            elif lbl in known_classes:
                true_labels_processed.append(lbl)
            else:
                true_labels_processed.append("unknown")
                unknown_true_count += 1
                if unknown_true_count == 1:
                    print(f"⚠️ 示例：真实标签 '{lbl}' 不在训练类别中，已映射为 'unknown'")

        acc = accuracy_score(true_labels_processed, final_pred_labels)
        print(f"\n📈 总体准确率（包含 unknown）: {acc:.4f}")

        all_labels = set(true_labels_processed) | set(final_pred_labels)
        all_classes = sorted([lbl for lbl in all_labels if lbl != "unknown"]) + (["unknown"] if "unknown" in all_labels else [])
        print("\n📋 分类报告（包含 unknown）:")
        print(classification_report(true_labels_processed, final_pred_labels, labels=all_classes, zero_division=0))

        # 新增：保存各类别详细指标到CSV文件
        report_dict = classification_report(true_labels_processed, final_pred_labels,
                                            labels=all_classes, zero_division=0, output_dict=True)
        metrics_df = pd.DataFrame(report_dict).transpose()
        # 过滤掉汇总行（accuracy, macro avg, weighted avg）
        metrics_df = metrics_df[~metrics_df.index.isin(['accuracy', 'macro avg', 'weighted avg'])]
        # 保留需要的列
        metrics_df = metrics_df[['precision', 'recall', 'f1-score', 'support']]
        metrics_df.columns = ['Precision', 'Recall', 'F1-Score', 'Sample_Count']
        metrics_df.to_csv('test_set_metrics.csv', encoding='utf-8')
        print("📊 各类别指标已保存至: test_set_metrics.csv")

        cm = confusion_matrix(true_labels_processed, final_pred_labels, labels=all_classes)
        n_classes = len(all_classes)
        figsize = (max(10, n_classes * 0.4), max(8, n_classes * 0.4))
        plt.figure(figsize=figsize)
        plt.imshow(cm, cmap='Blues', interpolation='nearest')
        plt.colorbar()
        tick_marks = np.arange(n_classes)
        plt.xticks(tick_marks, all_classes, rotation=90, ha='right', fontsize=6 if n_classes > 20 else 8)
        plt.yticks(tick_marks, all_classes, fontsize=6 if n_classes > 20 else 8)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix (XDPN, temp={predictor.temperature}, thresh={args.conf_threshold})')
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                         color='white' if cm[i, j] > cm.max()/2 else 'black',
                         fontsize=6 if n_classes > 20 else 8)
        plt.tight_layout()
        plt.savefig('xdpn_confusion_matrix.png', dpi=150)
        print("📊 混淆矩阵已保存: xdpn_confusion_matrix.png")
    else:
        print("\n⚠️ 输入数据不含真实标签，仅输出预测结果")

    # 保存预测结果
    output = {
        "temperature": predictor.temperature,
        "confidence_threshold": args.conf_threshold,
        "selected_features": predictor.selected_features,
        "predictions": final_pred_labels.tolist(),
        "raw_predictions": pred_labels_raw,
        "prediction_indices": pred_indices.tolist(),
        "confidence_scores": confidences.tolist(),
        "probabilities": probabilities.tolist(),
        "class_mapping": predictor.idx2label,
        "unknown_samples": np.where(unknown_mask)[0].tolist()
    }
    if has_labels:
        output["true_labels"] = true_labels_raw
        output["true_labels_processed"] = true_labels_processed
    out_file = "xdpn_predictions_filtered.json"
    with open(out_file, "w", encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n💾 预测结果已保存至: {out_file}")

    # 置信度分布图
    plt.figure(figsize=(8, 5))
    plt.hist(confidences, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    plt.axvline(x=args.conf_threshold, color='red', linestyle='--', label=f'Threshold ({args.conf_threshold})')
    plt.xlabel('Confidence Score')
    plt.ylabel('Number of Samples')
    plt.title(f'Confidence Distribution (XDPN, temp={predictor.temperature})')
    plt.legend()
    plt.tight_layout()
    plt.savefig('xdpn_confidence_distribution.png', dpi=150)
    print("📊 置信度分布图已保存: xdpn_confidence_distribution.png")

    print("\n✅ 预测完成！")


if __name__ == "__main__":
    main()