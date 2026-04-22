import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# ------------------------------
# 特征解析函数（复用之前的逻辑，同时返回标签）
# ------------------------------
def parse_feature_and_label(item):
    """解析单个样本，返回 (features_dict, label_str)"""
    feature_str = item['input']
    label_str = item['output'].strip()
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

        return features, label_str
    except Exception:
        return None, None

# ------------------------------
# 特征重要性计算（用于去除高相关特征对）
# ------------------------------
def compute_feature_importance(X, y, feature_names):
    """使用随机森林计算特征重要性"""
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_
    return {name: imp for name, imp in zip(feature_names, importances)}

# ------------------------------
# 去除高相关特征对（保留重要性高的特征）
# ------------------------------
def remove_high_correlation_features(X, y, feature_names, corr_threshold=0.8):
    """基于相关性和随机森林重要性，去除冗余特征"""
    # 计算相关性矩阵
    corr_matrix = np.corrcoef(X.T)
    importance_dict = compute_feature_importance(X, y, feature_names)
    
    to_remove = set()
    for i in range(len(feature_names)):
        for j in range(i+1, len(feature_names)):
            if abs(corr_matrix[i, j]) > corr_threshold:
                # 保留重要性高的特征，移除重要性低的
                if importance_dict[feature_names[i]] >= importance_dict[feature_names[j]]:
                    to_remove.add(feature_names[j])
                else:
                    to_remove.add(feature_names[i])
    
    selected_features = [f for f in feature_names if f not in to_remove]
    print(f"原始特征数: {len(feature_names)}，去除冗余后: {len(selected_features)}")
    print(f"移除的特征: {to_remove}")
    return selected_features

# ------------------------------
# 绘制相关性热力图（优化版）
# ------------------------------
def plot_correlation_heatmap(corr_matrix, title, output_file, annot=True, fmt='.2f', cmap='coolwarm'):
    """绘制美观的相关性热力图"""
    plt.figure(figsize=(12, 10))
    sns.set_theme(style='whitegrid', font_scale=0.9)
    heatmap = sns.heatmap(
        corr_matrix,
        annot=annot,
        fmt=fmt,
        cmap=cmap,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        annot_kws={'size': 8}
    )
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 热力图已保存: {output_file}")

# ------------------------------
# 主程序：解析数据、计算相关性、绘制两张热力图
# ------------------------------
def main(json_file_path):
    # 读取 JSON 文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features_list = []
    labels = []
    skipped = 0

    for item in data:
        feat, label = parse_feature_and_label(item)
        if feat is None:
            skipped += 1
            continue
        features_list.append(feat)
        labels.append(label)

    if skipped > 0:
        print(f"⚠️ 跳过 {skipped} 条数据（解析失败）")

    df = pd.DataFrame(features_list)
    print(f"✅ 成功解析 {len(df)} 条样本，特征数：{df.shape[1]}")
    print(f"特征列表: {list(df.columns)}")

    # 将标签转换为数值（用于特征重要性）
    unique_labels = list(set(labels))
    label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
    y = np.array([label_to_id[lbl] for lbl in labels])

    # ========== 1. 原始全部特征的热力图（无mask，优化配色） ==========
    corr_all = df.corr()
    plot_correlation_heatmap(
        corr_all,
        title="Feature Correlation Matrix (All Features, Pearson)",
        output_file="feature_correlation_all.png",
        annot=True, fmt='.2f', cmap='coolwarm'
    )

    # ========== 2. 去除高相关特征对后的热力图 ==========
    # 特征选择：去除相关性 > 0.8 的特征对（保留重要性高的）
    X = df.values
    selected_features = remove_high_correlation_features(X, y, df.columns.tolist(), corr_threshold=0.8)
    
    if len(selected_features) > 1:
        df_selected = df[selected_features]
        corr_selected = df_selected.corr()
        plot_correlation_heatmap(
            corr_selected,
            title=f"Feature Correlation Matrix (After Removing |r|>0.8 Pairs, {len(selected_features)} features)",
            output_file="feature_correlation_pruned.png",
            annot=True, fmt='.2f', cmap='coolwarm'
        )
        # 输出剩余特征列表
        print(f"\n剩余特征列表（{len(selected_features)}个）: {selected_features}")
    else:
        print("⚠️ 特征筛选后剩余特征过少，无法绘制热力图。")

    # 可选：打印高相关特征对（原始矩阵中 >0.8 的）
    high_pairs = []
    for i in range(len(corr_all.columns)):
        for j in range(i+1, len(corr_all.columns)):
            r = corr_all.iloc[i, j]
            if abs(r) > 0.8:
                high_pairs.append((corr_all.columns[i], corr_all.columns[j], r))
    if high_pairs:
        print("\n⚠️ 原始特征中高相关对 (|r| > 0.8)：")
        for f1, f2, r in high_pairs:
            print(f"   {f1} ↔ {f2}: {r:.3f}")
    else:
        print("\n✅ 原始特征中无高相关对 (|r| > 0.8)。")

if __name__ == "__main__":
    # 请将路径改为您的 JSON 数据文件
    json_file = 'processed_valleys_data_all_train.json'
    main(json_file)