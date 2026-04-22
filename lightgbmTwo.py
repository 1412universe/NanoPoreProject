import json
import warnings
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import os
import joblib

# LightGBM库
try:
    import lightgbm as lgb

    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("⚠️ LightGBM不可用，请安装: pip install lightgbm")

# SHAP特征重要性分析库
try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️ SHAP不可用，将跳过特征重要性分析")

warnings.filterwarnings('ignore')


# ==========================================
# 🛠️ 0. 全局配置与种子锁定
# ==========================================
def set_seed(seed=42):
    """锁定所有随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    print(f"🔒 全局随机种子已固定为: {seed}")


set_seed(42)

plt.rcParams['agg.path.chunksize'] = 10000
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def configure_fonts():
    system_fonts = set(f.name for f in fm.fontManager.ttflist)
    candidate_fonts = ['WenQuanYi Zen Hei', 'Heiti TC', 'SimHei', 'Arial', 'DejaVu Sans', 'sans-serif']
    selected_font = next((f for f in candidate_fonts if f in system_fonts), 'sans-serif')
    plt.rcParams['font.sans-serif'] = [selected_font]


configure_fonts()


# ==========================================
# 1. 数据解析与处理 - 只提取2个关键特征
# ==========================================

def parse_2feature_string(feature_str):
    """
    解析特征字符串，只提取2个关键特征

    2个关键特征：
    1. relative_intensity (相对强度)
    2. current_extreme (电流极值)
    """
    features = {}
    try:
        # 解析核心形态
        if "核心形态:" not in feature_str:
            raise ValueError("缺少 '核心形态' 字段")

        core_morphology = feature_str.split("核心形态:")[1].split("| 动力学:")[0]
        features['relative_intensity'] = float(core_morphology.split("相对强度:")[1].split(" |")[0].strip())
        features['current_extreme'] = float(core_morphology.split("电流极值(pA):")[1].split("；")[0])

        return features

    except Exception as e:
        # 截取前50个字符以便定位问题
        snippet = feature_str[:50] + "..." if len(feature_str) > 50 else feature_str
        print(f"⚠️ 数据解析失败: {str(e)} | 数据片段: {snippet}")
        return None


def load_2feature_data(json_file_path):
    """
    加载并预处理数据，只使用2个关键特征
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features_list = []
    labels = []
    label_mapping = {}
    current_label_id = 0
    skipped_count = 0

    for item in data:
        features = parse_2feature_string(item['input'])

        # [优化]: 如果解析失败（返回None），直接跳过该条数据
        if features is None:
            skipped_count += 1
            continue

        features_list.append(features)
        label_str = item['output'].strip()

        if label_str not in label_mapping:
            label_mapping[label_str] = current_label_id
            current_label_id += 1
        labels.append(label_mapping[label_str])

    if skipped_count > 0:
        print(f"⚠️ 警告: 已跳过 {skipped_count} 条无法解析的数据，以防止模型中毒。")

    if not features_list:
        raise ValueError("❌ 错误: 没有成功解析任何数据，请检查输入格式！")

    df = pd.DataFrame(features_list)

    # 确保只有2个特征
    required_features = ['relative_intensity', 'current_extreme']

    # 检查缺失的特征
    missing_features = [f for f in required_features if f not in df.columns]
    if missing_features:
        print(f"⚠️ 警告: 缺失特征 {missing_features}，将填充默认值")
        for f in missing_features:
            df[f] = 0.0

    # 只保留2个关键特征
    df = df[required_features]

    labels = np.array(labels)
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    class_names = [reverse_mapping[i] for i in range(len(reverse_mapping))]

    simplified_names = []
    for name in class_names:
        if 'GSH' in name:
            try:
                parts = name.split()
                mv = [p for p in parts if 'mV' in p][0] if any('mV' in p for p in parts) else ""
                simplified = f"GSH_{mv}"
            except:
                simplified = name[:10]
        elif 'PUTAO' in name:
            simplified = 'PUTAO'
        elif 'N gan' in name:
            simplified = 'NganLao'
        elif 'D mutang' in name:
            simplified = 'Dmutang'
        else:
            simplified = name[:10] + '..'
        simplified_names.append(simplified)

    print(f"\n🎯 成功加载 {len(class_names)} 个类别, {len(labels)} 条有效数据")
    print(f"📊 使用2个关键特征: {', '.join(required_features)}")
    return df, labels, class_names, simplified_names


# ==========================================
# 2. 简化版Pipeline - 直接使用2个特征，不进行特征工程
# ==========================================

class SimpleFeaturePipeline:
    def __init__(self):
        self.scaler = None
        self.selected_features = None

    def fit(self, X_train, y_train, feature_names):
        print("🛠️ Fitting Simple Feature Pipeline (只进行标准化)...")
        self.selected_features = feature_names
        self.scaler = StandardScaler()
        self.scaler.fit(X_train)
        print(f"📊 使用 {len(self.selected_features)} 个特征: {', '.join(self.selected_features)}")
        return self

    def transform(self, X):
        if self.scaler is None:
            raise ValueError("Pipeline not fitted!")
        return self.scaler.transform(X)


# ==========================================
# 3. LightGBM模型训练
# ==========================================

def train_lightgbm_model(X_train_raw, y_train, X_val_raw, y_val, feature_names, num_classes):
    """
    训练单个LightGBM模型
    """
    # 1. Pipeline (简化)
    pipeline = SimpleFeaturePipeline()
    pipeline.fit(X_train_raw, y_train, feature_names)
    X_train_proc = pipeline.transform(X_train_raw)
    X_val_proc = pipeline.transform(X_val_raw)

    # 2. 计算类别权重 (用于处理类别不平衡)
    class_counts = np.bincount(y_train)
    max_count = class_counts.max()
    class_weights = {}
    for class_id, count in enumerate(class_counts):
        if count > 0:
            weight = max_count / count
            class_weights[class_id] = weight
        else:
            class_weights[class_id] = 1.0

    # 3. 计算样本权重
    sample_weights = np.array([class_weights[label] for label in y_train])

    # 4. LightGBM模型训练
    print(f"\n🔄 Training LightGBM Model (2个特征)...")

    # LightGBM参数配置
    params = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'boosting_type': 'gbdt',
        'max_depth': 6,
        'learning_rate': 0.05,
        'n_estimators': 300,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_samples': 10,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    # 训练模型
    print("   正在训练模型...")

    # 创建数据集
    train_data = lgb.Dataset(
        X_train_proc,
        label=y_train,
        weight=sample_weights,
        feature_name=feature_names
    )

    val_data = lgb.Dataset(
        X_val_proc,
        label=y_val,
        feature_name=feature_names,
        reference=train_data
    )

    # 训练模型
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=params['n_estimators'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )

    # 使用scikit-learn接口进行预测
    lgb_classifier = lgb.LGBMClassifier(**params)
    lgb_classifier.fit(X_train_proc, y_train, sample_weight=sample_weights)

    # 5. 评估模型
    y_pred_train = lgb_classifier.predict(X_train_proc)
    train_acc = accuracy_score(y_train, y_pred_train)

    y_pred_val = lgb_classifier.predict(X_val_proc)
    val_acc = accuracy_score(y_val, y_pred_val)

    print(f"✅ 训练完成!")
    print(f"   Train Acc: {train_acc:.4f}")
    print(f"   Val Acc: {val_acc:.4f}")

    # 保存模型和pipeline
    joblib.dump(lgb_classifier, f'lightgbm_2features_model.pkl')
    joblib.dump(pipeline, f'lightgbm_2features_pipeline.pkl')

    return lgb_classifier, pipeline, train_acc, val_acc


def predict_lightgbm_model(model, pipeline, X_test_raw):
    """
    使用LightGBM模型进行预测
    """
    X_test_proc = pipeline.transform(X_test_raw)
    predictions = model.predict(X_test_proc)
    return predictions


# ==========================================
# 4. 绘图函数
# ==========================================

def plot_final_results(y_true, y_pred, class_names, simplified_names,
                       save_path='lightgbm_2features_confusion_matrix.png'):
    """
    绘制最终结果的混淆矩阵
    """
    print("\n🎨 Plotting Final Results...")
    fig, ax = plt.subplots(figsize=(16, 14))
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=False, cmap='Blues', ax=ax)

    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j + 0.5, i + 0.5, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black", fontsize=8)

    ax.set_xticklabels(simplified_names, rotation=45, ha='right')
    ax.set_yticklabels(simplified_names, rotation=0)
    ax.set_xlabel('预测类别')
    ax.set_ylabel('真实类别')
    ax.set_title(f'LightGBM模型混淆矩阵 (2个特征, 准确率: {accuracy_score(y_true, y_pred):.4f})')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"📊 Result Saved: {save_path}")
    print("\n📋 分类报告:")
    print(classification_report(y_true, y_pred, target_names=class_names))


def plot_lightgbm_feature_importance(model, feature_names, save_path='lightgbm_2features_feature_importance.png'):
    """
    绘制LightGBM特征重要性图
    """
    print("\n🔍 Plotting LightGBM Feature Importance...")

    # 获取特征重要性
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 方法1: 使用feature_importances_属性
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    # 绘制条形图
    axes[0].barh(range(len(feature_names)), importances[indices], color='steelblue')
    axes[0].set_yticks(range(len(feature_names)))
    axes[0].set_yticklabels(np.array(feature_names)[indices])
    axes[0].set_xlabel('特征重要性 (split)')
    axes[0].set_title('LightGBM特征重要性 (split)')

    # 方法2: 使用gain重要性
    try:
        # 对于LightGBM，我们需要从Booster中获取gain重要性
        booster = model.booster_

        # 获取特征重要性
        importance_dict = booster.feature_importance(importance_type='gain')

        # 转换为列表格式
        gain_values = []
        for i, feature in enumerate(feature_names):
            gain_values.append(importance_dict[i])

        # 排序
        gain_indices = np.argsort(gain_values)

        # 绘制条形图
        axes[1].barh(range(len(feature_names)), np.array(gain_values)[gain_indices], color='darkorange')
        axes[1].set_yticks(range(len(feature_names)))
        axes[1].set_yticklabels(np.array(feature_names)[gain_indices])
        axes[1].set_xlabel('特征重要性 (gain)')
        axes[1].set_title('LightGBM特征重要性 (gain)')

    except Exception as e:
        print(f"   警告: 无法获取gain重要性: {str(e)}")
        axes[1].text(0.5, 0.5, '无法获取gain重要性',
                     horizontalalignment='center', verticalalignment='center',
                     transform=axes[1].transAxes)
        axes[1].set_title('LightGBM特征重要性 (gain)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 LightGBM特征重要性图已保存: {save_path}")

    # 打印最重要的特征
    print(f"\n🎯 LightGBM模型最依赖的特征 (split):")
    for rank, idx in enumerate(indices):
        print(f"  {rank + 1}. {feature_names[idx]}: {importances[idx]:.4f}")

    # 如果gain重要性可用，也打印
    try:
        if 'gain_values' in locals() and len(gain_values) > 0:
            gain_indices_sorted = np.argsort(gain_values)[::-1]
            print(f"\n🎯 LightGBM模型最依赖的特征 (gain):")
            for rank, idx in enumerate(gain_indices_sorted):
                print(f"  {rank + 1}. {feature_names[idx]}: {gain_values[idx]:.4f}")
    except:
        pass


def plot_shap_feature_importance(model, pipeline, X_raw, y_test, class_names, simplified_names,
                                 sample_size=200, save_path='lightgbm_2features_shap_importance.png'):
    """
    使用SHAP分析LightGBM模型特征重要性并可视化
    """
    if not SHAP_AVAILABLE:
        print("⚠️ SHAP库未安装，跳过特征重要性分析")
        print("   请安装: pip install shap")
        return None

    print("\n🔍 Computing SHAP Feature Importance for LightGBM...")

    # 准备数据
    X_proc = pipeline.transform(X_raw)
    feature_names = pipeline.selected_features

    # 采样以加速计算
    if len(X_proc) > sample_size:
        print(f"   使用{sample_size}个样本进行SHAP分析以加速计算...")
        indices = np.random.choice(len(X_proc), sample_size, replace=False)
        X_sample = X_proc[indices]
        y_sample = y_test[indices]
    else:
        X_sample = X_proc
        y_sample = y_test
        print(f"   使用全部{len(X_sample)}个测试样本进行SHAP分析...")

    try:
        print("   正在计算SHAP值...")

        # 创建SHAP解释器
        explainer = shap.TreeExplainer(model)

        # 计算SHAP值
        shap_values = explainer.shap_values(X_sample)

        print(f"   SHAP值计算完成，SHAP值类型: {type(shap_values)}")

        # 处理SHAP值格式
        if isinstance(shap_values, list):
            print(f"   多分类SHAP值: {len(shap_values)}个类别")
            # 多分类：计算平均绝对值重要性
            shap_abs_mean = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
            # 使用第一个类别的SHAP值进行可视化
            shap_values_single = shap_values[0]
        else:
            print(f"   单分类SHAP值: 形状 {shap_values.shape}")
            shap_abs_mean = np.abs(shap_values).mean(axis=0)
            shap_values_single = shap_values

        # 创建SHAP可视化图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. SHAP摘要图 (使用第一个类别或单分类的SHAP值)
        try:
            shap.summary_plot(shap_values_single, X_sample, feature_names=feature_names,
                              max_display=10, show=False, plot_size=None)
            # 保存摘要图到单独的文件
            plt.tight_layout()
            plt.savefig('lightgbm_2features_shap_summary_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("   SHAP摘要图已保存: lightgbm_2features_shap_summary_plot.png")
        except Exception as e:
            print(f"   ⚠️ 无法绘制SHAP摘要图: {str(e)}")

        # 2. 特征重要性条形图（平均绝对值）
        sorted_idx = np.argsort(shap_abs_mean)
        sorted_features = [feature_names[i] for i in sorted_idx]
        sorted_values = shap_abs_mean[sorted_idx]

        axes[0, 0].barh(range(len(sorted_features)), sorted_values, color='steelblue')
        axes[0, 0].set_yticks(range(len(sorted_features)))
        axes[0, 0].set_yticklabels(sorted_features)
        axes[0, 0].set_xlabel('平均SHAP绝对值')
        axes[0, 0].set_title('SHAP特征重要性 (2个特征)')

        # 3. 特征依赖图（选择最重要的特征）
        most_important_feature_idx = np.argmax(shap_abs_mean)
        most_important_feature = feature_names[most_important_feature_idx]

        axes[0, 1].scatter(X_sample[:, most_important_feature_idx],
                           shap_values_single[:, most_important_feature_idx],
                           alpha=0.5, s=10)
        axes[0, 1].set_xlabel(most_important_feature)
        axes[0, 1].set_ylabel(f'SHAP值 for {most_important_feature}')
        axes[0, 1].set_title(f'{most_important_feature}的特征依赖图')

        # 4. SHAP值热力图 (前20个样本)
        sample_count = min(20, len(X_sample))
        shap_values_heatmap = shap_values_single[:sample_count]

        im = axes[1, 0].imshow(shap_values_heatmap.T, aspect='auto', cmap='RdBu_r')
        axes[1, 0].set_xlabel('样本')
        axes[1, 0].set_ylabel('特征')
        axes[1, 0].set_title('SHAP值热力图 (前20个样本)')
        axes[1, 0].set_xticks(range(sample_count))
        axes[1, 0].set_yticks(range(len(feature_names)))
        axes[1, 0].set_yticklabels(feature_names)
        plt.colorbar(im, ax=axes[1, 0])

        # 5. 各类别SHAP重要性对比
        if isinstance(shap_values, list) and len(shap_values) <= 10:  # 只显示前10个类别
            n_classes_to_show = min(10, len(shap_values))
            class_shap_means = []
            for i in range(n_classes_to_show):
                class_shap_means.append(np.abs(shap_values[i]).mean(axis=0))

            class_importance_matrix = np.array(class_shap_means)

            im2 = axes[1, 1].imshow(class_importance_matrix, cmap='YlOrRd', aspect='auto')
            axes[1, 1].set_xlabel('特征')
            axes[1, 1].set_ylabel('类别')
            axes[1, 1].set_title('各类别SHAP重要性对比')
            axes[1, 1].set_xticks(range(len(feature_names)))
            axes[1, 1].set_xticklabels(feature_names, rotation=45, ha='right', fontsize=8)
            axes[1, 1].set_yticks(range(n_classes_to_show))
            axes[1, 1].set_yticklabels([f'类别{i}' for i in range(n_classes_to_show)], fontsize=8)
            plt.colorbar(im2, ax=axes[1, 1], label='SHAP绝对值')
        else:
            axes[1, 1].text(0.5, 0.5, '类别过多，不显示对比图',
                            horizontalalignment='center', verticalalignment='center',
                            transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('各类别SHAP重要性对比')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 SHAP特征重要性图已保存: {save_path}")

        # 打印最重要的特征
        print(f"\n🎯 SHAP分析显示最重要的特征:")
        for i, idx in enumerate(np.argsort(shap_abs_mean)[::-1]):
            if idx < len(feature_names):
                print(f"  {i + 1}. {feature_names[idx]}: {shap_abs_mean[idx]:.4f}")

        return shap_values, feature_names

    except Exception as e:
        print(f"⚠️ SHAP分析失败: {str(e)}")
        import traceback
        traceback.print_exc()

        # 尝试简化版SHAP分析
        try:
            print("\n   ⚠️ 尝试简化版SHAP分析...")
            explainer = shap.Explainer(model, X_sample[:10])  # 使用更少的样本
            shap_values_simple = explainer(X_sample[:50])  # 计算更少的样本

            # 创建简化的SHAP图
            plt.figure(figsize=(10, 6))
            shap.plots.beeswarm(shap_values_simple, max_display=2, show=False)
            plt.tight_layout()
            plt.savefig('lightgbm_2features_simple_beeswarm.png', dpi=300, bbox_inches='tight')
            print("   简化版SHAP图已保存: lightgbm_2features_simple_beeswarm.png")
        except Exception as e2:
            print(f"   简化版SHAP分析也失败: {str(e2)}")

        return None


# ==========================================
# 5. 主流程
# ==========================================

def main_analysis():
    print("=" * 60)
    print("🔬 LightGBM分类系统 (2个关键特征)")
    print("=" * 60)

    if not LGB_AVAILABLE:
        print("❌ LightGBM不可用，请安装: pip install lightgbm")
        return

    # 使用2特征数据加载函数
    df, labels, class_names, simplified_names = load_2feature_data(
        'processed_valleys_data.json')
    X_raw = df.values
    y = labels
    feature_names = df.columns.tolist()

    print("\n[Step 1] Splitting Data (70% Train, 15% Val, 15% Test)...")
    # 先分割出测试集
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_raw, y, test_size=0.15, random_state=42, stratify=y)

    # 再从剩余数据中分割出训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)  # 0.1765 ≈ 15%/85%

    print(f"   Train: {len(X_train)} samples")
    print(f"   Val: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")

    # 训练LightGBM模型
    model, pipeline, train_acc, val_acc = train_lightgbm_model(
        X_train, y_train, X_val, y_val, feature_names, len(class_names))

    print("\n[Step 2] Evaluating on Test Set...")
    y_pred = predict_lightgbm_model(model, pipeline, X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"🏆 Test Accuracy: {test_acc:.4f}")

    # 绘制混淆矩阵
    plot_final_results(y_test, y_pred, class_names, simplified_names)

    # 绘制特征重要性图
    print(f"\n[Step 3] Generating Feature Importance Visualization...")
    plot_lightgbm_feature_importance(model, feature_names)

    # SHAP特征重要性分析
    print(f"\n[Step 4] Analyzing Feature Importance with SHAP...")
    shap_results = plot_shap_feature_importance(
        model, pipeline, X_test, y_test, class_names, simplified_names,
        sample_size=200, save_path='lightgbm_2features_shap_importance.png'
    )

    print("\n✅ LightGBM分析完成!")
    print(f"📁 已保存以下文件:")
    print(f"   - lightgbm_2features_confusion_matrix.png (混淆矩阵)")
    print(f"   - lightgbm_2features_feature_importance.png (特征重要性)")
    if SHAP_AVAILABLE:
        print(f"   - lightgbm_2features_shap_importance.png (SHAP分析)")
        print(f"   - lightgbm_2features_shap_summary_plot.png (SHAP摘要图)")
        print(f"   - lightgbm_2features_simple_beeswarm.png (简化版SHAP图 - 如果生成)")
    print(f"   - lightgbm_2features_model.pkl (模型文件)")
    print(f"   - lightgbm_2features_pipeline.pkl (预处理管道)")

    # 总结性能
    print(f"\n📊 模型性能总结:")
    print(f"   Train Accuracy: {train_acc:.4f}")
    print(f"   Validation Accuracy: {val_acc:.4f}")
    print(f"   Test Accuracy: {test_acc:.4f}")

    # 特征重要性总结
    print(f"\n🔍 2个特征的重要性总结:")
    print(f"   1. relative_intensity (相对强度): 描述信号的相对强度特征")
    print(f"   2. current_extreme (电流极值): 描述信号的电流极值特征")


if __name__ == "__main__":
    try:
        main_analysis()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()