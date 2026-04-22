import json
import warnings
import random
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway, kruskal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist, squareform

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
# 1. 数据解析与处理 - 只提取5个关键特征
# ==========================================

def parse_5feature_string(feature_str):
    """
    解析特征字符串，只提取5个关键特征

    5个关键特征（基于统计分析）：
    1. relative_intensity (相对强度)
    2. current_extreme (电流极值)
    3. dynamic_range (动态范围)
    4. peak_to_valley_ratio (峰谷比)
    5. normalized_valley (归一化谷深)
    """
    features = {}
    try:
        # 解析核心形态
        if "核心形态:" not in feature_str:
            raise ValueError("缺少 '核心形态' 字段")

        core_morphology = feature_str.split("核心形态:")[1].split("| 动力学:")[0]
        features['relative_intensity'] = float(core_morphology.split("相对强度:")[1].split(" |")[0].strip())
        features['current_extreme'] = float(core_morphology.split("电流极值(pA):")[1].split("；")[0])

        # 获取谷深用于计算
        valley_depth = float(core_morphology.split("谷深(pA):")[1].split("；")[0])

        # 计算动态范围
        features['dynamic_range'] = abs(features['current_extreme'] - valley_depth)

        # 计算峰谷比
        if abs(valley_depth) > 1e-8:
            features['peak_to_valley_ratio'] = abs(features['current_extreme'] / valley_depth)
        else:
            features['peak_to_valley_ratio'] = 1.0

        # 计算归一化谷深
        if abs(features['current_extreme']) > 1e-8:
            features['normalized_valley'] = valley_depth / features['current_extreme']
        else:
            features['normalized_valley'] = -0.85  # 默认值

        return features

    except Exception as e:
        # 截取前50个字符以便定位问题
        snippet = feature_str[:50] + "..." if len(feature_str) > 50 else feature_str
        print(f"⚠️ 数据解析失败: {str(e)} | 数据片段: {snippet}")
        return None


def load_5feature_data(json_file_path):
    """
    加载并预处理数据，只使用5个关键特征
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features_list = []
    labels = []
    label_mapping = {}
    current_label_id = 0
    skipped_count = 0

    for item in data:
        features = parse_5feature_string(item['input'])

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

    # 确保只有5个特征
    required_features = ['relative_intensity', 'current_extreme', 'dynamic_range',
                         'peak_to_valley_ratio', 'normalized_valley']

    # 检查缺失的特征
    missing_features = [f for f in required_features if f not in df.columns]
    if missing_features:
        print(f"⚠️ 警告: 缺失特征 {missing_features}，将填充默认值")
        for f in missing_features:
            if f == 'peak_to_valley_ratio':
                df[f] = 1.2  # 常见值
            elif f == 'normalized_valley':
                df[f] = -0.85  # 常见值
            elif f == 'dynamic_range':
                df[f] = 40.0  # 常见值
            else:
                df[f] = 0.0

    # 只保留5个关键特征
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
                simplified = name[:8] + '..'
        elif 'PUTAO' in name:
            simplified = 'PUTAO'
        elif 'N gan' in name:
            simplified = 'NganLao'
        elif 'D mutang' in name:
            simplified = 'Dmutang'
        else:
            # 进一步简化名称
            if 'uM' in name:
                parts = name.split('uM')
                if len(parts) > 1:
                    simplified = parts[1][:15] + '..'
                else:
                    simplified = name[:8] + '..'
            else:
                simplified = name[:8] + '..'
        simplified_names.append(simplified)

    print(f"\n🎯 成功加载 {len(class_names)} 个类别, {len(labels)} 条有效数据")
    print(f"📊 使用5个关键特征: {', '.join(required_features)}")

    # 显示类别分布
    class_counts = np.bincount(labels)
    print(f"\n📈 类别分布:")
    for i, count in enumerate(class_counts):
        print(f"  类别 {i} ({simplified_names[i]}): {count} 个样本 ({count / len(labels) * 100:.1f}%)")

    return df, labels, class_names, simplified_names


# ==========================================
# 2. 基本统计分析
# ==========================================

def basic_statistical_analysis(df, labels, class_names, simplified_names):
    """
    进行基本的统计分析
    """
    print("\n" + "=" * 60)
    print("📊 基本统计分析")
    print("=" * 60)

    # 1. 整体数据描述性统计
    print("\n📈 整体数据描述性统计:")
    print(df.describe())

    # 2. 按类别的描述性统计
    print("\n📊 按类别的描述性统计:")

    # 为每个类别计算统计量
    for class_id in range(len(class_names)):
        mask = (labels == class_id)
        if np.sum(mask) > 0:
            class_data = df[mask]
            print(f"\n类别 {class_id}: {simplified_names[class_id]}")
            print(f"  样本数: {len(class_data)}")
            for feature in df.columns:
                mean_val = class_data[feature].mean()
                std_val = class_data[feature].std()
                min_val = class_data[feature].min()
                max_val = class_data[feature].max()
                print(f"  {feature}: 均值={mean_val:.3f}, 标准差={std_val:.3f}, 范围=[{min_val:.3f}, {max_val:.3f}]")


def plot_feature_distributions(df, labels, class_names, simplified_names):
    """
    绘制特征分布图
    """
    print("\n🎨 绘制特征分布图...")

    n_features = len(df.columns)
    n_classes = len(class_names)

    # 1. 每个特征的箱线图（按类别）
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, feature in enumerate(df.columns):
        if i < len(axes):
            # 准备数据
            data_by_class = []
            class_labels = []

            for class_id in range(min(n_classes, 21)):  # 最多显示21个类别
                mask = (labels == class_id)
                if np.sum(mask) > 0:
                    data_by_class.append(df[feature][mask].values)
                    class_labels.append(simplified_names[class_id])

            # 绘制箱线图
            bp = axes[i].boxplot(data_by_class, labels=class_labels, patch_artist=True)

            # 设置颜色
            colors = plt.cm.Set3(np.linspace(0, 1, len(data_by_class)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)

            axes[i].set_title(f'{feature} 分布')
            axes[i].set_xlabel('类别')
            axes[i].set_ylabel('值')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)

    # 如果还有多余的子图，移除
    for i in range(len(df.columns), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.savefig('feature_boxplots_by_class.png', dpi=300, bbox_inches='tight')
    print(f"📊 特征箱线图已保存: feature_boxplots_by_class.png")

    # 2. 特征直方图（整体）
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, feature in enumerate(df.columns):
        if i < len(axes):
            axes[i].hist(df[feature].values, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
            axes[i].set_title(f'{feature} 直方图')
            axes[i].set_xlabel('值')
            axes[i].set_ylabel('频率')
            axes[i].grid(True, alpha=0.3)

            # 添加统计信息
            mean_val = df[feature].mean()
            std_val = df[feature].std()
            axes[i].axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'均值: {mean_val:.3f}')
            axes[i].axvline(mean_val + std_val, color='orange', linestyle=':', linewidth=1, label=f'±1标准差')
            axes[i].axvline(mean_val - std_val, color='orange', linestyle=':', linewidth=1)
            axes[i].legend()

    # 如果还有多余的子图，移除
    for i in range(len(df.columns), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.savefig('feature_histograms.png', dpi=300, bbox_inches='tight')
    print(f"📊 特征直方图已保存: feature_histograms.png")

    # 3. 特征相关性热力图
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('特征相关性热力图')
    plt.tight_layout()
    plt.savefig('feature_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"📊 特征相关性热力图已保存: feature_correlation_heatmap.png")

    # 4. 散点图矩阵
    if n_classes <= 10:  # 类别太多时散点图会太混乱
        plt.figure(figsize=(15, 12))
        scatter_matrix = pd.plotting.scatter_matrix(df, alpha=0.5, figsize=(15, 12),
                                                    diagonal='hist', grid=True)
        plt.suptitle('特征散点图矩阵', fontsize=16)
        plt.tight_layout()
        plt.savefig('feature_scatter_matrix.png', dpi=300, bbox_inches='tight')
        print(f"📊 特征散点图矩阵已保存: feature_scatter_matrix.png")


# ==========================================
# 3. 统计显著性检验
# ==========================================

def statistical_significance_tests(df, labels, class_names):
    """
    进行统计显著性检验
    """
    print("\n" + "=" * 60)
    print("🔬 统计显著性检验")
    print("=" * 60)

    n_features = len(df.columns)
    n_classes = len(class_names)

    # 1. 单因素方差分析 (ANOVA) - 检验每个特征在不同类别间是否有显著差异
    print("\n📊 单因素方差分析 (ANOVA):")
    print("特征在不同类别间是否有显著差异 (p<0.05 表示有显著差异)")
    print("-" * 80)

    for feature in df.columns:
        # 为每个特征准备数据
        data_by_class = []
        for class_id in range(n_classes):
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                data_by_class.append(df[feature][mask].values)

        # 进行ANOVA检验
        if len(data_by_class) >= 2:
            f_stat, p_value = f_oneway(*data_by_class)
            print(f"{feature}:")
            print(f"  F统计量 = {f_stat:.4f}, p值 = {p_value:.4e}")

            if p_value < 0.05:
                print(f"  ✅ 有显著差异 (p < 0.05)")
            else:
                print(f"  ❌ 无显著差异")
            print()

    # 2. Kruskal-Wallis H检验 (非参数ANOVA)
    print("\n📊 Kruskal-Wallis H检验 (非参数ANOVA):")
    print("特征在不同类别间是否有显著差异 (p<0.05 表示有显著差异)")
    print("-" * 80)

    for feature in df.columns:
        # 为每个特征准备数据
        data_by_class = []
        for class_id in range(n_classes):
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                data_by_class.append(df[feature][mask].values)

        # 进行Kruskal-Wallis检验
        if len(data_by_class) >= 2:
            h_stat, p_value = kruskal(*data_by_class)
            print(f"{feature}:")
            print(f"  H统计量 = {h_stat:.4f}, p值 = {p_value:.4e}")

            if p_value < 0.05:
                print(f"  ✅ 有显著差异 (p < 0.05)")
            else:
                print(f"  ❌ 无显著差异")
            print()


def calculate_class_separability(df, labels, class_names):
    """
    计算类别可分离性指标
    """
    print("\n" + "=" * 60)
    print("📈 类别可分离性分析")
    print("=" * 60)

    n_features = len(df.columns)
    n_classes = len(class_names)

    # 1. 计算类内和类间距离
    print("\n📊 类内和类间距离分析:")

    # 标准化数据
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    # 计算类内距离（每个类别内部样本间的平均距离）
    intra_class_distances = []
    for class_id in range(n_classes):
        mask = (labels == class_id)
        if np.sum(mask) > 1:  # 至少需要2个样本才能计算距离
            class_data = X_scaled[mask]
            # 计算类内所有样本对之间的欧氏距离
            distances = pdist(class_data, metric='euclidean')
            intra_class_distances.append(np.mean(distances))
            print(f"类别 {class_id}: 类内平均距离 = {np.mean(distances):.4f}")

    # 计算类间距离（不同类别中心之间的平均距离）
    class_centers = []
    for class_id in range(n_classes):
        mask = (labels == class_id)
        if np.sum(mask) > 0:
            class_centers.append(np.mean(X_scaled[mask], axis=0))

    if len(class_centers) >= 2:
        inter_class_distances = pdist(class_centers, metric='euclidean')
        avg_inter_distance = np.mean(inter_class_distances)
        print(f"\n类间平均距离 = {avg_inter_distance:.4f}")

        # 可分离性指数：类间距离 / 类内距离
        if intra_class_distances:
            avg_intra_distance = np.mean(intra_class_distances)
            separability_index = avg_inter_distance / avg_intra_distance
            print(f"可分离性指数 = {separability_index:.4f}")
            print(f"  (值越大表示类别越容易分离)")

    # 2. 计算每个特征的判别能力
    print("\n📊 每个特征的判别能力:")
    print("(使用F-ratio: 类间方差 / 类内方差)")

    for feature in df.columns:
        # 计算类内方差
        within_var = 0
        total_samples = 0

        for class_id in range(n_classes):
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                class_data = df[feature][mask].values
                within_var += np.sum((class_data - np.mean(class_data)) ** 2)
                total_samples += len(class_data)

        within_var = within_var / (total_samples - n_classes) if total_samples > n_classes else 0

        # 计算类间方差
        overall_mean = df[feature].mean()
        between_var = 0

        for class_id in range(n_classes):
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                class_mean = df[feature][mask].mean()
                class_size = np.sum(mask)
                between_var += class_size * (class_mean - overall_mean) ** 2

        between_var = between_var / (n_classes - 1) if n_classes > 1 else 0

        # 计算F-ratio
        f_ratio = between_var / within_var if within_var > 0 else 0

        print(f"{feature}:")
        print(f"  类间方差 = {between_var:.4f}, 类内方差 = {within_var:.4f}")
        print(f"  F-ratio = {f_ratio:.4f}")
        print()


# ==========================================
# 4. 降维和聚类分析
# ==========================================

def dimensionality_reduction_analysis(df, labels, class_names, simplified_names):
    """
    进行降维分析，观察数据在低维空间的分布
    """
    print("\n" + "=" * 60)
    print("🔍 降维分析")
    print("=" * 60)

    # 标准化数据
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    # 1. 主成分分析 (PCA)
    print("\n📊 主成分分析 (PCA):")
    pca = PCA(n_components=min(5, X_scaled.shape[1]))
    X_pca = pca.fit_transform(X_scaled)

    print(f"主成分解释方差比例:")
    for i, var_ratio in enumerate(pca.explained_variance_ratio_):
        print(f"  PC{i + 1}: {var_ratio:.4f} ({var_ratio * 100:.2f}%)")

    print(f"累计解释方差比例:")
    cumulative_var = np.cumsum(pca.explained_variance_ratio_)
    for i, cum_var in enumerate(cumulative_var):
        print(f"  PC{i + 1}: {cum_var:.4f} ({cum_var * 100:.2f}%)")

    # 绘制PCA结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # PCA散点图 (PC1 vs PC2)
    scatter = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels,
                                 cmap='tab20', alpha=0.6, s=20)
    axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
    axes[0, 0].set_title('PCA: PC1 vs PC2')
    axes[0, 0].grid(True, alpha=0.3)

    # PCA散点图 (PC1 vs PC3)
    scatter = axes[0, 1].scatter(X_pca[:, 0], X_pca[:, 2], c=labels,
                                 cmap='tab20', alpha=0.6, s=20)
    axes[0, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    axes[0, 1].set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2] * 100:.1f}%)')
    axes[0, 1].set_title('PCA: PC1 vs PC3')
    axes[0, 1].grid(True, alpha=0.3)

    # 特征在PC1和PC2上的载荷
    pca_loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

    axes[1, 0].quiver(np.zeros(pca_loadings.shape[0]),
                      np.zeros(pca_loadings.shape[0]),
                      pca_loadings[:, 0], pca_loadings[:, 1],
                      angles='xy', scale_units='xy', scale=1, color='r', alpha=0.6)

    for i, feature in enumerate(df.columns):
        axes[1, 0].annotate(feature,
                            xy=(pca_loadings[i, 0], pca_loadings[i, 1]),
                            xytext=(pca_loadings[i, 0] * 1.1, pca_loadings[i, 1] * 1.1),
                            fontsize=9)

    axes[1, 0].set_xlabel('PC1')
    axes[1, 0].set_ylabel('PC2')
    axes[1, 0].set_title('特征在PC1和PC2上的载荷')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[1, 0].axvline(x=0, color='k', linestyle='-', alpha=0.3)
    axes[1, 0].set_xlim([-1, 1])
    axes[1, 0].set_ylim([-1, 1])

    # 方差解释比例条形图
    components = range(1, len(pca.explained_variance_ratio_) + 1)
    axes[1, 1].bar(components, pca.explained_variance_ratio_, alpha=0.7, color='steelblue')
    axes[1, 1].plot(components, cumulative_var, 'ro-', linewidth=2)
    axes[1, 1].set_xlabel('主成分')
    axes[1, 1].set_ylabel('解释方差比例')
    axes[1, 1].set_title('PCA方差解释比例')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xticks(components)

    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 PCA分析图已保存: pca_analysis.png")

    # 2. t-SNE降维 (如果样本数不太大)
    if X_scaled.shape[0] <= 5000:
        print("\n📊 t-SNE降维分析:")
        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            X_tsne = tsne.fit_transform(X_scaled)

            plt.figure(figsize=(12, 10))
            scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels,
                                  cmap='tab20', alpha=0.6, s=20)
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.title('t-SNE降维可视化')
            plt.grid(True, alpha=0.3)

            # 添加图例
            if len(class_names) <= 20:
                handles, _ = scatter.legend_elements()
                plt.legend(handles, simplified_names,
                           title="类别", bbox_to_anchor=(1.05, 1), loc='upper left')

            plt.tight_layout()
            plt.savefig('tsne_visualization.png', dpi=300, bbox_inches='tight')
            print(f"📊 t-SNE可视化图已保存: tsne_visualization.png")
        except Exception as e:
            print(f"⚠️ t-SNE分析失败: {str(e)}")

    # 3. 层次聚类热力图
    print("\n📊 层次聚类分析...")

    # 计算类别均值
    class_means = []
    class_labels_for_cluster = []

    for class_id in range(len(class_names)):
        mask = (labels == class_id)
        if np.sum(mask) > 0:
            class_means.append(df[mask].mean().values)
            class_labels_for_cluster.append(simplified_names[class_id])

    if class_means:
        class_means_array = np.array(class_means)

        # 标准化每个特征
        class_means_scaled = (class_means_array - class_means_array.mean(axis=0)) / class_means_array.std(axis=0)

        # 创建聚类热力图
        plt.figure(figsize=(14, 10))

        # 使用相关性作为距离度量
        linkage_matrix = sch.linkage(class_means_scaled, method='average', metric='correlation')
        dendrogram = sch.dendrogram(linkage_matrix, labels=class_labels_for_cluster,
                                    orientation='left', leaf_font_size=10)

        plt.title('类别层次聚类 (基于特征均值)')
        plt.xlabel('距离')
        plt.tight_layout()
        plt.savefig('hierarchical_clustering.png', dpi=300, bbox_inches='tight')
        print(f"📊 层次聚类图已保存: hierarchical_clustering.png")

        # 创建热力图
        plt.figure(figsize=(12, 10))

        # 重新排列数据以匹配聚类顺序
        reorder_indices = dendrogram['leaves']
        reordered_data = class_means_scaled[reorder_indices, :]
        reordered_labels = [class_labels_for_cluster[i] for i in reorder_indices]

        sns.heatmap(reordered_data,
                    xticklabels=df.columns,
                    yticklabels=reordered_labels,
                    cmap='RdBu_r', center=0,
                    cbar_kws={"label": "标准化特征值"})

        plt.title('类别特征热力图 (聚类排序)')
        plt.tight_layout()
        plt.savefig('class_feature_heatmap.png', dpi=300, bbox_inches='tight')
        print(f"📊 类别特征热力图已保存: class_feature_heatmap.png")


# ==========================================
# 5. 分类可行性评估
# ==========================================

def classification_feasibility_assessment(df, labels, class_names):
    """
    评估使用这5个特征进行分类的可行性
    """
    print("\n" + "=" * 60)
    print("🎯 分类可行性评估")
    print("=" * 60)

    n_classes = len(class_names)
    n_features = len(df.columns)

    # 1. 计算类别间的马氏距离
    print("\n📊 类别间马氏距离分析:")
    print("(马氏距离考虑了特征之间的相关性，值越大表示类别越容易区分)")

    # 计算总体协方差矩阵
    cov_matrix = np.cov(df.values.T)

    # 计算每对类别之间的马氏距离
    mahalanobis_distances = []

    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            mask_i = (labels == i)
            mask_j = (labels == j)

            if np.sum(mask_i) > 0 and np.sum(mask_j) > 0:
                mean_i = df[mask_i].mean().values
                mean_j = df[mask_j].mean().values

                # 计算马氏距离
                diff = mean_i - mean_j
                try:
                    inv_cov_matrix = np.linalg.inv(cov_matrix)
                    mahal_dist = np.sqrt(diff.T @ inv_cov_matrix @ diff)
                    mahalanobis_distances.append(mahal_dist)
                except:
                    # 如果协方差矩阵不可逆，使用欧氏距离
                    euclidean_dist = np.sqrt(np.sum(diff ** 2))
                    mahalanobis_distances.append(euclidean_dist)

    if mahalanobis_distances:
        avg_mahal_dist = np.mean(mahalanobis_distances)
        min_mahal_dist = np.min(mahalanobis_distances)
        max_mahal_dist = np.max(mahalanobis_distances)

        print(f"平均马氏距离: {avg_mahal_dist:.4f}")
        print(f"最小马氏距离: {min_mahal_dist:.4f}")
        print(f"最大马氏距离: {max_mahal_dist:.4f}")

        # 评估标准
        print(f"\n🎯 评估标准:")
        print(f"  平均距离 > 3.0: 类别容易区分")
        print(f"  平均距离 1.5-3.0: 类别可能可以区分")
        print(f"  平均距离 < 1.5: 类别难以区分")

        if avg_mahal_dist > 3.0:
            print(f"  ✅ 基于马氏距离，类别容易区分")
        elif avg_mahal_dist > 1.5:
            print(f"  ⚠️ 基于马氏距离，类别可能可以区分")
        else:
            print(f"  ❌ 基于马氏距离，类别难以区分")
    else:
        avg_mahal_dist = 0
        print("⚠️ 无法计算马氏距离")

    # 2. 计算类别重叠度
    print("\n📊 类别重叠度分析:")

    # 对于每个特征，计算类别间的重叠系数
    overlap_coefficients = []

    for feature in df.columns:
        # 计算所有类别在该特征上的范围
        all_min = df[feature].min()
        all_max = df[feature].max()

        # 计算每个类别的范围
        class_ranges = []
        for class_id in range(n_classes):
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                class_min = df[feature][mask].min()
                class_max = df[feature][mask].max()
                class_ranges.append((class_min, class_max))

        # 计算重叠度
        total_overlap = 0
        total_pairs = 0

        for i in range(len(class_ranges)):
            for j in range(i + 1, len(class_ranges)):
                min_i, max_i = class_ranges[i]
                min_j, max_j = class_ranges[j]

                # 计算重叠长度
                overlap_start = max(min_i, min_j)
                overlap_end = min(max_i, max_j)

                if overlap_end > overlap_start:
                    overlap_length = overlap_end - overlap_start
                    range_i = max_i - min_i
                    range_j = max_j - min_j

                    # 平均重叠比例
                    avg_overlap = (overlap_length / range_i + overlap_length / range_j) / 2
                    total_overlap += avg_overlap
                    total_pairs += 1

        if total_pairs > 0:
            avg_overlap = total_overlap / total_pairs
            overlap_coefficients.append(avg_overlap)
            print(f"{feature}: 平均重叠度 = {avg_overlap:.4f}")

    if overlap_coefficients:
        avg_overlap_all = np.mean(overlap_coefficients)
        print(f"\n所有特征的平均重叠度: {avg_overlap_all:.4f}")

        print(f"\n🎯 评估标准:")
        print(f"  平均重叠度 < 0.2: 类别区分度好")
        print(f"  平均重叠度 0.2-0.5: 类别有一定区分度")
        print(f"  平均重叠度 > 0.5: 类别区分度差")

        if avg_overlap_all < 0.2:
            print(f"  ✅ 基于重叠度分析，类别区分度好")
        elif avg_overlap_all < 0.5:
            print(f"  ⚠️ 基于重叠度分析，类别有一定区分度")
        else:
            print(f"  ❌ 基于重叠度分析，类别区分度差")
    else:
        avg_overlap_all = 0.5  # 默认值
        print("⚠️ 无法计算重叠度")

    # 3. 基于统计检验的分类可行性总结
    print("\n" + "=" * 60)
    print("📋 分类可行性总结")
    print("=" * 60)

    print(f"\n📊 数据集信息:")
    print(f"  类别数量: {n_classes}")
    print(f"  特征数量: {n_features}")
    print(f"  总样本数: {len(df)}")

    # 检查每个类别的样本数
    class_counts = np.bincount(labels)
    min_samples = np.min(class_counts)
    max_samples = np.max(class_counts)

    print(f"\n📈 样本分布:")
    print(f"  最少样本的类别: {min_samples} 个样本")
    print(f"  最多样本的类别: {max_samples} 个样本")
    print(f"  类别不平衡比例: {max_samples / min_samples:.2f}:1" if min_samples > 0 else "  有类别样本数为0")

    print(f"\n🔍 特征分析:")
    for feature in df.columns:
        feature_range = df[feature].max() - df[feature].min()
        feature_std = df[feature].std()
        print(f"  {feature}: 范围={feature_range:.3f}, 标准差={feature_std:.3f}")

    print(f"\n🎯 最终建议:")

    # 检查关键指标是否已定义
    if 'avg_mahal_dist' in locals() and 'avg_overlap_all' in locals():
        if n_features >= 5 and avg_mahal_dist > 2.0 and avg_overlap_all < 0.4:
            print(f"  ✅ 从统计角度看，使用这5个特征进行21分类是可行的")
            print(f"  ✅ 建议: 可以尝试使用传统的机器学习方法（如SVM、随机森林）")
        elif n_features >= 3 and avg_mahal_dist > 1.5 and avg_overlap_all < 0.6:
            print(f"  ⚠️ 从统计角度看，使用这5个特征进行21分类有一定挑战")
            print(f"  ⚠️ 建议: 可能需要更复杂的模型或特征工程")
        else:
            print(f"  ❌ 从统计角度看，使用这5个特征进行21分类很困难")
            print(f"  ❌ 建议: 需要更多特征或重新设计特征")
    else:
        print(f"  ⚠️ 无法获取完整评估指标，请检查数据")
        print(f"  ⚠️ 建议: 检查数据质量和特征提取过程")


# ==========================================
# 6. 主流程
# ==========================================

def statistical_analysis_main():
    print("=" * 60)
    print("🔬 纯数学统计分析系统 (5个关键特征, 21个类别)")
    print("=" * 60)

    # 使用5特征数据加载函数
    df, labels, class_names, simplified_names = load_5feature_data(
        'processed_valleys_data.json')

    # 1. 基本统计分析
    basic_statistical_analysis(df, labels, class_names, simplified_names)

    # 2. 绘制特征分布图
    plot_feature_distributions(df, labels, class_names, simplified_names)

    # 3. 统计显著性检验
    statistical_significance_tests(df, labels, class_names)

    # 4. 类别可分离性分析
    calculate_class_separability(df, labels, class_names)

    # 5. 降维和聚类分析
    dimensionality_reduction_analysis(df, labels, class_names, simplified_names)

    # 6. 分类可行性评估
    classification_feasibility_assessment(df, labels, class_names)

    print("\n✅ 统计分析完成!")
    print(f"📁 已生成以下分析文件:")
    print(f"   - feature_boxplots_by_class.png (特征箱线图)")
    print(f"   - feature_histograms.png (特征直方图)")
    print(f"   - feature_correlation_heatmap.png (特征相关性热力图)")
    print(f"   - feature_scatter_matrix.png (特征散点图矩阵 - 如果生成)")
    print(f"   - pca_analysis.png (PCA分析图)")
    print(f"   - tsne_visualization.png (t-SNE可视化图 - 如果生成)")
    print(f"   - hierarchical_clustering.png (层次聚类图)")
    print(f"   - class_feature_heatmap.png (类别特征热力图)")
    print(f"\n📊 所有统计分析结果已显示在控制台输出中")


if __name__ == "__main__":
    try:
        statistical_analysis_main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()