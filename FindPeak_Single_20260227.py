import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re
import gc  # 新增：用于内存回收
from scipy.signal import medfilt, savgol_filter
import warnings

# 忽略警告信息（通常用于忽略不必要的运行时警告）
warnings.filterwarnings('ignore')

# 设置matplotlib绘图参数，优化大数据的绘图性能和样式
plt.rcParams['agg.path.chunksize'] = 10000  # 路径渲染时的分块大小，防止大数据绘图卡顿
plt.rcParams['font.family'] = 'Arial'  # 设置全局字体
plt.rcParams['font.size'] = 8  # 字体大小
plt.rcParams['axes.linewidth'] = 0.5  # 坐标轴线宽
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def evaluate_detection_quality(features, baseline_std):
    """
    评估检测到的特征的质量指标。

    参数:
        features (list): 检测到的事件特征列表，每个元素是一个字典。
        baseline_std (float): 基线的标准差，用于计算深度一致性。

    返回:
        dict: 包含平均信噪比、深度变异系数、有效事件数和信噪比标准差的质量指标。
    """
    if not features:
        return {'avg_snr': 0, 'depth_variation': 0, 'valid_event_count': 0, 'snr_std': 0}

    # 提取所有事件的有效信噪比（大于0）
    snr_values = [f['signal_to_noise'] for f in features if f['signal_to_noise'] > 0]
    depth_values = [f['valley_depth'] for f in features]  # 所有事件的谷深

    avg_snr = np.mean(snr_values) if snr_values else 0
    # 深度变异系数：深度的标准差除以基线标准差，反映深度的一致性
    depth_consistency = np.std(depth_values) / baseline_std if baseline_std and depth_values else 0

    return {
        'avg_snr': avg_snr,
        'depth_variation': depth_consistency,
        'valid_event_count': len(features),
        'snr_std': np.std(snr_values) if snr_values else 0
    }


# 因为数据太大了，所以就直接按信号区间等分切了1000份儿，然后看哪一个区间中的值最多，即所谓的频数最大，则该区间/2便可视为该信号区间的众数
def calculate_baseline_mode(signal, bins=1000):
    """
    计算信号的众数作为稳健基线。

    原理：
        1. 使用箱线图法剔除异常值（超出Q1-1.5*IQR 或 Q3+1.5*IQR 的点）。
        2. 对剩余信号绘制直方图，取频数最高的区间的中点作为众数估计。
        3. 返回该值作为基线。

    参数:
        signal (array-like): 输入信号（通常是滤波后的电流数据）。
        bins (int): 直方图的分箱数，默认为1000。

    返回:
        float: 信号的众数估计值，作为基线。
    """
    # 计算第一四分位数(Q1)和第三四分位数(Q3)
    q1, q3 = np.percentile(signal, [25, 75])
    iqr = q3 - q1
    # 定义异常值界限：低于Q1-1.5*IQR或高于Q3+1.5*IQR的点视为异常值
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    # 保留正常范围内的点
    filtered_signal = signal[(signal >= lower_bound) & (signal <= upper_bound)]

    # 如果全部被剔除（罕见情况），则回退到原始信号
    if len(filtered_signal) == 0:
        filtered_signal = signal

    # 对过滤后的信号绘制直方图，得到每个区间的频数和边界
    counts, bin_edges = np.histogram(filtered_signal, bins=bins)
    # 找到频数最大的区间索引
    peak_idx = np.argmax(counts)
    # 取该区间的中点作为众数估计值
    mode_value = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
    return mode_value


def remove_outliers_mad(y_data, threshold=3.5):
    """
    【修改1】基于中位数绝对偏差 (MAD) 的稳健离群值剔除，仅去除极端的毛刺。
    不会误删幅度较大的真实事件。
    """
    median = np.median(y_data)
    mad = np.median(np.abs(y_data - median))
    if mad == 0:
        return np.ones_like(y_data, dtype=bool)
    modified_zscore = 0.6745 * (y_data - median) / mad
    return np.abs(modified_zscore) <= threshold


def calculate_comprehensive_snr(y_data, peak_idx, left_bound, right_bound, noise_window=10):
    """
    计算综合信噪比(SNR)。

    方法：取事件左侧和右侧的紧邻区域作为噪声估计，事件本身的深度作为信号强度，
         信号深度 / 噪声标准差 即为SNR。

    参数:
        y_data (array): 滤波后的信号数据。
        peak_idx (int): 谷值点的索引。
        left_bound (int): 事件起始索引。
        right_bound (int): 事件结束索引。
        noise_window (int): 从事件两侧取多少点作为噪声区域，默认为10。

    返回:
        float: 信噪比，若无法计算则返回0。
    """
    # 确定噪声区域：事件左侧之前 noise_window 个点，事件右侧之后 noise_window 个点
    pre_noise_start = max(0, left_bound - noise_window)
    pre_noise_end = left_bound
    post_noise_start = right_bound
    post_noise_end = min(len(y_data), right_bound + noise_window)

    # 拼接两侧噪声区域
    noise_region = np.concatenate([
        y_data[pre_noise_start:pre_noise_end],
        y_data[post_noise_start:post_noise_end]
    ])

    # 噪声区域点数太少则无法估计
    if len(noise_region) < 5:
        return 0
    noise_std = np.std(noise_region)
    if noise_std == 0:
        return 0

    # 信号深度：事件区间内的中位数减去谷值点的值（取中位数可减少极端值影响）【原始方法，保持不变】
    signal_depth = np.median(y_data[left_bound:right_bound]) - y_data[peak_idx]
    return signal_depth / noise_std


def calculate_kinetic_features(y_data, x_data, start_idx, peak_idx, end_idx, baseline_mean):
    """
    计算事件的动力学特征：上升时间、下降时间、半高全宽(FWHM)。

    参数:
        y_data (array): 滤波后的信号。
        x_data (array): 时间轴数据。
        start_idx (int): 事件起始索引。
        peak_idx (int): 谷值点索引。
        end_idx (int): 事件结束索引。
        baseline_mean (float): 基线值。

    返回:
        dict: 包含上升时间、下降时间、半高全宽的字典。
    """
    # 上升时间：从事件起点到谷值点的时间
    rise_time = x_data[peak_idx] - x_data[start_idx]
    # 下降时间：从谷值点到事件终点的时间
    fall_time = x_data[end_idx] - x_data[peak_idx]

    # 半高值：基线到谷值的一半高度对应的电流值
    valley_val = y_data[peak_idx]
    half_height = baseline_mean - (baseline_mean - valley_val) / 2  # 防止数据越界

    # 寻找左侧半高位置：从谷值点向左扫描，找到第一个 >= half_height 的点
    left_x = x_data[start_idx]
    for i in range(peak_idx, start_idx - 1, -1):
        if y_data[i] >= half_height:
            left_x = x_data[i]
            break

    # 寻找右侧半高位置：从谷值点向右扫描，找到第一个 >= half_height 的点
    right_x = x_data[end_idx]
    for i in range(peak_idx, end_idx + 1):
        if y_data[i] >= half_height:
            right_x = x_data[i]
            break

    # 半高全宽 = 右侧半高时间 - 左侧半高时间
    fwhm = right_x - left_x

    return {
        'rise_time': rise_time,
        'fall_time': fall_time,
        'full_width_half_max': fwhm
    }


def validate_parameters(sampling_rate):
    """
    验证采样率参数是否有效。
    """
    if sampling_rate <= 0:
        raise ValueError("采样率必须为正数")
    return True


def parse_voltage_from_filename(filename):
    """
    从文件名中解析电压值（单位mV），例如 "500 mV" 返回 500。
    """
    voltage_match = re.search(r'(\d+)\s*mV', filename, re.IGNORECASE)
    return int(voltage_match.group(1)) if voltage_match else None


def get_processing_params():
    """
    获取统一的处理参数集，用于后续滤波和分类。
    """
    return {
        'noise_window': 8,  # 噪声窗口（用于SNR计算）
        'savgol_window': 9,  # Savgol滤波器窗口长度
        'kernel_size': 3,  # 中值滤波器核大小
        'outlier_sigma': 4.0,  # 异常值去除的sigma倍数（仅用于MAD方法）
        # 持续时间范围及最小间隔将在主函数中覆盖使用
        'min_width': 3,
        'max_width': 20,
        'min_distance': 10
    }


def create_connected_peaks_image(features, x_data, y_data, baseline_value,
                                 x_col, y_col, start_idx, output_image,
                                 xlim=None, ylim=None, figsize=(8, 5)):
    """
    绘制连接峰事件图片，将所有检测到的事件片段连接在一起，并在同一图上显示。
    每个事件用统一颜色绘制，并标记谷值点。

    参数:
        features (list): 事件特征列表。
        x_data (array): 时间轴数据。
        y_data (array): 滤波后的信号数据。
        baseline_value (float): 基线值。
        x_col (str): 时间列名。
        y_col (str): 信号列名。
        start_idx (int): 数据起始行（用于上下文，此处未使用）。
        output_image (str): 输出图片路径（基础名，函数会添加后缀）。
        xlim, ylim: 坐标轴范围，可选。
        figsize: 图像大小。
    返回:
        str: 实际保存的图片路径。
    """
    if not features:
        print("无事件，跳过连接峰图绘制。")
        return

    print(f"\n开始创建连接峰事件图片...")
    # 按起始时间排序
    sorted_features = sorted(features, key=lambda x: x['start_time'])
    fig, ax = plt.subplots(figsize=figsize)

    # 统一颜色和标记（不再按分类区分）
    event_color = '#0072B2'  # 蓝色
    event_marker = 'o'  # 圆圈

    all_x_segments = []
    all_y_segments = []

    # 遍历每个事件，绘制曲线和谷值点
    for i, feature in enumerate(sorted_features):
        array_start = feature['array_start_idx']
        array_end = feature['array_end_idx']

        if array_start < 0 or array_end >= len(y_data):
            continue

        segment_x = x_data[array_start:array_end + 1]
        segment_y = y_data[array_start:array_end + 1]

        all_x_segments.extend(segment_x)
        all_y_segments.extend(segment_y)

        # 绘制事件曲线（统一颜色）
        ax.plot(segment_x, segment_y, linewidth=0.7, alpha=0.9,
                color=event_color, label='Events' if i == 0 else "", zorder=2)

        # 标记谷值点
        valley_value = feature['extreme_value']
        rel_idx = feature.get('relative_peak_idx', 0)

        if rel_idx < len(segment_x):
            valley_t = segment_x[rel_idx]
            ax.scatter(valley_t, valley_value,
                       color=event_color, s=20, marker=event_marker,
                       edgecolors='#000000', linewidth=0.5, zorder=3)

    # 【修改2】将基线绘制和坐标自动范围移到数据收集完成之后
    if all_x_segments:
        min_x, max_x = min(all_x_segments), max(all_x_segments)
        ax.plot([min_x, max_x], [baseline_value, baseline_value],
                linewidth=0.6, alpha=0.8, color='#D55E00',
                linestyle='--', label='Baseline', zorder=1)

        # 自动设置坐标轴范围（如果未提供）
        if xlim is None:
            x_margin = (max_x - min_x) * 0.05
            xlim = [min_x - x_margin, max_x + x_margin]
        if ylim is None and all_y_segments:
            y_min, y_max = min(all_y_segments), max(all_y_segments)
            y_lim_min = min(y_min, baseline_value)
            y_lim_max = max(y_max, baseline_value)
            y_margin = (y_lim_max - y_lim_min) * 0.1
            ylim = [y_lim_min - y_margin, y_lim_max + y_margin]

    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)

    # 美化图像
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)

    title = f"Connected Peaks ({len(sorted_features)} events) - 0.1 < Sym < 0.55"
    if features[0].get('voltage_mv'):
        title += f" - {features[0]['voltage_mv']} mV"
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7, loc='best')
    ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)
    plt.tight_layout()

    connected_image = None  # 初始化，避免未定义
    if output_image:
        output_dir = os.path.dirname(output_image)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        base_name = os.path.splitext(output_image)[0]
        connected_image = f"{base_name}_connected_peaks.png"
        plt.savefig(connected_image, dpi=600, bbox_inches='tight', format='png')
        print(f"连接峰事件图片保存至: {connected_image}")
    plt.close(fig)
    return connected_image


def create_detail_comparison_image(features, x_data, y_data_raw, y_data_filtered, baseline_value, output_path):
    """
    创建详细对比图（Zoom In），展示原始数据 vs 滤波数据，仅显示深度最大的前6个事件。
    每个事件单独一个子图，并标注检测到的区域。

    参数:
        features (list): 事件特征列表。
        x_data (array): 时间轴数据。
        y_data_raw (array): 原始信号数据。
        y_data_filtered (array): 滤波后信号数据。
        baseline_value (float): 基线值。
        output_path (str): 输出图片的基础路径（函数会添加后缀）。
    """
    if not features or not output_path:
        return

    # 按谷深排序，取前6个
    top_features = sorted(features, key=lambda x: x['valley_depth'], reverse=True)[:6]

    rows = min(len(top_features), 6)
    if rows == 0:
        return

    fig, axes = plt.subplots(rows, 1, figsize=(8, 2 * rows), sharex=False)
    if rows == 1:
        axes = [axes]

    print(f"正在生成Top {rows} 事件的原始/滤波对比细节图...")

    for i, (ax, feature) in enumerate(zip(axes, top_features)):
        # 获取事件索引范围，前后扩展20个点以便观察上下文
        start = max(0, feature['array_start_idx'] - 20)
        end = min(len(y_data_raw), feature['array_end_idx'] + 20)

        t = x_data[start:end]
        raw = y_data_raw[start:end]
        filt = y_data_filtered[start:end]

        # 绘制原始信号（灰色）、滤波信号（蓝色）、基线（橙色虚线）
        ax.plot(t, raw, color='#999999', alpha=0.6, linewidth=1, label='Raw Signal')
        ax.plot(t, filt, color='#0072B2', linewidth=1.5, label='Filtered')
        ax.axhline(baseline_value, color='#D55E00', linestyle='--', linewidth=1, label='Baseline')

        # 用黄色半透明区域标记检测到的事件范围
        ax.axvspan(feature['start_time'], feature['end_time'], color='yellow', alpha=0.2, label='Detected Region')

        ax.set_ylabel('Current (pA)')
        if i == 0:
            ax.legend(loc='upper right', fontsize=6)

        # 隐藏顶部和右边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()

    # 保存图片
    base_name = os.path.splitext(output_path)[0]
    detail_image = f"{base_name}_detail_comparison.png"
    plt.savefig(detail_image, dpi=300, bbox_inches='tight')
    print(f"事件细节对比图保存至: {detail_image}")
    plt.close(fig)


def auto_detect_significant_feature(
        csv_file_path,
        start_row=0,
        end_row=None,
        max_peak_count=500,
        x_col=None,
        y_col=None,
        plot_result=True,
        output_image="detected_valley_features.png",
        output_csv="detected_valley_features.csv",
        sampling_rate=1e6,
        enable_filtering=True,
        savgol_polyorder=3,
        enable_outlier_removal=False,  # 【修改1】默认关闭
        create_connected_peaks=True
):
    """
    自动检测显著特征（谷值）的主函数。
    （详细文档不变，仅移除事件分类相关内容）
    """
    global connected_image_path
    voltage_mv = parse_voltage_from_filename(os.path.basename(csv_file_path))
    proc_params = get_processing_params()

    # 最大持续时间从20点改为200点（对应2000 μs）  # 注释修正：200点对应200 μs @ 1MHz
    LIMIT_MAX_WIDTH = 200
    LIMIT_MIN_WIDTH = 3
    LIMIT_MIN_DISTANCE = 10
    SYMMETRY_MIN = 0.1
    SYMMETRY_MAX = 0.55

    print(f"已加载统一处理参数集，电压信息: {voltage_mv if voltage_mv else '未识别'} mV")
    print(f"【逻辑优化】使用Mode作为稳健基线")
    print(f"【严格约束】持续时间 [{LIMIT_MIN_WIDTH}, {LIMIT_MAX_WIDTH}] 点")
    print(f"【连续性】掩膜法确保事件在基线下方完全连续")
    print(f"【筛选条件】对称性比率需在 ({SYMMETRY_MIN}, {SYMMETRY_MAX}) 之间")
    print(f"【重要修改】深度筛选条件：|谷深| > 1.5 * |基线众数|")
    print(f"【新逻辑】若事件中存在高于基线的点，且其最大值 ≥ |基线值| × 1.2，则视为无效峰")

    validate_parameters(sampling_rate)
    np.random.seed(42)

    try:
        # 文件读取与数据加载（保持不变）...
        if not os.path.exists(csv_file_path):
            print(f"错误: 文件不存在 - {csv_file_path}")
            return None

        with open(csv_file_path, 'r', encoding='utf-8') as f:
            header_line = f.readline().strip()
            total_data_rows = sum(1 for _ in f)
        all_columns = [col.strip() for col in header_line.split(',')]

        end_row = min(end_row, total_data_rows - 1) if end_row else total_data_rows - 1
        actual_row_count = end_row - start_row + 1

        if x_col is None:
            time_keywords = ['time', '时刻', 't(s)', 't', '时间']
            for col in all_columns:
                if any(keyword in col.lower() for keyword in time_keywords):
                    x_col = col
                    break
            x_col = x_col or all_columns[0]
        if y_col is None:
            for col in all_columns:
                if col != x_col:
                    y_col = col
                    break

        skip_rows = list(range(1, start_row + 1)) if start_row > 0 else None
        df = pd.read_csv(
            csv_file_path,
            skiprows=skip_rows,
            nrows=actual_row_count,
            usecols=[x_col, y_col],
            header=0
        ).dropna(subset=[x_col, y_col])

        # 【修改1】改用MAD稳健离群值剔除，默认关闭
        if enable_outlier_removal and not df.empty:
            mask = remove_outliers_mad(df[y_col].values, threshold=proc_params['outlier_sigma'])
            df = df[mask]
            print(f"MAD离群值剔除: 保留 {mask.sum()}/{len(mask)} 个点")

        if df.empty:
            return None

        df['global_row'] = start_row + df.index
        y_data_raw = df[y_col].values
        x_data = df[x_col].values

        if enable_filtering:
            y_data = medfilt(y_data_raw, kernel_size=proc_params['kernel_size'])
            if len(y_data) > proc_params['savgol_window']:
                y_data = savgol_filter(y_data, proc_params['savgol_window'], savgol_polyorder)
        else:
            y_data = y_data_raw.copy()

        baseline_mode = calculate_baseline_mode(y_data)
        baseline_std = np.std(y_data[np.abs(y_data - baseline_mode) < np.std(y_data)])
        if baseline_std == 0:
            baseline_std = np.std(y_data)

        print(f"基线统计: Mode(众数)={baseline_mode:.6f}, 局部Std={baseline_std:.6f}")

        all_features = []
        excluded_count_symmetry = 0
        excluded_count_upward = 0
        excluded_count_depth = 0

        is_below_baseline = y_data < (baseline_mode - 1e-12)
        padded_mask = np.concatenate(([False], is_below_baseline, [False]))
        diffs = np.diff(padded_mask.astype(int))
        start_indices = np.where(diffs == 1)[0]
        end_indices = np.where(diffs == -1)[0] - 1

        print(f"初步识别到 {len(start_indices)} 个低于基线(Mode)的连续片段")

        abs_baseline = abs(baseline_mode)
        upward_threshold = abs_baseline * 1.2

        last_valid_end_idx = -LIMIT_MIN_DISTANCE - 100

        for start_idx, end_idx in zip(start_indices, end_indices):
            duration = end_idx - start_idx + 1
            if duration < LIMIT_MIN_WIDTH or duration > LIMIT_MAX_WIDTH:
                continue

            distance_from_last = start_idx - last_valid_end_idx
            if distance_from_last <= LIMIT_MIN_DISTANCE:
                continue

            segment_y = y_data[start_idx:end_idx + 1]

            above_mask = segment_y > baseline_mode
            if np.any(above_mask):
                max_up = np.max(segment_y[above_mask])
                if max_up >= upward_threshold:
                    excluded_count_upward += 1
                    continue

            local_min_idx = np.argmin(segment_y)
            peak_idx = start_idx + local_min_idx
            valley_depth = baseline_mode - y_data[peak_idx]

            # 最终修正：排除 |谷深| <= 1.5 * |基线众数| 的事件 【保持不变】
            if abs(valley_depth) <= 1.5 * abs(baseline_mode):
                excluded_count_depth += 1
                continue

            left_half = peak_idx - start_idx
            right_half = end_idx - peak_idx
            max_half = max(left_half, right_half)
            min_half = min(left_half, right_half)
            symmetry_ratio = 1.0
            if max_half > 0:
                symmetry_ratio = min_half / max_half

            if symmetry_ratio <= SYMMETRY_MIN or symmetry_ratio >= SYMMETRY_MAX:
                excluded_count_symmetry += 1
                continue

            last_valid_end_idx = end_idx

            region_df = df.iloc[start_idx:end_idx + 1]
            area_under_curve = np.trapz(baseline_mode - segment_y)
            snr = calculate_comprehensive_snr(y_data, peak_idx, start_idx, end_idx)
            kinetic = calculate_kinetic_features(y_data, x_data, start_idx, peak_idx, end_idx, baseline_mode)

            feature_data = {
                'voltage_mv': voltage_mv if voltage_mv else 0,
                'feature_type': 'valley',
                'start_row': region_df['global_row'].min(),
                'end_row': region_df['global_row'].max(),
                'array_start_idx': start_idx,
                'array_end_idx': end_idx,
                'start_time': region_df[x_col].min(),
                'end_time': region_df[x_col].max(),
                'extreme_value': y_data[peak_idx],
                'relative_peak_idx': int(local_min_idx),
                'valley_depth': valley_depth,
                'corrected_depth': valley_depth,
                'area_under_curve': area_under_curve,
                'signal_to_noise': snr,
                'duration': duration,
                'symmetry_ratio': symmetry_ratio,
                **kinetic,
                'signal_values': region_df[y_col].tolist(),
                'signal_rows': region_df['global_row'].tolist()
            }
            all_features.append(feature_data)

        all_features.sort(key=lambda x: x['valley_depth'], reverse=True)
        if len(all_features) > max_peak_count:
            all_features = all_features[:max_peak_count]

        print(f"深度不足排除: {excluded_count_depth} 个 (因 |谷深| <= 1.5 * |基线众数|)")
        print(f"对称性筛选排除: {excluded_count_symmetry} 个")
        print(f"向上峰无效排除: {excluded_count_upward} 个 (存在高于基线且≥ |基线|×1.2 的点)")
        print(f"最终保留有效事件: {len(all_features)} 个")

        if not all_features:
            print("未检测到符合条件的事件")
            return None

        # --- 数据合理性检查（原始代码保留）---
        sum_valuePeak = 0
        total_points = 0
        for f in all_features:
            seg_sum = np.sum(y_data[f['array_start_idx']:f['array_end_idx'] + 1])
            sum_valuePeak += seg_sum
            total_points += (f['array_end_idx'] - f['array_start_idx'] + 1)
        avg_sum = sum_valuePeak / total_points if total_points > 0 else 0

        if abs(avg_sum) - abs(baseline_mode) > 200:
            print(f"选定部分数据不合理：avg_sum = {avg_sum:.2f}, baseline_mode = {baseline_mode:.2f}, "
                  f"abs(avg_sum) - abs(baseline_mode) = {abs(avg_sum) - abs(baseline_mode):.2f} > 200")
        # --- 合理性检查结束 ---

        quality_metrics = evaluate_detection_quality(all_features, baseline_std)

        if output_csv:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_csv)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            save_features = []
            for f in all_features:
                save_f = f.copy()
                save_f['signal_values'] = ','.join(map(str, f['signal_values']))
                save_f['signal_rows'] = ','.join(map(str, f['signal_rows']))
                save_features.append(save_f)
            features_df = pd.DataFrame(save_features)
            features_df.to_csv(output_csv, index=False, encoding='utf-8-sig')

        # 图片生成部分现在会无条件执行
        connected_image_path = None  # 初始化变量
        if create_connected_peaks and output_image:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_image)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            connected_image_path = create_connected_peaks_image(
                features=all_features,
                x_data=x_data,
                y_data=y_data,
                baseline_value=baseline_mode,
                x_col=x_col,
                y_col=y_col,
                start_idx=start_row,
                output_image=output_image,
                figsize=(10, 6)
            )

        create_detail_comparison_image(
            features=all_features,
            x_data=x_data,
            y_data_raw=y_data_raw,
            y_data_filtered=y_data,
            baseline_value=baseline_mode,
            output_path=output_image
        )

        if plot_result:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(x_data, y_data_raw, linewidth=0.5, alpha=0.4, color='#888888', label='Raw')
            ax.plot(x_data, y_data, linewidth=0.7, alpha=0.9, color='#000000', label='Filtered')
            ax.axhline(y=baseline_mode, linewidth=0.6, alpha=0.8, color='#D55E00', linestyle='--',
                       label='Baseline (Mode)')

            event_color = '#0072B2'

            for feature in all_features:
                ax.axvspan(feature['start_time'], feature['end_time'], alpha=0.2, color=event_color)

                idx_offset = feature['array_start_idx'] + feature['relative_peak_idx']
                if idx_offset < len(x_data):
                    valley_t = x_data[idx_offset]
                    ax.scatter(valley_t, feature['extreme_value'], color=event_color, s=10, zorder=5)

            ax.set_title(f"Features: {len(all_features)} (0.1 < Sym < 0.55) - |Depth| > 1.5×|Mode|")
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.legend(loc='upper right', fontsize=7)
            plt.tight_layout()

            if output_image:
                plt.savefig(output_image, dpi=600, bbox_inches='tight')
                print(f"全局检测对比图保存至: {output_image}")
            else:
                plt.show()

        return {
            'features': all_features,
            'quality_metrics': quality_metrics,
            'voltage': voltage_mv,
            'connected_image_path': connected_image_path
        }

    except Exception as e:
        print(f"处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def batch_process_folder(input_folder, output_folder, **kwargs):
    """
    批量处理指定文件夹下的所有 CSV 文件。
    每处理3个文件后主动清理内存，避免卡死。
    """
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"创建输出文件夹: {output_folder}")

    # 获取输入文件夹下所有 CSV 文件（不递归子文件夹）
    csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.csv')]
    if not csv_files:
        print(f"输入文件夹 {input_folder} 中没有找到 CSV 文件。")
        return

    print(f"找到 {len(csv_files)} 个 CSV 文件，开始批量处理...")

    for idx, filename in enumerate(csv_files, 1):
        input_path = os.path.join(input_folder, filename)
        # 构造输出文件路径：使用原始文件名（不含扩展名）作为基础名
        base_name = os.path.splitext(filename)[0]
        output_image = os.path.join(output_folder, base_name + '.png')      # 全局图基础名
        output_csv = os.path.join(output_folder, base_name + '.csv')        # 特征 CSV 文件

        print(f"\n===== 正在处理 ({idx}/{len(csv_files)}): {filename} =====")
        try:
            result = auto_detect_significant_feature(
                csv_file_path=input_path,
                output_image=output_image,
                output_csv=output_csv,
                **kwargs  # 传递其他用户参数
            )
            if result is None:
                print(f"处理 {filename} 时未检测到有效事件或出错，但已继续。")
        except Exception as e:
            print(f"处理 {filename} 时发生异常: {e}")
            # 继续处理下一个文件
        finally:
            # 【新增功能】每3个文件（或最后一个）清理内存
            if idx % 3 == 0 or idx == len(csv_files):
                gc.collect()
                plt.close('all')
                print(f"--- 已处理 {idx} 个文件，内存已清理 ---")

    print("\n===== 批量处理完成 =====")


if __name__ == "__main__":
    # ==================== 单文件处理示例（保留原逻辑）====================
    # 如需使用单文件处理，取消下面代码的注释并按需修改文件路径
    """
    result = auto_detect_significant_feature(
        csv_file_path="data/merged_ABF/8 uM GSH 1 mM KCl  700 mV_0001.csv",
        start_row=0,
        end_row=None,
        max_peak_count=300,
        sampling_rate=1e6,
        output_image="data/merged_CSV/8 uM GSH 700 mV 40 nm 1 mM KCl.png",
        output_csv="data/merged_CSVV/8 uM GSH 700 mV 40 nm 1 mM KCl.csv",
        create_connected_peaks=True
    )
    """

    # ==================== 批量处理示例（保留灵活性）====================
    # 如需批量处理文件夹，取消下面代码的注释并按需修改路径

    input_folder = "data/mergedABF"  # 输入文件夹路径
    output_folder = "data/mergedABF/mergedCSV"  # 输出文件夹路径
    batch_process_folder(
        input_folder=input_folder,
        output_folder=output_folder,
        start_row=0,
        end_row=None,
        max_peak_count=300,
        sampling_rate=1e5,
        create_connected_peaks=True
    )