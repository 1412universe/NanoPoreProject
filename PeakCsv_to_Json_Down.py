import os
import csv
import json
import glob
import random
from pathlib import Path
import numpy as np
import re
from collections import defaultdict


def clean_string(s):
    if s is None:
        return ""
    s = str(s)
    s = s.replace('\uFEFF', '').replace('\u200B', '').replace('\u200C', '').replace('\u200D', '')
    s = ''.join(char for char in s if ord(char) >= 32 or char in '\t\n\r')
    return s.strip()


def extract_category_from_filename(filename):
    name = os.path.basename(filename)
    if name.startswith('enhanced_'):
        name = name[9:]
    if name.endswith('.csv'):
        name = name[:-4]
    name = clean_string(name)
    name = re.sub(r'_\d+$', '', name)
    name = re.sub(r'-\d+$', '', name)
    name = re.sub(r'\s+\d+$', '', name)
    name = re.sub(r'_\s*\d+\.?\d*\s*min\s*-\s*\d+\.?\d*\s*min', '', name)
    name = re.sub(r'_\s*\d+\.?\d*\s*s\s*-\s*\d+\.?\d*\s*s', '', name)
    name = re.sub(r'_\s*\d+\.?\d*\s*-\s*\d+\.?\d*\s*min', '', name)
    name = re.sub(r'_\s*\d+\.?\d*\s*-\s*\d+\.?\d*\s*$', '', name)
    name = re.sub(r'_\s*$', '', name)
    name = re.sub(r'\s+$', '', name)
    return name


def safe_float_conversion(value, default=np.nan):
    if value is None or value == '' or (isinstance(value, float) and value != value):
        return default
    try:
        if isinstance(value, str):
            value = clean_string(value)
            if 'e' in value.lower() or 'e+' in value.lower() or 'e-' in value.lower():
                return float(value)
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int_conversion(value, default=0):
    float_value = safe_float_conversion(value, default)
    if np.isnan(float_value):
        return default
    return int(round(float_value))


def compute_slopes_from_features(features):
    """
    根据 valley_depth, rise_time, fall_time 计算 rise_slope 和 fall_slope (单位: pA/μs)
    如果原字段已有非零值，则保留原值；否则自动计算。
    """
    valley_depth = features.get('valley_depth', 0.0)
    rise_time_sec = features.get('rise_time', 0.0)
    fall_time_sec = features.get('fall_time', 0.0)

    # 计算上升斜率 (pA/μs)
    if 'rise_slope' not in features or features['rise_slope'] == 0.0:
        if rise_time_sec > 0 and valley_depth != 0:
            rise_time_us = rise_time_sec * 1e6
            features['rise_slope'] = valley_depth / rise_time_us
        else:
            features['rise_slope'] = 0.0

    # 计算下降斜率 (pA/μs)
    if 'fall_slope' not in features or features['fall_slope'] == 0.0:
        if fall_time_sec > 0 and valley_depth != 0:
            fall_time_us = fall_time_sec * 1e6
            features['fall_slope'] = valley_depth / fall_time_us
        else:
            features['fall_slope'] = 0.0

    return features


def normalize_slope_values(input_features):
    normalized_features = input_features.copy()
    slope_fields = ['rise_slope', 'fall_slope']
    for field in slope_fields:
        if field in normalized_features:
            slope_value = normalized_features[field]
            if np.isnan(slope_value):
                continue
            if abs(slope_value) > 1000:
                normalized_slope = slope_value * 1e-6
                print(f"标准化斜率: {field} 从 {slope_value:.2f} 转换为 {normalized_slope:.6f}")
                normalized_features[field] = normalized_slope
    return normalized_features


def normalize_time_values(input_features):
    normalized_features = input_features.copy()
    time_fields = ['rise_time', 'fall_time', 'full_width_half_max']
    for field in time_fields:
        if field in normalized_features:
            time_value = normalized_features[field]
            if np.isnan(time_value):
                continue
            normalized_time = time_value * 1e6
            normalized_features[field] = normalized_time
            print(f"时间单位转换: {field} 从 {time_value:.2e}秒 转换为 {normalized_time:.2f}微秒")
    return normalized_features


def should_keep_as_string(key, value):
    string_fields = ['feature_type', 'feature_name', 'event_class', 'signal_values', 'signal_rows']
    clean_key = clean_string(key).lower()
    if any(field in clean_key for field in [f.lower() for f in string_fields]):
        return True
    if isinstance(value, str):
        cleaned_value = clean_string(value)
        if any(c.isalpha() for c in cleaned_value) and 'e' not in cleaned_value.lower():
            return True
    return False


def get_instruction():
    return "你是一个电化学信号分类专家。请基于以下特征直接输出对应的物质类别，不要解释或添加其他内容。"


def format_feature_string(input_features, feature_set='all'):
    """
    将特征字典格式化为字符串，根据 feature_set 选择特征子集。
    已永久移除 relative_intensity 和 dynamic_range 两个冗余特征。
    feature_set 可选值：
        'all'    : 全部剩余特征（静态+动态）
        'static' : 仅静态形态特征
        'dynamic': 仅动态特征
    """
    event_class = input_features.get('event_class', 'unknown')
    feature_type = input_features.get('feature_type', 'valley')
    valley_depth = input_features.get('valley_depth', 0.0)
    area_under_curve = input_features.get('area_under_curve', 0.0)
    full_width_half_max = input_features.get('full_width_half_max', 0.0)
    extreme_value = input_features.get('extreme_value', 0.0)
    rise_slope = input_features.get('rise_slope', 0.0)
    fall_slope = input_features.get('fall_slope', 0.0)
    signal_to_noise = input_features.get('signal_to_noise', 0.0)

    # 计算衍生特征（始终计算，但根据 feature_set 决定是否展示）
    slope_asymmetry = abs(rise_slope) / abs(fall_slope) if fall_slope != 0 else 1.0
    signal_sharpness = valley_depth / full_width_half_max if full_width_half_max != 0 else 0
    area_efficiency = area_under_curve / (valley_depth * full_width_half_max) if (valley_depth * full_width_half_max) != 0 else 0
    peak_to_valley_ratio = abs(extreme_value / valley_depth) if valley_depth != 0 else 1.0
    normalized_valley = valley_depth / extreme_value if extreme_value != 0 else -0.85

    # 基础字段（分类信息始终保留）
    base_part = f"分类特征: 类别: {event_class}；特征类型: {feature_type}"

    # 根据 feature_set 构建核心形态、动力学、信号质量、高级特征部分
    parts = [base_part]

    # 静态形态特征（核心形态部分）
    static_morph = []
    if feature_set in ('all', 'static'):
        static_morph.append(f"谷深(pA): {valley_depth:.3f}")
        static_morph.append(f"曲线面积(pA·μs): {area_under_curve:.3f}")
        static_morph.append(f"半高宽(μs): {full_width_half_max:.1f}")
        static_morph.append(f"电流极值(pA): {extreme_value:.3f}")
        # 峰谷比与归一化谷深属于静态衍生特征
        static_morph.append(f"峰谷比: {peak_to_valley_ratio:.3f}")
        static_morph.append(f"归一化谷深: {normalized_valley:.3f}")

    # 动态特征（动力学 + 信号质量 + 高级特征中的动态部分）
    dynamic_parts = []
    if feature_set in ('all', 'dynamic'):
        # 动力学
        kinetics = f"上升斜率(pA/μs): {rise_slope:.4f}；下降斜率(pA/μs): {fall_slope:.4f}"
        # 信号质量
        signal_quality = f"信噪比: {signal_to_noise:.2f}"
        # 高级特征中的动态部分
        advanced_dynamic = f"斜率不对称性: {slope_asymmetry:.3f}；信号锐度: {signal_sharpness:.4f}"

        dynamic_parts = [kinetics, signal_quality, advanced_dynamic]

    # 高级特征中的面积效率（独立于动静分类，但按原逻辑保留在 all 模式下）
    if feature_set == 'all':
        advanced_static = f"面积效率: {area_efficiency:.2f}"
    else:
        advanced_static = ""

    # 组装字符串
    if static_morph:
        parts.append("核心形态: " + "；".join(static_morph))
    if dynamic_parts:
        parts.append("动力学: " + dynamic_parts[0])
        parts.append("信号质量: " + dynamic_parts[1])
        parts.append("高级特征: " + dynamic_parts[2])
    if advanced_static:
        # 如果 all 模式，追加面积效率到高级特征末尾
        if '高级特征' in parts[-1]:
            parts[-1] += f"；{advanced_static}"
        else:
            parts.append("高级特征: " + advanced_static)

    feature_string = " | ".join(parts)
    return feature_string


def extract_features_with_fallback(input_features):
    features = {
        'event_class': input_features.get('event_class', 'unknown'),
        'feature_type': input_features.get('feature_type', 'valley'),
        'valley_depth': safe_float_conversion(input_features.get('valley_depth', 0.0), 0.0),
        'area_under_curve': safe_float_conversion(input_features.get('area_under_curve', 0.0), 0.0),
        'full_width_half_max': safe_float_conversion(input_features.get('full_width_half_max', 0.0), 0.0),
        'extreme_value': safe_float_conversion(input_features.get('extreme_value', 0.0), 0.0),
        'rise_time': safe_float_conversion(input_features.get('rise_time', 0.0), 0.0),
        'fall_time': safe_float_conversion(input_features.get('fall_time', 0.0), 0.0),
        'rise_slope': safe_float_conversion(input_features.get('rise_slope', 0.0), 0.0),
        'fall_slope': safe_float_conversion(input_features.get('fall_slope', 0.0), 0.0),
        'signal_to_noise': safe_float_conversion(input_features.get('signal_to_noise', 0.0), 0.0),
    }
    for key in features:
        if isinstance(features[key], float) and np.isnan(features[key]):
            features[key] = 0.0

    # 根据 rise_time / fall_time 和 valley_depth 自动计算斜率
    features = compute_slopes_from_features(features)
    return features


def split_data_into_train_val(json_data, train_ratio=0.8, seed=42, stratify_by_class=True):
    if not json_data:
        print("警告: 输入数据为空，无法进行分割")
        return [], []
    random.seed(seed)
    total_size = len(json_data)
    train_size = int(total_size * train_ratio)
    print(f"数据分割: 总样本数={total_size}, 训练集比例={train_ratio}")
    print(f"训练集大小: {train_size}, 测试集大小: {total_size - train_size}")

    if stratify_by_class:
        print("使用分层抽样，保持类别分布一致...")
        class_groups = defaultdict(list)
        for item in json_data:
            class_groups[item['output']].append(item)
        train_data, val_data = [], []
        for class_label, class_items in class_groups.items():
            class_size = len(class_items)
            class_train_size = max(1, int(class_size * train_ratio))
            random.shuffle(class_items)
            train_data.extend(class_items[:class_train_size])
            val_data.extend(class_items[class_train_size:])
            print(f"  类别 '{class_label}': 总数={class_size}, 训练={class_train_size}, 测试={class_size - class_train_size}")
        random.shuffle(train_data)
        random.shuffle(val_data)
    else:
        print("使用简单随机抽样...")
        shuffled_data = json_data.copy()
        random.shuffle(shuffled_data)
        train_data = shuffled_data[:train_size]
        val_data = shuffled_data[train_size:]
    return train_data, val_data


def save_split_datasets(json_data, output_filename, output_folder, train_ratio=0.8, seed=42, stratify_by_class=True):
    train_data, val_data = split_data_into_train_val(json_data, train_ratio, seed, stratify_by_class)
    os.makedirs(output_folder, exist_ok=True)
    base_name = output_filename.replace('.json', '')
    train_filepath = os.path.join(output_folder, f"{base_name}_train.json")
    val_filepath = os.path.join(output_folder, f"{base_name}_val.json")
    with open(train_filepath, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(val_filepath, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"训练集已保存: {train_filepath} ({len(train_data)} 条数据)")
    print(f"测试集已保存: {val_filepath} ({len(val_data)} 条数据)")
    return train_filepath, val_filepath


def process_csv_to_json(csv_folder_path, output_folder_path, output_filename=None, use_filename_as_class=True,
                        split_train_val=True, train_ratio=0.8, seed=42, stratify_by_class=True,
                        feature_set='all'):
    """
    新增 feature_set 参数：
        'all'    : 全部剩余特征（已剔除 relative_intensity 和 dynamic_range）
        'static' : 仅静态形态特征
        'dynamic': 仅动态特征
    """
    os.makedirs(output_folder_path, exist_ok=True)
    csv_files = glob.glob(os.path.join(csv_folder_path, "*.csv"))
    print(f"找到 {len(csv_files)} 个CSV文件")
    category_mapping = {}
    for i, csv_file in enumerate(csv_files):
        filename = os.path.basename(csv_file)
        category_mapping[filename] = extract_category_from_filename(filename)
        print(f"  {i + 1}. {filename} -> '{category_mapping[filename]}'")

    all_json_data = []
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        category_from_filename = extract_category_from_filename(filename)
        print(f"\n处理文件: {filename}")
        print(f"  使用类别: '{category_from_filename}'")
        try:
            encodings = ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']
            file_data_count = 0
            for encoding in encodings:
                try:
                    with open(csv_file, 'r', encoding=encoding) as file:
                        reader = csv.DictReader(file)
                        if reader.fieldnames:
                            reader.fieldnames = [clean_string(field) for field in reader.fieldnames]
                        for row in reader:
                            input_features = {}
                            for key, value in row.items():
                                clean_key = clean_string(key)
                                if clean_key.lower() in ['class', 'category', 'label']:
                                    continue
                                if should_keep_as_string(key, value):
                                    input_features[clean_key] = clean_string(value) if value is not None else ""
                                else:
                                    input_features[clean_key] = safe_float_conversion(value)
                            # 计算斜率（基于原始时间，未转换前）
                            input_features = compute_slopes_from_features(input_features)
                            input_features = normalize_slope_values(input_features)
                            input_features = normalize_time_values(input_features)
                            extracted_features = extract_features_with_fallback(input_features)
                            feature_string = format_feature_string(extracted_features, feature_set=feature_set)
                            json_data = {
                                "instruction": get_instruction(),
                                "input": feature_string,
                                "output": category_from_filename
                            }
                            all_json_data.append(json_data)
                            file_data_count += 1
                            if file_data_count % 100 == 0:
                                print(f"  已处理: {file_data_count} 条数据")
                    print(f"  成功处理: {file_data_count} 条数据")
                    break
                except UnicodeDecodeError:
                    print(f"  尝试使用 {encoding} 编码读取失败，尝试下一种编码...")
                    continue
                except Exception as e:
                    print(f"  使用 {encoding} 编码读取时出错: {str(e)}")
                    continue
            else:
                print(f"  错误: 无法使用任何编码读取文件 {filename}")
        except Exception as e:
            print(f"读取文件 {csv_file} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    if output_filename is None:
        output_filename = "processed_valleys_data.json"
    elif not output_filename.endswith('.json'):
        output_filename += '.json'
    output_filepath = os.path.join(output_folder_path, output_filename)

    try:
        with open(output_filepath, 'w', encoding='utf-8') as json_file:
            json.dump(all_json_data, json_file, ensure_ascii=False, indent=2)
        print(f"\n处理完成！成功转换: {len(all_json_data)} 条数据")
        print(f"完整数据集: {output_filepath}")
        if all_json_data:
            show_statistics(all_json_data)
        if split_train_val and all_json_data:
            print("\n" + "=" * 50)
            print("开始分割数据集为训练集和测试集...")
            print("=" * 50)
            train_filepath, val_filepath = save_split_datasets(
                all_json_data, output_filename, output_folder_path, train_ratio, seed, stratify_by_class
            )
            return all_json_data, train_filepath, val_filepath
    except Exception as e:
        print(f"保存JSON文件时出错: {str(e)}")
        return []
    return all_json_data


def process_single_csv_file(csv_file_path, output_json_path, use_filename_as_class=True,
                            split_train_val=True, train_ratio=0.8, seed=42, stratify_by_class=True,
                            feature_set='all'):
    """
    新增 feature_set 参数，含义同上。
    """
    output_dir = os.path.dirname(output_json_path)
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(csv_file_path)
    category_from_filename = extract_category_from_filename(filename)
    print(f"处理文件: {filename}")
    print(f"使用类别: '{category_from_filename}'")

    all_json_data = []
    try:
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']
        file_data_count = 0
        for encoding in encodings:
            try:
                with open(csv_file_path, 'r', encoding=encoding) as file:
                    reader = csv.DictReader(file)
                    if reader.fieldnames:
                        reader.fieldnames = [clean_string(field) for field in reader.fieldnames]
                    for row in reader:
                        input_features = {}
                        for key, value in row.items():
                            clean_key = clean_string(key)
                            if clean_key.lower() in ['class', 'category', 'label']:
                                continue
                            if should_keep_as_string(key, value):
                                input_features[clean_key] = clean_string(value) if value is not None else ""
                            else:
                                input_features[clean_key] = safe_float_conversion(value)
                        # 计算斜率（基于原始时间，未转换前）
                        input_features = compute_slopes_from_features(input_features)
                        input_features = normalize_slope_values(input_features)
                        input_features = normalize_time_values(input_features)
                        extracted_features = extract_features_with_fallback(input_features)
                        feature_string = format_feature_string(extracted_features, feature_set=feature_set)
                        json_data = {
                            "instruction": get_instruction(),
                            "input": feature_string,
                            "output": category_from_filename
                        }
                        all_json_data.append(json_data)
                        file_data_count += 1
                        if file_data_count % 100 == 0:
                            print(f"  已处理: {file_data_count} 条数据")
                print(f"成功处理: {file_data_count} 条数据")
                break
            except UnicodeDecodeError:
                print(f"  尝试使用 {encoding} 编码读取失败，尝试下一种编码...")
                continue
            except Exception as e:
                print(f"  使用 {encoding} 编码读取时出错: {str(e)}")
                continue
        else:
            print(f"  错误: 无法使用任何编码读取文件 {filename}")
            return []
    except Exception as e:
        print(f"读取文件 {csv_file_path} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return []

    try:
        with open(output_json_path, 'w', encoding='utf-8') as json_file:
            json.dump(all_json_data, json_file, ensure_ascii=False, indent=2)
        print(f"\n处理完成！成功转换: {len(all_json_data)} 条数据")
        print(f"完整数据集: {output_json_path}")
        if all_json_data:
            show_statistics(all_json_data)
        if split_train_val and all_json_data:
            print("\n" + "=" * 50)
            print("开始分割数据集为训练集和测试集...")
            print("=" * 50)
            output_filename = os.path.basename(output_json_path)
            train_filepath, val_filepath = save_split_datasets(
                all_json_data, output_filename, os.path.dirname(output_json_path),
                train_ratio, seed, stratify_by_class
            )
            return all_json_data, train_filepath, val_filepath
    except Exception as e:
        print(f"保存JSON文件时出错: {str(e)}")
        return []
    return all_json_data


def show_statistics(json_data):
    if not json_data:
        print("无数据可显示统计信息")
        return
    class_distribution = defaultdict(int)
    for item in json_data:
        class_distribution[item['output']] += 1
    print("\n类别分布:")
    total_count = sum(class_distribution.values())
    for class_label, count in sorted(class_distribution.items()):
        percentage = count / total_count * 100
        print(f"  类别 '{class_label}': {count} 条数据 ({percentage:.1f}%)")
    if json_data:
        print(f"\n第一条数据示例:")
        print(json.dumps(json_data[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    csv_folder = "data/mergedCSV"
    output_folder = "data/mergedCSV"

    # 示例1：输出全部剩余特征（已剔除 redundant 特征）
    result_all = process_csv_to_json(
        csv_folder,
        output_folder,
        output_filename="processed_valleys_data_all.json",
        use_filename_as_class=True,
        split_train_val=True,
        train_ratio=0.8,
        seed=42,
        stratify_by_class=True,
        feature_set='all'
    )

    # 示例2：仅输出静态特征
    result_static = process_csv_to_json(
        csv_folder,
        output_folder,
        output_filename="processed_valleys_data_static.json",
        use_filename_as_class=True,
        split_train_val=True,
        train_ratio=0.8,
        seed=42,
        stratify_by_class=True,
        feature_set='static'
    )

    # 示例3：仅输出动态特征
    result_dynamic = process_csv_to_json(
        csv_folder,
        output_folder,
        output_filename="processed_valleys_data_dynamic.json",
        use_filename_as_class=True,
        split_train_val=True,
        train_ratio=0.8,
        seed=42,
        stratify_by_class=True,
        feature_set='dynamic'
    )