import os
import json

def filter_json_by_output(input_json_path, output_json_path, keyword, case_sensitive=False):
    """
    从输入的 JSON 文件中筛选 output 字段包含指定关键词的条目，保存到新文件。

    参数:
        input_json_path (str): 输入的 JSON 文件路径。
        output_json_path (str): 输出的 JSON 文件路径。
        keyword (str): 要匹配的关键词。
        case_sensitive (bool): 是否大小写敏感，默认为 False。
    """
    # 读取原 JSON 文件
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 筛选包含关键词的条目
    filtered = []
    for item in data:
        output_val = item.get('output', '')
        if output_val is None:
            continue
        if case_sensitive:
            if keyword in output_val:
                filtered.append(item)
        else:
            if keyword.lower() in output_val.lower():
                filtered.append(item)

    # 保存筛选后的数据
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    print(f"筛选完成：共 {len(filtered)} 条数据，已保存至 {output_json_path}")

if __name__ == "__main__":
    # 使用示例：从默认生成的 processed_valleys_data.json 中筛选 output 包含 'kongbai' 的条目
    input_file = "data/merged_CSV/processed_valleys_data_val.json"
    output_file = "data/merged_CSV/filtered_GSH.json"
    keyword = "GSH"

    # 如果输入文件不存在，给出提示
    if not os.path.exists(input_file):
        print(f"错误：输入文件 {input_file} 不存在。请先运行数据生成脚本。")
    else:
        filter_json_by_output(input_file, output_file, keyword, case_sensitive=False)