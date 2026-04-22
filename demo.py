import inkhinge
from inkhinge.core import abf_to_csv, FindPeak_Single, HAP_MoE, load_HAP_MoE, PeakCsv_to_Json_Down

# abf_to_csv("data/merged_ABF", "data/merged_CSV", recursive=False)
# FindPeak_Single(
#         csv_file_path="data/merged_CSV/8 uM xueguanjinzhangsu-II 900 mV 1 mM KCl_0000.csv",
#         start_row=0,
#         end_row=None,
#         max_peak_count=300,
#         sampling_rate=1e6,
#         output_image="data/mergedData/unknown/unknown_png/unknown_4.png",
#         output_csv="data/mergedData/unknown/unknown_CSV/unknown_4.csv",
#         create_connected_peaks=True,)
PeakCsv_to_Json_Down(input_path="data/mergedData/unknown/unknown_CSV",output_folder="data/mergedData/unknown/unknown_CSV",output_filename="processed_valleys_data.json",
        use_filename_as_class=True,
        split_train_val=True,  # 启用分割功能
        train_ratio=0.8,  # 训练集比例80%
        seed=42,  # 随机种子，确保可复现
        stratify_by_class=True)  # 按类别分层抽样
# HAP_MoE(json_file_path="processed_valleys_data.json",test_size=0.15,n_splits=5,seed=42,output_dir="my_hap_moe_run")
# load_HAP_MoE(deployment_dir="hap_moe_results/hap_moe_deployment_package",new_data_path="new_valley_data.json",anomaly_threshold=0.8,output_dir="prediction_output",save_plots=True)