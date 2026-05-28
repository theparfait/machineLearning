# data_processor.py
import os
import re
import pandas as pd
# Import cấu hình và hàm tính toán từ 2 module vừa viết
from config import CATEGORIES, REMOVE_BENIGN, REMOVE_MALIGNANT
from feature_extraction import extract_advanced_features

def get_image_id(filename):
    """Trích xuất số ID nằm trong dấu ngoặc đơn của tên file"""
    match = re.search(r'\((\d+)\)', filename)
    return int(match.group(1)) if match else None

def run_dataset_preprocessing(data_dir, output_csv_name):
    """Quét toàn bộ thư mục dữ liệu, áp dụng bộ lọc và xuất ra file CSV sạch."""
    data_rows = []
    skipped_count = 0

    if not os.path.exists(data_dir):
        print(f"Thư mục gốc không tồn tại: {data_dir}")
        return None

    for category, label in CATEGORIES.items():
        folder_path = os.path.join(data_dir, category)
        if not os.path.exists(folder_path):
            continue
            
        img_files = [f for f in os.listdir(folder_path) if '_mask' not in f and f.endswith('.png')]
        blacklist = REMOVE_BENIGN if category == 'benign' else REMOVE_MALIGNANT
        
        for img_name in img_files:
            img_id = get_image_id(img_name)
            
            # Lọc ảnh lỗi theo danh sách đen
            if img_id in blacklist:
                skipped_count += 1
                continue 
                
            mask_name = img_name.replace(".png", "_mask.png")
            image_path = os.path.join(folder_path, img_name)
            mask_path = os.path.join(folder_path, mask_name)
            
            if os.path.exists(mask_path):
                try:
                    features = extract_advanced_features(image_path, mask_path)
                    if features is not None:
                        features['Ten_File'] = img_name
                        features['ID_Anh'] = img_id
                        features['Nhan_Label'] = label
                        data_rows.append(features)
                except Exception:
                    continue

    # Xuất thành bảng dữ liệu CSV
    if len(data_rows) > 0:
        df_clean = pd.DataFrame(data_rows)
        df_clean.to_csv(output_csv_name, index=False)
        print("\n" + "="*50)
        print(f"HOÀN THÀNH TIỀN XỬ LÝ MODULE HÓA!")
        print(f"Số lượng mẫu nhiễu/trùng đã lọc bỏ: {skipped_count} mẫu.")
        print(f"Số lượng mẫu ĐẠT CHUẨN giữ lại: {df_clean.shape[0]} dòng.")
        print(f"File dữ liệu sạch đã lưu tại: '{output_csv_name}'")
        print("="*50)
        return df_clean
    else:
        return None