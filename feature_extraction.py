# feature_extraction.py
import cv2
import numpy as np

def extract_advanced_features(image_path, mask_path):
    """
    Đọc ảnh gốc và ảnh mask, lọc sạch nhiễu đồ họa (annotations),
    sau đó tính toán đặc trưng hình học và đặc trưng dải xám.
    """
    img_raw = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img_raw is None or mask is None:
        return None
    
    # Chuyển ảnh mask về nhị phân (0 và 255)
    _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # Tìm đường biên lớn nhất từ mask để đo hình học
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None
        
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)       
    perimeter = cv2.arcLength(c, True) 
    
    if perimeter == 0: 
        return None
        
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    
    # LỌC SẠCH ANNOTATIONS: Chỉ lấy pixel trong u và loại bỏ vạch thước đo (255), nhiễu đen (0)
    tumor_pixels = img_raw[thresh == 255]
    tumor_pixels_clean = tumor_pixels[(tumor_pixels > 0) & (tumor_pixels < 255)]
    
    if len(tumor_pixels_clean) == 0:
        return None
        
    # Tính toán các giá trị thống kê dải xám "sạch"
    mean_brightness = np.mean(tumor_pixels_clean)  
    std_brightness = np.std(tumor_pixels_clean)    
    min_brightness = np.min(tumor_pixels_clean)    
    max_brightness = np.max(tumor_pixels_clean)    

    return {
        'Dien_Tich': area,
        'Chu_Vi': perimeter,
        'Do_Tron': circularity,
        'Do_Sang_Trung_Binh': mean_brightness,
        'Do_Tuong_Phan_Noi_Tai': std_brightness,
        'Diem_Toi_Nhat': min_brightness,
        'Diem_Sang_Nhat': max_brightness
    }