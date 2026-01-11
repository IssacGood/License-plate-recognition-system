import cv2
import time
from ultralytics import YOLO
from paddleocr import PaddleOCR

# 1. 載入模型
print("正在載入模型，請稍候...")
# 請確保路徑正確，若在不同資料夾請修改
model = YOLO(r'runs\detect\train2\weights\best.pt') 

# 載入 OCR，加入 show_log=False 減少終端機洗版
ocr = PaddleOCR(use_textline_orientation=True, lang='en')

# 2. 開啟攝影機
cap = cv2.VideoCapture(0)

# 設定每隔幾幀做一次 OCR，避免畫面卡死 (Frame Skipping)
frame_count = 0
detect_interval = 5  # 每 5 幀才辨識一次文字，數值越大畫面越順，但字更新越慢

# 用來暫存顯示的變數
current_plate_text = ""
current_plate_conf = 0.0
box_coords = None

print("系統啟動！按 'q' 離開。")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_count += 1
    
    # 3. YOLO 偵測 (每一幀都做，確保框框跟著車子跑)
    results = model(frame, conf=0.5, verbose=False) # verbose=False 讓終端機乾淨點

    has_detection = False
    
    for result in results:
        for box in result.boxes:
            has_detection = True
            # 取得座標
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_coords = (x1, y1, x2, y2)
            
            # 畫出車牌框 (綠色)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # --- 4. OCR 辨識 (降低頻率以提升流暢度) ---
            if frame_count % detect_interval == 0:
                plate_img = frame[y1:y2, x1:x2]
                
                if plate_img.size > 0:
                    # 稍微放大影像
                    plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    try:
                        # 執行辨識
                        ocr_results = ocr.ocr(plate_img)
                        # print(f"DEBUG: {ocr_results}") # 如果想看原始結構可打開
                    except Exception as e:
                        print(f"OCR 執行錯誤: {e}")
                        continue

                    best_text = ""
                    best_score = 0.0
                    
                    # ★ 針對您發現的結構進行解析: List -> Dict ★
                    # 檢查 ocr_results 是否為列表，且第一個元素是否為字典
                    if isinstance(ocr_results, list) and len(ocr_results) > 0 and isinstance(ocr_results[0], dict):
                        
                        data = ocr_results[0] # 取出第一個字典
                        
                        # 確認裡面有我們要的 key
                        if 'rec_texts' in data and 'rec_scores' in data:
                            texts = data['rec_texts']   # 這裡是文字清單 ['J6X-932', 'A', ...]
                            scores = data['rec_scores'] # 這裡是分數清單 [0.99, 0.2, ...]
                            
                            # 把文字和分數配對起來檢查
                            for text, score in zip(texts, scores):
                                # 過濾雜訊：
                                # 1. 分數要夠高 ( > 0.8 )
                                # 2. 長度要合理 ( > 4，過濾掉單個字母雜訊)
                                if score > 0.8 and len(text) > 4:
                                    # 找出信心度最高的那個
                                    if score > best_score:
                                        best_score = score
                                        best_text = text
                    
                    # (備用) 假如偶爾回傳舊版格式，這裡也不會報錯
                    elif isinstance(ocr_results, list) and len(ocr_results) > 0:
                         # 這是舊版 List -> List -> Tuple 的邏輯，保留著以防萬一
                         if ocr_results[0] and isinstance(ocr_results[0], list):
                             for line in ocr_results[0]:
                                 if isinstance(line[1], tuple):
                                     text, score = line[1]
                                     if score > 0.8 and len(text) > 4 and score > best_score:
                                         best_score = score
                                         best_text = text

                    # ★ 最終顯示與控制區 ★
                    if best_text:
                        current_plate_text = best_text
                        current_plate_conf = best_score
                        
                        # 印出漂亮的成功訊息
                        print(f"🚀 [辨識成功] 車牌: {current_plate_text} | 信心度: {current_plate_conf:.2f}")
                        
                        # TODO: 這裡可以加入 Arduino 控制碼
                        # if current_plate_text == "J6X-932":
                        #     ser.write(b'OPEN\n')
                        
                        # TODO: 這裡就是觸發 Arduino 的地方
                        # if current_plate_text == "J6X-932":
                        #     print("✅ 白名單相符，開啟閘門！")

    # 5. 將文字持續顯示在畫面上 (即使這一幀沒做 OCR)
    if box_coords and current_plate_text:
        bx1, by1, bx2, by2 = box_coords
        # 顯示底色背景，讓字比較清楚
        cv2.rectangle(frame, (bx1, by1 - 40), (bx2, by1), (0, 255, 0), -1)
        # 顯示文字
        cv2.putText(frame, f"{current_plate_text}", (bx1, by1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # 顯示畫面
    cv2.imshow('Taiwan LPR System', frame)

    # 每一幀都檢查按鍵，避免視窗卡死
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()