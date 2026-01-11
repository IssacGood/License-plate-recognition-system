import cv2
import time
from ultralytics import YOLO
from paddleocr import PaddleOCR
import paho.mqtt.client as mqtt

# ================= 設定區 =================
whitelist = ['J6X-932', 'ABC-1234'] # 白名單
MQTT_BROKER = "MQTTGO.io"   # 使用公開 Broker 比較穩
MQTT_PORT = 1883
MQTT_TOPIC = "gate"      # 記得跟積木一樣

detect_interval = 5   # 每 5 幀做一次 OCR (節省效能)
cooldown_duration = 5 # ★設定：偵測成功後休息 5 秒

# ================= 初始化 =================
print("1. 正在連線 MQTT...")
client = mqtt.Client()
try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()
    print("   ✅ MQTT 連線成功！")
except Exception as e:
    print(f"   ⚠️ MQTT 連線失敗: {e}")

print("2. 載入模型中...")
model = YOLO(r'runs\detect\train3\weights\best.pt') 
ocr = PaddleOCR(use_textline_orientation=True, lang='en')

print("3. 啟動攝影機...")
cap = cv2.VideoCapture(0)

# 狀態變數
frame_count = 0
cooldown_end_time = 0  # 用來記錄冷卻結束的時間點
current_plate_text = ""
current_plate_conf = 0.0
box_coords = None      # 暫存框框座標
display_color = (0, 255, 0)

print("🚀 系統啟動完成！等待車牌出現...")

# ================= 主迴圈 =================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_count += 1
    current_time = time.time() # 取得現在時間

    # 1. YOLO 偵測 (持續運作，這樣框框才不會消失)
    results = model(frame, conf=0.5, verbose=False)
    
    has_detection = False 
    for result in results:
        for box in result.boxes:
            has_detection = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_coords = (x1, y1, x2, y2) # 更新框框位置
            
            # 畫出車牌框
            cv2.rectangle(frame, (x1, y1), (x2, y2), display_color, 2)

            # ★ 重點邏輯：檢查是否在冷卻時間內 ★
            if current_time < cooldown_end_time:
                # 如果還在冷卻，計算剩餘秒數
                remaining = int(cooldown_end_time - current_time)
                # 在框框上方顯示倒數計時
                cv2.putText(frame, f"Wait {remaining}s...", (x1, y1 - 35), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                continue # 跳過下方的 OCR，直接進入下一幀

            # 2. OCR 辨識 (不在冷卻中才執行)
            if frame_count % detect_interval == 0:
                plate_img = frame[y1:y2, x1:x2]
                
                if plate_img.size > 0:
                    plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    
                    try:
                        ocr_results = ocr.ocr(plate_img)
                    except Exception:
                        continue

                    # --- 您提供的解析邏輯 (已整合) ---
                    best_text = ""
                    best_score = 0.0
                    
                    # 針對您的 Dict 格式結構
                    if isinstance(ocr_results, list) and len(ocr_results) > 0 and isinstance(ocr_results[0], dict):
                        data = ocr_results[0]
                        if 'rec_texts' in data and 'rec_scores' in data:
                            texts = data['rec_texts']
                            scores = data['rec_scores']
                            for text, score in zip(texts, scores):
                                if score > 0.8 and len(text) > 4:
                                    if score > best_score:
                                        best_score = score
                                        best_text = text

                    # 3. 處理辨識結果
                    if best_text:
                        current_plate_text = best_text
                        current_plate_conf = best_score
                        
                        # ★ CMD 顯示：這裡就是您說原本沒顯示的地方，現在補上了
                        print(f"🚀 [辨識成功] 車牌: {current_plate_text} | 信心度: {current_plate_conf:.2f}")

                        # 發送 MQTT
                        client.publish(MQTT_TOPIC, current_plate_text)
                        
                        # 檢查白名單換顏色
                        if current_plate_text in whitelist:
                            display_color = (0, 255, 0) # 綠色
                        else:
                            display_color = (0, 0, 255) # 紅色

                        # ★ 設定冷卻時間：現在時間 + 5秒 ★
                        cooldown_end_time = current_time + cooldown_duration
                        print(f"💤 進入 {cooldown_duration} 秒休息模式...")

    # 4. 畫面文字繪製 (這裡負責把字畫在框框上)
    # 只要有框框座標，且有文字紀錄，就把它畫出來 (即使現在在冷卻中也要顯示上次的結果)
    if box_coords and current_plate_text:
        bx1, by1, bx2, by2 = box_coords
        
        # 顯示文字背景 (讓字清楚一點)
        cv2.rectangle(frame, (bx1, by1 - 30), (bx2, by1), display_color, -1)
        # 顯示車牌文字
        cv2.putText(frame, current_plate_text, (bx1, by1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    cv2.imshow('Taiwan LPR System', frame)

    if not has_detection:
        box_coords = None # 如果沒偵測到車，清除框框紀錄

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
client.disconnect()