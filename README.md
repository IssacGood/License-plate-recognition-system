# 車牌辨識系統 (License Plate Recognition System)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

這是一個結合深度學習偵測與物聯網應用的車牌辨識系統。本專案使用 **YOLOv8** 進行車牌精準定位，並透過 **MQTT** 通訊協議與 **Webduino** 進行整合，實現即時辨識與硬體聯動功能。

## 📺 系統演示

[![車牌辨識系統演示](https://img.youtube.com/vi/Xl_-RExZv1o/0.jpg)](https://youtu.be/Xl_-RExZv1o)
*點擊上方圖片跳轉至 YouTube 觀看實機運行影片*

## 🚀 核心功能
- **高精度辨識**：採用 YOLOv8n 模型，針對車牌特徵進行優化訓練。
- **即時串流處理**：支援鏡頭即時影像辨識。
- **IoT 整合**：辨識結果透過 MQTT 協定發送，可即時連動 Webduino 控制閘門或顯示器。
- **多平台訓練支援**：提供針對不同硬體（如 RTX 3070）優化的訓練腳本。

## 📂 專案結構
- `main.py` / `main2.py`：系統核心執行檔，包含影像擷取、辨識與 MQTT 發送邏輯。
- `train.py` / `train_3070.py`：模型訓練腳本。
- `test_cam.py`：相機串流測試工具。
- `test_mqtt.py`：MQTT 連線與訊息傳送測試工具。
- `best.pt`：經過訓練優化後的權重檔案。
- `requirements.txt`：環境依賴套件清單。

## 🛠️ 安裝步驟

1. **複製儲存庫**
   ```bash
   git clone [https://github.com/IssacGood/License-plate-recognition-system.git](https://github.com/IssacGood/License-plate-recognition-system.git)
   cd License-plate-recognition-system
