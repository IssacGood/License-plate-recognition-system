from ultralytics import YOLO
import os

def main():
    # 1. 設定 data.yaml 的路徑 (使用絕對路徑最保險)
    # 假設您的 train.py 跟 data 資料夾在同一個地方
    current_path = os.getcwd()
    yaml_path = os.path.join(current_path, 'data', 'data.yaml')

    # 2. 載入模型 (yolov8n 是 nano 版，最輕量)
    model = YOLO('yolov8n.pt')

    # 3. 開始訓練
    print("開始訓練車牌偵測模型...")
    model.train(
        data=yaml_path,
        epochs=5,       # 先跑 50 輪試試看
        imgsz=320,       # 影像大小
        batch=4,        # 每次丟 16 張圖進去跑，電腦太卡可改 8
        device='cpu',    # 如果沒顯卡就用 cpu，有 NVIDIA 顯卡改為 0
        workers=0        # Windows 系統建議先設為 0 避免多線程報錯
    )

    print("訓練完成！")

if __name__ == '__main__':
    main()