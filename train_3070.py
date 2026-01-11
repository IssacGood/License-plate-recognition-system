from ultralytics import YOLO
import os

def main():
    # 1. 設定 data.yaml 的路徑
    current_path = os.getcwd()
    yaml_path = os.path.join(current_path, 'data', 'data.yaml')

    # 2. 載入模型
    model = YOLO('yolov8n.pt')

    # 3. 開始訓練
    print("🚀 開始訓練車牌偵測模型 (使用 RTX 3070 Laptop GPU)...")
    
    model.train(
        data=yaml_path,
        epochs=50,       # 既然有 GPU，建議跑 50 輪以上效果較好 (測試可先跑 5)
        imgsz=640,       # ★ 顯卡夠力，建議改成 640 (標準大小)，320 有點太模糊，會影響小車牌辨識
        batch=16,        # ★ 3070 顯存夠大，改為 16 或 32 可以跑更快
        device=0,        # ★【關鍵修改】 0 代表使用您的 NVIDIA 顯卡
        workers=2,       # Windows 若用 GPU，設為 2 可以加速讀圖 (若報錯請改回 0)
        patience=10      # 如果連續 10 輪沒進步就提早結束，節省時間
    )

    print("訓練完成！")

if __name__ == '__main__':
    main()