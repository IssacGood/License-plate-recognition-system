import cv2

# 0 通常是筆電內建鏡頭，如果是外接 USB 攝影機可能是 1
cap = cv2.VideoCapture(0)

print("正在開啟攝影機... 按下 'q' 鍵可以關閉視窗")

while True:
    ret, frame = cap.read()
    if not ret:
        print("無法取得影像")
        break

    cv2.imshow('Camera Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()