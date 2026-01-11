import paho.mqtt.client as mqtt
import time

# 修正：改用 emqx 確保與積木端的 WebSocket 埠號對應
MQTT_BROKER = "MQTTGO.io"
MQTT_TOPIC = "gate"

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Python 遙控器連線成功！")
        print(f"📡 正在發送測試訊號到: {MQTT_TOPIC} ...")
        # 發送訊號給板子
        client.publish(MQTT_TOPIC, "OPEN-GATE")
        print("🎉 訊號已發送！")
    else:
        print(f"❌ 連線失敗，代碼: {rc}")

client = mqtt.Client()
client.on_connect = on_connect

try:
    # Python 走 1883 埠，積木走 ws 8083 埠，兩邊會透過伺服器相連
    client.connect(MQTT_BROKER,1883,60)
    client.loop_start()
    time.sleep(3) 
    client.loop_stop()
except Exception as e:
    print(f"連線錯誤: {e}")