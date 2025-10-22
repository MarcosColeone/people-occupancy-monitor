from ultralytics import YOLO
import cv2

# CONFIGURAÇÕES INICIAIS
VIDEO_PATH = "data/test_video.mp4"   # Caminho do vídeo que você quer testar
MODEL_PATH = "yolov8n.pt"       # Modelo YOLO pré-treinado (pode usar n, s, m, l)
CONF_THRESHOLD = 0.5            # Confiança mínima para considerar uma detecção


# INICIALIZAÇÃO
print("[INFO] Carregando modelo YOLO...")
model = YOLO(MODEL_PATH)

print("[INFO] VAI ABRIR O VIDEO...")
cap = cv2.VideoCapture(0) # (0) WEBCAM | (VIDEO_PATH) PARA O VIDEO

if not cap.isOpened():
    print("❌ ERRO: não foi possível abrir o vídeo/webcam")
    exit()


# LOOP PRINCIPAL
while True:
    ret, frame = cap.read()
    if not ret:
        break 

    # Redimensiona opcionalmente para acelerar o processamento
    frame = cv2.resize(frame, (1280, 720))

    # Faz a detecção com YOLOv8
    results = model.track(frame, persist=True, conf=CONF_THRESHOLD, classes=[0])  # class 0 = person

    # Inicializa contagem de pessoas
    lotacao_atual = 0
    active_ids = set()

    # Percorre todos os rastros detectados
    if results[0].boxes.id is not None:
        for box, track_id in zip(results[0].boxes.xyxy, results[0].boxes.id):
            x1, y1, x2, y2 = map(int, box)
            active_ids.add(int(track_id))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {int(track_id)}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    lotacao_atual = len(active_ids)

    # Exibe contagem na tela
    cv2.putText(frame, f"Lotacao atual: {lotacao_atual}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Monitoramento de Lotação - YOLOv8", frame)

    # Sai ao pressionar Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# FINALIZAÇÃO
cap.release()
cv2.destroyAllWindows()
print("[INFO] Finalizado com sucesso.")
