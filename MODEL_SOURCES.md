# Модели

- objects.onnx: собственная YOLO26n, 25 эпох; исходный yolo26n.pt — официальный Ultralytics assets v8.4.0; 107 кадров добровольной записи, лица пикселизированы для обучения. Native exporter: ultralytics 8.4.230, ONNX opset 17, nms=True, IoU=0.5, conf=0.001, imgsz=320. У приложения свой настраиваемый порог не ниже 0.1.
- food_part1.onnx: собственная YOLO11 из первой части, 20 эпох, используется только класс food. Экспорт Ultralytics 8.3.237, opset 17, imgsz=320.
- coco_part1.onnx: официальный yolo11n.pt Ultralytics, COCO80, используется телефон/еда; bottle не используется.
- face_detection_yunet.onnx, face_recognition_sface.onnx: OpenCV Zoo, YuNet/SFace. Галерея пользователя не включена.
- face_landmarker.task: официальная MediaPipe FaceLandmarker float16/1.

Не публикуйте исходную личную запись и галерею вместе с кодом. Список SHA256 включён в MODEL_SHA256.json. Исходные условия использования производителей сохраняются. Сводные уведомления и ссылки на лицензии находятся в `THIRD_PARTY_NOTICES.md`.
