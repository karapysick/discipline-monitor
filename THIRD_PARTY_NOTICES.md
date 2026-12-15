# Уведомления о сторонних компонентах

Этот репозиторий содержит учебный код и файлы моделей из нескольких источников. Лицензия GNU AGPL-3.0 на проект не отменяет условия сторонних компонентов.

## Ultralytics YOLO

- `objects.onnx` обучена с использованием YOLO26n.
- `food_part1.onnx` обучена с использованием YOLO11.
- `coco_part1.onnx` экспортирована из официальной YOLO11n.
- Условия: GNU AGPL-3.0 или отдельная Enterprise License.
- Источники: https://docs.ultralytics.com/models/yolo26/ и https://github.com/ultralytics/ultralytics .

## OpenCV Zoo

- `face_detection_yunet.onnx` — YuNet, лицензия MIT в каталоге модели.
- `face_recognition_sface.onnx` — SFace, лицензия Apache-2.0 в каталоге модели.
- Источник: https://github.com/opencv/opencv_zoo .

## MediaPipe

- `face_landmarker.task` — официальный MediaPipe Face Landmarker float16/1.
- Исходная модель: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task .
- Проект MediaPipe: https://github.com/google-ai-edge/mediapipe .

## Библиотеки Python

Приложение использует Streamlit, streamlit-webrtc, ONNX Runtime, OpenCV, MediaPipe и imageio-ffmpeg. Их версии закреплены в `requirements.txt`; условия доступны в репозиториях соответствующих проектов.

Личные видео, фотографии и галерея лиц в публичный репозиторий не включаются.
