# fscan для Render

Это готовый сервер распознавания продуктов по фото.

- `fscan.py` — вся логика и сервер
- `requirements.txt` — библиотеки (OpenCV, NumPy, scikit-learn)
- `Procfile` — команда запуска на Render
- `runtime.txt` — версия Python
- `dataset/` — фото для обучения

Адреса после запуска:
- `GET /predict` и `POST /predict` — список продуктов на фото
- `POST /learn` — сохранить ответ капчи и дообучить модель

Тест: откройте `https://ваш-адрес.onrender.com/` в браузере — должен
появиться список продуктов JSON.
