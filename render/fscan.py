"""fscan — простое распознавание продуктов по одному фото.

Запуск:
    python3 fscan.py            # сервер для сайта (порт 8765)
    python3 fscan.py train      # только обучить модель
    python3 fscan.py photo <файл>  # проверить одно фото

Сайт обращается к серверу по адресу http://localhost:8765:
    POST /predict  -> список продуктов на фото
    POST /learn    -> сохранить ответ капчи и дообучить модель

Ответы капчи сохраняются в dataset/captcha/<продукт>/ и попадают в обучение.
"""

import base64
import csv
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, "dataset")
CAPTCHA = os.path.join(DATASET, "captcha")
CSV_FILE = os.path.join(DATASET, "features.csv")
PORT = int(os.environ.get("PORT", "8765"))

# Список продуктов, которые умеем отличать. Берём из папок датасета.
NAMES = {
    "apple": "Яблоки",
    "banana": "Бананы",
    "cucumber": "Огурцы",
    "lemon": "Лимон",
    "orange": "Апельсины",
    "potato": "Картошка",
    "tomato": "Помидоры",
}

# Признаки: 16 на 16 серых пикселей + 6 цветовых чисел. Всего 262.
FEATURES = ["p" + str(i) for i in range(256)] + ["c" + str(i) for i in range(6)]

# Строгость. Смотрим не видео, а несколько областей одного фото:
# всё фото, центр и четыре четверти. Так точнее и код проще.
MIN_CONFIDENCE = 0.60

model = None


def features(image):
    """Превращаем картинку в один ряд из 262 чисел."""
    small = cv2.resize(image, (32, 32))
    gray = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (16, 16),
                      interpolation=cv2.INTER_AREA)
    values = [float(v) / 255.0 for v in gray.flatten()]

    b, g, r = cv2.split(small.astype(float) / 255.0)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.where(mx == 0, 1.0, mx)

    values += [
        float(r.mean()),
        float(g.mean()),
        float(b.mean()),
        float(sat.mean()),
        float(((g > r * 1.15) & (g > b * 1.1)).mean()),
        float(((mx > 0.75) & (sat < 0.15)).mean()),
    ]
    return values


def photo_files(folder):
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]


def train():
    """Собираем признаки из фото и обучаем маленькую нейросеть."""
    global model
    rows = []
    folders = []
    for label in NAMES:
        folders.append((label, os.path.join(DATASET, label)))
        folders.append((label, os.path.join(CAPTCHA, label)))

    for label, folder in folders:
        for path in photo_files(folder):
            image = cv2.imread(path)
            if image is None:
                continue
            rows.append(features(image) + [label])
            # Браузер присылает JPEG после перерисовки на canvas.
            _, encoded = cv2.imencode(".jpg", image)
            rows.append(features(cv2.imdecode(encoded, 1)) + [label])
            # Тот же продукт на разных фонах: чтобы модель не зависела от фона.
            for bg in (210, 150, 40, 240, 255):
                canvas = np.full((240, 240, 3), bg, np.uint8)
                canvas[50:190, 50:190] = cv2.resize(image, (140, 140))
                rows.append(features(canvas) + [label])

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FEATURES + ["label"])
        writer.writerows(rows)

    x_data = [row[:-1] for row in rows]
    y_data = [row[-1] for row in rows]
    model = make_pipeline(
        MinMaxScaler(),
        MLPClassifier(hidden_layer_sizes=(24,), alpha=0.5,
                      max_iter=2000, random_state=42),
    )
    with np.errstate(all="ignore"):
        model.fit(x_data, y_data)
    print("Фото:", len(rows), "точность:",
          round(model.score(x_data, y_data) * 100, 1), "%", flush=True)
    return model


def get_model():
    return model if model is not None else train()


def decode_image(data_url):
    """Принимаем данные из браузера (data:image/jpeg;base64,...)."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    array = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def scan_photo(image):
    """Смотрим на всё фото и на его части, собираем список продуктов."""
    net = get_model()
    h, w = image.shape[:2]
    pieces = [image]

    # Центр и четыре четверти: если на фото несколько продуктов, найдём и их.
    pieces.append(image[h // 8: h * 7 // 8, w // 8: w * 7 // 8])
    for y in (0, h // 2):
        for x in (0, w // 2):
            pieces.append(image[y:y + h // 2, x:x + w // 2])

    with np.errstate(all="ignore"):
        probs = net.predict_proba(np.array([features(p) for p in pieces]))

    # Главный ответ — по всему фото.
    first = int(probs[0].argmax())
    main_label = str(net.classes_[first])
    main_conf = float(probs[0][first])
    results = []
    if main_label in NAMES and main_conf >= MIN_CONFIDENCE:
        results.append({"key": main_label, "name": NAMES[main_label],
                        "confidence": round(main_conf, 2)})

    # Другие продукты добавляем только если их уверенно нашли в паре кусков.
    extra = {}
    for prob in probs[1:]:
        best = int(prob.argmax())
        label = str(net.classes_[best])
        confidence = float(prob[best])
        if label in NAMES and label != main_label and confidence >= 0.92:
            extra.setdefault(label, []).append(confidence)
    for label, scores in extra.items():
        if len(scores) >= 2:
            results.append({"key": label, "name": NAMES[label],
                            "confidence": round(sum(scores) / len(scores), 2)})
    results.sort(key=lambda r: -r["confidence"])
    return results[:6]


def learn(label, data_url):
    """Сохраняем правильный ответ капчи и переобучаем модель."""
    if label not in NAMES:
        return False
    image = decode_image(data_url)
    if image is None:
        return False
    folder = os.path.join(CAPTCHA, label)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "captcha_" + str(int(time.time() * 1000)) + ".jpg")
    cv2.imwrite(path, image)
    train()
    return True


def answer(method, path, body=b""):
    """Один ответ на запрос. Используют и локальный сервер, и хостинг."""
    if method == "OPTIONS":
        return {"ok": True}, 200
    if method == "GET":
        return {"ok": True, "products": NAMES}, 200
    if method != "POST":
        return {"ok": False, "error": "Неизвестный адрес"}, 404

    try:
        data = json.loads(body.decode("utf-8"))
    except Exception:
        return {"ok": False, "error": "Некорректный запрос"}, 400

    if path == "/predict":
        image = decode_image(data.get("image", ""))
        if image is None:
            return {"ok": False, "error": "Нет фото"}, 400
        return {"ok": True, "results": scan_photo(image)}, 200
    if path == "/learn":
        return {"ok": learn(data.get("label", ""), data.get("image", ""))}, 200
    return {"ok": False, "error": "Неизвестный адрес"}, 404


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json(*answer("OPTIONS", self.path))

    def do_GET(self):
        self.send_json(*answer("GET", self.path))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.send_json(*answer("POST", self.path, self.rfile.read(length)))

    def log_message(self, *args):
        pass


def application(environ, start_response):
    """Точка входа для российского хостинга (WSGI): тот же /predict и /learn."""
    path = "/" + environ.get("PATH_INFO", "/").strip("/").split("/")[-1]
    length = int(environ.get("CONTENT_LENGTH") or "0")
    body = environ["wsgi.input"].read(length) if length else b""
    data, code = answer(environ.get("REQUEST_METHOD", "GET"), path, body)
    status = {200: "200 OK", 400: "400 Bad Request", 404: "404 Not Found"}[code]
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    start_response(status, [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(payload))),
        ("Access-Control-Allow-Origin", "*"),
        ("Access-Control-Allow-Headers", "Content-Type"),
        ("Access-Control-Allow-Methods", "POST, GET, OPTIONS"),
    ])
    return [payload]


def serve():
    train()
    print("Сервер распознавания: http://localhost:" + str(PORT), flush=True)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if command == "train":
        train()
    elif command == "photo" and len(sys.argv) > 2:
        img = cv2.imread(sys.argv[2])
        print(scan_photo(img) if img is not None else "Нет фото")
    else:
        serve()
