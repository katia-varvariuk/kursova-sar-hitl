# HITL-розмітка людей на SAR-знімках з активним навчанням

Курсова робота (ЧНУ, «Активне машинне навчання»). Система розмітки шару 1 (людина, поза, видимість)
для датасетів C2A і SARD: гармонізація, цикл АМН, маршрутизація рамок, верифікація в Label Studio,
трекінг у MLflow.

Стек: Python 3.11, Ultralytics YOLO11, Cleanlab, FiftyOne, MLflow, Label Studio, FastAPI, Docker Compose.

## Встановлення

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\pip install -r requirements.txt
copy docker\.env.example docker\.env
docker compose -f docker/docker-compose.yml up -d
```

## Запуск

```powershell
.venv\Scripts\python src\harmonize_c2a.py
.venv\Scripts\python src\harmonize_sard.py
.venv\Scripts\python src\train_baseline.py --epochs 30 --name yolo11n_e30
powershell -ExecutionPolicy Bypass -File scripts\run_overnight.ps1
.venv\Scripts\python src\analyze.py --q1-tag main --q2-tag q2_sard
.venv\Scripts\python src\build_crops.py
.venv\Scripts\python src\validate_manifest.py
```

Оркестратор:

```powershell
.venv\Scripts\python -m uvicorn orchestrator:app --app-dir src --port 8000
```

API: `/init`, `/rounds/select`, `/sync`, `/train`, `/metrics`, `/export`. Документація — http://localhost:8000/docs.

Моделі в `models/`:

- `yolo11n_sard.pt` — фінальна: YOLO11n (COCO) → C2A → АМН на SARD (умова А, seed 0, 350 запитів);
  копія `data/work/al/q2_sard_random_seed0/runs/r6/weights/last.pt`;
- `yolo11n_c2a.pt` — після навчання на C2A (30 епох), стартова для АМН і оркестратора;
  копія `runs/baseline_c2a/yolo11n_e30/weights/best.pt`.

Прогнозний модуль і демо:

```powershell
.venv\Scripts\python src\predict.py data\processed\sard\images\test\<файл>.jpg
.venv\Scripts\python src\demo_app.py
.venv\Scripts\python src\baselines.py
.venv\Scripts\python src\explain.py
```

Зовнішній детектор (третій сигнал) і маршрутизація з ним:

```powershell
.venv\Scripts\python src\external_detector.py --select
.venv\Scripts\python src\external_detector.py --model yoloworld_l --split test
.venv\Scripts\python src\exp_routing.py --dataset sard --weights <ваги> --tag al_r6_ext --external yoloworld_l
```

В оркестраторі він увімкнений за замовчуванням (`POST /rounds/select`, поле `external`).

Поза й видимість на SARD (еталонна підвибірка, розмітка в Label Studio):

```powershell
.venv\Scripts\python src\sard_attributes.py create
.venv\Scripts\python src\sard_attributes.py push --project <id> --n 80
.venv\Scripts\python src\sard_attributes.py pull --project <id>
```

Демо — http://127.0.0.1:7860.

## Структура

- `src/` — гармонізація, оракул, експерименти, маршрутизація, оркестратор, маніфест кропів;
  кілька анотаторів: `annotators.py` (симуляція), `agreement.py` (узгодженість),
  `consensus.py` (розбіжності), `exp_multi_annotator.py` (експеримент)
- `configs/` — схема класів, модель часу анотатора, схема маніфесту
- `labelstudio/` — шаблон верифікації рамок
- `docker/` — Label Studio, MLflow, оркестратор
- `scripts/` — прогін експериментів

## Основні результати

- Аудит розмітки (3 сіди): Cleanlab знаходить 37.5% помилок за 20% перевірок, випадковий порядок — 20.7%.
- АМН C2A → SARD (5 сідів), 350 запитів: recall 0.59 [0.58; 0.60] (випадковий відбір) і 0.53 [0.51; 0.55] (невизначеність), Wilcoxon p = 0.0625.
- Маршрутизація на SARD: 54–59% рамок приймаються автоматично, до людини потрапляє 81–88% помилок.
- Третій сигнал маршрутизації — готовий зовнішній детектор YOLO-World L (open-vocabulary, клас «person» текстом,
  без донавчання; на 300 тайлах пулу SARD AP50 0.58 проти 0.36 у YOLO11x COCO). Рамка приймається автоматично,
  лише коли погоджуються розмітка, наша модель і зовнішня (3 сіди, тест SARD):
  - модель лише на C2A: до людини 77% помилок замість 57%, повз людину 17 замість 32, автоприйняття 10–11%;
  - модель після АМН: до людини 87% замість 85%, повз людину 10 замість 11, автоприйняття 44–50% замість 54–59%,
    економія часу 34% замість 40%.
- Поза й видимість на SARD: еталонна підвибірка 80 тайлів / 118 людей, розмічена вручну в Label Studio
  (`src/sard_attributes.py`). Пози: стоїть 40, лежить 26, йде 16, сидить 8, нахилена 7, на колінах 4,
  невизначено 17; видимість: повна 83, часткова 22, частково засипана 4, невизначено 9.
- Драбина базових рішень на тесті SARD (recall): правило без ML 0, YOLO11n COCO 0.25, після C2A 0.13, після АМН на SARD 0.65.
- SAHI (нарізка 320/256): на C2A recall 0.58 → 0.68–0.69 (дрібні люди), на SARD без приросту, precision падає.
- Кілька анотаторів (3 симульовані: careful / average / sloppy, 3 сіди, без GPU):
  - узгодженість рамок: попарна F1 0.78–0.79, середній IoU 0.77–0.78; κ Фляйса для пози на C2A 0.62;
  - фінальна розмітка (F1 рамок): найгірший анотатор 0.77–0.78, більшість 0.98, Давід–Скін 0.96;
  - Давід–Скін + експерт для спірних рамок (смуга 0.1–0.9): F1 0.998–0.999 за ~13 рамок
    на експерта на 100 рамок; передача експерту всіх неодностайних (більшість + експерт)
    дає F1 1.0, але коштує ~62–64 рамки на 100;
  - α Кріппендорфа для наявності рамки низька (~0.12): кластери, де рамку не поставив ніхто,
    не спостерігаються, тож «відсутність» трапляється лише як розбіжність. Для рамок
    інформативніші F1 та IoU.
