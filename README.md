# Kinect VR Tracking — прототип ядра

Платформенно-независимое ядро предсказания позы для трекера Kinect 360 → VR. Kinect 360 уже проверен через `libfreenect`: RGB/depth показываются в `freenect-glview`. Проект содержит отдельные raw IR/depth источники, формат позы, predictor, симулятор и JSON/UDP-выход.

## Требования

- Python 3.10 или новее. Демо, тесты и геометрический detector не требуют внешних пакетов.
- Нейросетевой runtime требует NumPy; CuPy нужен только для явного `--compute cuda`. PyTorch нужен только для обучения в отдельном `.venv`.
- Для Kinect 360 на Linux используется установленный `libfreenect`; суставы головы и рук вычисляются отдельным модулем поверх IR/depth.
- Для Kinect SDK v1 на Windows потребуется совместимая установка Kinect for Windows SDK v1.

## Запуск демонстрации

```sh
python3 -m kinect_vr --source demo --duration 5
```

Выводятся строки JSON с позой, предсказанным временем и уверенностью. В демо человек поворачивается на 180° во время короткого пропуска наблюдений. Это тест алгоритма на синтетике, а не обещание восстановить произвольное движение, пока камера ничего не видит.

UDP-вывод (JSON datagram):

```sh
python3 -m kinect_vr --source demo --duration 10 --udp 127.0.0.1:9000
```

Параметры predictor можно менять: `--prediction-ms 35`,
`--max-extrapolation-ms 200`, `--confidence-half-life-ms 120`.

## Live-пайплайн головы и рук

В `kinect-track` и GUI используется раздельный конвейер:

```text
HybridDepthPoseDetector (голова/угол из CNN + кисти из depth blobs)
  → PointTracker (отдельные observed / predicted / lost и confidence)
  → BodySolver (плечи, локти через IK, позвоночник, таз, ноги)
  → PoseEstimate JSON / UDP
```

- Предсказываются только измеряемые точки: голова, левая и правая кисть.
  У каждой свой `state`, `confidence`, скорость и возраст последнего
  наблюдения. Потеря кисти не обнуляет голову и вторую кисть.
- Геометрический CPU-детектор использует Kinect DEPTH_MM: порог near/far
  относительно торса, 8-связные blob-компоненты, фильтр площади и привязку
  кистей к предыдущим областям. Это адаптация подхода из
  `kinect-hand-tracker-osc`, без openFrameworks/OpenCV и с сохранением
  метрических координат.
- После `--max-extrapolation-ms` точка становится `lost` с `confidence: 0`;
  бесконечной экстраполяции нет. Линейная и угловая скорость ограничены.
- `BodySolver` помечает все математически рассчитанные суставы
  (`neck`, `shoulder_*`, `elbow_*`, `spine_*`, `pelvis`, `hip_*`, `knee_*`,
  `ankle_*`) как `source: "estimated"` и даёт им меньший confidence.
  Только `head` и видимые кисти бывают `tracked` или `predicted`.
- Пропорции тела задаются ростом и могут переопределяться:
  `--height 1.78`, `--shoulder-width 0.42`, `--upper-arm 0.31`,
  `--forearm 0.27`. `--body-follow 0.15` задаёт, насколько медленно корпус
  следует за yaw головы (не копирует каждое движение головы).
- Угол поворота головы хранится как quaternion; `yaw_deg`, `pitch_deg`,
  `roll_deg` — только отладочное представление. Нейросетевой детектор
  оценивает ориентацию головы как 6D-поворот и отдаёт отдельный
  `PoseFrame.head_rotation_confidence`; `PointTracker` хранит уверенность
  ориентации отдельно от уверенности позиции. Геометрический baseline
  ориентацию не оценивает: его `rotation_state: "lost"`,
  `rotation_confidence: 0`, корпус остаётся в нейтральном направлении.
- JSON расширен обратно-совместимо: добавлены `format_version: 2`,
  `points` (голова/кисти с состояниями и ориентацией) и `source` у каждого
  сустава в `joints`. Старые поля сохранены.

## Нейросетевой depth-only детектор

Компактная CNN (`kinect_vr/neural_spec.py`,
`kinect_vr/training/model.py`, `kinect_vr/tracking/neural.py`) работает
**только по depth** (без RGB) и предсказывает ровно три якоря: `head`,
`hand_left`, `hand_right`.

- Вход: 2×120×160 (нормализованная глубина + маска валидности), stride-4
  признаковая сетка 30×40.
- Выход: 3 тепловые карты (голова/кисти), 2D-смещения внутри ячейки,
  logits глубины (0.30–5.0 м), 6D-поворот головы и отдельная уверенность
  ориентации (низкая для затылка/неоднозначных ракурсов).
- Параметров: 124 155; веса runtime: `models/neural_depth_pose_v1.npz`
  (~0.47 МБ). Runtime не импортирует PyTorch: только NumPy на CPU (по
  умолчанию) или CuPy при явном `--compute cuda`. CUDA не выбирается
  автоматически.
- `--detector auto` (по умолчанию) использует гибрид: CNN оценивает голову
  и её quaternion, а depth-blob tracker определяет кисти; если веса не
  найдены, включается геометрический baseline. `--detector hybrid`,
  `geometric` или `neural` и `--model PATH` задают выбор явно.
  Угол головы пока экспериментальный: веса обучены на синтетике, поэтому
  реальная точность поворота головы требует проверки и дообучения на
  датасете с Kinect depth и размеченной ориентацией.

```sh
# live Kinect (depth medium mode, без RGB)
python3 -m kinect_vr --source kinect-track --detector auto --frames 300

# тот же детектор на CUDA (CuPy) — быстрее на GTX 1650, но только явно
python3 -m kinect_vr --source kinect-track --detector auto --compute cuda --frames 300

# веб-панель: выбор детектора и модели
python3 -m kinect_vr --gui --detector auto
```

### Обучение

```sh
python3 -m venv .venv
.venv/bin/pip install torch numpy pillow
.venv/bin/python -m kinect_vr.training.train \
  --data-dir data/neural \
  --train-samples 8000 --val-samples 1000 --test-samples 1000 \
  --epochs 30 --batch-size 64 --workers 4 --gen-workers 8
```

Скрипт генерирует синтетические depth-шарды (отдельные seed-диапазоны для
train/val/test, не соседние кадры), обучает CNN на GPU (только обучение),
выбирает лучший checkpoint по validation и экспортирует NumPy/CuPy `.npz`.
Метрики пишутся в `models/neural_depth_pose_v1.metrics.json`.

Текущее качество (обучение **только на процедурной синтетике**, тест — 1000
кадров, порог детекции 0.35):

| Якорь | Detection rate | Ошибка позиции mean / median / p90 |
| --- | --- | --- |
| `head` | 0.98 | 10.6 / 7.9 / 22.0 см |
| `hand_left` | 0.90 | 11.1 / 9.6 / 21.0 см |
| `hand_right` | 0.88 | 13.0 / 12.4 / 23.0 см |

Ориентация головы на синтетике: средняя геодезическая ошибка ~45° на
фронтальных ракурсах (заметно лучше, чем константа, но пока грубо);
`rotation_confidence` отделяет фронт от затылка с MAE ≈ 0.08. Это
ограничение синтетического рендера и компактной модели, а не готовое
качество на реальном человеке. Реальные датасеты и их статус — в
[`DATASETS.md`](DATASETS.md).

### Benchmark

```sh
python3 scripts/benchmark_detectors.py --all-detectors
.venv/bin/python scripts/benchmark_detectors.py            # NumPy с OpenBLAS
python3 scripts/benchmark_detectors.py --backend cuda      # CuPy
```

На этой машине (системный NumPy собран с эталонным BLAS, поэтому медленнее):
геометрический детектор CPU ~1.4 мс (160×120) / ~2.5 мс (640×480),
нейросетевой CPU NumPy ~55 мс/кадр (~18 FPS), NumPy из `.venv` (OpenBLAS)
~5.6 мс/кадр, CuPy CUDA ~6.7 мс/кадр (включая переносы). Поэтому `auto`
остаётся CPU-first, а для 30 FPS на системе с эталонным BLAS используйте
`--compute cuda` либо интерпретатор с оптимизированным BLAS.

### Датасеты

Подробная таблица с проверенными ссылками, лицензиями и статусом:
[`DATASETS.md`](DATASETS.md). Кратко: **BIWI Kinect Head Pose** (Kinect v1
depth + поза/поворот головы; зеркало Hugging Face `ZihanWang1029/BIWI`,
файлы `BK-1.zip`/`BK-2.zip`), **NYU Hand Pose** (Kinect v1 depth, 36
суставов, CC BY 4.0, архив ~92 ГБ), **MSRA Hand Pose** (Kinect v1 depth, 21
сустав), **ICVL Hand Pose** (на проверке официальная страница HTTP 500).
Загрузчики реальных датасетов в `.npz`-шарды пока не реализованы; текущие
веса обучены только на синтетике.

## Тесты

```sh
python3 -m unittest discover -s tests -v
```

## Формат/модули

- `kinect_vr/model.py` — нормализованные кадр скелета и оценка (`source`, `format_version`).
- `kinect_vr/predictor.py` — ограниченная экстраполяция корпуса и суставов (используется демо и для совместимости).
- `kinect_vr/tracking/points.py` — per-point трекер головы/кистей: observed/predicted/lost, confidence, clamp скорости и угловой скорости.
- `kinect_vr/tracking/pipeline.py` — связка PointTracker → BodySolver.
- `kinect_vr/reconstruction/calibration.py` — пропорции пользователя и нейтральная стойка.
- `kinect_vr/reconstruction/arm_ik.py` — двухзвенная IK руки с ограничением достижимости и pole-вектором.
- `kinect_vr/reconstruction/body_solver.py` — математический скелет из головы и кистей, суставы `estimated`.
- `kinect_vr/tracking/hands.py` — прежний HandVisibilityTracker (совместимость/демо).
- `kinect_vr/sources/demo.py` — только синтетические данные для разработки.
- `kinect_vr/output/udp.py` — простой JSON/UDP bridge для интеграции.
- `kinect_vr/sources/v4l2.py` — реальный Linux MMAP-захват Kinect depth через V4L2 и декодер Y10B.
- `kinect_vr/sources/libfreenect.py` — реальный callback-захват depth через установленный Python-модуль `libfreenect`.
- `kinect_vr/sources/libfreenect_ir.py` — реальный сырой 8-bit IR-поток без RGB.
- `PLAN.md` — этапы и аппаратные ограничения.
- `REFERENCES.md` — какие идеи и API взяты из указанных ссылок и что намеренно не подключается.

### Координаты и время

`PoseFrame.root_position` и все `Joint.position` заданы в **мировых координатах
источника, метры**, axes: X вправо по изображению Kinect, Y вверх, Z от камеры
к человеку. `Quaternion` задаёт ориентацию body/root, порядок компонент x,y,z,w.
`PoseFrame.timestamp` — секунды монотонных часов producer; его нельзя напрямую
сравнивать с часами другого процесса. UDP-потребитель должен использовать
порядок пакетов и оценивать собственную задержку по локальному времени приёма.
`PoseFrame.rotation` — ориентация корпуса/root; ориентация головы передаётся
отдельно в `PoseFrame.head_rotation` и не смешивается с поворотом корпуса.
`point.state`: `observed` (из текущего кадра), `predicted` (короткая
экстраполяция), `lost` (горизонт истёк, `confidence: 0`). `joint.source`:
`tracked`, `predicted` или `estimated` (математический solver).
`PoseEstimate.confidence=0` означает, что позу следует считать недостоверной;
позиция после горизонта предсказания удерживается, а не разгоняется дальше.

## libfreenect

Исходники OpenKinect `libfreenect` находятся в `third_party/libfreenect`.
Это userspace-библиотека для Kinect v1, отдельная от уже работающего kernel
V4L2-драйвера. Сборка не смешивается с системными файлами:

Системный пакет уже проверен на подключённом Kinect: `freenect-micview`
успешно нашёл устройство, загрузил `audios.bin` и запустил микрофон. Значит
прямой USB-доступ к Kinect работает; предупреждения `strange length` относятся
к отдельным аудиопакетам и не являются проверкой глубины.

После запуска `freenect-micview` и закрытия `freenect-glview` проверить поток
из нашего Python-кода:

```sh
python3 -m kinect_vr --source kinect-libfreenect --frames 30
```

Это диагностический depth-захват. `libfreenect` не распознаёт суставы;
детектор головы и двух рук будет отдельным модулем поверх этих кадров.

Сырой IR без RGB:

```sh
python3 -m kinect_vr --source kinect-ir --frames 30
```

Этот режим явно выбирает `VIDEO_IR_8BIT`. Для трёхмерного положения головы и
рук всё равно лучше использовать `kinect-libfreenect` (depth), потому что
сырой IR сам по себе не содержит расстояние до точки.

Установленная сборка `freenect.so` на IR-endpoint отдаёт одинаковую аппаратную
метку времени для всех кадров, хотя данные меняются. `KinectDeviceClock` в этом
случае использует монотонное время прихода кадра, а при возобновлении аппаратных
тиков сохраняет непрерывность меток. Depth-поток отдаёт нормальные метки
(~30 FPS). Перед запуском нашего источника закрой `freenect-glview`/`freenect-micview`:
одновременно они не могут владеть Kinect (`LIBUSB_ERROR_BUSY`).

Экспериментальный live detector по depth с одновременным захватом IR (RGB
не запускается; используется поддерживаемый DEPTH_MM medium mode, а отдельный
IR-видеопоток отключён ради частоты кадров. IR-проектор всё равно работает для depth):

```sh
python3 -m kinect_vr --source kinect-track --frames 300
```

GPU режим реализован как необязательный backend. На этой машине NVIDIA GTX
1650 и CUDA driver доступны, но CuPy пока не установлен. Для реального запуска
вычислений на GPU установи пакет:

```sh
sudo pacman -S python-cupy
python3 -m kinect_vr --source kinect-track --compute cuda --frames 300
```

`--compute auto` и `--compute cpu` сейчас выбирают CPU: на измеренном небольшом
depth-кадре он быстрее, а текущая CuPy-реализация требует частых синхронных
чтений результатов на CPU. CUDA оставлена экспериментальным принудительным
режимом через `--compute cuda`; для VR пока не рекомендуется. USB-callback
libfreenect и отрисовка GUI на GPU не переносятся. Вернём авто-выбор CUDA после
оптимизации детектора и подтверждения стабильной частоты на реальном Kinect.

GUI (локальная веб-панель, не требует Tkinter/Pillow; использует DEPTH_MM
medium mode и пропускает 3 из 4 пикселей detector для скорости):

```sh
python3 -m kinect_vr --gui
```

Откроется браузер с сырым IR, depth-картой и точками детектора. Кнопка
«Остановить» закрывает захват; для выхода из сервера нажми Ctrl+C в терминале.

Это геометрический baseline для статично установленной камеры, а не готовый
скелетный SDK. Сначала проверь, что в JSON появляются `detected: true`,
`head`, `hand_left` и `hand_right`; при пропуске кисти её состояние станет
`predicted`, а затем `lost`/`neutral` без нулевого маркера. Плечи, локти,
корпус и ноги строятся математически и помечены `estimated`. Результат пока не
отправляется в SteamVR.

```sh
./scripts/build-libfreenect.sh
```

Сейчас на машине отсутствует `cmake`; скрипт сообщит это явно и не изменит
систему. Для CachyOS/Arch нужен один раз:

```sh
sudo pacman -S cmake
```

## Первый тест подключённого Kinect 360 на Linux

Kinect уже проверен через `freenect-glview`: справа виден RGB, слева —
визуализация глубины. Live-трекинг использует метрический DEPTH_MM; IR-проектор
активен, отдельный IR-видео endpoint выключен для снижения USB-нагрузки.

Для kernel V4L2 depth режима (альтернативный путь):

```sh
./scripts/kinect-depth-mode.sh depth
python3 -m kinect_vr --source kinect-depth --device /dev/video2 --frames 30
```

Вернуть цвет:

```sh
./scripts/kinect-depth-mode.sh color
```

Для этого переключения нужен пароль `sudo`: модуль ядра должен быть
перезагружен с `depth_mode=1`. Без этого `/dev/video2` остаётся цветным/IR
потоком, даже если в нём доступен формат `Y10B`.

Если `libfreenect` получает `LIBUSB_ERROR_IO`, используй встроенный Linux-
драйвер и обойди проблемный USB-аудиоинтерфейс:

```sh
./scripts/kinect-backend.sh v4l2-depth
python3 -m kinect_vr --source kinect-depth --device /dev/video2 --frames 30
```

Вернуть цветной/IR режим kernel-драйвера:

```sh
./scripts/kinect-backend.sh v4l2-color
```

### Прямая проверка libfreenect

`gspca_kinect` и `libfreenect` нельзя использовать для одного Kinect
одновременно. Если `freenect-glview` выдаёт `LIBUSB_ERROR_IO`, отключи
конфликтующий kernel-драйвер:

```sh
./scripts/kinect-backend.sh libfreenect
sudo freenect-glview
```

Вернуть V4L2 можно так:

```sh
./scripts/kinect-backend.sh v4l2
```

Если после отключения `gspca_kinect` в `dmesg` остаётся `error=-110`, это уже
USB timeout. Тогда нужно проверить питание Kinect 360, USB-адаптер и другой
физический USB-порт (без хаба); это не исправляется кодом трекера.

Поворот спиной сам по себе не обязательно означает потерю трекинга: камера всё ещё может видеть глубину тела, но готовый скелетный трекер может потерять суставы. Поэтому предсказание закрывает только краткие провалы; оно не заменяет оценку позы и не должно бесконечно угадывать движение.


## Native C++ engine (new development path)

The initial C++20 foundation now lives in [`cpp-engine/`](cpp-engine/README.md). It deliberately coexists with the Python prototype: no existing Python tracking path has been removed or replaced.

Current native milestone: offline PGM depth playback, 8-connected depth-component extraction, approximate 3D back-projection, a JSON inspection tool, and CTest coverage. These components are anonymous depth candidates, **not yet head/hand detections**. Live Kinect capture, anatomical left/right identity, head orientation and VR output remain future milestones. See the [C++ engine README](cpp-engine/README.md) for build instructions.
