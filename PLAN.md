# План: Kinect 360 → предсказанный трекинг → VR

## Цель и ограничения

Сделать кроссплатформенное приложение для трекинга тела с низкой задержкой и предсказанием позы при кратком пропадании тела из кадра. Приоритет разработки и проверки — Linux; Windows поддерживается отдельным адаптером. Первая реальная камера — Kinect for Xbox 360 (Kinect v1).

**Важно:** Kinect 360 уже проверен через `libfreenect` на Linux: RGB/depth отображаются в `freenect-glview`. `libfreenect` не выдаёт готовые суставы скелета, поэтому для головы и двух рук нужен отдельный pose-estimator. Симулятор нужен только для разработки общего ядра.

## Архитектура

1. **Источники кадров** — единый интерфейс; Kinect 360/Linux (libfreenect), Kinect 360/Windows (Kinect SDK v1), позднее обычная веб-камера.
2. **Оценка скелета** — переводит данные устройства/модели в нормализованный кадр: положение и ориентация корпуса, суставы, уверенность и монотонная временная метка.
3. **Предсказание** — экстраполяция движения корпуса и суставов на небольшой горизонт; при временной окклюзии продолжает движение с затухающей уверенностью и ограничением максимального времени предсказания.
4. **Выходы** — сейчас JSON/UDP для отладки и будущего bridge; далее адаптер SteamVR/OpenVR или совместимого трекерного драйвера.
5. **UI и калибровка** — после проверки захвата: выбор источника, статус датчика, калибровка пола/роста и настройка сглаживания/горизонта.

## Этапы

- [x] Описать формат данных и границы платформенных адаптеров.
- [x] Реализовать независимое от SDK ядро, ограниченное предсказание и тесты.
- [x] Добавить демонстрационный источник и UDP-вывод для проверки без камеры.
- [x] Подключить Kinect 360 на Linux: USB/питание и цветной поток проверены, kernel V4L2-захват добавлен.
- [x] Скачать исходники `libfreenect` в `third_party/libfreenect`.
- [x] Установить системный пакет `libfreenect` и проверить наличие udev-правил.
- [x] Проверить прямой доступ `libfreenect`: Kinect найден, аудиопрошивка загружена, микрофонный поток запущен.
- [x] Подтвердить RGB/depth в `freenect-glview` и добавить Python callback-source `libfreenect`.
- [x] Добавить отдельный сырой IR 8-bit source без RGB.
- [x] Добавить GUI-панель raw IR/depth и статусов детектора на localhost.
- [x] Перевести GUI на medium DEPTH_MM, отключить лишний IR-video endpoint и масштабировать detector stride.
- [x] Добавить экспериментальный CUDA detector backend через CuPy и `--compute` переключатель.
- [ ] Оптимизировать CUDA детектор без синхронных scalar readbacks; текущая проверка показывает низкую частоту кадров, поэтому `auto` временно остаётся CPU.
- [x] Измерить benchmark геометрического CPU, нейросетевого CPU (NumPy) и нейросетевого CUDA (CuPy) на синтетических 640×480 depth-кадрах (`scripts/benchmark_detectors.py`); `auto` остаётся CPU, CUDA включается только явно (`--compute cuda`).
- [x] Оставить medium DEPTH_MM, отключить отдельный IR video endpoint в live-режиме и использовать stride-4 detector; IR-проектор работает для depth.
- [ ] Измерить FPS в поддерживаемом medium `DEPTH_MM` режиме на реальном Kinect; не включать неподдерживаемый low mode.
- [x] Реализовать per-hand visibility state, 250 ms local prediction, neutral rest pose и 120 ms reacquisition blend.
- [x] Добавить per-point контракт: `TrackedPoint`/`TrackedHead`, состояния `observed`/`predicted`/`lost`, раздельный confidence позиции и ориентации головы, `source` у суставов, `format_version: 2` в JSON.
- [x] Заменить предсказание только измеряемых точек: PointTracker (голова + две кисти) с адаптивным сглаживанием, clamp линейной/угловой скорости, независимыми состояниями и нулевым confidence после горизонта.
- [x] Добавить математический BodySolver: калибровка пропорций, плечи/позвоночник/таз/ноги, двухзвенная IK рук с pole-вектором, clamp недостижимых целей; все расчётные суставы помечены `estimated`.
- [x] Подключить `TrackingPipeline` к `kinect-track`, GUI и JSON/UDP; сохранить `demo` и старые поля JSON.
- [x] Добавить нейросетевой depth-only detector головы/кистей (компактная CNN, 124k параметров, NumPy/CuPy runtime, экспорт `.npz`), выдающий 3D-позиции головы и кистей, а также ориентацию головы (quaternion) с отдельным `head_rotation_confidence`; геометрический baseline оставлен как fallback.
- [ ] Добавить запись/повтор Depth/IR сессий и метрики ошибок/латентности.
- [x] Добавить экспериментальный геометрический detector головы/кистей по `DEPTH_MM` и синхронный сырой IR source без RGB.
- [ ] Проверить detector на реальном пользователе/движении и откалибровать ROI, intrinsics, стороны рук и высоту Kinect; модель пока обучена только на синтетике, реальные датасеты (BIWI/NYU/MSRA — см. `DATASETS.md`) ещё не подключены как загрузчики.
- [ ] Собрать локальную `libfreenect` после установки `cmake`.
- [ ] Переключить kernel-драйвер в depth-режим и проверить реальный глубинный поток.
- [ ] Выбрать и проверить источник скелетных суставов для Linux (совместимый OpenNI/NiTE либо отдельная модель позы для depth-кадров). Не считать этот этап решённым одной установкой libfreenect.
- [ ] Реализовать адаптер Kinect SDK v1 для Windows и привести его суставы к общему формату.
- [ ] Измерить задержку и качество предсказания при повороте спиной и кратких окклюзиях; добавить запись/повтор реальных кадров.
- [ ] Добавить VR bridge и проверить получение треков в выбранном VR runtime.
- [ ] Добавить обычную web-camera как отдельный RGB-источник и соответствующий pose-estimator.


- [x] Добавить CPU-трекинг кистей по 8-связным depth-blob компонентам:
  near/far фильтр, ограничение площади и сопоставление областей между кадрами.
- [x] Добавить гибридный detector: CNN даёт положение/ориентацию головы,
  depth blobs заменяют CNN-оценки кистей при наличии корректных компонент;
  `auto` выбирает гибрид при наличии весов.
- [ ] Проверить качество головы/угла и обеих кистей на реальной Kinect depth
  записи; синтетические метрики не считать подтверждением качества на человеке.

## Критерии готовности прототипа

- Общее ядро и тесты работают без подключённой камеры и проприетарных SDK.
- Потеря кадра не вызывает скачка позы; предсказание ограничено по времени, а уверенность уменьшается.
- Драйверы устройств не протекают в формат ядра и могут собираться/устанавливаться независимо.
- Успех Linux и Windows подтверждается отдельно на реальном устройстве; симуляция не считается аппаратной проверкой.


## Native C++ migration — staged

### Completed foundation

- [x] Add an isolated C++20 project under `cpp-engine/`; preserve the Python prototype.
- [x] Add a dependency-free metric depth-frame type and offline PGM P2/P5 loader.
- [x] Add 8-connected depth components with a local depth-discontinuity guard.
- [x] Back-project component centres to approximate metric 3D coordinates.
- [x] Add a small JSON diagnostic executable and CTest unit test.

### Next milestones (not yet implemented)

1. Add a reusable frame-source interface and deterministic recorded-frame playback (including a simple sequence format).
2. Add a calibrated live Kinect v1 depth adapter using the existing `third_party/libfreenect` source; do not vendor a second copy.
3. Build robust head/hand candidate detection and temporal identity tracking. Never assign anatomical left/right from image halves; support hands crossing and hands raised above the head.
4. Add confidence, observed/predicted/lost states and bounded filtering; measure capture-to-output latency.
5. Validate head position and orientation independently. Keep orientation unavailable/low-confidence until measured on real Kinect data.
6. Evaluate optional ONNX models (including A2J for cropped hand ROIs) only after the geometric baseline is measurable.
7. Connect the validated head + hands output to the existing VR/UDP contract; body reconstruction remains downstream and must not contaminate anchor tracking.

The current C++ milestone is a processing foundation, not a finished tracker. Performance and accuracy claims require benchmarks on real frames and the target GTX 1650 Mobile / CPU system.
