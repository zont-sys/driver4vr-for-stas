# Archived mixed Python / early C++ plan

This file preserves the historical plan from before the project adopted the native C++20 runtime. The active plan is in the repository root at ../PLAN.md.

---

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
- [x] Add a Linux live Kinect v1 depth viewer using the repository's existing `third_party/libfreenect` source and OpenCV.
- [x] Add raw 16-bit PGM snapshot capture from the live depth stream.
- [x] Add Clang/GCC-compatible CMake configuration and CMake/Ninja build-output ignores.
- [x] Reduce per-frame allocations in component extraction and the live capture callback; measure capture FPS at callback arrival.
- [ ] Verify the current C++ live viewer on the user's actual Kinect and record real capture FPS, USB stability, and end-to-end display age. A successful core build alone does not count as live-device validation.

### Immediate engineering prerequisites

1. [x] Add deterministic PGM sequence playback: lexicographical ordering, EOF, rewind, optional looping, consistent-dimension checks, CTest coverage, per-frame candidate inspection, and restoration of recorded sensor/monotonic timestamps from `recording.csv`. Clang/GCC build and test execution still need to be confirmed on the user's machine.
2. [x] Add a Kinect calibration path: derive focal lengths from the connected device's libfreenect factory camera-to-world mapping and save per-session 640x480 intrinsics beside PGM frames; the sequence inspector loads the saved calibration. [ ] Verify the projected coordinates against known physical targets at multiple distances and image locations on the user's actual sensor.
3. [x] Define common C++ `TrackedPoint` / `TrackedHead` records with semantic head/left-hand/right-hand IDs, camera-space XYZ, position confidence, monotonic timestamp, `observed` / `predicted` / `lost` state, and separate optional head orientation confidence.
4. [x] Add a timestamp-aware One Euro point tracker with confidence-decayed short-term constant-velocity prediction, a bounded prediction horizon, duplicate/out-of-order timestamp rejection, and gross-outlier gating. Unit tests cover smoothing, prediction, expiry, reacquisition after loss, and invalid configuration.
5. [ ] Validate filter parameters and jitter/lag against saved Kinect motion sequences. The live viewer now supports continuous PGM recording with per-frame timestamps; current unit tests are synthetic and are not a real-camera accuracy result.

### Priority: reliable head + both hands tracking

**This is the main near-term goal. Track only the head and the two hands first. Do not spend this phase on body reconstruction, full skeleton completion, or IK.**

1. [x] **Head detection on the depth map — first geometric baseline implemented.** The C++ detector estimates the head from a body-relative upper-central silhouette cap, with confidence and an absent/lost result. [ ] Validate across real users, body positions, occlusions, and raised-arm poses.
   - Detect and segment the head from Kinect depth using depth discontinuities, connected regions, shape/size constraints, and temporal continuity.
   - Use torso/upper-body context only as a spatial prior; do not make the head detector depend on a neural network or on one fixed image coordinate.
   - Reject background components and invalid depth; expose a confidence score and an explicit lost state.
   - Validate head position first. Treat yaw/pitch/roll as unavailable or low-confidence until a separate estimator is validated on real labelled Kinect recordings.

2. [x] **Detect both hands, including hands raised above the head — unordered candidate baseline implemented.** The detector merges nearby depth-compatible arm components, searches silhouette boundary extremities over the full usable vertical range, and returns up to two candidates without assigning anatomical IDs. [ ] Validate hands near the face/torso, bent elbows, hands directly overhead, and partial occlusions on real recordings.
   - Search the full valid body workspace; do not clip the hand search region below the head or assume hands must remain at shoulder height.
   - Detect left and right hand candidates independently of their final anatomical identity. Use depth segmentation, contours/shape and local arm/wrist context.
   - Handle partial occlusion, hands near the face, hands near the torso, and hands leaving/re-entering the field of view.
   - Keep the detector modular so an optional model such as A2J can later refine a cropped hand ROI without becoming responsible for full-frame discovery.

3. [x] **Calculate 3D positions from calibrated depth.** Candidate XYZ is computed from median local depth and session-specific Kinect factory intrinsics saved by the live viewer. [ ] Verify metric accuracy with known targets at multiple distances and image locations.
   - Convert each head/hand detection from pixel coordinates and depth to calibrated camera-space XYZ.
   - Use validated Kinect intrinsics/registration or the corresponding libfreenect camera-to-world conversion; document coordinate axes, origin, units, and sign conventions.
   - Reject zero/invalid depth and out-of-range points. Report position confidence separately from any orientation estimate.
   - Test known targets at multiple distances and image locations; do not treat provisional focal lengths as final calibration.

4. [x] **Maintain calibrated anatomical left/right hand IDs through crossings — association baseline implemented.** The live Viewer exposes two numbered candidates and asks the user to explicitly identify the anatomical LEFT hand. 3D motion prediction associates unordered candidates and flags ambiguous matches instead of guessing. Synthetic crossing tests added. [ ] Validate crossings, overlap, and long occlusion on real Kinect sequences.
   - Establish anatomical identity during a short calibration pose, then maintain it with temporal track association using 3D position, velocity, depth, hand/arm context, and track history.
   - Never assign anatomical left/right using image halves, screen X alone, or a per-frame nearest-candidate rule.
   - When hands cross, overlap, or become occluded, preserve track identity using prediction and association gates.
   - When identity is genuinely ambiguous, mark it uncertain/lost rather than silently swapping left and right.

5. [x] **Filter jitter and handle missing frames/occlusion — temporal baseline implemented.** The One Euro tracker smooths positions, bounds short-term prediction, decays confidence, rejects large jumps, transitions through observed/predicted/lost, and limits the first movement when reacquiring after a short lost interval. Hand IDs are predicted only inside the short trusted horizon; after a longer loss the identity is marked ambiguous and the viewer requests recalibration rather than guessing. Synthetic tests added. [ ] Tune filter constants against recorded Kinect movement and measure jitter/lag on real sequences.
   - Add timestamp-aware filtering (evaluate One Euro and Kalman-style filters) with configurable parameters and velocity limits.
   - Adapt smoothing to movement speed: suppress sensor jitter while keeping fast hand motion responsive.
   - Maintain bounded short-term prediction during brief missing detections, decay confidence with elapsed time, and transition explicitly through observed/predicted/lost states.
   - Reacquire with a controlled blend and outlier rejection; do not snap to a distant false detection or preserve stale positions indefinitely.
   - Measure stationary jitter, motion lag, reacquisition time, dropped-frame behaviour, and CPU cost on recorded and live Kinect data.

### Acceptance criteria for the head + hands milestone

- The output contains one head track and two separately identified hand tracks, each with calibrated XYZ, timestamp, confidence, and tracking state.
- A raised hand remains detectable above the head; moving the hand across the image does not cause it to disappear because of a fixed vertical ROI.
- Left/right IDs do not swap when the hands cross in front of the body. Ambiguous identity is reported as uncertain instead of guessed.
- Short occlusions do not cause large position jumps; confidence decays and stale tracks expire after a bounded timeout.
- Tests cover synthetic depth frames, recorded Kinect sequences, and live-device sessions. Report measured accuracy/jitter/latency; never substitute synthetic metrics for real-camera validation.
- Head orientation is evaluated separately from head position.
- BodySolver, full-body reconstruction, and IK stay downstream and are not the focus until head + both hands pass these criteria.

### After head + hands are stable

1. [ ] Evaluate optional ONNX models (including A2J for cropped hand ROIs) against the measured geometric baseline; add a model only when real-data tests show a repeatable quality or latency benefit.
2. [ ] Connect the validated head + hands output to the existing VR/UDP contract.
3. [ ] Only then revisit downstream body reconstruction and IK; keep estimated joints clearly distinguished from directly tracked anchors.

The current native viewer is a capture/debugging tool, not a finished head/hand tracker. Performance and accuracy claims require benchmarks on real frames and the target CPU / GTX 1650 Mobile system.
