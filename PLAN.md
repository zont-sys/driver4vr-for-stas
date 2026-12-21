# Driver4VR

> **Решение по Kinect capture (2026-12-21): Depth-first, с ограничением USB.** Depth (метрические кадры) — обязательная основа runtime. Дополнительный IR-поток допустим только как опция после измерений USB bandwidth/stability и подтверждения пользы; по умолчанию выключен. RGB пока не использовать. Kinect v1 допускает Depth вместе с одним видеопотоком (RGB или IR), но RGB и IR одновременно не запускать. Не заменять Depth на IR-only. Развивать C++20 `DepthTrackingPipeline`; при проверке дополнительных потоков фиксировать FPS, dropped frames, frame age/latency и USB errors. Геометрия Depth и temporal tracking должны обеспечивать базовый трекинг головы и обеих кистей; ONNX — необязательный refiner ROI.
 — текущий план C++20

Последнее обновление: 20 декабря 2026 года.

## Цель проекта

Нативный Linux/C++20 runtime для Kinect for Xbox 360 (Kinect v1). Первоочередная задача — устойчиво получать 3D-координаты головы и обеих кистей, сохранять LEFT/RIGHT identity во времени и корректно переживать краткие пропуски Depth.

**Сейчас не реализуем** полный skeleton, BodySolver, IK или реконструкцию всего тела. Сначала должны пройти проверку реальные голова и две кисти.

Python-прототип, его тесты, training scripts и старые веса находятся в [legacy/](legacy/README.md). Они не входят в C++ runtime.

## Архитектура

```text
Kinect v1 / libfreenect
  -> DepthFrame (uint16 millimetres + monotonic timestamp)
  -> calibrated 3D point samples
  -> RANSAC floor + plausible vertical room planes
  -> floor / wall filtering
  -> depth-adaptive metric clustering
  -> person component selection by physical dimensions and geometry
       -> head profile (cap / neck / shoulders), then safe fallback
       -> up to two unordered hand proposals
  -> calibrated camera-space XYZ
  -> temporal filtering / bounded prediction
  -> explicit H1/H2 LEFT/RIGHT association
  -> head + left hand + right hand
```

The existing geometry detector remains responsible for fast full-frame person/head/hand proposals. The CPU-only [OnlyKinect](https://github.com/Adixqa/OnlyKinect) segmentation and 3D skeleton estimator supplies the upper-body torso/neck/shoulder/elbow/wrist/palm chain. OnlyKinect is integrated as a vendored MIT subset; its USB backend, GUI and CUDA code are not used.

**Mini neural network training pipeline is implemented:** compact spatial depth-only ROI model, manual-landmark dataset builder, masked training/validation, checkpointing and ONNX export. It refines existing proposals and does not replace full-frame geometry. It is not trained and is not connected to the C++ runtime; head rotation is supervised from optional manually labelled head_pose.csv. See [cpp-engine/NEURAL_MODEL.md](cpp-engine/NEURAL_MODEL.md).

## Реализовано

### Capture и replay
- [x] C++20 core, CMake, GCC/Clang, CTest.
- [x] Kinect v1 DEPTH_MM capture through vendored libfreenect on Linux.
- [x] OpenCV live viewer with capture/render diagnostics.
- [x] 16-bit PGM snapshots and continuous recording with sensor/monotonic timestamps.
- [x] Per-session factory intrinsics saved and restored on replay.
- [x] Deterministic PGM sequence loader and offline sequence inspector.

### Upper-body skeleton

- [x] Vendor the CPU-only OnlyKinect `HumanoidDetector` and `SkeletonEstimator` source subset, pinned to upstream commit `e93796bc266ad668b907632aa0740106f5613ed2`, with the MIT license.
- [x] Feed the existing Kinect v1 depth frames and camera intrinsics into OnlyKinect without adding a second device backend, CUDA dependency or GUI.
- [x] Export per-joint 3D positions, confidence, tracking state and estimator timing into the Driver4VR tracking contract.
- [x] Draw the torso/neck and left/right shoulder–elbow–wrist–palm chains in the offline recording viewer.
- [x] Add per-frame upper-body joints and observed/inferred counts to the CSV report.
- [ ] Validate upper-body skeleton output against manually labelled real Kinect recordings, especially raised arms and self-occlusion.
- [ ] Compare OnlyKinect and geometry-only outputs across all recorded frames; tune CPU fit limits against latency without degrading joint coverage.

### Geometry и detection
- [x] Sparse 3D back-projection for Kinect-size frames.
- [x] Cached RANSAC floor plane and up to two plausible vertical room planes.
- [x] Wall removal guarded by physical extent and occupancy checks.
- [x] Depth-adaptive 3D clustering, full-resolution component expansion and physical width/height/depth metrics.
- [x] Person selection by physical geometry and size scoring rather than largest 2D blob alone.
- [x] Re-attachment of nearby, depth-compatible components.
- [x] 3D head vertical profile: cap / neck narrowing / shoulder widening.
- [x] Safe 2D head fallback with explicit diagnostics when profile geometry is not usable.
- [x] Up to two unordered hand proposals, including candidates from raised-arm regions.
- [x] Synthetic full-size Kinect scene test for floor/wall filtering and person geometry.

### Temporal tracking
- [x] Camera-space XYZ in metres from depth and session intrinsics.
- [x] Timestamp-aware One Euro filters, bounded prediction, confidence decay and outlier rejection.
- [x] Explicit observed / predicted / lost states.
- [x] H1/H2 calibration and 3D LEFT/RIGHT association with ambiguity reporting.
- [x] Integrated DepthTrackingPipeline and live viewer overlay.

## Проверка на реальной записи

Запись: [recordings/kinect-1797746161537/](recordings/kinect-1797746161537/), 732 Depth-кадра 640×480.

Результат C++ sequence inspector из GitHub Actions run [50596737511](https://github.com/zont-sys/driver4vr-for-stas/actions/runs/50596737511), commit `b7c5e6e`:

| Метрика | Найдено | Доля |
| --- | ---: | ---: |
| Кадры с выбранным человеком | 725 / 732 | 99,04% |
| Кадры с head proposal | 725 / 732 | 99,04% |
| Кадры с двумя hand candidates | 725 / 732 | 99,04% |
| Кадры с использованным 3D head profile | 535 / 732 | 73,09% |

Человек не был выбран в `depth_000424.pgm`, `depth_000425.pgm`, `depth_000443.pgm`, `depth_000444.pgm`, `depth_000446.pgm`, `depth_000447.pgm`, `depth_000448.pgm`. В этих же кадрах отсутствует head proposal. Их нужно изучить отдельно, а не исключать из метрик.

Контрольные размеченные кадры:
- `depth_000001.pgm`: 479 × 1362 × 211 мм;
- `depth_000366.pgm`: 524 × 1506 × 442 мм;
- `depth_000732.pgm`: 633 × 1364 × 256 мм.

Это положительные примеры с широкими допустимыми диапазонами физических габаритов, а не точная анатомическая разметка. Показатель двух кандидатов означает наличие двух геометрических proposals, не подтверждает, что точки совпали с центрами ладоней. LEFT/RIGHT correctness, координатная ошибка и устойчивость при crossing пока не имеют ground-truth оценки.

Дополнительная проверка конечных semantic tracks из C++ report artifact (GitHub Actions, commit 29636cf8):
- Голова: observed 712/732, predicted 20/732, lost 0/732.
- Левая кисть: observed 702/732, predicted 26/732, lost 4/732.
- Правая кисть: observed 687/732, predicted 41/732, lost 4/732.
- Во всех семи кадрах без geometry person selection OnlyKinect всё равно вернул валидный upper-body skeleton; обе кисти были observed с confidence примерно 0.82–0.87. Значит, эти семь кадров — пропуски geometry proposals, а не полная потеря семантических кистей.
- Четыре кадра с lost для обеих кистей: первые три кадра без валидного OnlyKinect skeleton и depth_000566.pgm, где геометрические proposals есть, но скелетные hand points потеряны. Этот последний кадр требует отдельного анализа fallback/identity.

### Измеренная стоимость стадий на GitHub Actions runner

| Стадия | Mean, ms | p50, ms | p95, ms | p99, ms |
| --- | ---: | ---: | ---: | ---: |
| Depth anchor detector | 5.07 | 4.53 | 8.98 | 10.16 |
| OnlyKinect input conversion | 0.039 | 0.035 | 0.050 | 0.061 |
| OnlyKinect full-frame detector | 2.30 | 1.97 | 3.70 | 4.53 |
| OnlyKinect skeleton estimator | 5.91 | 2.76 | 15.67 | 16.98 |
| Complete OnlyKinect adapter | 8.25 | 5.46 | 18.27 | 19.63 |
| Complete tracking pipeline | 13.32 | 10.99 | 23.42 | 26.38 |

Это CI-runner baseline, а не измерение на целевом i5 пользователя. Он показывает, что второй full-frame detector имеет измеримую стоимость около 2.3 ms mean, а estimator — заметный разброс latency; оптимизировать их следует только после профилирования на целевом устройстве и проверки качества.

## Offline GUI и отчёт по каждому кадру

- [x] Добавлен C++ OpenCV recording viewer, работающий без подключённого Kinect и без инициализации libfreenect.
- [x] Просмотр записи с паузой, покадровым шагом, restart и управлением скоростью.
- [x] Overlay выбранного человека (bounding box), головы и неупорядоченных hand proposals H1/H2.
- [x] Передача bounding box, body area, физических размеров и head-profile diagnostics из detector в GUI/report pipeline.
- [x] Полный CSV-отчёт по каждому кадру и Markdown summary через клавишу E.
- [x] Headless export тем же C++ executable через --export-report-only.
- [x] CI собирает offline viewer и экспортирует полный per-frame C++ отчёт как artifact.

GUI показывает текущие detector proposals. H1/H2 не являются анатомическими LEFT/RIGHT без явной калибровки; наличие двух proposals не является доказательством точной локализации ладоней. Следующий шаг — просмотр проблемных кадров и добавление размеченных 2D/3D точек головы/кистей.

## Автоматическая проверка записей

`tools/verify_person_recordings.py`:
- ищет все директории с `recording.csv` внутри `recordings/`;
- читает локальный `person_presence.csv` для каждой записи;
- проверяет положительные и, если добавлены, отрицательные кадры;
- сверяет 3D габариты положительных кадров с разметкой;
- требует общую долю `body=yes` не ниже 95% по всей последовательности;
- сохраняет исходный per-frame report и сводку.

GitHub Actions:
- GCC и Clang: configure, build и CTest;
- Clang: воспроизведение каждой размеченной записи и person-presence verification;
- diagnostics прикладываются как artifact `kinect-recording-reports`.

Разметка и её формат: [recordings/README.md](recordings/README.md). Текущий `person_presence.csv` размечает три положительных кадра. Новые записи должны получить собственную разметку до того, как станут проверяемыми.

## Следующие задачи — по приоритету

### P0 — качество обнаружения человека
- [ ] Разобрать семь кадров с потерей человека: проверить исходный Depth, floor/wall planes, размеры компонент и причину отказа.
- [ ] Добавить больше положительных кадров в разных частях записи, включая смену позы и крайние положения рук.
- [ ] Добавить настоящие отрицательные кадры, если в новых записях человек отсутствует, и проверять false positives.
- [ ] Проверить, не выбирается ли фон вместо человека в сложных сценах с мебелью, стенами, другими объектами и несколькими людьми.
- [ ] Оценить generalization на второй независимой записи, а не только на одной сессии.

### P1 — компактная нейросеть

- [x] Implement the compact depth-only spatial ROI model with 21 landmark heatmaps, depth offsets and visibility logits.
- [x] Add a dataset builder for real recording PGM frames + manual `landmarks.csv`, with proposal jitter and session/temporal splits.
- [x] Add masked training, validation, early stopping, checkpoints and ONNX export/verification.
- [ ] Add optional C++ ONNX Runtime inference with CPU fallback and batched ROI processing.
- [ ] Run one batched ROI pass for head + both hands; fuse only high-confidence predictions with the geometry/OnlyKinect estimates.
- [ ] Keep the model opt-in until held-out real Kinect metrics beat the geometry/OnlyKinect baseline; report p50/p95 latency and memory.

### P0 — голова и кисти
- [x] Добавить offline GUI-разметчик центра головы и 21 точки каждой кисти: visible/occluded, 2D pixel, локальная глубина и camera-space XYZ; автосохранение в `landmarks.csv`.
- [ ] Разметить реальные кадры с разными позами, расстояниями, перекрытиями и поднятыми руками; проверить согласованность анатомических LEFT/RIGHT.
- [ ] Сравнить detector geometry-only с ручной ground truth по голове и кистям, включая 2D/3D ошибки, пропуски и ложные срабатывания.
- [ ] Измерить позиционную ошибку, пропуски и false positives отдельно для головы, левой и правой кистей.
- [ ] Проверить руки вниз, руки над головой, согнутые локти, кисти возле лица/торса, перекрытия и выход из кадра.
- [ ] Улучшить поиск ладони/запястья с учётом forearm/wrist geometry. Нынешние silhouette candidates не считать полноценным hand-pose detector.
- [ ] Сопоставлять hand proposals во времени и проверять калиброванные LEFT/RIGHT ID на crossing и long occlusion.

### P1 — 3D-калибровка и temporal tracking
- [ ] Сверить camera-space XYZ с физическими контрольными точками на нескольких дистанциях и позициях кадра.
- [ ] Документировать оси, origin и sign conventions; проверить преобразования Viewer → pipeline → output.
- [ ] Измерить stationary jitter, motion lag, dropped frames, reacquisition time и ID ambiguity.
- [ ] Сравнить One Euro с Kalman association/prediction только по записанным измерениям.

### P1 — производительность
- [ ] Добавить независимые таймеры preprocessing, plane fitting, clustering, person selection, head/hand proposals, temporal filtering и viewer rendering.
- [ ] Измерить CPU utilization и p50/p95 frame time на целевом i5 и GTX 1650 Mobile.
- [ ] При необходимости уменьшить стоимость RANSAC/3D clustering, не ухудшая качество на контрольных записях.
- [ ] Оставить GPU свободной в idle; не загружать модель заранее. Один GPU model stage за раз, только если его выигрыш доказан.

### P2 — после успешного head + hands milestone
- [ ] Head yaw/pitch/roll через опциональную компактную depth-only ONNX-модель; confidence ориентации отдельно от position confidence.
- [ ] A2J или другая 3D hand-pose модель как refiner уже найденного hand ROI, не как full-frame detector.
- [ ] Жесты на геометрических признаках кисти; классификатор только при необходимости.
- [ ] Стабильный C++ JSON/UDP output и VR/SteamVR bridge.
- [ ] Полный body reconstruction и IK — только после приёмки головы и обеих кистей.
- [ ] Windows Kinect SDK v1 backend после стабилизации Linux backend.

## Производительность и зависимости

- C++20 — единственный поддерживаемый runtime.
- Core и geometric tracking работают на CPU; обязательной зависимости от CUDA, Python, PyTorch, Eigen, PCL или Open3D нет.
- OpenCV используется Viewer и capture visualization; геометрическая логика ядра не должна зависеть от GUI.
- Цели 1–3 ms preprocessing и 2–5 ms geometric detection/frame — ориентиры оптимизации, **не измеренные результаты**.
- Benchmark должен измерять этапы отдельно. Один screenshot FPS или общий Viewer render time не является detector benchmark.

## Источники

Сравнение алгоритмов и внешние зависимости: [REFERENCES.md](REFERENCES.md). Происхождение заимствованного кода, версии upstream, лицензии и открытые вопросы: [CODE_PROVENANCE.md](CODE_PROVENANCE.md). Подробности runtime и команд: [cpp-engine/README.md](cpp-engine/README.md).

## Дополнительный аудит отказоустойчивости (2026-12-20)

Исправлены опасные fallback-переходы между Depth и OnlyKinect:
- При валидных Depth bounds OnlyKinect теперь обязан иметь пересекающийся bbox выбранного человека даже если обнаружен всего один tracked person.
- Если Depth bounds отсутствуют, несколько кандидатов OnlyKinect не разрешаются произвольным выбором первого.
- Удалён fallback на единственный skeleton, когда его person ID не совпадает с выбранным ID. Отсутствие совпадения теперь означает отсутствие скелета на этом кадре, а не подмену человека.
- Анатомические стороны признаются валидными только при валидных shoulder/elbow points, а не только по enum-состоянию.
- Флаг hand identity ambiguity снимается только если обе результирующие кисти действительно валидны и не потеряны.

Оставшиеся проверки:
- [ ] Добавить unit-тесты выбора person ID для одного/нескольких людей, нулевого IoU, отсутствующих bounds и несовпадающего skeleton ID.
- [ ] Добавить regression-тест на skeleton с валидными плечами/локтями, но потерянной кистью: ambiguity не должна исчезать.
- [ ] Проверить переключение выбранного Depth-компонента между двумя людьми на последовательности; сейчас выбор компонента основан на геометрическом score, а не на отдельном persistent person ID.


## Временная непрерывность выбора человека (2026-12-21)

- [x] Хранить только bbox видимого union-компонента между кадрами; не копировать массивы пикселей и не добавлять второй capture path.
- [x] При следующем кадре оценивать IoU и расстояние между центрами bbox; непрерывность даёт только мягкий бонус `+0.18 × continuity`, не запрещая выбор более сильного текущего компонента.
- [x] Хранить bbox полного видимого union, а не только seed-компонента, чтобы учитывать отсоединённые руки.
- [x] Очищать устаревшую подсказку после 3 кадров без выбранного компонента; при наличии единственного нового кандидата не блокировать его жёстким grace period.
- [x] Добавить синтетические regression-тесты: прежний объект сохраняет приоритет при близких геометрических оценках; когда остаётся только новый компонент, он снова выбирается.
- [x] Повторить replay существующей записи на мягкой версии: person selection **725/732** (ровно baseline), валидный OnlyKinect upper-body skeleton **729/732** против baseline 725/732, observed head **732/732**.
- [x] GCC и Clang CI: все C++ targets собраны, unit tests прошли; Clang replay, human-detection verification и label validation завершились успешно.
- [ ] Проверить поведение на записи с реальным движением, частичными перекрытиями и несколькими людьми; синтетический тест и одиночная запись не доказывают multi-person identity.

Реализация: [commit с soft preference](https://github.com/zont-sys/driver4vr-for-stas/commit/7384ca69f66e49477dbbd17fb8fdf39ee452f4b06ddd7b5a82fa0ea0e61b1566), [регрессионные тесты](https://github.com/zont-sys/driver4vr-for-stas/commit/a9ff50a1cb83f978d73bb3b7426937985065f160a315ffaabe424521d65b49f4), [GCC/Clang CI + replay](https://github.com/zont-sys/driver4vr-for-stas/actions/runs/50670220268).

Две более жёсткие настройки были отклонены по replay: grace 10 кадров дал 709/732, grace 3 кадра с hard-reject — 721/732 против baseline 725/732. Они удерживали устаревшие фрагменты силуэта и ухудшали соответствие OnlyKinect. Принята только soft-preference версия: она восстановила baseline person selection и дала +4 валидных скелета на той же записи. Средний pipeline time в CI составил 8.17 ms против baseline 7.70 ms; это разные CI-запуски, не замер целевого ноутбука, поэтому вывод о регрессии производительности делать нельзя.

Это пространственная непрерывность выбора компонента, а не полноценный multi-person tracker и не постоянный ID человека. Она уменьшает скачки между удалёнными компонентами, но не решает пересечения людей или длительные перекрытия.

## Повторная проверка RANSAC и replay (2026-12-21, commit d7d5e332)

- [x] Регрессионный synthetic test: более доминантная близкая плоская помеха отклоняется как стена, после чего RANSAC продолжает поиск и находит реальную стену помещения.
- [x] GCC build + CTest: PASS (GitHub Actions run [50702350982](https://github.com/zont-sys/driver4vr-for-stas/actions/runs/50702350982)).
- [x] Clang build + CTest: PASS.
- [x] Clang replay: human-detection verification и label validation завершились успешно; диагностический artifact создан.
- [ ] Archive annotation audit отдельно остаётся красным: в удалённой записи нет `landmarks.csv`. Это отдельная проверка наличия sidecar-разметки, а не ошибка C++ CI.

### Повторные показатели записи (732 кадра)

| Метрика | Значение |
| --- | ---: |
| Person detections | 725 / 732 (99,04%) |
| Head available / observed | 732 / 732 |
| Два hand proposals | 725 / 732 (99,04%) |
| Valid OnlyKinect upper-body skeleton | 729 / 732 (99,59%) |
| Depth anchor detector mean / p50 / p95 / p99 | 3,02 / 2,79 / 4,89 / 5,69 ms |
| OnlyKinect input conversion mean / p50 / p95 / p99 | 0,020 / 0,018 / 0,025 / 0,032 ms |
| OnlyKinect detector mean / p50 / p95 / p99 | 1,52 / 1,32 / 2,47 / 2,85 ms |
| OnlyKinect estimator mean / p50 / p95 / p99 | 3,25 / 1,48 / 8,63 / 9,51 ms |
| Complete OnlyKinect adapter mean / p50 / p95 / p99 | 4,79 / 3,23 / 10,35 / 11,25 ms |
| Complete pipeline mean / p50 / p95 / p99 | 7,81 / 6,62 / 13,47 / 15,15 ms |

Это offline replay на GitHub Actions runner, а не измерение на целевом ноутбуке. Эти цифры нельзя напрямую сравнивать с более ранним CI baseline 13,32 ms: runner и условия разных запусков не гарантированно идентичны. Не делать вывод о приросте производительности до повторного замера на одном и том же устройстве/runner. Основной хвост latency сейчас виден в OnlyKinect estimator (p95 8,63 ms); следующий аудит должен выяснить, какие ветви/позы вызывают его разброс, не меняя лимиты подгонки без проверки качества.

### Разбор разброса OnlyKinect estimator

- В per-frame CSV p50 estimator равен 1,48 ms, p95 — 8,63 ms; высокие кадры не объясняются простым периодом framesSinceFullFit < 12 (средние по остаткам frame_number % 12 близки).
- В исходном vendored estimator стоимость зависит от fastPath, bodyTurning, здоровья четырёх limb tracks, числа точек и числа стартовых поз fitLimb; при полном поиске выполняются дополнительные starts и повторные SearchLimb/LimbCost.
- Экспорт подробной диагностики реализован через существующие upstream `SetTrace()` / `TakeTrace()`: CMake option `DRIVER4VR_ENABLE_ONLYKINECT_TRACE` выключен по умолчанию, а `--onlykinect-trace` записывает `onlykinect-trace.jsonl` только при offline replay. Обычная сборка и live runtime не создают trace JSON. При первой trace-сборке CI обнаружил отсутствующий в vendored subset `TraceSettings.inc`; добавлен точный upstream-файл из pinned OnlyKinect revision и зафиксирован в `CODE_PROVENANCE.md`.
- В trace доступны fastPath, framesSinceFullFit, bodyTurning, здоровье четырёх limb tracks, количество назначенных/выбранных точек, стартовые позы и cost до/после поиска, финальные cost terms и recovery counts. Следующий шаг — связать эти признаки с p95/p99 кадрами и качеством конкретных суставов.
- Базовый trace CI run `50769088183` (732 кадра): estimator mean/p50/p95/p99 = 5.48/2.70/14.12/15.19 ms; полный pipeline mean/p95 = 11.60/20.56 ms. Fast path: 509 кадров, 2.57 ms mean / 2.94 ms p95, 4 fit calls и 4 старта. Full path: 220 кадров, 12.30 ms mean / 15.05 ms p95, 8 fit calls и в среднем 40.57 стартов.
- Full path в 171/220 кадрах совпадал с хотя бы одним unhealthy limb, в 22 — с body turning, в 32 — с `framesSinceFullFit >= 12` (категории пересекаются). Чаще всего unhealthy были обе руки; пороги качества не ослаблять без размеченных сравнений.
- Trace показал точную избыточность: `run.d1/d2` присваиваются из `spec.d1Pred/d2Pred` непосредственно перед `fitLimb`, поэтому starts `current` и `predicted` имели одинаковую позу и одинаковый шаг. На 732 кадрах было 880 таких дублей (4 конечности × 220 full-fit кадров); `predicted` не выбирался ни разу. Удалён только дублирующий `SearchLimb` запуск; остальные стартовые гипотезы оставлены.
- Первая trace-сборка CI run `50769941343` прошла GCC/Clang build, CTest, replay и trace-валидатор, но сравнение обнаружило ABI-ошибку: `ONLYKINECT_TRACE` менял размер `SkeletonEstimator::Skeleton` в upstream library, а adapter не видел этот макрос. Поле `upstream_skeleton_count` было повреждено; результаты этой сборки не принимать как финальную проверку.
- Исправление: CMake применяет `ONLYKINECT_TRACE` и к `driver4vr_onlykinect_skeleton`, и к `driver4vr_core`; CI теперь дополнительно сверяет `upstream_skeleton_count` с `upstream_person_id`. Новая проверка после ABI-фикса ожидается.
- Предыдущие timing-цифры trace-enabled сборки (5.48→5.12 ms estimator mean и 11.60→11.07 ms pipeline mean) считать предварительными: подробная trace-инструментация сама добавляет CPU/память и не отражает обычный runtime. Нужен повторный replay после ABI-фикса; отдельно не путать CI-тайминги с целевым i5.
- Следующий безопасный шаг после корректного replay — анализировать причины unhealthy arm tracks и дорогих full-fit кадров; не снижать пороги качества и не удалять остальные стартовые гипотезы без размеченного сравнения поз.
- Не оптимизировать остальные borrowed OnlyKinect fitting loops без такой корреляции и повторной проверки поз/покрытия joints.
- В собственном adapter устранена одна лишняя per-frame копия std::vector<Skeleton>: ссылка на результат GetSkeletons() используется до следующего estimator.Update(). Изменение алгоритм не меняет; для commit `470fe71c` GCC/Clang build, tests и Clang replay завершились успешно.
- Post-ABI CI run `50770962898` (commit `a313b2ae`) завершился успешно: GCC и Clang build, CTest, Clang replay, trace JSONL validation, person-detection и annotation checks прошли. Текущие `kinect_depth_viewer.cpp` и `CMakeLists.txt` на main имеют те же blob SHA, что и в этом проверенном commit.
- Исправленный artifact содержит 732 frame reports и 732 trace records. Для всех кадров `upstream_skeleton_count` равен 0 или 1 и согласован с `upstream_person_id`; 729 кадров дали skeleton, 3 — нет. В trace найдено 10 082 fit starts и 0 дублирующихся поз.
- В исправленном trace: fast path — 509 кадров, full path — 220. Средние времена на CI runner: depth-anchor detector 4.95 ms, OnlyKinect detector 2.30 ms, estimator 6.18 ms, полный adapter 8.52 ms, pipeline 13.47 ms. Estimator p50/p95/p99 = 3.25/15.41/16.81 ms; pipeline p50/p95/p99 = 11.32/23.13/26.30 ms.
- Эти значения относятся к trace-enabled offline replay на GitHub Actions runner. Их нельзя использовать как target-device benchmark или напрямую сравнивать с предыдущими trace-запусками; подробная трассировка добавляет overhead. Запись не содержит размеченного ground truth, поэтому replay подтверждает целостность trace, стабильность состояния и latency, но не точность суставов.
- Следующий безопасный шаг — коррелировать unhealthy arm tracks и дорогие full-fit кадры с размеченными позами; не снижать quality thresholds и не удалять остальные fitting starts без оценки точности.
- Не оптимизировать остальные borrowed OnlyKinect fitting loops без такой корреляции и повторной проверки поз/покрытия joints.

### Аудит захвата Kinect и временного трекинга (2026-12-21)

- В `KinectDepthViewer` уже есть защита частичной инициализации: constructor ловит исключение из `initialize()`, вызывает `close()` и повторно выбрасывает ошибку. При текущей реализации это закрывает уже созданные libfreenect context/device, поэтому отдельную утечку из неуспешного constructor не подтверждаю.
- `close()` останавливает Depth stream только после успешного старта, закрывает device и затем context. Ошибки stop/close игнорируются при noexcept teardown; это допустимо для cleanup, но не даёт диагностировать отказ освобождения.
- Подтверждён недостаток диагностики: сообщение при `freenect_open_device()` безусловно советует проверить permissions и закрыть другие приложения. Оно не различает access denied и сбой USB/control initialization вроде наблюдаемого `send_cmd: Bad len`. Исправить формулировку/этап ошибки, не угадывая причину USB-сбоя.
- В CI нет физического Kinect, поэтому успешная сборка и offline replay не проверяют USB controller, udev, питание сенсора и фактический старт Depth stream. Аппаратная проверка остаётся отдельным обязательным этапом; текущая ошибка возникает до DepthTrackingPipeline.
- Проверены формулы C++ unprojection: runtime использует Kinect optical coordinate convention (+X right, +Y down, +Z forward); regression test явно проверяет знак Y. В просмотренных C++ путях Depth detector и OnlyKinect используются согласованные формулы — координатного sign mismatch не найдено.
- Временной фильтр ограничивает prediction horizon, скорость и reacquisition step, снижает confidence при пропуске и отвергает немонотонные timestamps. C++ tests покрывают outlier rejection, prediction/loss, reacquisition и duplicate timestamps.
- HandIdentityTracker проверяет монотонность времени, ограничивает association gate, сохраняет ambiguous состояние при неразрешимом пересечении и требует recalibration после потери обеих track identities. Текущие C++ regression cases покрывают crossing, ambiguity, loss и recalibration; подтверждённого дефекта в этих путях пока нет.
- Синтетический pipeline test проверяет связку detector + OnlyKinect adapter + head/hands fusion. Прямых hardware lifecycle tests нет; Graphify test links для viewer неполны, поэтому наличие/отсутствие теста проверялось по исходному `core_tests.cpp`, а не только по графу.
- Scene model/cache invalidation и component association проверены; далее продолжить анализ RANSAC plane fitting и hand/head proposal quality. Capture error reporting остаётся отдельной задачей после аппаратной проверки USB.
- Первоначальный аудит выявил три кандидата для scene model: cache key не учитывал intrinsics, sparse-depth fallback не увеличивал `frames_since_update`, а RANSAC не refit-ил плоскость по всем inliers. Первые два воспроизведены/закрыты отдельными regression tests; отсутствие RANSAC refit пока остаётся кандидатом на улучшение точности, а не доказанным дефектом.

- Подтверждена семантика Kinect v1 clock: libfreenect передаёт сырой 32-bit счётчик PrimeSense 60 MHz, а не миллисекунды; это также явно подтверждает сохранённый legacy `KinectDeviceClock` и OpenNI PS1080 source. Переименованы C++ metadata/API/report fields в `sensor_timestamp_ticks`; старый CSV header `sensor_timestamp_ms` продолжает читаться как raw ticks. В live/offline UI теперь отображаются ticks, а не ложные ms.
- Timestamp regression tests используют реальный шаг около 2 002 155 ticks на кадр и проверяют legacy CSV header, максимальное значение около uint32 wrap и продолжение после wrap. `arrival_monotonic_ns` остаётся временной базой C++ tracking; raw device ticks не используются как monotonic host time.
- Удалено неиспользуемое `DepthTrackingConfig::upper_body_temporal`: в проекте не было ни одного потребителя, а OnlyKinect уже выполняет per-joint temporal estimation. Второй фильтр поверх него создал бы риск double smoothing.
- CI run `50772327642` прошёл GCC/Clang build, CTest, offline recording report, OnlyKinect trace validation и person-detection checks. Run `50772426052` на commit с timestamp fix и удалением dead config также прошёл GCC/Clang build, CTest и Clang replay/trace/detection checks. Финальный run `50773021033` для scene-cache + sparse-depth fixes прошёл GCC/Clang build, CTest, Clang replay, trace validation и person-detection checks.
- Graphify index на момент этого прохода был на commit `36a4406`, то есть отставал от изменённого main; для изменённых файлов использовался прямой source fetch. После обновления индекса повторить graph impact/test-link analysis.
- Исправление scene cache: `DepthSceneModel` хранит `fx/fy/cx/cy`; изменение intrinsics сверх 1e-3 запускает повторную оценку плоскостей при прежнем разрешении. Full-resolution 640×480 synthetic test проверяет первичную оценку, cache reuse и invalidation после изменения `fy`. GCC и Clang сборки/CTest и Clang replay в run `50773021033` прошли.
- Исправлен sparse-depth counter: fallback кадры увеличивают `frames_since_update` с насыщением на пороге 9; regression test подтверждает, что после 9 sparse кадров следующий dense frame обновляет room planes. GCC/Clang CTest в run `50773021033` прошёл.
- Артефакт финального replay run `50773021033`: 732 кадра, 725/732 person detections, 729/732 валидных upper-body skeletons, 725/732 кадров с двумя hand proposals; `upstream_skeleton_count` и `upstream_person_id` согласованы на всех кадрах. CSV содержит `sensor_timestamp_ticks`; trace — 732 записи. Результаты не ухудшились относительно предыдущего replay.
- Следующий участок аудита: RANSAC plane fit на шумной наклонной поверхности — оценить residual/normal stability и пользу refit по inliers; проверить смену сцены/положение камеры. PCL имеет отдельный `optimizeModelCoefficients` с least-squares/SVD refit, но это только алгоритмический ориентир, не код для копирования. Не менять пороги до воспроизводимого теста.
