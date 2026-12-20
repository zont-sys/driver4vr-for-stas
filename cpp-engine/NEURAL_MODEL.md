# Compact neural refinement for head and hands

> **Источник данных runtime: Depth-first (решение от 2026-12-21).** Depth frames — обязательная основа модели и C++ `DepthTrackingPipeline`. RGB пока не использовать. Дополнительный IR может исследоваться отдельно только как необязательный сигнал после проверки USB bandwidth/stability; он не заменяет Depth и не должен быть обязательным входом модели. ONNX остаётся необязательным ROI-refiner; без модели геометрический трекинг головы и обеих кистей обязан работать.


Статус: **компактная модель, dataset builder, обучение и ONNX-export реализованы; обучение на твоих ручных метках и C++ runtime integration ещё не выполнены**.

## Назначение

Нейросеть — маленький depth-only ROI refiner. Поиск человека, генерация исходных ROI и временное сопровождение остаются в C++ геометрии и OnlyKinect. Модель получает уже найденную область головы или кисти и уточняет landmark-позиции.

Архивная synthetic-only сеть из legacy/models/neural_depth_pose_v1.* не используется: её результаты на синтетике не подтверждают точность на реальном Kinect.

## Архитектура

В training/compact_refiner/ реализованы:
- shared depthwise-separable encoder;
- spatial decoder до heatmap resolution 32×32 — сеть сохраняет координатную информацию;
- 21 spatial heatmap;
- 21 depth offset;
- 21 visibility logit;
- фиксированный вход 4×128×128, dynamic ROI batch для ONNX.

Входные каналы:
1. (depth_mm - proposal_depth_mm) / 1000, clipped [-1,1];
2. valid-depth mask;
3. Gaussian prior в центре ROI proposal;
4. task plane: 0=head, 0.5=left hand, 1=right hand.

Для головы обучается channel 0 (head_center); остальные 20 каналов маскируются. Для кисти используются 21 точки: wrist, затем 4 сустава каждого пальца. LEFT/RIGHT не угадывается нейросетью: соответствующая сторона закодирована в task plane и сохраняется за существующей системой identity/calibration.

Ориентация головы представлена выходом head_rotation_6d[N,6]. Метки берутся из отдельного head_pose.csv, создаваемого режимом M в Viewer. Конвенция: R = Rz(roll) @ Ry(yaw) @ Rx(pitch), camera axes +X right, +Y down, +Z forward. Если head_pose.csv отсутствует, rotation loss маскируется и угол не обучается.

## Dataset и обучение

build_dataset.py:
- читает локальные 16-bit PGM кадры, intrinsics и ручные landmarks.csv;
- строит ROI и несколько вариантов с jitter исходного proposal;
- преобразует ручные метки в heatmap coordinates и depth offsets;
- использует explicit visibility mask для visible/occluded/unlabelled;
- разделяет независимые recording sessions между train/validation/test; для одной сессии делает временные блоки и оставляет промежутки между ними;
- не использует OnlyKinect output как ground truth.

train.py:
- masked heatmap, coordinate, depth и visibility losses;
- лёгкая depth-noise / missing-depth augmentation;
- AdamW, scheduler, gradient clipping и early stopping;
- сохраняет best.pt, last.pt, metrics.json;
- оценивает held-out test после выбора checkpoint по validation.

Смотри training/compact_refiner/README.md для установки и команд.

Пока в репозитории нет ручного landmarks.csv с достаточным количеством разнообразных меток, обучать реальную сеть не на чем. Не использовать detector outputs как метки вместо человека. Для первых экспериментов нужны хотя бы 100–200 разнообразных вручную размеченных кадров; лучше несколько независимых сессий и сотни разных положений рук.

## ONNX и future C++ runtime

export_onnx.py создаёт ONNX model и JSON metadata sidecar. Выходы:
- joint_heatmaps[N,21,32,32];
- joint_depth[N,21], смещение относительно proposal depth в единицах 250 мм;
- joint_visibility[N,21], logits;
- head_rotation_6d[N,6], optional supervised head orientation.

Heatmap декодируется spatial softmax + expected x/y в координатах ROI. Depth переводится как proposal_depth_mm + joint_depth * 250. C++ inference должен сохранить crop origin/span, proposal depth и intrinsics для перевода в camera-space XYZ.

C++ интеграция остаётся отдельной задачей: ONNX Runtime optional, CPU fallback обязателен, inference batching для головы и обеих рук, confidence gating и geometry fallback. Случайные/необученные веса не загружаются. В idle GPU должна оставаться свободной.

## Критерии приёмки

На held-out реальных Kinect-сессиях сравнить geometry/OnlyKinect baseline и NN-refined:
- head center 2D/3D median и P90;
- hand 21-joint 2D/3D median и P90;
- depth error;
- visibility precision/recall и false positives;
- пропуски и стабильность на поднятых руках/перекрытиях;
- inference p50/p95 и память.

Снижение train loss само по себе не считается успехом. Включать NN в live tracking по умолчанию можно только после выигрыша на независимых реальных данных.
