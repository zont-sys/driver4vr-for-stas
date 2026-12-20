# Driver4VR — план продолжения работы (handoff для нового чата)

> **Решение по Kinect v1 (2026-12-21): Depth-first, USB-aware capture.** Depth — обязательный основной поток для метрического трекинга. IR разрешён как дополнительный поток только после отдельного теста пропускной способности USB и доказанной пользы для головы/кистей; по умолчанию IR выключен. RGB пока не использовать. У Kinect v1 Depth может работать вместе с одним видеопотоком (RGB или IR), но RGB и IR одновременно не включать. Не создавать IR-only runtime и не пытаться подменять им Depth. Развивать C++20 `DepthTrackingPipeline`; любые дополнительные потоки должны включаться явно и проходить замеры FPS, dropped frames, frame age/latency и USB errors на целевом контроллере. Геометрия Depth остаётся рабочей базой, ONNX — необязательный ROI-refiner.


Дата: 2026-12-21  
Репозиторий: https://github.com/zont-sys/driver4vr-for-stas  
Ветка: `main`  
Зафиксированное состояние дерева при подготовке этого плана: `4da4999a5c8bd6ec09bd92d19b405304daf6301006446d8dea884cfeb2f65211`

Этот файл предназначен для передачи контекста в новый чат. Сначала прочитать его и актуальные файлы репозитория, затем продолжать работу без повторного сбора уже известных требований.

## 1. Цель проекта и неизменяемые требования

Создать надёжный Driver4VR на базе Kinect v1 (Xbox 360), который отслеживает:
- голову, включая её положение и yaw/pitch/roll;
- левую и правую кисти;
- кости верхней части тела: шею, позвоночник, плечи, локти, запястья и кисти.

Остальную часть тела в дальнейшем можно восстанавливать математикой/IK. Приоритет сейчас — качественный трекинг головы и обеих рук, а не полная реконструкция тела.

Архитектурные ограничения:
- основной поддерживаемый runtime — **C++20**;
- Python оставить для подготовки датасетов, экспериментов, обучения и экспорта ONNX;
- сначала геометрия глубины и временное сопровождение, нейросеть — компактный дополнительный refiner, а не замена детектора;
- CPU-first. Не занимать VRAM в простое; GPU использовать только по необходимости для обучения/инференса;
- целевая видеокарта пользователя — NVIDIA GTX 1650 Mobile, около 4 ГБ VRAM. Для обучения начинать с batch size 2;
- пользователь предпочитает изменения непосредственно в `main`, без отдельной ветки и PR;
- не создавать фиктивные метки, не обучать модель на псевдоразметке и не добавлять случайные/необученные веса как готовую модель;
- не заявлять, что обучение, CI или визуальная проверка выполнены, пока это не подтверждено результатом.

## 2. Текущая структура репозитория

Основные каталоги:
- `cpp-engine/` — поддерживаемый C++20 runtime, обработка глубины, трекинг, просмотрщик записей и C++ тесты.
- `training/compact_refiner/` — компактная нейросеть и Python pipeline обучения.
- `recordings/` — тестовые Kinect-записи и разметка; текущая запись: `kinect-1797746161537`.
- `third_party/onlykinect/` — CPU-часть OnlyKinect, адаптер в C++.
- `third_party/libfreenect/` — Kinect backend.
- `tools/` — проверка разметки и диагностические инструменты.
- `legacy/` — старое Python-приложение, модели и тесты; архив, не основной runtime.
- `.github/workflows/cpp-engine.yml` — CI сборки C++ и проверок.

Ключевые C++ файлы:
- `cpp-engine/src/depth_frame.cpp` — представление depth frame.
- `cpp-engine/src/camera_calibration.cpp` — параметры камеры.
- `cpp-engine/src/depth_processing.cpp` — обработка глубины и геометрия.
- `cpp-engine/src/depth_anchor_detector.cpp` — обнаружение кандидатов.
- `cpp-engine/src/hand_identity_tracker.cpp` — идентификация левой/правой руки.
- `cpp-engine/src/temporal_filter.cpp` — временная фильтрация и прогноз.
- `cpp-engine/src/depth_tracking_pipeline.cpp` — связка pipeline.
- `cpp-engine/src/onlykinect_skeleton_adapter.cpp` — адаптация верхнего скелета.
- `cpp-engine/src/recording_viewer.cpp` — просмотрщик, аннотация и отчёты.
- `cpp-engine/tests/core_tests.cpp` — основные C++ тесты.

Текущая архитектура в общих чертах:
Kinect/libfreenect → DepthFrame → калибровка и 3D back-projection → геометрическая фильтрация/кластеризация → кандидаты головы и рук → temporal tracking → идентификация LEFT/RIGHT → OnlyKinect skeleton adapter.
Не считать SteamVR runtime/output полностью завершённым: сначала довести качество трекинга и интерфейсы данных.

## 3. Нейросеть и существующий pipeline

Файлы:
- `training/compact_refiner/model.py`
- `training/compact_refiner/build_dataset.py`
- `training/compact_refiner/train.py`
- `training/compact_refiner/export_onnx.py`
- `training/compact_refiner/run_training.py`
- `training/compact_refiner/README.md`
- `training/compact_refiner/PUBLIC_DATASETS.md`
- `cpp-engine/NEURAL_MODEL.md`

Модель принимает ROI 128×128 с 4 каналами и выдаёт 21 heatmap, 21 depth offset, 21 visibility logit и 6D rotation для головы. Она должна уточнять геометрические предложения трекера, а не искать руки по всему кадру.

Текущий pipeline `run_training.py` строит датасет из собственных Kinect recordings, запускает обучение и опционально экспортирует ONNX. Он **не скачивает NYU/BIWI**. Полноценная интеграция ONNX-инференса в C++ runtime ещё не завершена. Не утверждать, что модель уже обучена: обученного актуального checkpoint для этого pipeline пока нет.

Для собственных записей ожидаются:
- 16-bit PGM depth в миллиметрах;
- `camera_intrinsics.txt`;
- `landmarks.csv` с `head_center` и точками кистей;
- необязательный `head_pose.csv` с yaw/pitch/roll.

## 4. Самая срочная задача: разобраться с разметкой

Ранее запускали:
```bash
python3 tools/validate_landmark_annotations.py recordings/kinect-1797746161537
```

Вывод валидатора:
- Rows: 1
- Frames with at least one label: 1
- Frames with head_center: 0
- Frames with all 21 left-hand points: 0
- Frames with all 21 right-hand points: 0
- Visible labels: 1
- Occluded labels: 0

После этого `build_dataset.py` сообщал, что нет пригодных samples и нужны видимые `head_center` и достаточное число видимых точек кистей.

**Пользователь утверждал, что разметка сделана правильно. Не обвинять пользователя и не просить механически повторить разметку. Сначала проверить код и реальные файлы.**

Порядок расследования:
1. Получить актуальное содержимое `recordings/kinect-1797746161537/landmarks.csv`, `recording.csv` и соответствующих частей `recording_viewer.cpp`.
2. Проследить полный путь: выбор активного landmark → обработка клика → сохранение CSV → загрузка CSV → валидация → чтение в `build_dataset.py`.
3. Сверить заголовок и формат CSV, кодировку/разделитель, frame_number/filename, visibility, названия landmark, координаты и поведение append/overwrite.
4. Проверить, не теряет ли viewer разметку при переключении кадров/режимов и не сохраняет ли только одну строку.
5. Проверить, корректно ли validator и builder интерпретируют существующий формат. Исправить найденную ошибку в коде, добавить регрессионный тест.
6. Повторно запустить валидатор и builder на имеющихся данных. Честно сообщить фактическое число меток и ROI.

В viewer функция `active_landmark_name()` ранее выглядела так: голова → `head_center`; кисть → `<side>_<joint>`. Но проверить актуальный код на текущем HEAD, не полагаться только на это описание.

## 5. NYU Hand Pose v2 — следующий большой этап

Документация уже есть: `training/compact_refiner/PUBLIC_DATASETS.md`.
NYU v2: около 92 ГБ исходного архива, 72 757 train и 8 252 test RGB-D кадра, 36 hand landmarks. В архиве три Kinect-вида. Для первого этапа брать только frontal camera 1 и реальные depth frames `depth_1_*.png`. Глубина упакована в G/B каналы:
`depth_mm = (G << 8) | B`.
Не декодировать как обычный grayscale.

**Конвертера NYU пока нет.** Не пытаться запускать существующий `run_training.py` напрямую на NYU.

План реализации:
1. Изучить реальную структуру архива, `joint_names`, форматы annotation и официальные условия использования.
2. Создать `training/compact_refiner/nyu_to_driver4vr.py`.
3. Поддержать выборочную загрузку/обработку только camera 1 и depth; не скачивать ненужные RGB/прочие камеры, если источник позволяет получить нужные файлы отдельно.
4. Декодировать packed depth PNG по G/B точно, добавить тесты на известные значения.
5. Сопоставить 36 суставов NYU с нашим wrist + 4×5 finger layout (21 точка) только по фактическому `joint_names`; не угадывать индексы. Зафиксировать и протестировать mapping.
6. Преобразовать UVD/XYZ, глубину и camera intrinsics в единый формат проекта. Проверить координатные оси и единицы.
7. Сохранить оригинальное разделение train/test, не допускать утечки между кадрами/субъектами и ROI-аугментациями.
8. Добавить проверки качества и отчёт: число исходных кадров, пропуски, диапазоны depth, валидные joints, распределение split.
9. Сохранять производный набор как компактный архив/NPZ artifact, не коммитить исходные данные или большой dataset в Git.

Ориентир для первого поднабора — 5 000 кадров для smoke test, затем 15–20 тысяч, при необходимости 30–40 тысяч. Это целевые объёмы, не подтверждённые размеры архива. Сначала измерить фактический объём выбранных depth frames и производного набора.

## 6. BIWI Kinect Head Pose

Документация также есть в `PUBLIC_DATASETS.md`; около 15 тысяч depth frames, 20 субъектов, 3D head position и rotation. Условия использования ограничивают коммерческое использование — перепроверить актуальную лицензию до загрузки/производных публикаций.

Конвертер пока отсутствует. План:
- загрузить только необходимые depth frames и аннотации;
- проектировать 3D head center в пиксели с правильными intrinsics;
- преобразовать rotation matrix в соглашение проекта `R = Rz(roll) @ Ry(yaw) @ Rx(pitch)`, camera +X right, +Y down, +Z forward;
- проверить фронтальные и повёрнутые примеры;
- разделять train/validation/test по субъектам, исключить утечку.

## 7. GitHub Actions

Существующий workflow: `.github/workflows/cpp-engine.yml`.
Он имеет `workflow_dispatch` и выполняет GCC/Clang C++ builds, CTest, Python syntax check, отчёт по Kinect recordings и проверку аннотаций. Это не workflow загрузки/подготовки NYU.

Предыдущий ответ ошибочно говорил, что ручного запуска нет. Исправление: `workflow_dispatch` уже объявлен в YAML, значит запуск поддержан GitHub Actions UI. Не путать наличие dispatch в YAML с фактом уже выполненного запуска.

Нужно добавить отдельный workflow, например `.github/workflows/nyu-dataset.yml`, после появления рабочего конвертера:
- ручной `workflow_dispatch` с параметрами subset size, camera=1, output format;
- проверить доступность исходного хранилища и условия лицензии;
- не скачивать весь 92 GB архив без необходимости;
- сначала вычислить/скачать только необходимые файлы;
- использовать runner с достаточным свободным диском; стандартный runner может оказаться недостаточным для полного архива;
- запускать конвертер и его тесты;
- публиковать компактный результат и отчёт как GitHub Actions Artifact;
- не коммитить dataset в репозиторий.
Не заявлять, что workflow уже существует или запускался, пока это не сделано и не подтверждено.

## 8. Рекомендуемая очередность задач

**Этап A — исправность данных**
1. Проверить CSV и viewer save/load.
2. Исправить баги и добавить тесты.
3. Проверить builder на реальной записи и получить честную статистику samples/splits.

**Этап B — NYU**
4. Исследовать архив и mapping суставов.
5. Реализовать NYU converter + тесты.
6. Проверить на маленькой выборке.
7. Добавить NYU GitHub Actions workflow и получить Artifact.

**Этап C — BIWI**
8. Реализовать head-pose converter и проверки осей/rotation.
9. Сохранить subject-wise splits.

**Этап D — обучение и runtime**
10. Объединить датасеты без утечки и с source-specific evaluation.
11. Запустить обучение; batch size 2 для GTX 1650 Mobile 4 GB как старт.
12. Проверить метрики на held-out собственных Kinect v1 записях.
13. Только после успешной проверки интегрировать ONNX Runtime в C++ как опциональный refiner.
14. Замерить latency/CPU/RAM/VRAM и убедиться, что idle VRAM не занята.

## 9. Рабочие правила для нового чата

- Перед изменениями получить актуальный HEAD и прочитать относящиеся к задаче исходники.
- Работать прямо в `main`, если GitHub-инструменты позволяют.
- Не делать крупную реализацию вслепую: сначала трассировка данных и тестируемый минимальный шаг.
- Не переписывать C++ runtime на Python. C++20 остаётся основным runtime.
- Не переносить содержимое `legacy/` обратно в основной runtime без отдельного обоснования.
- Не менять формат данных без миграции/обратной совместимости и тестов.
- Не путать геометрические оценки OnlyKinect с ground truth.
- После каждого этапа: тесты, commit SHA, ссылки на изменённые файлы и фактический статус CI.
- Если инструмент не может выполнить операцию, прямо сказать об этом; не изображать выполненную работу.

## 10. Ссылки

- Репозиторий: https://github.com/zont-sys/driver4vr-for-stas
- C++ engine: https://github.com/zont-sys/driver4vr-for-stas/tree/main/cpp-engine
- Compact refiner: https://github.com/zont-sys/driver4vr-for-stas/tree/main/training/compact_refiner
- Public datasets notes: https://github.com/zont-sys/driver4vr-for-stas/blob/main/training/compact_refiner/PUBLIC_DATASETS.md
- CI workflow: https://github.com/zont-sys/driver4vr-for-stas/blob/main/.github/workflows/cpp-engine.yml
- NYU official page: https://jonathantompson.github.io/NYU_Hand_Pose_Dataset.htm
- BIWI dataset card: https://huggingface.co/datasets/ETHZurich/biwi_kinect_head_pose

## 8. Новые результаты проверки (2026-12-21)

### Архив и разметка
- В GitHub действительно существует `recordings/kinect-1797746161537.zip` (40,285,334 bytes), помимо распакованной папки записи. Это подтверждено GitHub Contents API.
- Добавлен диагностический скрипт `tools/inspect_kinect_archive.py`: ищет единственный `landmarks.csv` в архиве, считает строки/кадры/типы меток, извлекает CSV и соседние PGM во временный каталог и запускает существующий валидатор. Он не меняет исходный архив.
- Добавлен workflow `.github/workflows/kinect-archive-audit.yml`. Первый запуск завершился ошибкой на checkout: runner не смог получить SHA, созданный GitHub connector (`fatal: couldn't find remote ref <sha>`). Это инфраструктурная ошибка checkout, а не результат проверки разметки. Не считать аудит выполненным. Workflow обновлён с явным `ref: main`; проверить следующий запуск после синхронизации ветки.
- Сам скрипт пока не дал фактического числа меток, потому что шаг checkout не выполнился. Не делать вывод, что CSV отсутствует или неверен.

### Найденная архитектурная стоимость
- `DepthTrackingPipeline::process()` запускает собственный `DepthAnchorDetector::detect()`, затем `OnlyKinectSkeletonAdapter::update()`.
- Внутри адаптера каждый кадр дополнительно конвертируется из `uint16_t` в float и проходит через отдельный `HumanoidDetector::Update()`, который снова обрабатывает весь depth frame, после чего запускается `SkeletonEstimator::Update()`.
- Таким образом, в текущем кадре работают два независимых full-frame detector/segmentation пути. Это вероятная значимая стоимость CPU и памяти, но пока не измеренная на целевом устройстве.
- `OnlyKinectSkeletonAdapter::average_ms` получает значение из `SkeletonEstimator::GetAverageFrameMs()`; это не end-to-end время адаптера, поскольку конвертация кадра и `HumanoidDetector::Update()` выполняются до вызова estimator. Поэтому этот показатель нельзя считать полной задержкой скелетного пути.
- Следующий инженерный шаг: добавить раздельные таймеры для geometry detector, float conversion, upstream HumanoidDetector, SkeletonEstimator и полного pipeline; измерить на записи; только затем решать, какой из двух detector-путей объединять/оптимизировать. Не удалять один detector без теста качества head/hand/body на записях.

### Интернет-исследование
- OnlyKinect уже vendored и лицензирован MIT; его скелетный estimator использует 3D геометрию, temporal joint state, confidence, bone constraints и адаптивный quality budget.
- LightBuzz Kinect Finger Tracking (Apache-2.0, C# / Kinect v2) — полезный reference для ROI от известного hand/body anchor, контуров и fingertip geometry; не переносить напрямую в C++ runtime.
- xqs Kinect self-occlusion extraction предлагает arm segmentation по разнице глубины + Guo-Hall thinning + elbow anchor. Root tree не содержит LICENSE; не копировать код до прояснения лицензии. Проверять идею на наших данных, не переносить опубликованные метрики.
- Kinect2StreamsRecorder показывает полезную схему синхронизации depth/body/joint streams и timestamped recordings; это reference для офлайн-формата, но он ориентирован на Kinect v2/Windows.
- CUDA Execution Provider docs предупреждают, что `cuda_mem_limit` ограничивает только arena, а общий GPU memory usage может быть выше. Для GTX 1650 4 GB нужен реальный memory profiling.

## 9. Опциональное управление играми жестами рук

Пользователь подтвердил функцию: Driver4VR сможет преобразовывать жесты рук в игровые действия, но функция **выключена по умолчанию**.

Требования:
- Отдельный модуль GestureInput, не обязательный для базового head/hand tracking.
- Когда выключен: не запускать классификатор жестов, не создавать игровые bindings и не выполнять инъекцию/эмуляцию ввода; обычный трекинг работает как прежде.
- Включение только явным действием пользователя в настройках; заметный индикатор активного управления и быстрый выключатель.
- Начальный набор жестов: открытая ладонь, кулак, thumbs-up, V-sign; жесты должны быть настраиваемыми, не зашивать их как игровые команды.
- Пользовательские bindings: жест + рука + опционально удержание/переход состояния → клавиша/кнопка/действие. Профили по играм.
- Антидребезг: временная стабилизация, hysteresis, cooldown, neutral/release state; не повторять одноразовое действие каждый кадр.
- Обрабатывать confidence/visibility и потерю руки: при низкой уверенности не отправлять новые команды; при отключении функции немедленно отпускать все виртуально удерживаемые кнопки.
- Распознавание жестов должно работать поверх уже полученных hand landmarks/ROI, не запускать второй full-frame detector.
- Сначала CPU/geometric baseline на 21 hand landmarks; ML-классификатор — только если геометрии недостаточно, с lazy-load и без постоянного занятия VRAM.
- Отдельно протестировать левую/правую руку, зеркальность, окклюзии, дрожание, быстрые переходы и потерю tracking.
- Не обещать совместимость со всеми играми до выбора и реализации конкретного output backend (например, виртуальный gamepad/keyboard); проверить платформу и права доступа до реализации.
- Не перехватывать ввод и не отправлять команды в игру, пока пользователь явно не включил функцию.

Порядок реализации:
1. Найти текущие настройки/config, слой output/input и границы платформ; не придумывать API до чтения кода.
2. Добавить сериализуемые настройки с default=false и тестом миграции старого config.
3. Реализовать pure C++ gesture state machine на landmark/confidence input без OS-зависимостей.
4. Добавить unit tests на debounce/hysteresis/cooldown/lost-hand/disable-release.
5. Добавить UI toggle и профили только после определения существующего UI framework.
6. Выбрать безопасный input backend и сделать интеграционный тест с явным opt-in.
7. Измерить CPU overhead при enabled/disabled; при disabled overhead должен быть практически нулевым.

### Исследование жестов (2026-12-21)
- Google MediaPipe Gesture Recognizer документирует 21 landmark на руку, handedness и confidence score для категорий; стандартные классы включают Closed_Fist, Open_Palm, Pointing_Up, Thumb_Up и Victory. Документация: https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer
- Полный опубликованный bundle около 8.37 MB включает palm detector + landmark model + gesture classifier; для Driver4VR не следует подключать весь bundle автоматически, потому что это дублировало бы поиск/трекинг рук. Исследовать возможность использовать только компактный классификатор поверх наших 21 landmarks, если его формат и лицензия подходят.
- Классификатор должен выдавать Unknown/None при неуверенном/неизвестном жесте; нельзя преобразовывать слабый score в игровое действие. Model card: https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/model_card_hand_gesture_classification_with_faireness_2022.pdf
- ViGEmBus/ViGEmClient — известный путь виртуального геймпада для Windows, но upstream проект retired/archived с 2023 года: https://github.com/nefarius/ViGEmBus . Не делать его обязательной зависимостью и не считать активно поддерживаемым backend.
- Пока в поддерживаемом cpp-engine нет действующего game-input/output слоя и настроек для него; legacy/kinect_vr/output/udp.py относится к архивному Python runtime и не является готовым игровым backend. Поэтому реализацию bindings/output начинать только после выбора целевой ОС и проверки доступных backend API/лицензий.

### Результат GitHub archive audit (2026-12-21)
- Проверка ZIP через GitHub Actions теперь успешно проходит checkout SHA-256 репозитория; причина предыдущих checkout failures была несовпадение Git object format (client SHA-1 / server SHA-256). В workflow добавлена настройка init.defaultObjectFormat=sha256 до checkout.
- Затем сам аудит прочитал архив: 734 файла, `landmarks.csv` внутри архива нет. Рекурсивное дерево GitHub также не содержит ни одного tracked `landmarks.csv` — ни внутри ZIP, ни рядом в `recordings/`.
- Это доказывает только отсутствие разметки в удалённом репозитории/архиве. Это НЕ доказывает, что локальная разметка пользователя неверна или отсутствует на его компьютере. Прежний локальный вывод валидатора с одной строкой мог относиться к локальному файлу, который не был отправлен в GitHub.
- Для обучения удалённый runner пока не имеет labels и не может построить supervised dataset из этой записи. Не запускать обучение на псевдометках. Следующий практический шаг — понять, почему локальная разметка не попала в репозиторий, без просьбы повторно размечать кадры.

### Диагностика производительности — реализация в C++ (2026-12-21)
- В `OnlyKinectSkeletonAdapter` добавлен `OnlyKinectTimingBreakdown`: input conversion, `HumanoidDetector::Update`, `SkeletonEstimator::Update`, total adapter time.
- В `DepthTrackingFrame` добавлены stage timings для собственного `DepthAnchorDetector` и OnlyKinect, плюс полный `pipeline_total_ms`.
- C++ recording viewer теперь пишет эти значения в `frame-report.csv` и сводку `summary.md`; прежнее `onlykinect_average_frame_ms` сохранено как legacy rolling-average диагностический показатель, отдельно от нового фактического per-frame времени estimator.
- Добавлены unit assertions на конечность и неотрицательность таймингов, а также на то, что pipeline total включает anchor detector.
- Код отправлен в main. GitHub Actions C++ build/test для текущих изменений: run https://github.com/zont-sys/driver4vr-for-stas/actions/runs/50665496247 . На момент записи ожидает выполнения; не считать тесты пройденными, пока run не завершится успешно.
- Следующий шаг после CI: проверить GCC и Clang, затем прогнать recording report на полном наборе кадров и сравнить stage timings. Только после этого оптимизировать или объединять два full-frame пути.


## 10. Последующие исправления после проверки handoff (2026-12-21)

### Landmark sidecar и archive audit
- В актуальном main проверено: в recordings/kinect-1797746161537/ есть 732 PGM, recording.csv, camera_intrinsics.txt и person_presence.csv, но нет tracked landmarks.csv. В ZIP также нет landmarks.csv.
- Это подтверждает отсутствие меток в удалённом репозитории, но не говорит ничего о правильности локального файла пользователя.
- Найдена ошибка инструмента аудита: tools/inspect_kinect_archive.py проверял только ZIP и игнорировал отдельный recordings/<session>/landmarks.csv, хотя .gitignore и recordings/README.md специально разрешают хранить такой sidecar отдельно. Из-за этого корректно опубликованный sidecar всё равно приводил бы к падению archive audit.
- Исправлено: сначала проверяется sidecar в распакованной папке записи, затем — CSV внутри ZIP для обратной совместимости.
- Добавлены тесты tools/tests/test_inspect_kinect_archive.py: sidecar без CSV в ZIP, CSV внутри ZIP и отсутствие labels.
- recordings/README.md дополнен командами публикации только landmarks.csv; исходный ZIP перепаковывать не требуется.
- Последний HEAD на момент записи: 6931f29e8dddb5b3de973315b3157627cdcaa1164c31e626ab188a1ebd5f3611.
- CI для 29636cf8 и 6931f29e запущен/ожидает выполнения; проверить GCC, Clang, Python unit tests и archive audit перед следующими изменениями.
- Оставшийся блокер: в GitHub пока нет recordings/kinect-1797746161537/landmarks.csv; supervised training запускать нельзя до появления проверенных реальных меток.


### Уточнение по NYU после проверки официальной страницы (2026-12-21)
- Официальная страница подтверждает: 72,757 train и 8,252 test; train содержит одного человека, test — двух, причём один test subject совпадает с train subject. Поэтому официальный test split не является полностью subject-disjoint.
- Не заявлять cross-subject generalization по общей метрике NYU test. Не пытаться угадать принадлежность test frames к субъектам по порядку файлов: сначала найти надёжные метаданные/последовательности; иначе использовать отдельную запись другого человека для независимой проверки.
- Лицензия на официальной странице — CC BY 4.0; сохранять attribution и citation. Packed depth: верхние 8 бит в G, нижние 8 бит в B.
- Источник: https://jonathantompson.github.io/NYU_Hand_Pose_Dataset.htm . Подробная оговорка добавлена в training/compact_refiner/PUBLIC_DATASETS.md.


### Проверка исправления sidecar audit (2026-12-21)
- C++ engine workflow для commit 29636cf854e2918086acb21f77780a10a77275a08bb40e52902a5db82a19d41d завершился успешно: GCC и Clang configure/build/CTest прошли; Clang также выполнил Python syntax check, recording export и person-presence verification.
- В шаге Python unit tests выполнено 7 тестов, результат OK; это включает 3 новых теста archive audit.
- Archive audit для commit 6931f29e и последующих коммитов падает не из-за checkout или кода: лог показывает, что sidecar и ZIP действительно не содержат landmarks.csv; exit code 2 — ожидаемое состояние до публикации реальной разметки.
- Следующий C++ workflow на commit c2962da0 ещё выполнялся на момент записи; исходный код после успешно проверенного 29636cf8 не менялся, последующие изменения — документация.


### Анализ C++ recording artifact и исправление выбора hand track (2026-12-21)
- Скачан и разобран artifact kinect-recording-reports из успешного C++ CI run 50666821667 (commit 29636cf8). Конечные состояния semantic tracks: head observed 712 / predicted 20 / lost 0; left hand observed 702 / predicted 26 / lost 4; right hand observed 687 / predicted 41 / lost 4.
- Все 7 кадров, где DepthAnchorDetector не выбрал человека, всё равно имеют valid OnlyKinect skeleton и обе semantic hands observed (confidence примерно 0.82–0.87). Поэтому не считать эти 7 кадров потерей головы/кистей: это пропуск геометрических proposals, компенсированный OnlyKinect.
- Найден отдельный edge case depth_000566.pgm: геометрические hand proposals есть, upper skeleton valid, но OnlyKinect left/right hand points потеряны. Старый pipeline безусловно копировал skeleton hand points при anatomical_sides_valid и мог перезаписать валидный geometry fallback состоянием Lost.
- Исправление в C++: добавлен prefer_tracked_point(fallback, preferred), который не позволяет invalid/Lost preferred track затирать валидный fallback; observed имеет приоритет над predicted, далее учитываются timestamp/confidence, mismatched TrackId отклоняется. DepthTrackingPipeline теперь выбирает hand tracks независимо для каждой стороны.
- Добавлены C++ unit tests на Lost skeleton fallback, observed-vs-predicted priority, recovery и запрет cross-hand ID.
- Измеренный CI-runner baseline из того же artifact: depth anchor mean 5.07 ms / p95 8.98; OnlyKinect detector 2.30 / 3.70; estimator 5.91 / 15.67; full pipeline 13.32 / 23.42; p99 pipeline 26.38 ms. Это не замер на целевом i5 пользователя.
- Результаты и оговорки внесены в PLAN.md. Последний HEAD: ed42a10f4106b9158cfa673f0287266758f4750a05d2bea5cbc39e8dd317ee34.
- C++ CI для кода с prefer_tracked_point (commit aa7d9821) ещё выполнялся на момент записи; дождаться GCC/Clang/CTest, не заявлять pass до завершения.


### Решение по следующей записи и слиянию OnlyKinect + Depth (2026-12-21)
- Пользователь готов перезаписать Kinect recording, но сообщит отдельно, когда будет доступен. До этого не просить перезаписывать текущую запись и не блокировать работу ожиданием новой сессии.
- Следующая запись должна быть отдельной новой сессией (не затирать старую), с depth frames, intrinsics, timestamps и ground-truth landmarks для head center и обеих рук; дополнительно полезны короткие сценарии: спокойная стойка, руки опущены/подняты, движение в стороны, сгибание локтей, перекрёст рук, кратковременное перекрытие кистей и поворот корпуса.
- Направление архитектуры: не выбирать OnlyKinect вместо Depth и не запускать два независимых capture/runtime. Использовать один Kinect-v1 Depth stream и общий C++20 pipeline.
- Сильные стороны OnlyKinect, которые нужно сохранить/адаптировать: depth clustering и person segmentation; floor/wall rejection; body-part labels/arm segmentation; 3D torso/limb fitting; анатомическая LEFT/RIGHT continuity; bone-length/kinematic constraints; temporal estimates и adaptive quality. Его RGB/face/color evidence, CUDA и capture/GUI backend не нужны в текущем baseline.
- Сильные стороны Driver4VR Depth: metric depth/intrinsics, explicit body bounds and head/hand proposals, depth-supported 3D anchors, independent temporal hand identity/calibration, lightweight geometry fallback.
- Целевой fusion: единый person identity; сопоставление depth proposals с OnlyKinect segmented person; joint-level fusion по 3D residual, timestamp, visibility/state, confidence и anatomical ID; observed depth point выше inferred kinematic estimate; prediction только ограниченное время; не смешивать LEFT/RIGHT по экранным половинам; не применять двойное сглаживание без измерений.
- Текущий код уже запускает оба CPU пути на одном DepthFrame и использует OnlyKinect anatomical sides; исправлен edge case, где Lost OnlyKinect hand мог затереть валидный geometry fallback (prefer_tracked_point + unit tests). Это первый safety fix, не завершённый joint-level fusion.
- До новой записи продолжать статический анализ upstream OnlyKinect, тесты fusion/ID/loss/recovery, метрики и устранение дублирующих вычислений. Новую запись использовать для количественной проверки точности/latency и настройки, а не для предположений.
