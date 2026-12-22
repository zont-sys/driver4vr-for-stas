# Driver4VR — Kinect v1 head and hand tracking

**Основной runtime проекта — C++20.** Целевая камера — Kinect for Xbox 360 (Kinect v1), основной рабочий backend — Linux/CachyOS. Старое Python-приложение, его модели, эксперименты и тесты сохранены в [legacy/](legacy/README.md) как архив и не требуются для сборки или запуска C++-движка.

Текущая цель — надёжно отслеживать **голову, обе кисти и кости верхней части тела**: позвоночный столб, шею, плечи, локти и запястья. Полная реконструкция ног и IK пока не входят в задачу.

## Архитектура

```text
Kinect v1 / libfreenect
        |
        v
DepthFrame (uint16, миллиметры) + factory intrinsics + timestamps
        |
        v
3D back-projection / scene geometry
        |-- RANSAC floor plane
        |-- up to two plausible vertical room planes
        |-- floor / wall filtering
        v
depth-adaptive 3D clustering
        |
        v
person component selection by physical geometry + soft temporal bbox preference (not a full multi-person identity tracker)
        |-- head profile: cap -> neck -> shoulders
        |-- safe 2D head fallback
        |-- up to two unordered hand proposals
        v
calibrated XYZ -> temporal filtering / prediction
        |
        v
head + unordered hands -> explicit H1/H2 LEFT/RIGHT calibration
        |
        v
observed / predicted / lost + confidence
```

- **Поиск человека:** для кадров Kinect 640×480 строится разреженное облако точек; RANSAC оценивает пол и до двух вертикальных плоскостей помещения. Удаление стен ограничено проверкой физических размеров и заполненности, чтобы не принять человека за плоскость стены.
- **Сегментация:** компоненты группируются по адаптивному расстоянию в 3D. Выбор человека учитывает физические размеры и геометрию, а не только площадь 2D-силуэта.
- **Голова:** профиль по вертикальным полосам ищет верхнюю часть головы, сужение шеи и расширение плеч. Если профиль неубедителен или геометрия пола недоступна, используется резервная оценка по верхней части маски.
- **Кисти:** текущий detector выдаёт до двух неупорядоченных геометрических предложений из границ маски человека. Это ещё не полноценная оценка ладони, запястья или суставов пальцев.
- **Анатомические стороны:** LEFT/RIGHT назначаются отдельным этапом явной калибровки и 3D-временной ассоциации. Порядок кандидатов и половина изображения не используются как идентификатор.
- **Временная устойчивость:** One Euro сглаживает координаты; краткое предсказание ограничено по времени, confidence уменьшается, выбросы отбрасываются, состояние переходит между observed / predicted / lost.
- **Верхний скелет:** CPU-only `HumanoidDetector` и `SkeletonEstimator` из [OnlyKinect](https://github.com/Adixqa/OnlyKinect) выполняют body segmentation, fitting 3D torso/limbs и bone-length projection. В Viewer выводятся позвоночник/шея, плечи, локти, запястья и ладони. Суставы `observed` и `inferred` отображаются разными маркерами; оценённые точки не считаются измеренной ground truth.
- **OnlyKinect license:** vendored subset закреплён за upstream commit `e93796bc266ad668b907632aa0740106f5613ed2`; исходная MIT-лицензия сохранена в `third_party/onlykinect/LICENSE`. USB backend, GUI и CUDA OnlyKinect не собираются — используются наши существующие Kinect frames. Происхождение и проверка файлов, включая libfreenect, описаны в [CODE_PROVENANCE.md](CODE_PROVENANCE.md).
- **Мини-нейросеть:** в `training/compact_refiner/` реализованы компактная spatial CNN, сборка датасета из ручного `landmarks.csv`, обучение с validation/test и экспорт ONNX. Она уточняет уже найденные геометрией ROI головы/кистей и пока не подключена к C++ runtime. Центр головы, 21 точка кисти и, при наличии ручного head_pose.csv, yaw/pitch/roll обучаются по разметке. Инструкции: [training/compact_refiner/README.md](training/compact_refiner/README.md). Старые synthetic-only веса не используются.

## Реальная запись Kinect

В репозитории есть запись [recordings/kinect-1797746161537/](recordings/kinect-1797746161537/) и её архив. Она содержит 732 кадра Depth размером 640×480, заводские intrinsics Kinect и `recording.csv` с временными метками.

Результат нативного C++ replay в GitHub Actions от 20 декабря 2026 года (коммит `b7c5e6e`, run [50596737511](https://github.com/zont-sys/driver4vr-for-stas/actions/runs/50596737511)):

| Проверка | Результат |
| --- | ---: |
| Обработано кадров | 732 / 732 |
| Найден человек (`body=yes`) | 725 / 732 — 99,04% |
| Есть предложение головы | 725 / 732 — 99,04% |
| Возвращено два кандидата кистей | 725 / 732 — 99,04% |
| Использован 3D-профиль головы | 535 / 732 — 73,09% |

Человек и голова потеряны в семи кадрах: `depth_000424.pgm`, `depth_000425.pgm`, `depth_000443.pgm`, `depth_000444.pgm`, `depth_000446.pgm`, `depth_000447.pgm`, `depth_000448.pgm`. Их причины требуют отдельного анализа.

Три вручную размеченных контрольных кадра проходят проверку широких диапазонов физических размеров:

| Кадр | Ширина × высота × глубина |
| --- | ---: |
| `depth_000001.pgm` | 479 × 1362 × 211 мм |
| `depth_000366.pgm` | 524 × 1506 × 442 мм |
| `depth_000732.pgm` | 633 × 1364 × 256 мм |

Это **проверка наличия выбранного 3D-компонента и разумных габаритов**, а не ground-truth оценка точности головы/кистей. Два hand candidates не означают, что обе кисти правильно локализованы во всех позах, а стабильность LEFT/RIGHT должна валидироваться отдельно. Профиль головы применяется не на каждом кадре; fallback намеренно сохраняется.

## Сборка на CachyOS / Arch Linux

Зависимости:

```sh
sudo pacman -S --needed clang lld cmake ninja pkgconf libusb opencv
```

Сборка Clang:

```sh
CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-engine-clang \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"

cmake --build build/cpp-engine-clang -j"$(nproc)"
ctest --test-dir build/cpp-engine-clang --output-on-failure
```

GCC используй в отдельном каталоге:

```sh
CC=gcc CXX=g++ cmake -S cpp-engine -B build/cpp-engine-gcc \
  -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-engine-gcc -j"$(nproc)"
ctest --test-dir build/cpp-engine-gcc --output-on-failure
```

## Kinect Viewer

Установи udev-правила и переподключи камеру:

```sh
sudo install -Dm644 third_party/libfreenect/platform/linux/udev/51-kinect.rules \
  /etc/udev/rules.d/51-kinect.rules
sudo udevadm control --reload-rules
sudo udevadm trigger
```

Закрой программы, которые уже используют Kinect, и запусти:

```sh
./build/cpp-engine-clang/driver4vr_kinect_viewer
```

| Клавиша | Действие |
| --- | --- |
| R | Начать / остановить непрерывную запись |
| S | Сохранить один Depth-кадр |
| C | Начать калибровку ID кистей |
| 1 / 2 | Указать, какой кандидат является анатомической LEFT-кистью |
| Q / Esc | Выход |

Во время калибровки обе кисти должны быть видимы и разнесены. При неоднозначности движок не должен угадывать анатомическую сторону.

## Запись и offline-проверка

Viewer сохраняет сессию в `recordings/kinect-<session-id>/`:
- `depth_000001.pgm` — исходная 16-битная глубина в миллиметрах;
- `camera_intrinsics.txt` — intrinsics depth-камеры Kinect;
- `recording.csv` — имя файла, индекс кадра, timestamp сенсора и монотонный timestamp прихода.

Инспекция всех кадров:

```sh
./build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
  recordings/kinect-<session-id> > tracking-report.txt
```

Автоматическая проверка наличия человека на всех записях, имеющих `recording.csv`:

```sh
python3 tools/verify_person_recordings.py \
  --inspector build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
  --recordings recordings \
  --reports build/kinect-recording-reports \
  --min-body-detection-ratio 0.95
```

Для каждой записи нужен `person_presence.csv` с контрольными кадрами. Формат и правила разметки описаны в [recordings/README.md](recordings/README.md). При ошибке валидатор возвращает ненулевой exit code. GitHub Actions запускает его на Clang после unit-тестов и прикладывает подробный per-frame отчёт как artifact.

## GUI-проверка записи без Kinect

Записанные Depth-кадры можно открыть в отдельном OpenCV GUI. Физически подключённая камера не нужна: программа читает PGM-файлы и camera_intrinsics.txt из выбранной сессии, затем повторно прогоняет каждый кадр через тот же C++ DepthTrackingPipeline.

Чтобы собрать только офлайн-просмотрщик (без libfreenect и USB-зависимостей):

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-recording-viewer \
      -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DDRIVER4VR_BUILD_KINECT_VIEWER=OFF \
      -DDRIVER4VR_BUILD_RECORDING_VIEWER=ON
    cmake --build build/cpp-recording-viewer --target driver4vr_recording_viewer -j"$(nproc)"

Запуск:

    ./build/cpp-recording-viewer/driver4vr_recording_viewer \
      recordings/kinect-1797746161537

Управление в окне:
- SPACE — пауза / воспроизведение;
- N — следующий кадр;
- R — перезапустить запись;
- + / - — изменить скорость;
- O — показать / скрыть overlay;
- D — показать / скрыть сырые кандидаты кистей, когда известны стороны;
- F — переключить полноэкранный режим;
- E — обработать всю запись и сохранить полный отчёт;
- Q / Esc — выход.

Экспериментальный параметр `--robust-depth` доступен в live- и офлайн-просмотрщике, а также при экспорте отчёта. Он заменяет только выброс в опорной точке 3D-сегментации, если четыре соседние точки согласны, и не меняет сырые кадры. По умолчанию выключен; остальные настройки остаются прежними.

Окно можно растягивать мышью или разворачивать средствами оконного менеджера.
Сохраняется пропорция изображения Depth. В полноэкранный режим и обратно — клавиша F.

GUI показывает рамку человека, голову (HEAD) и состояние кистей. `L/R OBS` означает наблюдение, `L/R PRED` — прогноз; потерянная кисть не рисуется. Если стороны не определены или спорны, остаются нейтральные `RAW H1/H2` без подписей левой и правой кистей.

Клавиша **A** включает ручную разметку центра головы и 21 точки каждой кисти. Метки сохраняются сразу в `recordings/<session-id>/landmarks.csv`. Для кистей доступны метки видимых и перекрытых суставов, pixel/depth и рассчитанные 3D-координаты. Все клавиши и формат CSV описаны в [recordings/README.md](recordings/README.md).

Клавиша **A** включает ручную разметку центра головы и 21 точки каждой кисти. Метки сохраняются сразу в `recordings/<session-id>/landmarks.csv`. Для кистей доступны метки видимых и перекрытых суставов, pixel/depth и рассчитанные 3D-координаты. Все клавиши и формат CSV описаны в [recordings/README.md](recordings/README.md).

### Отчёт по всем кадрам

Нажми E в GUI. По умолчанию файлы появятся в:

    recording-reports/kinect-1797746161537/frame-report.csv
    recording-reports/kinect-1797746161537/summary.md

CSV содержит результат каждого кадра: person_found, область человека, границы bbox, плоскости сцены, физические размеры, состояние головы, head profile и координаты/confidence до двух hand proposals.

Полный отчёт можно экспортировать и без открытия окна:

    ./build/cpp-recording-viewer/driver4vr_recording_viewer \
      --export-report-only recordings/kinect-1797746161537 \
      --report-dir build/kinect-cpp-report

Это удобно для пакетного анализа и повторяемых проверок. Отдельная проверка person-presence в CI по-прежнему проверяет размеченные кадры и порог обнаружения 95%; GUI-отчёт содержит диагностические измерения и сам по себе не является ground-truth оценкой кистей.

## Структура репозитория

```text
cpp-engine/                 Поддерживаемый C++20 runtime
recordings/                 Реальные записи Depth и разметка проверочных кадров
tools/                      Инструменты валидации записей
third_party/libfreenect/    Vendored OpenKinect capture backend
legacy/                     Архив Python-прототипа, моделей и старых экспериментов
PLAN.md                     Актуальный C++ roadmap и статус проверки
REFERENCES.md               Внешние алгоритмы и библиотеки
```

Состояние реализации и следующие задачи: [PLAN.md](PLAN.md). Источники алгоритмов: [REFERENCES.md](REFERENCES.md).
