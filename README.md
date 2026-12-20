# Driver4VR — Kinect 360 tracking engine

**Основной runtime проекта — C++20.** Он рассчитан на Kinect 360 (Kinect v1), Linux/CachyOS и Clang/GCC. Python-приложение, его тесты, обучение и старые веса перенесены в legacy/ и больше не являются частью runtime.

## Архитектура

Используем гибридный подход: классические алгоритмы компьютерного зрения и геометрия Depth выполняют основную работу. Небольшие нейросети будут подключаться как необязательные уточняющие этапы, когда реальные измерения покажут их пользу.

    Kinect 360 / libfreenect
            |
            v
    DepthFrame (миллиметры)
            |
            v
    OpenCV preprocessing + C++ depth geometry
            |
            +----> Head proposal ----> 3D XYZ ----> temporal tracking
            |
            +----> Hand proposals ---> 3D XYZ ----> anatomical ID association
                                          |
                                          v
                               observed / predicted / lost
                                          |
                         +----------------+----------------+
                         |                                 |
                 optional ONNX CNN                 optional A2J
                 head orientation                  cropped hand ROIs

- 3D-геометрия Depth: разреженное облако точек, оценка пола и до двух вертикальных плоскостей комнаты, удаление фона.
- Кластеризация по адаптивному физическому расстоянию в 3D и выбор человека по реальным размерам, а не по площади крупнейшего 2D-компонента.
- Геометрические предложения головы и двух кистей строятся по маске выбранного человека; raised-hand ROI не ограничен только строками ниже головы.
- One Euro уже используется для сглаживания отдельных треков; Kalman будет оцениваться для сопровождения и ассоциации.
- CNN для Yaw / Pitch / Roll головы и A2J для суставов кисти/пальцев — будущие необязательные ONNX-модули.
- Нейросети не заменяют полный поиск объектов: сначала геометрия находит кандидатов и ROI.
- Жесты сначала строятся на геометрических признаках кисти; небольшой классификатор добавляется только при необходимости.
- CUDA не обязательна. CPU — базовый путь; GPU/ONNX CUDA EP включается лишь после измеренного выигрыша.

## Что уже есть в C++

- C++20 core, CMake, CTest, совместимость сборки с Clang/GCC.
- Live Depth Viewer через существующие исходники third_party/libfreenect.
- Захват Depth, отображение, FPS захвата и сохранение 16-битных PGM.
- Непрерывная запись с метками времени в recording.csv.
- Воспроизведение записанных последовательностей и offline-инспектор с диагностикой найденных плоскостей и физических размеров человека.
- Сохранение intrinsics конкретного Kinect-сеанса.
- Первый геометрический detector головы и до двух неупорядоченных кандидатов кистей.
- Пересчёт кандидатов в XYZ в метрах.
- Ручная анатомическая калибровка H1/H2 и ассоциация LEFT/RIGHT по 3D-движению.
- One Euro, ограниченное предсказание, confidence и состояния observed / predicted / lost.
- Интегрированный DepthTrackingPipeline, используемый Viewer и sequence inspector.

Это базовая реализация, а не подтверждение точности на реальном человеке. Пять основных задач ещё нужно измерить на реальных записях Kinect: качество головы, поднятые руки, координаты, пересечения рук и восстановление после потери.

**Перенос ещё не завершён по функциям.** Python-код уже перемещён в legacy/, но JSON/UDP output, конфигурационная UI, ONNX-модели, Windows backend и прежний BodySolver/IK ещё не портированы. Они перечислены в PLAN.md; в runtime не будет зависимости от Python.

## Сборка на CachyOS / Arch Linux

Установить зависимости:

    sudo pacman -S --needed clang lld cmake ninja pkgconf libusb opencv

Сборка через Clang:

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-engine-clang \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang \
      -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"

    cmake --build build/cpp-engine-clang -j"$(nproc)"
    ctest --test-dir build/cpp-engine-clang --output-on-failure

Для GCC используй отдельный каталог сборки:

    CC=gcc CXX=g++ cmake -S cpp-engine -B build/cpp-engine-gcc \
      -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build/cpp-engine-gcc -j"$(nproc)"
    ctest --test-dir build/cpp-engine-gcc --output-on-failure

## Kinect Viewer

Перед запуском установи udev-правила:

    sudo install -Dm644 third_party/libfreenect/platform/linux/udev/51-kinect.rules \
      /etc/udev/rules.d/51-kinect.rules
    sudo udevadm control --reload-rules
    sudo udevadm trigger

Отключи и снова подключи Kinect. Закрой другие программы, использующие камеру, затем запусти:

    ./build/cpp-engine-clang/driver4vr_kinect_viewer

| Клавиша | Действие |
|---|---|
| R | Начать / остановить непрерывную запись |
| S | Сохранить один Depth-кадр |
| C | Начать калибровку ID кистей |
| 1 | Обозначить H1 как анатомическую LEFT |
| 2 | Обозначить H2 как анатомическую LEFT |
| Q / Esc | Выход |

Во время калибровки держи обе кисти видимыми и разнесёнными. Вторая кисть назначается RIGHT. Приложение не определяет анатомическую сторону по половине изображения. При неоднозначности оно не должно угадывать ID.

Запись сохраняется в recordings/kinect-<session-id>/:
- depth_000001.pgm — исходная 16-битная глубина в миллиметрах;
- camera_intrinsics.txt — intrinsics по заводской калибровке Kinect;
- recording.csv — индекс кадра, timestamp Kinect и монотонный timestamp прихода.

## Offline-инспекция

    ./build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
      recordings/kinect-<session-id>

Для повторения последовательности добавь --loop. Инспектор показывает количество найденных плоскостей комнаты, состояние floor geometry, физические размеры выбранного человека, head proposal, неупорядоченные кандидаты рук, confidence и XYZ по каждому кадру. Это основной способ проверить всю запись без подключённого Kinect.

## Структура репозитория

    cpp-engine/                 Основной C++20 runtime
    third_party/libfreenect/    Исходники OpenKinect без изменения upstream-структуры
    scripts/                    Linux helper scripts
    legacy/                     Архив старого Python-приложения, тестов и моделей
    PLAN.md                     Актуальный C++ roadmap
    REFERENCES.md               Библиотеки и исследования для C++ архитектуры

Python-примеры внутри third_party/libfreenect принадлежат upstream-проекту и не используются Driver4VR runtime.
