> **Архивная заметка:** эти рекомендации относятся к прежнему Python-прототипу. Текущие C++ зависимости и алгоритмы описаны в [корневом REFERENCES.md](../../REFERENCES.md). Не используй Python API и пакеты ниже как требования для C++ runtime.

# Использованные внешние рекомендации

Ссылки из запроса использованы как описание подходов, а не как обязательные
зависимости и не как код, скопированный в проект.

## OpenKinect/libfreenect

Используем подтверждённый Python API `freenect`:

- `init`, `num_devices`, `open_device`, `shutdown` — жизненный цикл устройства;
- `set_video_mode(..., RESOLUTION_MEDIUM, VIDEO_IR_8BIT)` — сырой 8-bit IR;
- `set_depth_mode(..., RESOLUTION_MEDIUM, DEPTH_MM)` — сырая метрическая глубина;
- `set_video_callback`/`set_depth_callback`, `start_video`/`start_depth`,
  `process_events`, `stop_video`/`stop_depth`, `close_device` — callback-потоки.
- Callback timestamp libfreenect — 32-битный счётчик 60 MHz; значения unwrap-
  ятся с учётом переполнения и переводятся в монотонные секунды.

`VIDEO_RGB` и `DEPTH_REGISTERED` в трекинге не используются. IR и depth
остаются в своих исходных координатных сетках; для 3D применяется калибровка
depth-камеры, а не регистрация в RGB.

## clovistessier/kinect-hand-tracker-osc

Из README и исходного `ofApp.cpp` взят алгоритм для стационарной камеры:
порог near/far по глубине, поиск отдельных связных blob-областей, фильтрация
по площади, получение центра в координатах кадра, перевод depth в 3D и
сопоставление найденных областей с предыдущим кадром. В Python-версии
используется scanline/union-find разметка 8-связных компонент; openFrameworks,
OSC и OpenCV не добавляются. Существующий JSON/UDP bridge сохраняется.
Исходный пример отслеживает только кисти и сам по себе не определяет
ориентацию головы.

## jonasfehr/HandTracker_KinectV1

Из README взят принцип palm/hand tracking по depth contour и перевод результата
в real-world координаты. Его openFrameworks addons и Mac-проект не являются
зависимостями этого приложения.

## kronihias/head-pose-estimation

Указанный URL README сейчас возвращает 404, поэтому из него не копируются
функции или структуры. Оценка головы будет реализована геометрически по depth
карте и явно помечена как detector, а не как готовый skeleton SDK.

## ETH Zürich AvatarPoser / EgoPoser

Берём только контракт sparse-input: head + left/right hand, временное окно и
устойчивость к пропущенным hand observations. В частности, `prepare_data.py` и
модели `AvatarPoser`/`EgoPoser` не подключаются к runtime: они требуют PyTorch,
SMPL/AMASS и обученных весов. Наш `HandVisibilityTracker` реализует лёгкое
 детерминированное поведение из запроса — per-hand visibility, 250 ms
 экстраполяция в body-local frame, neutral rest pose и 120 ms reacquisition blend.

## GPU backend

Detector optionally uses CuPy arrays for depth masks/ROI operations when CUDA is
available. This is an optional runtime dependency only; the default core/tests
remain CPU-compatible. The installed system has a GTX 1650 and NVIDIA CUDA
driver, but Python CuPy is not currently installed, so GPU execution still
requires the user to install the distro package and verify measured FPS.
