# CompactDepthRefiner — обучение на реальных Kinect-записях

Это небольшой depth-only ROI refiner для уже найденных геометрией областей головы и кистей. Он не ищет человека по всему кадру и не заменяет OnlyKinect. Модель выдаёт spatial heatmaps 21 точки, смещения глубины и visibility. Для головы используется только канал 0 как head_center.

Checkpoint и ONNX в репозитории не хранятся. Ты обучаешь модель на своих размеченных записях. До появления хороших метрик нейросеть не подключается к live C++ runtime.

## Публичные depth-датасеты

Список NYU Hand Pose и BIWI Kinect Head Pose, лицензии, форматы и требования к корректному импорту: [PUBLIC_DATASETS.md](PUBLIC_DATASETS.md). Сами архивы в репозиторий не добавляются.

## 1. Разметка

Собери разные записи в recordings/<session>/. Для каждой сессии нужны:

- depth_000001.pgm и остальные 16-bit depth кадры в миллиметрах;
- camera_intrinsics.txt;
- recording.csv;
- landmarks.csv из offline recording viewer.

В Viewer:

- A — включить разметку и остановить воспроизведение;
- H — выбрать центр головы;
- L — левая кисть, T — правая кисть;
- TAB — сменить сторону;
- [ и ] — выбрать сустав кисти;
- клик по кадру — сохранить видимую точку;
- I — пометить выбранный сустав как перекрытый;
- C — удалить выбранную метку;
- M — включить/выключить режим углов головы;
- Y / P / R — выбрать yaw / pitch / roll;
- [ / ] — изменить выбранный угол на -5 / +5 градусов;
- 0 — сохранить текущие значения углов, в том числе yaw/pitch/roll = 0;
- C в режиме углов — удалить угловую разметку текущего кадра;
- S — сохранить таблицы.

Углы сохраняются отдельно в head_pose.csv рядом с landmarks.csv. Конвенция:
R = Rz(roll) @ Ry(yaw) @ Rx(pitch), camera axes +X right, +Y down, +Z forward.
Значения в градусах, диапазон [-180,180]. Yaw — поворот головы влево/вправо,
pitch — наклон вверх/вниз, roll — наклон к плечу. Знак задаётся правилом
правой руки вокруг соответствующей оси камеры. Размечай ориентацию головы,
а не направление взгляда глаз.

Порядок 21 точки кисти: wrist; thumb cmc/mcp/ip/tip; index mcp/pip/dip/tip;
middle mcp/pip/dip/tip; ring mcp/pip/dip/tip; pinky mcp/pip/dip/tip.

Размечай разнообразные позы: руки вниз и над головой, согнутые локти, кисти возле лица и торса, повороты, частичные перекрытия, разные расстояния до Kinect и положения в кадре. Не размечай только соседние кадры одного неподвижного положения.

Для первого эксперимента набери хотя бы 100–200 разнообразных вручную размеченных кадров; лучше несколько независимых сессий и сотни поз. Это начальный практический ориентир, не гарантия качества.

Центр головы размечается как head_center в landmarks.csv. Углы yaw/pitch/roll размечаются отдельно в head_pose.csv через режим M в Viewer. Если head_pose.csv отсутствует, rotation loss выключен и модель не учится ориентации головы.

Проверь CSV:

    python3 tools/validate_landmark_annotations.py recordings/<session>

## 2. Установка

Используй отдельное виртуальное окружение:

    python3 -m venv .venv-training
    source .venv-training/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r training/compact_refiner/requirements.txt

PyTorch установи для своей ОС и подходящей CUDA-версии по официальному селектору PyTorch. GTX 1650 Mobile имеет ограниченную VRAM: начни с batch size 2 или 4. Если CUDA недоступна или не хватает памяти, укажи --device cpu или уменьши batch size. GPU используется только во время обучения/экспорта; приложение Driver4VR не загружает GPU в idle.

Проверка:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    python training/compact_refiner/model.py

## 3. Построение датасета

Из корня репозитория:

    python training/compact_refiner/build_dataset.py \
      --recordings recordings \
      --output build/compact-refiner-dataset.npz \
      --roi-variants 4

Скрипт читает только ручные метки. Для каждой видимой головы и кисти строятся ROI 128×128, несколько вариантов с небольшим сдвигом центра и глубины proposal. Все варианты одного исходного кадра остаются в одном split.

Вход сети:
1. относительная глубина (depth_mm - proposal_depth_mm) / 1000;
2. valid-depth mask;
3. Gaussian prior в центре proposal;
4. task plane: 0=head, 0.5=left hand, 1=right hand.

Цели:
- 21 spatial heatmap;
- 21 относительная глубина в единицах 250 мм;
- 21 visibility logit;
- 6D rotation representation головы, обучаемая только по head_pose.csv.

Для головы обучается только channel 0. Для кистей используются все 21 точки. Occluded обучает только visibility=0, но не выдумывает координату. Отсутствующая метка вообще не участвует в loss.

Разделение:
- 3+ независимых сессии: целые сессии назначаются train/validation/test;
- 2 сессии: одна удерживается для test, вторая делится по времени на train/validation;
- 1 сессия: хронологические блоки 70/15/15 с промежутком, чтобы соседние кадры не утекали между наборами.

Скрипт выведет количество кадров и ROI в каждом наборе. Нужны непустые train и validation; для тестовой оценки крайне желателен отдельный test split.

## 4. Обучение

Для GTX 1650 Mobile начни с batch size 2:

    python training/compact_refiner/train.py \
      --dataset build/compact-refiner-dataset.npz \
      --output-dir training/compact_refiner/runs/kinect-v1 \
      --epochs 120 \
      --batch-size 2 \
      --device auto

Если памяти хватает, подними batch до 4 или 8. auto выбирает CUDA при доступности, иначе CPU.

Обучение использует masked heatmap/coordinate/depth/visibility losses и optional masked head-rotation loss, небольшую depth noise и missing-depth augmentation, AdamW, scheduler, gradient clipping и early stopping. best.pt сохраняется по validation loss; last.pt — последний epoch. Test split используется только после выбора best checkpoint.

metrics.json содержит validation/test метрики, отдельную 2D pixel ошибку для головы, левой и правой кисти, ошибку глубины и visibility accuracy. Смотри прежде всего на test-метрики, а не только на train loss. Если validation/test содержит мало точек или одну похожую позу, добавь независимые записи.

## 5. Полный запуск одной командой

После разметки и установки зависимостей можно запустить сборку датасета, обучение и экспорт одной командой:

    python training/compact_refiner/run_training.py \
      --recordings recordings \
      --epochs 120 \
      --batch-size 2 \
      --device auto

Скрипт сначала строит NPZ, печатает число ROI и размеченных примеров отдельно для головы и каждой руки, затем запускает train.py и экспортирует best.pt в ONNX. Для GTX 1650 Mobile начальный batch size — 2. Если CUDA OOM, повтори с --batch-size 1. Для уже собранного NPZ используй --skip-build; чтобы не экспортировать ONNX, добавь --no-export.

Важно: pipeline намеренно останавливается, если train или validation пусты. Он не создаёт фиктивные метки и не использует предсказания трекера как ground truth. При малом количестве ручной разметки сначала собери больше разнообразных кадров.

## 6. Экспорт ONNX

После обучения:

    python training/compact_refiner/export_onnx.py \
      --checkpoint training/compact_refiner/runs/kinect-v1/best.pt \
      --output models/compact_depth_refiner.onnx \
      --verify

Рядом сохранится JSON с формами и точным декодированием выходов. Для --verify установи onnxruntime, если хочешь сравнить CPU output ONNX с PyTorch.

Heatmap декодируется spatial softmax + expected x/y в нормализованных координатах ROI. Depth переводится как proposal_depth_mm + joint_depth * 250. Сохранённые для ROI координаты crop и intrinsics нужны для перевода в camera-space XYZ в C++ runtime.

## Важно

- Не добавляй старые synthetic-only веса из legacy/.
- Не запускай сеть со случайными весами.
- Не используй предсказания OnlyKinect как ground truth.
- Не дели соседние кадры одной сессии случайно между train и test.
- Угол головы обучается только при наличии ручных строк в head_pose.csv; без них rotation loss полностью маскируется.
- Модель пока не интегрирована в C++ runtime.
- До включения в live tracking сравни geometry-only и geometry+NN на held-out реальных записях, включая raised arms и occlusion.
