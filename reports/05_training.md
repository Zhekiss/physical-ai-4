# Урок 5. Обучение модели на расширенных наблюдениях

## Архитектура
`BCPolicy` поддерживает режимы image, proprio и both. ResNet-18 (`timm`, предобученные веса) формирует 512 визуальных признаков и создаётся только при `use_image`. Для проприо вычисляются покомпонентные mean и population std (`unbiased=False`) только по train-датасету; нормализация — `(p - mean) / (std + 1e-6)`. Статистики хранятся как buffers и попадают в `state_dict`. Энкодер проприо: `mlp` — 16→64→64 с ReLU, `identity` — 16 нормализованных чисел передаются напрямую. Доступные признаки конкатенируются, декодер — Linear(вход,256), ReLU, Linear(256,128), ReLU, Linear(128,8), Tanh. Для режима image имена модулей и размеры совпадают с практикой 3, поэтому старые checkpoint без `obs_mode` загружаются без правок.

| Режим | Вход декодера |
|---|---:|
| image | 512 |
| proprio MLP | 64 |
| both MLP | 576 |
| both identity | 528 |

`EpisodeDataset` читает LeRobotDataset и возвращает словарь `action` и нужные ключи `image`/`proprio`; в режиме proprio видео не декодируется (читается только Parquet-таблица). Изображение уже CHW float32 в диапазоне [0,1]. Обучение — Adam, MSE, batch 64, lr 1e-4, seed 42, fp32. Checkpoint содержит веса, состояние оптимизатора, режим наблюдений и тип энкодера. Для выбора лучшей модели используется минимальный eval loss; `--resume` продолжает обучение с `last.pt`.

## Запуск
Все четыре конфигурации — на одном датасете (`train_1k`, 1000 эпизодов, 44 895 кадров; eval — 200 эпизодов, 9 686 кадров) и с одинаковыми параметрами. Вместо 100 эпох по методичке выполнено 30.

```bash
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_image         --obs_mode image   --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_mlp      --obs_mode both    --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_proprio       --obs_mode proprio --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_identity --obs_mode both    --proprio_encoder_type identity --epochs 30 --batch_size 64 --lr 1e-4
```

### Условия выполнения
Обучение шло на CPU (8 vCPU), в fp32. Эпохи на CPU занимали несколько минут у моделей с изображением (при остановках — заметно дольше) и около 6 с у `bc_proprio`. Обучение возобновлялось через `--resume` из `last.pt` (восстанавливаются веса и состояние оптимизатора, `best.pt` не теряется). `bc_both_identity` остановлено после 17-й эпохи и продолжено с 18-й на CPU. Первые эпохи `bc_image` (1–3) и `bc_both_mlp` (1–12, в несколько запусков) выполнены на GPU NVIDIA T4 (тоже fp32, те же параметры), затем обучение продолжено на CPU с `--resume`. В полных журналах обучения указано устройство каждого запуска. На стыках запусков кривые loss идут без скачков, но строго исключить влияние смены устройства и перезапусков на результат нельзя.

## Результаты (bc_image vs bc_both_mlp)

| Метрика | bc_image | bc_both_mlp |
|---|---:|---:|
| Initial train loss | 0.137556 | 0.127633 |
| Initial eval loss | 0.083174 | 0.073286 |
| Final train loss | 0.006907 | 0.005614 |
| Final eval loss | 0.047407 | 0.034108 |
| Best eval loss | 0.047407 | 0.034108 |
| Best epoch | 30 | 30 |

![bc_image vs bc_both_mlp](../screenshots/loss_image_vs_both_mlp.png)

Best eval loss снизился на 28.05% (0.047407 → 0.034108). Мультимодальная модель показывает меньшую ошибку на протяжении всего обучения. Разрыв train/eval у обеих моделей велик (final eval/train ≈ 6.9× у `bc_image` и ≈ 6.1× у `bc_both_mlp`): модели хорошо запоминают train и ограниченно обобщают; rollout нужен для проверки поведения. Лучшая эпоха у обеих — последняя (30), то есть кривые eval loss к концу ещё не вышли на плато.

![Журнал обучения bc_both_mlp](../screenshots/terminal_6_training_bc_both_mlp.png)

## Все четыре модели

| Модель | Энкодер проприо | Final train loss | Final eval loss | Best eval loss | Best epoch |
|---|---|---:|---:|---:|---:|
| `bc_image` | — | 0.006907 | 0.047407 | 0.047407 | 30 |
| `bc_proprio` | mlp | 0.042366 | 0.049299 | 0.049299 | 30 |
| `bc_both_mlp` | mlp | 0.005614 | 0.034108 | 0.034108 | 30 |
| `bc_both_identity` | identity | 0.005269 | 0.035173 | 0.034915 | 28 |

![Кривые обучения всех моделей](../screenshots/loss_all_models.png)

Кривые построены по TensorBoard-событиям. У `bc_proprio` train loss падает медленно (0.209 → 0.042) и почти не расходится с eval. У `bc_both_identity` eval loss заметно колеблется (например, 0.0481 на 17-й эпохе при соседних 0.0394 и 0.0381 и 0.0444 на 25-й при соседних 0.0367 и 0.0368); лучшая эпоха — 28-я.

## Тесты
После реализации модели, датасета и обучения проходят `test_bc_policy_modalities.py`, `test_training_modalities.py`, `test_train_step.py` и `test_lerobot_writer.py` (включая чтение train-датасета через `EpisodeDataset`).

## Вывод
Проприоцепция улучшила предсказание действий эксперта на валидации при фиксированных данных и параметрах: best eval loss снизился на 28.05% (MLP) и 26.35% (identity). Проприо без изображения даёт eval loss на уровне image-only модели, что само по себе не говорит о качестве управления — это проверяет rollout.
