# Physical AI. Практика 4: проприоцепция в визуомоторной BC-политике

В задаче PandaPickCube (Franka Panda, MuJoCo) к изображению с камеры на гриппере добавлена проприоцепция — 9 положений (7 суставов руки и 2 пальца) и 7 скоростей суставов руки, всего 16 чисел. Доработаны среда, сбор данных, схема LeRobotDataset, модель, обучение и инференс. Вклад сенсоров и отдельного MLP-энкодера проверен двумя ablation-экспериментами; все результаты получены на собственных запусках.

## Результаты

Rollout: 50 эпизодов, seed 999, CPU. Доверительный интервал — 95%, метод Уилсона.

| Модель | Наблюдения | Данные / эпохи | Best eval loss | SR | 95% ДИ |
|---|---|---|---:|---:|---:|
| `bc_image` | Изображение | train_1k / 30 | 0.047407 | 25/50 (50.0%) | 36.6–63.4% |
| `bc_proprio` | Проприоцепция | train_1k / 30 | 0.049299 | 0/50 (0.0%) | 0.0–7.1% |
| `bc_both_mlp` | Изображение + проприо (MLP 16→64→64) | train_1k / 30 | 0.034108 | 37/50 (74.0%) | 60.4–84.1% |
| `bc_both_identity` | Изображение + проприо (identity, 16) | train_1k / 30 | 0.034915 | 42/50 (84.0%) | 71.5–91.7% |
| `bc_10k` (baseline курса) | Изображение | train_10k / 100 | 0.018064 | 43/50 (86.0%) | 73.8–93.0% |
| `rl_expert` (эксперт курса) | Privileged state (29) | — | — | 49/50 (98.0%) | 89.5–99.6% |

![Success rate с доверительными интервалами](screenshots/rollout_success_rate.png)

Добавление проприоцепции к изображению заметно повысило SR при одинаковых данных и гиперпараметрах: 50% у `bc_image`, 74% у `bc_both_mlp` и 84% у `bc_both_identity` (точный критерий Фишера: p = 0.023 и p = 0.0006 соответственно к `bc_image`). Без изображения `bc_proprio` не решила ни одного эпизода из 50: в 42 эпизодах куб не был поднят, в 8 — уронен после подъёма. Прямая конкатенация (identity) набрала на 10 п.п. больше, чем MLP, хотя минимальный eval loss у них почти одинаков (0.0349 и 0.0341); при 50 эпизодах эта разница не значима (p = 0.33, интервалы пересекаются). Eval loss на записанных действиях не заменяет проверку поведения в симуляции.

Все четыре новые модели обучены на одном наборе из 1000 успешных эпизодов эксперта (44 895 кадров), валидация — 200 эпизодов (9 686 кадров), **30 эпох** вместо 100 по методичке, fp32, batch 64, lr 1e-4, seed 42. Вместо 10 000 эпизодов по методичке использовано 1000; baseline `bc_10k` (10 000 эпизодов, 100 эпох) — готовый checkpoint курса, оценивался отдельно тем же `inference.py`. Обучение шло преимущественно на CPU (8 vCPU), с остановками и продолжением через `--resume`; первые эпохи `bc_image` (1–3) и `bc_both_mlp` (1–12) выполнены на GPU NVIDIA T4 (подробнее — в [отчёте 5](reports/05_training.md)). Rollout всех шести политик — на CPU, MuJoCo EGL. Тесты: 25 из 25 проходят (после замены строгого сравнения float32 в одном тесте на сравнение с допуском, [отчёт 6](reports/06_rollout.md)).

## Структура

- [Урок 1 — новые сенсоры](reports/01_sensors.md)
- [Урок 2 — baseline](reports/02_baseline.md)
- [Урок 3 — среда](reports/03_environment.md)
- [Урок 4 — датасет](reports/04_dataset.md)
- [Урок 5 — обучение](reports/05_training.md)
- [Урок 6 — rollout](reports/06_rollout.md)
- [Урок 7 — ablation и итоги](reports/07_ablation.md)
- `results/` — выводы `inference.py` (`rollout_<модель>.txt`) для шести политик.
- `screenshots/` — графики (кривые loss, SR, причины неудач, длина эпизодов), кадры симулятора и снимки вывода команд.
- `scripts/` — изменённые файлы исходного репозитория курса: `collect_data.py`, `env.py`, `model.py`, `teleop.py`, `train_bc.py`.

## Воспроизведение

Команды выполняются в корне полного репозитория курса, куда изменённые файлы из `scripts/` скопированы под теми же именами.

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl
pytest                                   # 25 тестов

python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 --save_dir dataset/train_1k --only_success --seed 42 --format lerobot
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200  --save_dir dataset/eval     --only_success --seed 100 --format lerobot

python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_image         --obs_mode image   --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_proprio       --obs_mode proprio --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_mlp      --obs_mode both    --proprio_encoder_type mlp      --epochs 30 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_identity --obs_mode both    --proprio_encoder_type identity --epochs 30 --batch_size 64 --lr 1e-4

python3 -u inference.py --checkpoint logs/<модель>/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 -u inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

В репозитории приведены только изменённые файлы (`scripts/`), отчёты, результаты rollout и скриншоты. Датасеты, обучающие checkpoint'ы (`logs/`) и checkpoint `bc_10k_best.pt` не включены из-за размера; они воспроизводятся командами выше в полном репозитории курса. `bc_10k_best.pt` берётся из артефактов практики 3.

## Ограничения

- Каждая конфигурация обучена один раз (seed 42), оценка — 50 эпизодов на модель: различия в 10 п.п. и меньше статистически неубедительны.
- Обучение длилось 30 эпох; у `bc_image`, `bc_both_mlp` и `bc_proprio` лучший eval loss получен на последней эпохе, то есть кривые ещё не вышли на плато. Абсолютные значения SR при 100 эпохах и 10 000 эпизодах могут быть выше.
- `bc_10k` обучена на другом объёме данных и числе эпох, поэтому служит ориентиром, а не контрольной точкой эксперимента.
- Loss для `bc_10k` взят из журналов курса (практика 3), остальные значения — из собственных запусков (TensorBoard и журналы обучения).
