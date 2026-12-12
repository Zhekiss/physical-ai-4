# Урок 3. Добавление проприоцепции в среду

## Реализация
В `PandaPickCubeEnv` добавлены `get_proprio()` и свойство `proprio_dim`. Из `qpos` берутся первые 9 координат (7 суставов руки и 2 пальца), из `qvel` — первые 7 скоростей руки. Вектор возвращается как отдельный непрерывный массив float32 длиной 16; координаты куба, цели и камеры в него не входят. Изображение, `reset`/`step` и privileged state эксперта сохраняют прежний контракт.

```python
def get_proprio(self):
    joint_pos = self.data.qpos[:NUM_ARM_JOINTS + NUM_FINGERS].copy()
    joint_vel = self.data.qvel[:NUM_ARM_JOINTS].copy()
    return np.ascontiguousarray(
        np.concatenate([joint_pos, joint_vel]), dtype=np.float32
    )

@property
def proprio_dim(self):
    return PROPRIO_DIM  # 7 + 2 + 7 = 16
```

## Проверка
Проверка среды: после `reset(seed=0)` форма (16,), `proprio_dim` 16, dtype float32, min/max −1.571/1.571. Положения: `[0, 0, 0, -1.571, 0, 1.571, -0.785, 0.04, 0.04]`; скорости нулевые. После 10 случайных действий (генератор seed 42, диапазон −0.3…0.3) положения изменились, скорости стали `[0.082, -0.053, -0.107, -0.12, -0.066, 0.036, 0.082]`, NaN нет.

![Проверка get_proprio](../screenshots/terminal_1_proprio_check.png)

Оба теста `test_env_proprio.py` проходят: порядок и состав компонент (9 `qpos` + 7 `qvel`), форма (16,), float32, непрерывность массива и возврат копии, а не ссылки на внутренние данные симулятора. Динамика после шагов проверена выше.

Для контекста — общий вид сцены в том же эпизоде эксперта (камера MuJoCo EGL):

![Общий вид сцены PandaPickCube](../screenshots/sim_scene_overview.png)

## Вывод
Среда предоставляет новый сенсорный канал отдельно от изображения; значения соответствуют состоянию суставов и обновляются при движении.
