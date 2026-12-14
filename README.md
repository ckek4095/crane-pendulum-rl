# Б3. Груз на кране, который не раскачивается

Численная модель тележки с маятниковым грузом и управляемой длиной троса. Тележка работает либо в силовом режиме (задаётся `Fx`), либо в кинематическом (задаётся `x_ddot`). Модель учитывает ветер, трение, натяжение троса и настроенные пределы приводов. Состояние модели в СИ: `[x, x_dot, theta, theta_dot, l, l_dot]`.

## Запуск

Из корня проекта в PowerShell, если окружения ещё нет:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

С активным окружением можно запускать `python -m pytest -q` и команды ниже. На Windows без активации замени `python` на `.\.venv\Scripts\python.exe`, на Linux/macOS — на `.venv/bin/python`.

| Команда | Что сохраняет в `figures/` |
| --- | --- |
| `python -m experiments.convergence` | `convergence.png`: порядок Эйлера и RK4 с треугольниками наклона; `adaptive_steps.png`: шаг адаптивного RK4 во времени |
| `python -m experiments.energy` | `energy.png`: дрейф энергии у маятника с неподвижной тележкой |
| `python -m experiments.adiabatic` | `adiabatic.png`: проверка \(E_{\rm кол}/\omega\) при медленном изменении длины |
| `python -m experiments.sway` | `sway.png`: трапеция, ZV и стрельба при постоянной и переменной длине |
| `python -m experiments.zv_phase` | `zv_phase.png`: две составляющие ZV в противофазе |
| `python -m experiments.hoist_phase` | `hoist_phase.png`: гашение и усиление раскачки изменением длины в разных фазах |
| `python -m experiments.trajectory` | `trajectory.png`: скорость, длина, угол и фазовый портрет |
| `python -m experiments.shooting_study` | `shooting_study.png`: влияние числа переключений и начального приближения |
| `python -m experiments.stress` | `stress.png`: порыв ветра и ошибка массы ±30%, отдельно для двух режимов |
| `python -m experiments.animation` | `comparison.gif`: трапеция и ПД-регулятор на двух кранах рядом |

Графики генерируются локально и не хранятся в Git. Формулы, параметры и результаты — в [численном отчёте](report/numerical.md). [План показа](slides/numerical.md) связывает графики с выводами.

## Интерфейс для сравнения с нейросетью

```python
from control.pd import PDController
from experiments.common import report_params
from experiments.motion import comparison_programs, make_program_commands

params = report_params()
controller = PDController(params, x_target=30.0, l_target=12.0)
controller.reset()
force, hoist = controller.act((-30.0, 0.0, -2.0, 0.0, 0.0, 0.0))

plan = comparison_programs(params, 12.0)['Shooting']
commands = make_program_commands(plan, params, 12.0, mode='force', until=44.0)
force_ref, hoist_ref = commands(0.0)
```

- `act(obs)` принимает `(x − x_target, x_dot, l − l_target, l_dot, theta, theta_dot)` в СИ и возвращает `np.ndarray` формы `(2,)`: `(Fx [Н], ul [м/с²])`. Это **не** порядок состояния `dynamics()`.
- В `PDController` передаются **номинальные** параметры, без фактической массы эпизода и ветра. Коэффициенты пересчитываются по измеренной длине. Используй одинаковые наблюдения, пределы привода и лебёдки, период выдачи действий и критерии для ПД и PPO. В `experiments.stress` ПД обновляется каждые 0,04 с; между обновлениями команда постоянна.
- `make_program_commands(...)` строит команду только по номинальной модели без ветра. Возвращённая функция зависит от времени, не от фактического состояния. В `mode='kinematic'` первый выход — ускорение тележки вместо силы.
- Файлы `ml/` относятся к отдельной части проекта. Ни один численный эксперимент не требует обученной модели PPO.

## Обучение с подкреплением (`ml/`)

PPO-регулятор для той же задачи и его сравнение с ПД. Отчёт с результатами — [report/ml.md](report/ml.md).

| Команда | Что делает |
| --- | --- |
| `python -m ml.train_ppo --out models/<имя> ...` | обучение PPO; лучший снимок по метрикам задачи — в `models/<имя>/best/` |
| `python -m ml.validate models/<имя>/best` | 50 валидационных сценариев рядом с ПД; `--csv results/tuning.csv` дописывает журнал |
| `python -m ml.reward_check models/<имя> --reward-weights ...` | проверка награды без обучения: кого она считает лучшим |
| `python -m ml.final_test` | итоговое испытание: 200 тестовых сценариев × 5 условий, `results/final_test/` |
| `python -m ml.timing` | время обучения RK4 и Эйлера, `results/timing.json` |
| `python -m ml.plots` | графики `figures/ml_*.png` |

Полная команда обучения итоговой модели — в конце [report/ml.md](report/ml.md). Обученные модели (`models/`) в Git не хранятся: финальные модели обучаются примерно за 14 минут (RK4) или 4 минуты (Эйлер) на 8 средах.
