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

Вторая часть проекта: нейросетевой регулятор, обученный методом PPO на той же модели крана, и его честное сравнение с ПД. Регулятор видит только измеряемое состояние — массу груза и ветер он не знает. Формулы, история подбора награды и все числа — в [отчёте ML-части](report/ml.md).

### Главный результат

Итоговое испытание: 200 тестовых сценариев на условие, PPO — среднее по трём обученным моделям.

| Условие | ПД, точная масса | ПД, номинальная масса | PPO (RK4) | PPO (Эйлер) |
| --- | --: | --: | --: | --: |
| Обычные | 100% | 74% | 99,2% | 99,5% |
| Тяжёлый груз 20–30 т | 100% | 56% | 92,5% | 91,2% |
| Резкий порыв ветра | 99% | 74% | 91,7% | 95,8% |
| Два порыва ветра | 100% | 76% | 96,7% | 97,8% |
| Задержка привода 0,1 с | 100% | 77% | 97,2% | 99,7% |

Успех — тележка ближе 0,1 м к цели, трос ближе 0,1 м к нужной длине, угол меньше 0,5° до конца 40-секундного эпизода, без аварий.

**Выводы.** PPO раскачивает груз в 2–3 раза меньше ПД: наибольший угол за переезд 2–3° против 7°. При этом он менее точен (2 см против 1 мм) и чаще превышает предел скорости в порывах ветра. ПД без знания массы на диапазоне грузов 2–20 т уступает PPO на 20–35 процентных пунктов. Модели, обученные на грубой физике (Эйлер, шаг 0,05 с), учатся в 3,6 раза быстрее и не хуже по успеху; их цена — систематическая ошибка троса 4 см.

### Запуск

Окружение то же, что для численной части: `requirements.txt` уже содержит `gymnasium`, `stable-baselines3` и `torch`. Обученные модели (`models/`) в Git не хранятся. Порядок работы:

| Команда | Что делает и что сохраняет |
| --- | --- |
| `python -m ml.train_ppo --out models/<имя> ...` | обучение PPO: `model.zip` (последний снимок), `best/` (лучший по метрикам задачи), `meta.json`, `progress.csv`, `snapshots.csv`. 3 млн шагов — около 14 мин (RK4) или 4 мин (Эйлер) |
| `python -m ml.validate models/<имя>/best` | 50 валидационных сценариев рядом с ПД; `--csv results/tuning.csv` дописывает журнал подбора |
| `python -m ml.reward_check models/<имя> --reward-weights ...` | проверка награды без обучения: кого она считает лучшим, ПД или неудачника |
| `python -m ml.final_test` | итоговое испытание всех `models/final_*/best` и двух ПД: `results/final_test/summary.md`, `per_model.csv`. Запускается один раз, около 4 мин |
| `python -m ml.timing` | честный замер времени обучения RK4 и Эйлера: `results/timing.json` |
| `python -m ml.plots` | `figures/ml_tuning.png`, `ml_learning.png`, `ml_test.png`, `ml_trajectory.png`, `ml_timing.png` |

Полная команда обучения итоговой модели — в конце [отчёта](report/ml.md). Чтобы повторить финал, обучи `final_rk4_s0…s2` и `final_euler_s0…s2` (для Эйлера — `--integrator euler --sim-dt 0.05`), затем запусти `ml.final_test` и `ml.plots`.

### Устройство

| Файл | Что внутри |
| --- | --- |
| `ml/config.py` | `EnvConfig`: все числа среды и награды в одном месте |
| `ml/scenarios.py` | случайные сценарии: масса, расстояние, трос, порыв, старт |
| `ml/wind.py` | сила ветра на груз и профили порывов |
| `ml/env.py` | `CraneEnv` (Gymnasium): шаг 0,05 с, RK4 или Эйлер внутри, награда, аварии, задержка привода |
| `ml/train_ppo.py` | обучение PPO (stable-baselines3) |
| `ml/checkpoint.py` | выбор лучшего снимка во время обучения |
| `ml/console_log.py` | понятный вывод обучения в консоль |
| `ml/policy.py` | `PolicyController`: обученная сеть как регулятор |
| `ml/evaluate.py` | прогон эпизода, метрики, критерий успеха, `PDAdapter` для ПД напарника |
| `ml/validate.py`, `ml/reward_check.py` | подбор: таблица с ПД и проверка награды |
| `ml/final_test.py`, `ml/timing.py`, `ml/plots.py` | итоговое испытание, замер времени, графики |

Обученная сеть подключается так же, как ПД — через `reset(scenario)` и `act(obs)` с тем же порядком наблюдения:

```python
from ml.policy import PolicyController

controller = PolicyController('models/final_rk4_s0/best')   # нормировка входа — из meta.json модели
force, hoist = controller.act(obs)   # obs = (x − x_target, x_dot, l − l_target, l_dot, theta, theta_dot)
```

- ПД и PPO проверяются одной средой `CraneEnv`: одинаковые физика (RK4, 0,01 с), пределы привода и лебёдки, частота управления 20 Гц и критерий успеха.
- Параметры среды ML-части отличаются от численной части: \(v_{\max}=2{,}5\) м/с, трение тележки не учитывается. Числа двух отчётов напрямую не сравниваются.
- Сценарии разделены по seed: 3000–3019 — выбор снимка при обучении, 1000–1049 — валидация, 2000–2199 — итоговый тест.
- Тесты ML-части: `python -m pytest tests -q -k ml`.
