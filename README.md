# route-rl-sigma-rgg

Код к магистерской работе (МФТИ): **оптимизация маршрута агента на
вероятностных графах методами RL**. Исследуется, улучшает ли графовый prior на
основе мягкого случайного геометрического графа (**σ-RGG**) PPO-политику в задаче
маршрутизации с покрытием в стохастической среде.

Агент посещает (покрывает) все целевые точки, минимизируя длину маршрута и число
шагов; переход успешен с вероятностью `p(e) = exp(-d² / 2σ²) · obstacle_modifier`.
Сравниваются три конфигурации энкодера политики - **MLP**, **детерминированный
GNN** и **GNN с σ-RGG-prior** (GAT с признаками рёбер и residual-связями).
Основной результат: σ-RGG-prior монотонно улучшает выученную политику над
остальными конфигурациями во всех условиях оценки в сравнении со всеми другими learn подходами (обучающее распределение,
zero-shot на реальной топологии Intel Berkeley Lab WSN, мис-спецификация модели
связности log-normal).

## Структура

```
route-rl-sigma-rgg/
├── env.py           # среда RouteEnv, сэмплирование, модели связности (rgg / log-normal)
├── graph.py         # построение графа: obs_to_graph_det, obs_to_graph_rgg (σ-RGG)
├── extractors.py    # GAT-энкодеры политики: GNNPolicyExtractor, GNNPolicyExtractorRGG
├── baselines.py     # эвристики: Random, NearestNeighbor, FarthestInsertion, CEM-MPC
├── evaluate.py      # load_model, evaluate_policy (парное сравнение на 100 эпизодах)
├── calibration.py   # калибровка σ под топологию (характерный масштаб)
├── notebooks/       # полный ноутбук: обучение, эксперименты, визуализации
├── figs/            # рисунки для текста диплома
├── requirements.txt
└── README.md
```

## Стек

Stable-Baselines3 (PPO) · PyTorch Geometric (GATConv с `edge_attr` + residual) ·
кастомный `gymnasium.Env` · NumPy / SciPy / Numba / Matplotlib / pandas.
Данные: Intel Berkeley Lab WSN (`mote_locs.txt`, MIT CSAIL).

## Запуск

```bash
pip install -r requirements.txt
```

Модули лежат в корне репозитория. Ноутбук находится в `notebooks/`
