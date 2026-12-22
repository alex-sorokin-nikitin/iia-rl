# iia-rl

Implementaciones propias, en PyTorch, de tres algoritmos de aprendizaje por refuerzo profundo —**A2C**, **PPO** y **SAC**— junto con los scripts para entrenarlos, evaluarlos y buscar sus hiperparámetros sobre entornos continuos de MuJoCo (`HalfCheetah-v5`, `Humanoid-v5` e `InvertedDoublePendulum-v5`).

## Qué es este proyecto

El código de los algoritmos está en [`src/iia_rl/algorithms.py`](src/iia_rl/algorithms.py). Las tres clases (`A2C`, `PPO`, `SAC`) heredan de una clase abstracta `Algorithm` y comparten la misma interfaz (`train`, `act`, `save`, `load`) y estas características:

- **Entornos vectorizados** de Gymnasium con `autoreset_mode=SAME_STEP`.
- **Buffers preasignados** (rollout en A2C y PPO, replay buffer circular en la GPU en SAC) que se reutilizan durante todo el entrenamiento.
- **Ejecución en GPU** (CUDA) si está disponible; en caso contrario, en CPU.
- **Gráfica del retorno en vivo** durante el entrenamiento, con escala logarítmica en el eje x y la marca del instante en que se alcanza un umbral de recompensa (`reward_threshold`) para comparar la eficiencia muestral. Al terminar se guarda en `train_results/`.
- **Nombres de argumentos al estilo de Stable-Baselines3** (`gamma`, `n_steps`, `batch_size`, `tau`, `policy_kwargs={"net_arch": [...]}`, etc.).

| Algoritmo | Resumen de la implementación |
|---|---|
| **A2C** | Actor-crítico síncrono con GAE y un único paso de gradiente por rollout. |
| **PPO** | Objetivo con recorte (`clip_range`), GAE, varias épocas por minibatches. |
| **SAC** | Política gaussiana con tanh, dos críticos con redes objetivo, temperatura de entropía aprendida automáticamente. Solo admite acciones continuas. |

## Estructura del repositorio

```
iia-rl/
├── src/
│   ├── iia_rl/algorithms.py     # A2C, PPO y SAC
│   ├── train.py                 # entrenamiento a partir de un YAML
│   ├── test.py                  # evaluación de un checkpoint
│   └── hpscan.py                # búsqueda en rejilla de hiperparámetros
├── config/
│   ├── a2c/ ppo/ sac/           # config_train_*.yaml y checkpoint_*.pt de cada experimento
│   └── config_hpscan.yaml       # valores a explorar en la búsqueda de hiperparámetros
├── train_results/               # gráficas del retorno durante el entrenamiento
├── test_results/                # recompensas y gráficas de la evaluación
├── scan_results/                # resultados de la búsqueda de hiperparámetros
├── pyproject.toml               # dependencias y entorno (pixi)
├── pixi.lock
└── environment.yaml             # exportación del entorno (conda)
```

Los checkpoints y los resultados de las ejecuciones anteriores ya están en el repositorio, de modo que se puede evaluar (`test.py`) sin volver a entrenar.

## Instalación

### Requisitos

- [pixi](https://pixi.sh) como gestor de entornos.
- Windows de 64 bits: es la única plataforma declarada en `pyproject.toml` (`platforms = ['win-64']`).
- Python 3.12 (lo instala pixi; el proyecto exige `>= 3.11`).
- Una GPU NVIDIA con un controlador compatible con CUDA 12.6 es lo recomendable, ya que PyTorch se instala desde el índice `https://download.pytorch.org/whl/cu126`. Sin GPU, los algoritmos se ejecutan en CPU, mucho más lento.

### Pasos

Desde la raíz del proyecto:

```bash
pixi install
```

Esto crea el entorno en `.pixi/envs/default` (que es el intérprete configurado en `.vscode/settings.json`) e instala el propio paquete `iia_rl` en modo editable. Para comprobar que PyTorch ve la GPU:

```bash
pixi run python -c "import torch; print(torch.cuda.is_available())"
```

Las dependencias principales son `gymnasium>=1.3`, `mujoco>=3.17`, `matplotlib`, `pyyaml`, `tqdm` y `stable-baselines3[extra]`.

**Alternativa con conda:** `environment.yaml` es una exportación exacta del entorno, con versiones fijas para Windows. Se puede recrear con `conda env create -f environment.yaml` ejecutándolo desde la raíz del proyecto, porque incluye la instalación editable `-e ./`.

**Otros sistemas operativos:** habría que añadir la plataforma correspondiente a `[tool.pixi.workspace].platforms` en `pyproject.toml` y revisar el índice de PyTorch. No se ha probado.

## Cómo reproducir los experimentos

Todos los comandos se ejecutan **desde la raíz del proyecto**, porque los scripts leen las configuraciones con rutas relativas (`config/...`). Se lanzan con `pixi run python ...` para usar el entorno del proyecto.

### 1. Entrenamiento

```bash
pixi run python src/train.py --algorithm <a2c|ppo|sac> --config <nombre_de_la_configuracion>
```

`--config` es el nombre, sin extensión, de un archivo de `config/<algoritmo>/`. El script crea el entorno vectorizado, entrena, guarda el checkpoint y la gráfica del retorno. Por ejemplo, para entrenar PPO en Humanoid:

```bash
pixi run python src/train.py --algorithm ppo --config config_train_human
```

Cada configuración tiene tres secciones:

```yaml
environment:                       # entorno y paralelización
  id: Humanoid-v5
  number_of_environments: 16
  vectorization_mode: async        # "async" o "sync"

algorithm:                         # argumentos del constructor del algoritmo
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.3
  learning_rate: 0.0003
  n_steps: 1024                    # por entorno
  batch_size: 512
  n_epochs: 10
  policy_kwargs: {net_arch: [64, 64]}

training:
  seed: 2026
  total_timesteps: 3000000
  reward_threshold: 2000           # se marca en la gráfica cuando el retorno medio lo alcanza
  checkpoint_path: config/ppo/checkpoint_human.pt
```

Durante el entrenamiento se abre una ventana de matplotlib con el retorno en vivo (necesita entorno gráfico). Al terminar se guardan:

- el checkpoint, en la ruta `checkpoint_path` de la configuración;
- la gráfica del retorno, en `train_results/<algoritmo>/<entorno>/<algoritmo>_training_return.png`.

#### Experimentos incluidos

Todas las configuraciones usan 16 entornos en paralelo (`async`) y la semilla `2026`.

| Algoritmo | Entorno | `--config` | Timesteps | `reward_threshold` | Checkpoint |
|---|---|---|---:|---:|---|
| A2C | HalfCheetah-v5 | `config_train_cheetah` | 2 000 000 | 1000 | `config/a2c/checkpoint_cheetah.pt` |
| A2C | Humanoid-v5 | `config_train_human` | 3 000 000 | 2000 | `config/a2c/checkpoint_human.pt` |
| A2C | InvertedDoublePendulum-v5 | `config_train_pendulum` | 2 000 000 | 500 | `config/a2c/checkpoint_pendulum.pt` |
| PPO | HalfCheetah-v5 | `config_train_cheetah` | 2 000 000 | 1000 | `config/ppo/checkpoint_cheetah.pt` |
| PPO | HalfCheetah-v5 | `config_train_cheetah_new` | 2 000 000 | 1000 | `config/ppo/checkpoint_new_reward.pt` |
| PPO | Humanoid-v5 | `config_train_human` | 3 000 000 | 2000 | `config/ppo/checkpoint_human.pt` |
| PPO | InvertedDoublePendulum-v5 | `config_train_pendulum` | 1 000 000 | 300 | `config/ppo/checkpoint_pendulum.pt` |
| SAC | Humanoid-v5 | `config_train_human` | 2 000 000 | 300 | `config/sac/checkpoint_human.pt` |
| SAC | InvertedDoublePendulum-v5 | `config_train_pendulum` | 50 000 | 500 | `config/sac/checkpoint_pendulum.pt` |

La segunda configuración de PPO en HalfCheetah (`config_train_cheetah_new`) tiene los mismos hiperparámetros que la primera; solo cambia la ruta del checkpoint. No hay configuración de SAC para HalfCheetah.

### 2. Evaluación

```bash
pixi run python src/test.py --algorithm <a2c|ppo|sac> --config <nombre_de_la_configuracion>
```

Se usa el mismo `--config` que en el entrenamiento: de él se toman el entorno, los argumentos del algoritmo y la ruta del checkpoint que se carga. Ejecuta 10 episodios con la política determinista (el número está en la constante `NUMBER_OF_TEST_EPISODES` de `src/test.py`) e imprime el retorno medio y su desviación típica. Por ejemplo:

```bash
pixi run python src/test.py --algorithm ppo --config config_train_human
```

Resultados en `test_results/<algoritmo>/<entorno>/`:

- `test_rewards.npy`: matriz `(episodios, pasos)` con la recompensa de cada paso. Los episodios más cortos se rellenan con `NaN`.
- `test_rewards.png`: recompensa media por paso con una banda de ±1 desviación típica entre episodios.

### 3. Búsqueda de hiperparámetros

```bash
pixi run python src/hpscan.py --algorithm <a2c|ppo|sac> --env-id <entorno> [--scan <hiperparámetro> ...]
```

- `--env-id` es obligatorio: el identificador del entorno de Gymnasium.
- `--scan` indica qué hiperparámetros se exploran; los demás se fijan al valor de `defaults`. Si se omite, se exploran **todos**, y el número de entrenamientos es el producto de sus valores (5 por hiperparámetro), por lo que crece muy rápido. Por eso conviene explorar solo dos o tres.
- `--config` es el nombre del archivo dentro de `config/` (por defecto, `config_hpscan.yaml`). Ahí se definen, para cada algoritmo, los valores a explorar, los valores por defecto, el presupuesto de cada entrenamiento (`total_timesteps`) y el número de repeticiones por celda (`runs_per_grid_cell`).

Con un solo hiperparámetro se obtiene un gráfico de barras; con dos o más, un mapa de calor por cada pareja (con tres o más, cada celda muestra la mejor puntuación entre los valores de los demás). Resultados en `scan_results/<algoritmo>/<entorno>/`:

- `scan_plot.png`: la gráfica.
- `best_hyperparameters.yaml`: la mejor combinación y su puntuación, que también se imprime por consola.

Las búsquedas incluidas en el repositorio exploran estos pares de hiperparámetros:

| Algoritmo | Hiperparámetros explorados | Entornos |
|---|---|---|
| A2C | `learning_rate`, `gamma` | HalfCheetah-v5, Humanoid-v5, InvertedDoublePendulum-v5 |
| PPO | `learning_rate`, `clip_range` | HalfCheetah-v5, Humanoid-v5, InvertedDoublePendulum-v5 |
| SAC | `learning_rate`, `gamma` | Humanoid-v5, InvertedDoublePendulum-v5 |

Por ejemplo, para reproducir la de PPO en Humanoid:

```bash
pixi run python src/hpscan.py --algorithm ppo --env-id Humanoid-v5 --scan learning_rate clip_range
```

## Notas

- **Atajos de pixi.** `pyproject.toml` define las tareas `train`, `test` y `hpscan` (`pixi run train ppo`), pero no aceptan los argumentos `--config` ni `--env-id`, que los scripts necesitan. Por eso en este README se usa siempre `pixi run python src/...`.
- **Resultados.** Los entrenamientos dependen de la semilla (`seed: 2026` en las configuraciones), pero pueden variar ligeramente entre máquinas y versiones de las bibliotecas.

## Licencia

MIT No Attribution. Consulta el archivo [`LICENSE`](LICENSE).# iia-rl

Implementaciones propias, en PyTorch, de tres algoritmos de aprendizaje por refuerzo profundo —**A2C**, **PPO** y **SAC**— junto con los scripts para entrenarlos, evaluarlos y buscar sus hiperparámetros sobre entornos continuos de MuJoCo (`HalfCheetah-v5`, `Humanoid-v5` e `InvertedDoublePendulum-v5`).

## Qué es este proyecto

El código de los algoritmos está en [`src/iia_rl/algorithms.py`](src/iia_rl/algorithms.py). Las tres clases (`A2C`, `PPO`, `SAC`) heredan de una clase abstracta `Algorithm` y comparten la misma interfaz (`train`, `act`, `save`, `load`) y estas características:

- **Entornos vectorizados** de Gymnasium con `autoreset_mode=SAME_STEP`.
- **Buffers preasignados** (rollout en A2C y PPO, replay buffer circular en la GPU en SAC) que se reutilizan durante todo el entrenamiento.
- **Ejecución en GPU** (CUDA) si está disponible; en caso contrario, en CPU.
- **Gráfica del retorno en vivo** durante el entrenamiento, con escala logarítmica en el eje x y la marca del instante en que se alcanza un umbral de recompensa (`reward_threshold`) para comparar la eficiencia muestral. Al terminar se guarda en `train_results/`.
- **Nombres de argumentos al estilo de Stable-Baselines3** (`gamma`, `n_steps`, `batch_size`, `tau`, `policy_kwargs={"net_arch": [...]}`, etc.).

| Algoritmo | Resumen de la implementación |
|---|---|
| **A2C** | Actor-crítico síncrono con GAE y un único paso de gradiente por rollout. |
| **PPO** | Objetivo con recorte (`clip_range`), GAE, varias épocas por minibatches. |
| **SAC** | Política gaussiana con tanh, dos críticos con redes objetivo, temperatura de entropía aprendida automáticamente. Solo admite acciones continuas. |

## Estructura del repositorio

```
iia-rl/
├── src/
│   ├── iia_rl/algorithms.py     # A2C, PPO y SAC
│   ├── train.py                 # entrenamiento a partir de un YAML
│   ├── test.py                  # evaluación de un checkpoint
│   └── hpscan.py                # búsqueda en rejilla de hiperparámetros
├── config/
│   ├── a2c/ ppo/ sac/           # config_train_*.yaml y checkpoint_*.pt de cada experimento
│   └── config_hpscan.yaml       # valores a explorar en la búsqueda de hiperparámetros
├── train_results/               # gráficas del retorno durante el entrenamiento
├── test_results/                # recompensas y gráficas de la evaluación
├── scan_results/                # resultados de la búsqueda de hiperparámetros
├── pyproject.toml               # dependencias y entorno (pixi)
├── pixi.lock
└── environment.yaml             # exportación del entorno (conda)
```

Los checkpoints y los resultados de las ejecuciones anteriores ya están en el repositorio, de modo que se puede evaluar (`test.py`) sin volver a entrenar.

## Instalación

### Requisitos

- [pixi](https://pixi.sh) como gestor de entornos.
- Windows de 64 bits: es la única plataforma declarada en `pyproject.toml` (`platforms = ['win-64']`).
- Python 3.12 (lo instala pixi; el proyecto exige `>= 3.11`).
- Una GPU NVIDIA con un controlador compatible con CUDA 12.6 es lo recomendable, ya que PyTorch se instala desde el índice `https://download.pytorch.org/whl/cu126`. Sin GPU, los algoritmos se ejecutan en CPU, mucho más lento.

### Pasos

Desde la raíz del proyecto:

```bash
pixi install
```

Esto crea el entorno en `.pixi/envs/default` (que es el intérprete configurado en `.vscode/settings.json`) e instala el propio paquete `iia_rl` en modo editable. Para comprobar que PyTorch ve la GPU:

```bash
pixi run python -c "import torch; print(torch.cuda.is_available())"
```

Las dependencias principales son `gymnasium>=1.3`, `mujoco>=3.17`, `matplotlib`, `pyyaml`, `tqdm` y `stable-baselines3[extra]`.

**Alternativa con conda:** `environment.yaml` es una exportación exacta del entorno, con versiones fijas para Windows. Se puede recrear con `conda env create -f environment.yaml` ejecutándolo desde la raíz del proyecto, porque incluye la instalación editable `-e ./`.

**Otros sistemas operativos:** habría que añadir la plataforma correspondiente a `[tool.pixi.workspace].platforms` en `pyproject.toml` y revisar el índice de PyTorch. No se ha probado.

## Cómo reproducir los experimentos

Todos los comandos se ejecutan **desde la raíz del proyecto**, porque los scripts leen las configuraciones con rutas relativas (`config/...`). Se lanzan con `pixi run python ...` para usar el entorno del proyecto.

### 1. Entrenamiento

```bash
pixi run python src/train.py --algorithm <a2c|ppo|sac> --config <nombre_de_la_configuracion>
```

`--config` es el nombre, sin extensión, de un archivo de `config/<algoritmo>/`. El script crea el entorno vectorizado, entrena, guarda el checkpoint y la gráfica del retorno. Por ejemplo, para entrenar PPO en Humanoid:

```bash
pixi run python src/train.py --algorithm ppo --config config_train_human
```

Cada configuración tiene tres secciones:

```yaml
environment:                       # entorno y paralelización
  id: Humanoid-v5
  number_of_environments: 16
  vectorization_mode: async        # "async" o "sync"

algorithm:                         # argumentos del constructor del algoritmo
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.3
  learning_rate: 0.0003
  n_steps: 1024                    # por entorno
  batch_size: 512
  n_epochs: 10
  policy_kwargs: {net_arch: [64, 64]}

training:
  seed: 2026
  total_timesteps: 3000000
  reward_threshold: 2000           # se marca en la gráfica cuando el retorno medio lo alcanza
  checkpoint_path: config/ppo/checkpoint_human.pt
```

Durante el entrenamiento se abre una ventana de matplotlib con el retorno en vivo (necesita entorno gráfico). Al terminar se guardan:

- el checkpoint, en la ruta `checkpoint_path` de la configuración;
- la gráfica del retorno, en `train_results/<algoritmo>/<entorno>/<algoritmo>_training_return.png`.

#### Experimentos incluidos

Todas las configuraciones usan 16 entornos en paralelo (`async`) y la semilla `2026`.

| Algoritmo | Entorno | `--config` | Timesteps | `reward_threshold` | Checkpoint |
|---|---|---|---:|---:|---|
| A2C | HalfCheetah-v5 | `config_train_cheetah` | 2 000 000 | 1000 | `config/a2c/checkpoint_cheetah.pt` |
| A2C | Humanoid-v5 | `config_train_human` | 3 000 000 | 2000 | `config/a2c/checkpoint_human.pt` |
| A2C | InvertedDoublePendulum-v5 | `config_train_pendulum` | 2 000 000 | 500 | `config/a2c/checkpoint_pendulum.pt` |
| PPO | HalfCheetah-v5 | `config_train_cheetah` | 2 000 000 | 1000 | `config/ppo/checkpoint_cheetah.pt` |
| PPO | HalfCheetah-v5 | `config_train_cheetah_new` | 2 000 000 | 1000 | `config/ppo/checkpoint_new_reward.pt` |
| PPO | Humanoid-v5 | `config_train_human` | 3 000 000 | 2000 | `config/ppo/checkpoint_human.pt` |
| PPO | InvertedDoublePendulum-v5 | `config_train_pendulum` | 1 000 000 | 300 | `config/ppo/checkpoint_pendulum.pt` |
| SAC | Humanoid-v5 | `config_train_human` | 2 000 000 | 300 | `config/sac/checkpoint_human.pt` |
| SAC | InvertedDoublePendulum-v5 | `config_train_pendulum` | 50 000 | 500 | `config/sac/checkpoint_pendulum.pt` |

La segunda configuración de PPO en HalfCheetah (`config_train_cheetah_new`) tiene los mismos hiperparámetros que la primera; solo cambia la ruta del checkpoint. No hay configuración de SAC para HalfCheetah.

### 2. Evaluación

```bash
pixi run python src/test.py --algorithm <a2c|ppo|sac> --config <nombre_de_la_configuracion>
```

Se usa el mismo `--config` que en el entrenamiento: de él se toman el entorno, los argumentos del algoritmo y la ruta del checkpoint que se carga. Ejecuta 10 episodios con la política determinista (el número está en la constante `NUMBER_OF_TEST_EPISODES` de `src/test.py`) e imprime el retorno medio y su desviación típica. Por ejemplo:

```bash
pixi run python src/test.py --algorithm ppo --config config_train_human
```

Resultados en `test_results/<algoritmo>/<entorno>/`:

- `test_rewards.npy`: matriz `(episodios, pasos)` con la recompensa de cada paso. Los episodios más cortos se rellenan con `NaN`.
- `test_rewards.png`: recompensa media por paso con una banda de ±1 desviación típica entre episodios.

### 3. Búsqueda de hiperparámetros

```bash
pixi run python src/hpscan.py --algorithm <a2c|ppo|sac> --env-id <entorno> [--scan <hiperparámetro> ...]
```

- `--env-id` es obligatorio: el identificador del entorno de Gymnasium.
- `--scan` indica qué hiperparámetros se exploran; los demás se fijan al valor de `defaults`. Si se omite, se exploran **todos**, y el número de entrenamientos es el producto de sus valores (5 por hiperparámetro), por lo que crece muy rápido. Por eso conviene explorar solo dos o tres.
- `--config` es el nombre del archivo dentro de `config/` (por defecto, `config_hpscan.yaml`). Ahí se definen, para cada algoritmo, los valores a explorar, los valores por defecto, el presupuesto de cada entrenamiento (`total_timesteps`) y el número de repeticiones por celda (`runs_per_grid_cell`).

Con un solo hiperparámetro se obtiene un gráfico de barras; con dos o más, un mapa de calor por cada pareja (con tres o más, cada celda muestra la mejor puntuación entre los valores de los demás). Resultados en `scan_results/<algoritmo>/<entorno>/`:

- `scan_plot.png`: la gráfica.
- `best_hyperparameters.yaml`: la mejor combinación y su puntuación, que también se imprime por consola.

Las búsquedas incluidas en el repositorio exploran estos pares de hiperparámetros:

| Algoritmo | Hiperparámetros explorados | Entornos |
|---|---|---|
| A2C | `learning_rate`, `gamma` | HalfCheetah-v5, Humanoid-v5, InvertedDoublePendulum-v5 |
| PPO | `learning_rate`, `clip_range` | HalfCheetah-v5, Humanoid-v5, InvertedDoublePendulum-v5 |
| SAC | `learning_rate`, `gamma` | Humanoid-v5, InvertedDoublePendulum-v5 |

Por ejemplo, para reproducir la de PPO en Humanoid:

```bash
pixi run python src/hpscan.py --algorithm ppo --env-id Humanoid-v5 --scan learning_rate clip_range
```

## Notas

- **Atajos de pixi.** `pyproject.toml` define las tareas `train`, `test` y `hpscan` (`pixi run train ppo`), pero no aceptan los argumentos `--config` ni `--env-id`, que los scripts necesitan. Por eso en este README se usa siempre `pixi run python src/...`.
- **Resultados.** Los entrenamientos dependen de la semilla (`seed: 2026` en las configuraciones), pero pueden variar ligeramente entre máquinas y versiones de las bibliotecas.

## Licencia

MIT No Attribution. Consulta el archivo [`LICENSE`](LICENSE).