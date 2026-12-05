# World model de CoinRun

Proyecto final del curso de Aprendizaje Profundo (Maestría UTEC): un **world model** que aprende a simular el juego [CoinRun](https://github.com/openai/procgen) a partir de frames de 64×64 y las acciones del jugador. Una vez entrenado, se puede "jugar" dentro del modelo: el juego real ya no corre y cada frame nuevo lo genera la red.

![Salto sostenido: fila 1 real, filas siguientes modelos](samples/fisica_salto_sostenido.png)

*Salto sostenido durante 32 pasos con el mismo contexto real. La primera fila es procgen real. La última es el modelo de este repo, y las intermedias son versiones anteriores.*

## Cómo funciona

Un autoencoder comprime cada frame a un latente de 4×16×16. Un transformer causal recibe los últimos 16 latentes y las acciones, y predice el siguiente. Ese latente predicho se agrega al contexto y el proceso se repite (rollout autorregresivo). El decoder solo se usa para mostrar el resultado.

```mermaid
flowchart LR
    F["Frame real<br/>64x64x3"] --> E["Encoder"]
    E --> Z["z de los 16 frames<br/>anteriores · 4x16x16"]
    Z --> T["FrameTokenizer<br/>1 token por frame"]
    A["Accion"] --> EMB["Embeddings<br/>accion + posicion + sigma"]
    T --> TR["Transformer causal<br/>4 capas · 8 cabezas · d=512"]
    EMB --> TR
    TR --> H["Cabeza B1 residual<br/>z_t + Delta"]
    H --> ZN["z siguiente"]
    ZN --> D["Decoder"] --> OUT["Frame mostrado"]
    ZN -. "vuelve al contexto" .-> Z
```

| Componente | Archivo | Parámetros |
|---|---|---:|
| Autoencoder convolucional (congelado) | `src/autoencoder.py` | 0.56 M |
| Dinámica: tokenizer, embeddings, transformer y cabeza B1 | `src/dynamics.py` | 15.9 M |

La cabeza **B1** predice el *cambio* Δ y no el frame completo. Si el modelo no sabe qué hacer, tiende a repetir el frame anterior en vez de inventar uno nuevo.

### Las tres ideas que más ayudaron

1. **Ruido de contexto en el entrenamiento** (σ ~ U[0, 0.7]). El modelo aprende a predecir bien aunque su contexto sea imperfecto, como pasa cuando se alimenta de sus propias predicciones.
2. **Fine-tune encadenado.** De cada ventana de 17 frames, el modelo recibe 13 reales y predice 4 pasos seguidos, usando su propia salida como entrada. La pérdida va solo en el último paso. Así se entrena con los mismos errores que comete en la demo.
3. **Datos scripted de procgen real.** Los humanos casi no saltan sostenidamente, casi no retroceden y casi nunca se quedan quietos. Una política de macro-acciones graba esos casos en el juego real.
   - `macro_v1`: salto y retroceso sostenidos.
   - `macro_v2`: quietud y empuje contra paredes de 16 a 48 pasos. Con v2 el modelo dejó de borrar las paredes cuando el personaje se queda quieto.

## Resultados

Error medio (MSE latente normalizado; menos es mejor) del modelo final, `b1_v2_rollout_ft_plain`, frente al modelo base sin fine-tune ni datos scripted:

| Prueba | Base (`b1_big`) | **Final** |
|---|---:|---:|
| Test humano, 8 pasos | 0.370 | **0.271** |
| Test humano, 32 pasos | 0.848 | **0.591** |
| Física: ↑ sostenido (pasos 17–31) | 0.583 | **0.240** |
| Física: ← sostenida | 0.556 | **0.059** |
| Física: vuelta al suelo tras un salto | 0.583 | **0.152** |
| Física: quieto | — | **0.096** |

- **Test humano:** rollouts con las acciones reales de partidas humanas que el modelo no vio.
- **Física:** el modelo y procgen real arrancan del mismo estado y reciben la misma acción sostenida durante 32 pasos; se compara qué predice el modelo con lo que realmente pasa en el juego.

Las dos pruebas se complementan. El test humano casi no tiene saltos sostenidos ni escenas quietas, así que elegir modelo solo por él llevaba a personajes que no vuelven al suelo.

[`arquitectura_actual.html`](arquitectura_actual.html) tiene la explicación completa, con todos los experimentos (difusión, frames ancla, pérdida en cada paso) y por qué se descartaron.

## Instalación

Hacen falta dos entornos, porque procgen solo tiene wheels para x86_64 y Python ≤ 3.10.

**Entorno principal** (entrenamiento, evaluación y demo; Python 3.11, usa MPS, CUDA o CPU):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Entorno de grabación** (procgen). En Mac con Apple Silicon corre bajo Rosetta:

```bash
uv venv -p cpython-3.10-macos-x86_64 .venv_procgen
VIRTUAL_ENV=.venv_procgen uv pip install "procgen==0.10.7" "numpy<2"
```

También se puede grabar en Colab con [`notebooks/grabar_procgen_colab.ipynb`](notebooks/grabar_procgen_colab.ipynb).

> `data/` y `checkpoints/` no están en el repo porque pesan demasiado (unos 2.4 GB entre los dos). Para usar la demo sin entrenar, pide los checkpoints entrenados al equipo y descomprímelos en la raíz del repo.

## Uso

### 1. Datos

```bash
# partidas humanas (ventana interactiva); agrega la sesion a BASE_DIRS en src/data.py
.venv_procgen/bin/python src/record.py --difficulty easy --output-dir data/raw/mi_sesion

# espejo horizontal de las partidas humanas (antes de grabar las scripted)
python src/augment_mirror.py

# datos scripted: van a data/raw/colab_<tag>_<dificultad>/ y se detectan solos
.venv_procgen/bin/python src/record_scripted.py --tag v1 --steps 150000 --seed 1
.venv_procgen/bin/python src/record_scripted.py --tag v2 --policy macro_v2 --steps 150000 --seed 2
```

El split train/val/test se hace por `level_seed`: un nivel y su espejo caen siempre en el mismo split. Las sesiones humanas están listadas en `BASE_DIRS` (`src/data.py`).

### 2. Entrenamiento

```bash
python src/train_ae.py                          # etapa 1: autoencoder
python src/precompute_latents.py                # frames -> latentes (+ norm_stats.npz)
python src/train_dynamics.py --context-noise --tag b1_v2 --epochs 40          # etapa 2
python src/finetune_rollout.py --init-tag b1_v2 --out-tag b1_v2_rollout_ft_plain \
    --rollout-steps 4 --epochs 60                                             # etapa 3
```

Si agregas datos nuevos después, usa `precompute_latents.py --only-missing`: no reescribe la normalización de la que dependen los checkpoints existentes.

### 3. Evaluación

```bash
.venv_procgen/bin/python src/record_physics_probes.py      # una vez: secuencias reales de prueba
python src/eval_physics.py b1_v2_rollout_ft_plain --strips  # física por escenario
python src/eval_action_buckets.py --k 32 b1_v2_rollout_ft_plain  # test humano y scripted
```

### 4. Demo

```bash
python src/demo_pygame.py
```

| Tecla | Acción |
|---|---|
| ← → | moverse |
| ↑ | saltar |
| R | reiniciar con otro contexto real |
| ESC | salir |

La demo arranca con 16 frames reales de una partida de test. A partir de ahí todo lo genera el modelo. Para comparar con otros checkpoints usa `--tags tag1 tag2` y cambia entre ellos con las teclas 1–9.

## Estructura

```
src/
  record.py, record_scripted.py     grabación (humana y scripted)
  augment_mirror.py                 espejo horizontal
  data.py, latent_data.py           carga, split por level_seed, ventanas
  autoencoder.py, train_ae.py       etapa 1
  precompute_latents.py             latentes precalculados
  dynamics.py, train_dynamics.py    etapa 2
  finetune_rollout.py               etapa 3
  record_physics_probes.py          secuencias reales de prueba
  eval_physics.py, eval_action_buckets.py   evaluación
  demo_pygame.py                    demo interactiva
  *_vq.py, *_diffusion.py           experimentos descartados (no los usa el modelo final)
notebooks/                          grabación en Colab
samples/                            imágenes de evaluación
arquitectura_actual.html            arquitectura y resultados detallados
```

## Limitaciones

- **El error se acumula.** A 1 paso es 0.09 y a 8 pasos 0.27. En rollouts largos la imagen se vuelve borrosa.
- **La erosión de escenas quietas está atenuada, no resuelta.** Con empujes muy largos puede reaparecer.
- **Una sola semilla por experimento.** Diferencias de alrededor de 8% entre modelos pueden ser ruido entre corridas.
