# Ejecutar en la DGX

## Qué es SLURM

La DGX la comparte mucha gente, así que nadie ejecuta sus programas directamente en ella. Lo que haces es enviar un **trabajo** (*job*): un script que dice qué ejecutar y qué recursos necesita (GPUs, CPUs, memoria, tiempo). **SLURM** es el gestor de colas que reparte las GPUs. Pone tu trabajo en la cola, lo ejecuta cuando hay recursos libres y guarda la salida en un fichero de log.

| Comando | Para qué |
|---|---|
| `sbatch script.sbatch` | Enviar un trabajo a la cola |
| `squeue -u $USER` | Ver tus trabajos (PD = esperando, R = ejecutándose) |
| `scancel <id>` | Cancelar un trabajo |
| `sinfo` | Ver las particiones (grupos de máquinas) y su estado |
| `srun --gres=gpu:1 --pty bash` | Abrir una terminal interactiva con una GPU, para pruebas |

## 1. Averiguar cómo está configurado tu clúster

Abre una terminal en la interfaz de VS Code de la DGX y ejecuta esto, una a una:

```bash
hostname
```

```bash
nvidia-smi
```

```bash
sinfo
```

```bash
which sbatch uv git
```

```bash
curl -sI https://pypi.org | head -1
```

Con eso sabremos cuatro cosas:

- **Si `nvidia-smi` muestra GPUs en esa terminal**, la interfaz de VS Code ya se está ejecutando dentro de un trabajo con GPU. En ese caso puedes lanzar el entrenamiento directamente, sin `sbatch`.
- **Qué particiones hay**, según `sinfo`. Si existe más de una, habrá que descomentar `--partition` en `train.sbatch`.
- **Si hay `uv` y `git`.**
- **Si hay acceso a Internet**, necesario para instalar paquetes y descargar imágenes.

Pégame la salida de esos comandos y ajusto `train.sbatch`.

## 2. Preparar el proyecto (una sola vez)

Si no hay `uv`, se instala en tu usuario sin permisos de administrador:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

El código está en un repositorio privado de GitHub: <https://github.com/Asfaloth25/xai-project>. Para clonarlo en la DGX hace falta autenticarse una vez. Lo más sencillo es crear un *token* en GitHub (Settings → Developer settings → Personal access tokens, con permiso de lectura sobre ese repositorio) y usarlo como contraseña al clonar:

```bash
git clone https://github.com/Asfaloth25/xai-project.git XAI_project
```

Para traer cambios posteriores, desde la carpeta del proyecto:

```bash
git pull
```

En git **no** van los ficheros de las fotos (~1,7 GB), los pesos (`*.pt`, `models/`) ni `runs/`. Lo que sí va es el `meta.csv` de cada animal, con la URL exacta de cada foto. Con él, este script descarga en la DGX **las mismas fotos** que hay en el portátil (no vuelve a buscar en iNaturalist), así que `detections.csv` y los resultados siguen siendo válidos:

```bash
uv run python scripts/fetch_images.py
```

Tarda unos minutos y muestra el progreso. Si se corta o falla alguna foto, vuelve a ejecutarlo: solo descarga las que faltan.

## 3. Lanzar un entrenamiento

Desde la carpeta del proyecto en la DGX:

```bash
sbatch scripts/dgx/train.sbatch
```

Para seguir el log mientras se ejecuta:

```bash
tail -f runs/slurm/xai-train_<id>.log
```

Los resultados (métricas, configuración y pesos) quedan en `runs/`, igual que en local.

## 4. Auditoría de anotaciones

Necesita en la DGX estas carpetas del proyecto:

- `data/images/` (~1,7 GB);
- `data/processed/` (tabla, partición y detecciones);
- y, para terminar la auditoría que quedó a medias, `runs/audit_20261201-144813/` (~450 MB, con los pliegues 1 a 5 ya entrenados).

El código y `data/processed/` llegan con `git clone` (apartado 2); las imágenes, con `scripts/fetch_images.py`. La auditoría a medias no está en git; si quieres terminarla en vez de empezar de cero, cópiala desde el portátil:

```bash
rsync -av ~/XAI_project/runs/audit_20261201-144813 USUARIO@SERVIDOR:XAI_project/runs/
```

En la DGX, para terminarla (solo entrena los pliegues 6 a 8, unos minutos):

```bash
RESUME=runs/audit_20261201-144813 sbatch scripts/dgx/audit.sbatch
```

O para hacer una auditoría nueva desde cero (8 pliegues):

```bash
sbatch scripts/dgx/audit.sbatch
```

Los resultados quedan en `runs/audit_<fecha>/`: `flags.csv` (alertas para revisar), `summary.txt` y `sheets/` (mapas de RISE). El progreso se ve con `uv run python -m xai.status` o con `tail -f runs/slurm/xai-audit_<id>.log`.

## 5. Barrido de entrenamientos

`scripts/sweep.py` entrena 6 configuraciones × 3 semillas (18 entrenamientos, unas 2–3 horas en la DGX) y resume la media ± desviación de cada una sobre `val_unseen`. Nunca toca `test_unseen`.

| Grupo | Modelo | Épocas |
|---|---|---|
| `r50_crop_e15`, `r50_crop_e30` | ResNet-50 preentrenada, recorte YOLO | 15 / 30 |
| `r50_full_e15`, `r50_full_e30` | ResNet-50 preentrenada, foto entera | 15 / 30 |
| `r18_scratch_e100`, `r18_scratch_e300` | ResNet-18 desde cero, 128 px | 100 / 300 |

Si la terminal ya tiene GPU, desde la carpeta del proyecto:

```bash
nohup uv run python -u scripts/sweep.py > sweep.log 2>&1 &
```

O por SLURM:

```bash
sbatch scripts/dgx/sweep.sbatch
```

Si se corta, el mismo comando lo reanuda: se salta los entrenamientos terminados. Para ver en qué va, `tail -3 sweep.log` muestra qué entrenamiento está haciendo (`[i/18]`) y `uv run python -m xai.status` cuánto le queda a ese entrenamiento.

Al terminar, el resumen queda en `runs/sweep1/summary.txt`. Para subirlo (solo los resúmenes, no los pesos):

```bash
git add -f runs/sweep1/summary.txt runs/sweep1/runs.csv runs/sweep1/*/metrics.json runs/sweep1/*/config.yaml
```

## 6. Evaluación final (una sola vez)

`scripts/final_eval.py` evalúa en `test_unseen` (los 16 animales reservados) los modelos del barrido `r50_crop_e15` y `r18_scratch_e100`, con 3 semillas cada uno. No reentrena nada. Antes de tocar el test fija y guarda el γ de cada modelo, elegido en validación, en `runs/final/protocol.json`. Si ya existe `runs/final/results.txt`, se niega a ejecutarse otra vez.

Requisito: haber ejecutado `scripts/export_preds.py runs/sweep1/*/` (apartado 5).

Primero, una comprobación sin tocar el test (usa `val_unseen` en su lugar):

```bash
uv run python scripts/final_eval.py --dry-run
```

Si termina sin errores, la evaluación de verdad:

```bash
uv run python scripts/final_eval.py
```

Para subir los resultados:

```bash
git add -f runs/final runs/sweep1/*/preds_last_test_unseen.npz
```

## 7. Ampliación: más animales de entrenamiento (sweep2)

Las tablas ampliadas (`data/processed/zoo_visual_{150,300,68llm}.csv`) ya están en el repositorio. Solo faltan las fotos de las 231 especies nuevas, y se descargan directamente en la DGX: unos 8 s por especie en paralelo, alrededor de 30 min en total. Se puede reanudar si se corta.

```bash
git pull
```

```bash
uv sync
```

```bash
uv run python scripts/download_images.py --new
```

Detección de animales en las fotos nuevas. Reanuda: solo procesa las que faltan en `detections.csv`.

```bash
uv run python scripts/detect_animals.py
```

Barrido: 6 grupos (ResNet-50 y ResNet-18 con las tablas 68llm, 150 y 300) × 3 semillas.

```bash
nohup uv run python -u scripts/sweep.py --sweep sweep2 > sweep2.log 2>&1 &
```

Progreso y tiempo restante:

```bash
uv run python scripts/sweep.py --sweep sweep2 --summary-only
```

Al terminar, predicciones y análisis:

```bash
uv run python scripts/export_preds.py runs/sweep2/*/
```

```bash
uv run python scripts/analyze_sweep.py runs/sweep2/*/
```

Para subir las fotos nuevas (solo los `meta.csv`), las detecciones y los resultados:

```bash
git add data/images/*/meta.csv data/processed/detections.csv
```

```bash
git add -f runs/sweep2/summary.txt runs/sweep2/runs.csv runs/sweep2/analysis.txt runs/sweep2/per_animal.csv runs/sweep2/*/metrics.json runs/sweep2/*/config.yaml runs/sweep2/*/preds_last_val_*.npz
```

```bash
git commit -m "sweep2: fotos de las especies nuevas, detecciones y resultados" && git push
```

## 8. Segunda evaluación en test (tabla 300, `runs/final2`)

Evalúa en `test_unseen` los ResNet-50 de sweep2 (tablas 300, 150 y 68llm) y los compara, animal por animal, con el modelo de la tabla original. La hipótesis principal (300 frente a la original) está fijada en `scripts/final_eval.py` antes de mirar el test. No reentrena nada. Primero, la comprobación en seco:

```bash
uv run python scripts/final_eval.py --eval final2 --dry-run
```

Luego, la evaluación de verdad, que solo se puede ejecutar una vez:

```bash
uv run python scripts/final_eval.py --eval final2
```

```bash
git add -f runs/final2 runs/sweep2/r50*/preds_last_test_unseen.npz && git commit -m "Segunda evaluación en test: tabla 300" && git push
```
