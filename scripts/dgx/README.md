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

En git **no** van las imágenes (`data/images/`, ~1,7 GB), los pesos (`*.pt`, `models/`) ni `runs/`. Las imágenes se pueden copiar desde el portátil, si hay SSH:

```bash
rsync -av ~/XAI_project/data/images/ USUARIO@SERVIDOR:XAI_project/data/images/
```

O volver a descargarlas en la DGX, si tiene Internet. Ojo: iNaturalist puede devolver fotos distintas a las de ahora, y `data/processed/detections.csv` y la auditoría a medias se refieren a las fotos concretas del portátil. Si las descargas de nuevo, hay que repetir la detección con `scripts/detect_animals.py`.

```bash
uv run python scripts/download_images.py
```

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

El código y `data/processed/` llegan con `git clone` (apartado 2); las imágenes, con `rsync` o descargándolas de nuevo. La auditoría a medias no está en git; si quieres terminarla en vez de empezar de cero, cópiala desde el portátil:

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
