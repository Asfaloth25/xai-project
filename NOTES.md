# Notas del proyecto

## Planteamiento actual

Partimos de una imagen. Una CNN preentrenada predice los atributos visuales de [`zoo_visual.csv`](data/processed/zoo_visual.csv). Después se buscan en la tabla las filas más parecidas a esa predicción y se devuelve un top-K de animales. Con métodos de explicabilidad (Grad-CAM y similares) se estudia qué regiones de la imagen pesan en cada atributo.

## Resultados iniciales (01/12/2026, fotos de iNaturalist)

Tras el filtro quedan 4.971 fotos de train, 813 de val_seen, 1.223 de val_unseen y 1.218 de test_unseen; se descarta el 31%. Métricas en `val_unseen` con el mejor `best.pt`. Ojo: la época se elige con val_unseen, así que estas cifras son algo optimistas.

| Modelo | Mejor época | AUC atributos | Top-1 entre los 15 no vistos (azar 6,7%) | Top-5 | Clase | Top-1 entre los 99 |
|---|---|---|---|---|---|---|
| ResNet-18 desde cero | 37/100 | 0,708 | 22,7% | 63,6% | 51% | 1,2% |
| ResNet-50 preentrenada (IN-1k) | 4/15 | 0,854 | 49,4% | 95,5% | 85% | 3,8% |

- **Indicio de fuga del preentrenamiento:** con la ResNet-50, los animales de val_unseen que son clase de ImageNet-1k aciertan 0,67 frente a 0,43 del resto (+0,24). Con la ResNet-18 desde cero, 0,25 frente a 0,20 (+0,05). Son solo 5 animales, así que es un indicio, no una prueba.
- **Atributos no visuales mejor predichos que los visuales.** En la ResNet-50, el AUC es 0,93 para los no visuales (milk, eggs…) y 0,82 para los visuales. La red deduce "da leche" reconociendo que es un mamífero. Los peores son `spots` (por debajo de 0,5), `gray`, `yellow` y `patches`: rasgos finos y anotaciones por animal probablemente ruidosas. Esto conecta con la auditoría de anotaciones.
- **Sesgo hacia los animales vistos.** Al buscar entre los 99, alrededor del 90% de las fotos de animales no vistos se asignan a un animal de train. Es el problema clásico de *generalized zero-shot*; probar a calibrar restando una constante a la puntuación de los animales vistos (*calibrated stacking*).
- Fallos totales: octopus, raccoon, pony y parakeet.
- La ResNet-18 desde cero sobreajusta a partir de la época ~40, y la ResNet-50 a partir de la 4.

## Saliencia (Grad-CAM por atributo, val_unseen, ~390 fotos)

Generada con `scripts/saliency_report.py`. **share** = fracción del mapa dentro de la caja del animal; **box** = fracción de la imagen que ocupa la caja; **ratio** = share/box (1 = mapa uniforme). **r** = correlación media entre los mapas de distintos atributos de la misma foto.

| Modelo | Top-1 entre los 15 no vistos | share / box | ratio | r (todos) | r (visual vs no visual) |
|---|---|---|---|---|---|
| ResNet-50 preentrenada, recorte | 49% | 0,91 / 0,61 | 1,45 | 0,79 | 0,91 |
| ResNet-50 preentrenada, foto completa | 48% | 0,71 / 0,29 | 2,1 | 0,84 | 0,94 |
| ResNet-18 desde cero, recorte | 23% | 0,69 / 0,61 | 1,09 | 0,35 | 0,52 |

- **Preentrenada:** los mapas caen sobre el animal, pero son casi iguales para todos los atributos. Grad-CAM muestra "dónde está el animal", no "dónde está el pelo". Incluso con la foto completa, `aquatic` mira al pez y no al agua (ratio 1,83 frente a 2,1 de media: solo un poco más de contexto).
- **Desde cero:** los mapas sí cambian entre atributos, pero no se concentran en el animal (ratio aprox. 1). `aquatic` y `toothed` se van al fondo (agua, suelo), lo que sugiere atajos de contexto. Ojo: a 128 px, la última capa da mapas de solo 4×4, muy gruesos.
- El recorte frente a la foto completa apenas cambia el acierto (49% frente a 48%).
**Grad-CAM en `layer3`** (`--layer layer3`, mapas 2× más finos; resultados en `saliency/val_unseen_layer3/`):

| Modelo | share / box | ratio | r (todos) | r (visual vs no visual) | Mapas vacíos |
|---|---|---|---|---|---|
| ResNet-50, recorte | 0,80 / 0,61 | 1,22–1,33 | **0,30** (antes 0,79) | 0,34 (antes 0,91) | 2% |
| ResNet-50, foto completa | 0,51–0,62 / 0,29 | 1,34–1,61 | **0,31** (antes 0,84) | 0,34 (antes 0,94) | 1% |
| ResNet-18 desde cero | 0,69 / 0,61 | 1,07 | 0,22 (antes 0,35) | 0,29 | 3% |

- En `layer3` **los mapas sí son específicos de cada atributo**: la correlación baja de 0,8–0,9 a 0,3. En la última capa la información de los atributos ya está mezclada en "qué animal es".
- Ejemplos: en el atún, `fins` marca la aleta caudal y `blue` el cuerpo. En el cangrejo de río sobre piedras, **`claws`, `toughskin` y `brown` se van a una lata de refresco cercana**, un atajo que en `layer4` quedaba tapado.
- Con la foto completa, los atributos no visuales son los más concentrados en el animal (`backbone`, `milk` y `breathes`, con ratio 1,84). Los visuales finos (`longneck`, `blue`, `black`, `longleg`) y `aquatic` (1,08) se reparten mucho más por el fondo.
- Algunos atributos predichos con p > 0,9 dan un mapa vacío en `layer3` (por ejemplo, `tail` del atún). Su evidencia positiva solo aparece en capas posteriores. Es una limitación de Grad-CAM en capas intermedias.
- Siguiente paso: una prueba de borrado (*deletion*). Si se tapan las zonas marcadas, ¿baja de verdad la probabilidad del atributo? Así se comprueba qué capa da explicaciones más fieles.

## Fidelidad de los métodos de saliencia (`scripts/deletion_test.py`)

90 fotos de val_unseen y ~350 pares (foto, atributo) por modelo. AUC de p(f)/p(0) para f entre 0 y 50%. Borrado: más bajo es mejor. Inserción: más alto es mejor. Intervalos de confianza del 95% por bootstrap, de ±0,02 aproximadamente.

| Método | Borrado R50-recorte | Borrado R50-completa | Borrado R18 | Inserción R50-recorte | Inserción R50-completa | Inserción R18 |
|---|---|---|---|---|---|---|
| RISE (logit centrado) | 0,763 | 0,740 | **0,606** | **0,909** | **0,907** | **1,109** |
| Integrated Gradients | **0,686** | **0,684** | 0,783 | 0,751 | 0,792 | 0,902 |
| Grad-CAM layer4 | 0,789 | 0,796 | 0,887 | 0,891 | 0,865 | 0,843 |
| Grad-CAM layer3 | 0,798 | 0,788 | 0,872 | 0,791 | 0,818 | 0,909 |
| Grad-CAM++ layer4 | 0,823 | 0,834 | 0,874 | 0,860 | 0,839 | 0,834 |
| Aleatorio | 0,934 | 0,931 | 0,948 | 0,706 | 0,720 | 0,795 |

- **RISE es el más robusto**: es el primero en inserción en los tres modelos, y en borrado es el primero o el segundo. Necesitó una modificación: usar el logit centrado en vez de la probabilidad, porque las probabilidades están saturadas.
- **Integrated Gradients** gana en borrado con la ResNet-50, pero queda de los últimos en inserción. Encaja con el sesgo conocido de los mapas por píxel: borrar píxeles sueltos rompe la red de forma artificial.
- **Grad-CAM layer4** es un término medio barato con la ResNet-50; con la ResNet-18 (mapas de 4×4) es malo. **layer3 no es más fiel que layer4**, aunque sus mapas sean más específicos por atributo.
- Las pruebas de borrado e inserción favorecen a los métodos de perturbación, como RISE: hay que presentar las dos.

## Pesos de los atributos en la búsqueda (`scripts/matching_variants.py`)

Top-1 entre los 15 animales de val_unseen (azar 6,7%). La calibración y la fiabilidad se ajustan con val_seen.

| Variante | R50-recorte | R50-completa | R18 |
|---|---|---|---|
| **Actual** | **0,494** | 0,476 | **0,227** |
| Rareza (−log frecuencia) | 0,494 | **0,481** | 0,209 |
| Fiabilidad (Gini en val_seen) | 0,491 | 0,476 | 0,226 |
| Calibrada (Platt en val_seen) | 0,447 | 0,426 | 0,184 |
| Calibrada + fiabilidad | 0,450 | 0,432 | 0,177 |
| Calibrada + rareza | 0,428 | 0,436 | 0,153 |

- **Ninguna variante mejora a la actual.** La de rareza empata con la ResNet-50 y empeora con la ResNet-18.
- `pos_weight` sí infla los atributos raros: en fotos que no tienen el atributo, la p media de `stripes` es 0,26, la de `green` 0,23 y la de `tusks` 0,09. Pero **corregirlo empeora el resultado**. La calibración ajustada en animales vistos vuelve las probabilidades más tajantes, y en animales no vistos, donde la red se equivoca más, esa seguridad castiga más los errores. La inflación hace de "colchón".
- Una temperatura global (T entre 0,5 y 5) apenas cambia nada (0,47–0,49).
- **Conclusión:** el cuello de botella son los errores al predecir los atributos de animales nuevos, no cómo se ponderan. Para mejorar hacen falta mejores datos (ImageNet) o mejores anotaciones (auditoría).

## Ideas pendientes

### Auditar las anotaciones con el propio modelo

**Idea:** comprobar si las anotaciones de la tabla se corresponden con las fotos reales. Por ejemplo, si el modelo marca `orange=1` en casi todas las fotos de pingüino (por el pico o por las manchas del pingüino rey), probablemente la tabla esté mal en esa casilla.

**Problema de circularidad:** las etiquetas son por animal, no por foto. Si el modelo se entrena con fotos de pingüino etiquetadas `orange=0`, aprende a "reconocer pingüino → orange=0" y reproduce el error de la tabla. Para que la auditoría funcione, el modelo no debe haber visto ese animal en entrenamiento:

1. **Dejar un animal fuera:** se entrena con todos los animales menos uno (o con k grupos de animales) y se predicen los atributos de las fotos del animal excluido. Así el modelo solo puede basarse en lo que ve, por ejemplo picos naranjas aprendidos de otras aves.
2. **Agregar por animal:** se calcula la media de la predicción de cada atributo sobre todas sus fotos y se compara con la tabla. Se marcan las discrepancias fuertes y consistentes (predicción alta con anotación 0, o al revés).
3. **Distinguir error del dataset de error del modelo con saliencia:**
   - si el mapa de `orange` en el pingüino cae sobre el pico, el problema probablemente está en la anotación;
   - si cae sobre el fondo (un atardecer, por ejemplo), es un atajo del modelo y la anotación probablemente está bien.
4. **Revisión humana** solo de las casillas marcadas, para corregirlas y medir la precisión de la auditoría (qué fracción de las alertas eran errores reales).
5. **Iterar:** corregir la tabla, reentrenar y repetir, comprobando si el rendimiento del modelo mejora.

**Por qué es interesante:**
- Usa la explicabilidad para algo práctico: depurar datos.
- Obliga a definir con precisión qué significa que un rasgo sea "prominente". ¿Un pico naranja pequeño cuenta?
- Es una buena prueba de las 82 filas que anotó Claude, todavía sin revisar.

**Relacionado:** detección de ruido en etiquetas, por ejemplo *confident learning* (Northcutt et al.) y la librería `cleanlab`. Las referencias están citadas de memoria y hay que comprobarlas.

### Partición por animales

La partición está en [`animal_splits.csv`](data/processed/animal_splits.csv): 68 animales de train, 15 de `val_unseen` y 16 de `test_unseen` (el bolsillo). En `test_unseen` han caído varios animales atípicos (penguin, porpoise, slowworm, toad, seal), lo que conviene para probar la generalización. La auditoría de anotaciones (dejar un animal fuera) se hace solo dentro de `train` y `val_unseen`, **nunca con `test_unseen`**.

### Otras tareas

Hecho:
- [x] Descarga de fotos con licencia desde iNaturalist (`scripts/download_images.py`), 120 por animal; descarga reproducible en otra máquina con `scripts/fetch_images.py`.
- [x] Recorte con YOLO-World y filtro (`scripts/detect_animals.py`, `scripts/review_detections.py`).
- [x] Experimento con y sin recorte: barrido `runs/sweep1`, sin diferencia (47,5 frente a 47,0%).
- [x] DGX: repositorio privado en GitHub y scripts de lanzamiento (`scripts/dgx/`).
- [x] Auditoría de anotaciones y correcciones (raccoon spots, gorilla longleg).
- [x] Barrido de 6 configuraciones × 3 semillas.

Pendiente, por orden:
1. [ ] Exportar en la DGX las predicciones del barrido (`scripts/export_preds.py`), subirlas y repetir `scripts/analyze_sweep.py` con las 18 ejecuciones.
2. [ ] Evaluación final en `test_unseen`, **una sola vez**: ResNet-50 con recorte y 15 épocas, y ResNet-18 desde cero con 100 épocas, con 3 semillas cada una; GZSL con el γ* fijado en validación.
3. [ ] Revisión humana de las anotaciones manuales, empezando por las 113 alertas visuales de la auditoría (`runs/audit_20261201-171348/flags.csv`, columnas `decision` y `comment`).
4. [ ] Figuras para el informe: ejemplos de saliencia (capas 3 y 4), curvas de borrado e inserción, hojas de RISE de la auditoría y curva seen–unseen del GZSL.
5. [ ] Redactar el informe.

Opcional:
- [ ] Revisar `data/annotations/zoo_taxa.csv` (frog = Ranidae, crab = Brachyura…).
- [ ] Mapas de saliencia en la inferencia con varios animales (`xai/infer.py`).
- [ ] Animales con filas idénticas en la tabla (bass/chub, catfish/stingray, fruitbat/vampire, lark/skua/wren, mink/puma): son indistinguibles por diseño; explicarlo en el informe o fusionarlos.
- [ ] ImageNet como fuente de fotos: ya no hace falta, el conjunto de iNaturalist funciona.

## Auditoría de anotaciones (DGX, runs/audit_20261201-171348)

8 pliegues × 4 épocas; 83 animales, 3.195 pares (animal, atributo) comprobables.
Acuerdo con la tabla 87,2%; 204 alertas (134 possible_missing, 70 possible_wrong).

- Por grupo: 158 visuales, 28 no visuales (Zoo: domestic, predator, eggs… no se ven en la foto → descartar), 18 de contexto.
- Tasa de alertas visuales por origen: AwA2 9,4% (35 / 17 animales × 22 atributos) vs anotación manual 6,8% (113 / 66 animales × 25).
- Patrones:
  - **Color del fondo**: `blue` en 7 peces/crustáceos (agua), `black` en 8 animales (sombras), `orange` de la jirafa con la evidencia RISE en la sabana.
  - **Atajos de grupo**: pony horns (p = 0,93; RISE en patas y suelo, no en la cabeza), gorilla claws, elephant hooves/horns, scorpion/seasnake eggs (Zoo acierta: vivíparos).
  - **Partes pequeñas**: chicken red, parakeet/gull yellow, duck green, ladybird spots.
  - **Fallo claro del modelo**: seasnake stripes (bandas evidentes, p = 0,08).
  - **Distribución de fotos ≠ animal típico**: termite white (la tabla describe obreras; iNat muestra aladas y soldados oscuros), chicken red (muchas gallinas negras o sedosas).
  - **Errores probables de la tabla**: raccoon spots = 1 (AwA2), raccoon brown = 0, elephant brown = 0 (barro), pike silver = 0, skua white = 0, gorilla longleg = 1.

**Decisión (2026-12-01): la tabla describe el animal típico**, no lo que aparece en las fotos.
Solo se corrigen dos errores claros de AwA2, mediante `awa2_overrides.csv`: raccoon spots 1→0 y gorilla longleg 1→0.
El resto de las alertas visuales (elefante marrón por el barro, termitas aladas, lucio plateado, fondo azul…) se mantienen en la tabla y se presentan en el informe como desajuste foto/anotación y atajos del modelo.
Los entrenamientos anteriores usan la tabla sin estas dos correcciones; el efecto es mínimo (2 de 4.100 celdas), pero conviene reentrenar antes de la evaluación final.

## Barrido de entrenamientos (`runs/sweep1`, 6 configuraciones × 3 semillas)

Top-1 entre los 15 animales de `val_unseen` (media de 3 semillas, última época) e IC 95% por bootstrap sobre animales (`scripts/analyze_sweep.py`, `runs/sweep1/analysis.txt`):

| Grupo | Top-1 | IC 95% | Top-1 vistos (val_seen) | GZSL H (γ=0 → γ*) |
|---|---|---|---|---|
| r50_crop_e15 | 47,5 | [28,0, 68,1] | 72,2 | 3,8 → 44,1 |
| r50_crop_e30 | 47,2 | [27,4, 67,4] | 77,0 | 3,6 → 45,4 |
| r50_full_e15 | 47,0 | [28,2, 66,3] | 72,2 | 4,0 → 43,0 |
| r50_full_e30 | 46,9 | [27,6, 67,3] | 76,2 | 3,0 → 44,2 |
| r18_scratch_e100 | 21,7 | [12,6, 31,2] | 29,7 | 2,5 → 15,1 |
| r18_scratch_e300 | 21,7 | [11,6, 32,3] | 34,7 | 2,4 → 16,5 |

- Ni el recorte ni más épocas cambian el acierto con animales nuevos; más épocas solo suben el de los vistos (memorización).
- La desviación entre semillas (±0,5–1,6) es diminuta frente al IC por animales (±20): la incertidumbre la pone qué animales caen en validación.
- Calibrated stacking multiplica por ~11 la H del GZSL.
- La similitud de filas de la tabla **no** explica los fallos: Spearman(acierto, distancia a la fila más parecida) entre −0,07 y −0,36, nunca significativo. Excepción: tuna/herring (2 atributos).

## Evaluación final en `test_unseen` (`runs/final`, una sola vez, 2026-12-03)

Protocolo fijado antes (`runs/final/protocol.json`, commit 8509d44): modelos r50_crop_e15 y r18_scratch_e100 del barrido, 3 semillas, γ* elegido en validación (≈9,2).

| Modelo | Top-1 / 16 (azar 6,2%) | IC 95% animales | Top-5 | ImageNet-1k (cavy, lynx, penguin) / resto | GZSL γ=0: vistos / nuevos / H | GZSL γ*: vistos / nuevos / H |
|---|---|---|---|---|---|---|
| ResNet-50 preentrenada | 57,6 ± 1,2 | [38,1, 75,1] | 90,0 | 41,2 / 62,3 | 72,2 / 0,8 / 1,7 | 54,8 / 18,6 / 27,7 |
| ResNet-18 desde cero | 29,3 ± 1,4 | [16,9, 42,5] | 63,0 | 19,2 / 32,1 | 29,7 / 0,6 / 1,2 | 18,9 / 7,5 / 10,8 |

- El test sale algo mejor que validación (57,6 frente a 47,5), dentro del IC: los 16 animales del test son algo más fáciles.
- **La fuga por ImageNet no se confirma**: en test los 3 animales de ImageNet-1k aciertan *menos* que el resto, con los dos modelos. Con 3 animales (y 5 en validación, donde salía lo contrario) no se puede concluir nada; cavy y penguin son difíciles para ambos.
- γ* transfiere solo en parte: la H en test (27,7) es bastante menor que en validación (44,1). Además, el acierto con vistos se mide en las mismas fotos de val_seen con las que se eligió γ*, así que es algo optimista.
- Fallos: seal (0,5%, → porpoise), clam (0,6%), seawasp (5,1%), penguin (12,8%), aardvark (17,9%, → lynx). Solo seal→porpoise y aardvark→lynx son la fila más parecida de la tabla; Spearman(acierto, distancia) = 0,30 (p = 0,25) y 0,07 (p = 0,78): de nuevo la tabla no explica los fallos.

## Ampliación: anotación automática con Claude desde Wikipedia (`scripts/annotate_wikipedia.py`)

Claude Opus 5.5 (lote, effort medium) lee el artículo de Wikipedia de cada animal y devuelve los 41 atributos + patas, con cita del artículo cuando la hay. Validación sobre los 99 animales de Zoo (`scripts/compare_llm_annotations.py`, `data/annotations/llm/zoo_agreement.txt`):

- Acuerdo global 93,1% (κ 0,83); atributos de Zoo 96,3% (κ 0,92); visuales 91,2% (κ 0,71); patas 94,9%.
- Frente a AwA2 (referencia humana independiente): 88,5% (κ 0,73). Frente a las filas manuales: 91,7%, pero **esas filas también las anotó Claude**, así que no es una comparación independiente.
- Claude marca más colores y rasgos que la tabla: white 29→46, black 31→45, claws 28→49, bulbous 17→35, orange 4→15, stripes 5→16.
- Coste del lote de 99 animales: unos 4 $.

## Más animales de entrenamiento (`runs/sweep2`, 2026-12-04)

231 especies nuevas de iNaturalist (`scripts/select_species.py`), anotadas por Claude, 120 fotos cada una. Tablas: 150 = 68 de Zoo + 82 nuevas; 300 = 68 + 231; 68llm = los mismos 68 de entrenamiento con las etiquetas de Claude (control: cambia solo el anotador). Los 31 animales reservados conservan su fila original en todas las tablas, así que la evaluación es idéntica.

ResNet-50, 15 epochs, 3 semillas, top-1 en val_unseen (15 animales), comparación pareada por animal con la tabla original (`scripts/compare_tables.py`, `runs/sweep2/compare_tables.txt`):

| Tabla | top-1 | diferencia [IC 95% pareado] | mejoran / empeoran | Wilcoxon p |
|---|---|---|---|---|
| original (68) | 47,5 | — | — | — |
| 68llm | 50,3 | +2,8 [−8,2, +15,5] | 7 / 7 | 0,60 |
| 150 | 57,4 | +9,9 [+0,8, +22,5] | 9 / 2 | 0,048 |
| 300 | 64,8 | +17,3 [+5,1, +31,5] | 12 / 3 | 0,007 |

- Más animales mejora el ranking de forma monótona; cambiar solo de anotador no tiene efecto claro. La mejora viene de tener más animales, no de las etiquetas de Claude.
- La AUC media de los atributos no cambia (84,5–84,6, frente a 85,9 con la tabla original). Cada atributo no se predice mejor de media, pero el ranking sí mejora.
- La mejora se concentra en pocos animales: hamster +72 (en la tabla 300 entran rata, ratón, ardilla y ardilla listada: roedores de otras familias, permitidos por la regla de exclusión por familia), parakeet +61/+68 (no hay loros entre las especies nuevas), raccoon +33. Octopus y pony siguen casi a 0 en todas las tablas.
- La precisión en los animales vistos baja (72 → 58 en la tabla 300), porque hay que distinguir entre 299 animales en vez de 68. La columna GZSL tampoco es comparable entre tablas.
- Ya hemos mirado val_unseen muchas veces. La confirmación debe ser una evaluación preregistrada en test_unseen (300 frente a 68), indicando en la memoria que el test ya se usó una vez.
- Pendiente: los ResNet-18 de sweep2.

### Segunda evaluación en test (`runs/final2`, 2026-12-04, segunda vez que se mira test_unseen)

Protocolo fijado antes (commit ec5444c). Hipótesis principal: 300 > original. ResNet-50, 3 semillas, top-1 entre los 16 animales de test, comparación pareada por animal con el modelo de la tabla original:

| Tabla | top-1 test | diferencia [IC 95% pareado] | mejoran / empeoran | Wilcoxon p | (val) |
|---|---|---|---|---|---|
| original | 57,6 | — | — | — | 47,5 |
| 68llm | 67,6 | +10,0 [+2,8, +19,6] | 11 / 1 | 0,002 | +2,8 |
| 150 | 57,8 | +0,2 [−11,5, +11,2] | 10 / 3 | 0,17 | +9,9 |
| 300 | 66,5 | +8,9 [−6,3, +25,4] | 9 / 3 | 0,083 | +17,3 |

- **La hipótesis principal no se confirma**: +8,9 puntos, pero el IC incluye el 0.
- En test, lo que mejora de forma significativa es cambiar de anotador (68llm), justo al revés que en validación. Con 15–16 animales por conjunto, el resultado depende mucho de qué animales tocan.
- Conclusión honesta: las tres variantes son iguales o mejores que la tabla original en los dos conjuntos (de +0 a +17), pero con estos datos no se puede separar el efecto de "más animales" del de "etiquetas de Claude".
- Por animal (test, original → 300): mejoran mucho seawasp 5→63, cavy 27→84, slowworm 31→79, penguin 13→58; empeoran pheasant 78→41 y haddock 66→30, que en 68llm no empeoran (82, 73). Seal sigue a 0. Los ImageNet-1k pasan de 41 a 79 con la tabla 300.
- GZSL con γ* de validación: H 27,7 (original) → 35,8 (300), 39,1 (68llm).

## Corrección humana de atributos (*test-time intervention*, `scripts/intervention.py`)

Simulación en test_unseen (ranking entre los 16 animales de test, media de 3 semillas). Un usuario examina k atributos de cada foto y los fija a su valor real de la tabla (usuario oráculo: es una cota superior). Orden en que mira los atributos: el que más separa al primer candidato del segundo (diferencia de log-verosimilitud, recalculada tras cada corrección; no necesita conocer el animal real), el más dudoso (p cerca de 0,5) o al azar. `legs` no se corrige. Figura `report/figures/intervention.png`.

| Modelo | k = 0 | k = 1 | k = 3 | k = 5 | k = 5, al azar |
|---|---|---|---|---|---|
| ResNet-50, tabla original | 57,6 | 71,4 | 89,0 | 95,3 | 76,8 |
| ResNet-50, tabla 300 | 66,5 | 83,2 | 92,7 | 97,2 | 82,6 |
| ResNet-18, tabla original | 29,3 | 38,7 | 57,9 | 72,4 | 49,2 |

- Mirar primero los atributos que deciden la elección es mucho mejor que mirarlos al azar o por incertidumbre: con 3 correcciones, la ResNet-50 pasa del 58% al 89%.
- Los animales que el modelo casi nunca acierta se recuperan con pocas correcciones: seal 0,5 → 59 (k = 3), clam 0,6 → 88, seawasp 5 → 66.
- La ResNet-18 necesita muchas más correcciones: sus atributos están peor predichos en general, no solo uno o dos.
- Es la tercera vez que se usan las predicciones de test, pero aquí no se elige ni ajusta nada.

## RISE en test: ¿más animales hacen que el modelo mire al animal? (`saliency/test_unseen_rise`)

RISE (1000 máscaras, fondo difuminado) sobre las 400 fotos de test_unseen, semilla 0 de la ResNet-50 con la tabla original y con la tabla de 300. Para cada par (foto, atributo positivo bien predicho): `share` = fracción de la saliencia dentro de la caja del animal; `ratio` = share / área de la caja (1 = igual que un mapa uniforme).

| Grupo de atributos | share original | share 300 | ratio original | ratio 300 |
|---|---|---|---|---|
| visuales | 0,76 | 0,77 | 1,36 | 1,35 |
| de contexto | 0,74 | 0,73 | 1,38 | 1,35 |
| no visuales | 0,78 | 0,78 | 1,37 | 1,37 |

- Los dos modelos concentran la saliencia en el animal (ratio ≈ 1,36: un 36% más de lo que tocaría por área), pero en la misma medida. Comparando las mismas fotos (384), la diferencia media de share es −0,0003 (Wilcoxon por foto p = 0,71); por animal, entre −4 y +3 puntos (p = 0,98).
- Por pares (foto, atributo) sale p < 0,001 con una diferencia mediana de −0,004, pero los atributos de una misma foto no son independientes y la diferencia es despreciable: no se interpreta.
- Los atributos no visuales (`milk`, `eggs`, `breathes`) se miran igual de dentro del animal que los visuales: el modelo los deduce del aspecto del animal, como se esperaba.
- Lo único que cambia algo: los mapas de distintos atributos de una misma foto se parecen menos con la tabla 300 (Pearson mediano 0,51 → 0,47; visuales frente a no visuales 0,64 → 0,54). Podría indicar mapas algo más específicos por atributo, pero es una sola semilla y sin intervalo.
- Conclusión: la mejora de exactitud con más animales (+8,9 en test, no significativa) no viene de mirar más al animal.
