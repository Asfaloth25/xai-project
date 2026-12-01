# Datos

## `processed/zoo_visual.csv`

La tabla Zoo de UCI (101 animales, 16 atributos, 7 clases) ampliada con **25 atributos visuales**: 22 de AwA2 y 3 colores que AwA2 no tiene. Se regenera con:

```bash
python scripts/build_zoo_visual.py
```

Columnas: `animal_name`, los 16 atributos de Zoo, los 22 de AwA2 (en el orden de `annotations/visual_attributes.txt`), los 3 extra (en el orden de `annotations/extra_attributes.txt`), `type`, `type_name` y `visual_source`.

Cada atributo visual es **una columna 0/1**. Un animal puede tener varios a 1; por ejemplo, el pingüino tiene `black=1` y `white=1`.

### Atributos añadidos

- **Colores de AwA2:** black, white, blue, brown, gray, orange, red, yellow
- **Colores extra, no existen en AwA2:** green, pink, silver. *silver* es el plateado metálico de los peces; *gray* queda para el gris mate.
- **Patrones:** patches, spots, stripes
- **Forma y piel:** toughskin, bulbous, lean
- **Partes del cuerpo:** hands, hooves, paws, claws, horns, tusks, longleg, longneck

Atributos de AwA2 que se dejaron fuera y por qué:

- *furry*, *hairless* y *tail*: repiten *hair* y *tail* de Zoo.
- *flippers*: repite *fins*.
- *big* y *small*: dependen de la escala, igual que *catsize*.
- *pads* y los cuatro tipos de dientes: casi nunca se ven en una foto.

### Origen de los valores (`visual_source`)

| Fuente | Filas | Detalle |
|---|---|---|
| `awa2` | 15 | El animal es una clase de AwA2; se copia su matriz binaria tal cual. |
| `awa2_proxy` | 4 | Se toma una clase muy cercana: pony→horse, calf→cow, fruitbat y vampire→bat. |
| `manual` | 82 | Anotadas en `annotations/zoo_visual_manual.csv` **por Claude, a partir de conocimiento general. Pendientes de revisión humana.** |

Los valores ausentes de AwA2 (−1 en la matriz continua) se resuelven en `annotations/awa2_overrides.csv`; solo afecta a cuatro colores de *antelope*. El mismo fichero recoge dos correcciones de errores de AwA2 detectados en la auditoría de anotaciones (*raccoon spots* y *gorilla longleg*, ambos a 0). Si aparece un valor ausente sin corrección, el script falla.

En las filas `awa2` y `awa2_proxy`, los colores extra valen 0 salvo que `awa2_overrides.csv` diga otra cosa. Ninguno de esos 19 mamíferos es verde, rosa ni plateado.

### Criterio de anotación manual

Un atributo vale 1 si es un rasgo **prominente de un adulto típico**. Para entradas genéricas se fijó un representante, que figura en la columna `note` (bear = oso pardo, pussycat = gato atigrado, duck = ánade real…). Las convenciones son:

- Las astas cuentan como *horns*, igual que en AwA2 con *deer*.
- Las pinzas de crustáceos y escorpiones cuentan como *claws*.
- *toughskin* incluye caparazones, exoesqueletos duros, escamas de reptil y pieles gruesas.

### Limitaciones conocidas

- **No hay columna para el morado**, porque ningún animal de Zoo lo tiene como color principal.
- *girl* no tiene ningún color, porque la piel y la ropa varían.
- **Los umbrales no son iguales en todas las filas.** AwA2 binariza su matriz continua por la media global, lo que da valores discutibles: *dolphin* = blue, o *gorilla* y *bat* = toughskin. Las filas manuales siguen el criterio de prominencia anterior.
- Siguen siendo indistinguibles por atributos visuales: bass/chub, catfish/stingray, fruitbat/vampire, lark/skua/wren y mink/puma.

### Animales excluidos

Se quitan de la tabla los animales de `annotations/excluded_animals.csv`. De momento solo es *girl*, porque añadía ruido. La tabla queda con 100 filas y 99 animales, ya que *frog* aparece dos veces.

## `processed/animal_splits.csv`

La partición se hace **por animales, no por imágenes**. Se regenera con:

```bash
python scripts/make_animal_splits.py
```

| Split | Animales | Uso |
|---|---|---|
| `train` | 68 | Sus imágenes se usan para entrenar. Más adelante se dividirán otra vez, por imagen, en train y val. |
| `val_unseen` | 15 | Animales que el modelo no ve en entrenamiento. Sirven para elegir modelos y comprobar la generalización durante el desarrollo. |
| `test_unseen` | 16 | **El "bolsillo".** No se usan para entrenar ni para tomar ninguna decisión; solo para la evaluación final. |

Las restricciones de la partición son:

- Se estratifica por clase de Zoo, y cada clase tiene al menos un animal en `test_unseen`.
- Los animales con vectores visuales idénticos (bass/chub…) van siempre juntos.
- Cada atributo visual tiene al menos 2 animales positivos en `train`, o todos sus positivos si tiene menos. Además, todos los valores de `legs` aparecen en `train`.

**La partición se congela en cuanto haya imágenes.** No se debe regenerar después de haber mirado resultados en `test_unseen`. Si cambian las anotaciones, el script podría producir otra partición.

## `raw/`

Copias sin modificar de los datos originales:

- `zoo/`: UCI Zoo, licencia CC BY 4.0.
- `awa2/`: el paquete base de AwA2, con clases, atributos y matrices (cvml.ista.ac.at/AwA2).
