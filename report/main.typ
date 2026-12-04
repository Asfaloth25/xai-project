// ---------- Estilo ----------
#set document(title: "Proyecto final de XAI - Máster Universitario de IA", author: "Marcos Garrido Ferrer")
#set page(paper: "a4", margin: (x: 2.6cm, y: 2.6cm), numbering: "1")
#set text(lang: "es", size: 10.5pt)
#set par(justify: true, leading: 0.68em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.6em, below: 0.9em)
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11pt)
#show figure: set block(above: 1.4em, below: 1.4em)
#show figure.caption: set text(size: 9pt)
#show link: set text(fill: rgb("#257de0"))
#set table(
  inset: (x: 8pt, y: 5pt),
  stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
)
#show table: t => block(stroke: (bottom: 0.8pt), t)

// ---------- Título ----------
#align(center)[
  #text(size: 17pt, weight: "bold")[Proyecto final de XAI - Máster Universitario de IA]
  #v(0.2em)
  #text(size: 12pt)[Bottleneck de conceptos para clasificación de animales]
  #v(0.4em)
  #text(size: 11pt, fill: rgb("#666666"))[Marcos Garrido Ferrer]
  #v(0.1em)
  #text(size: 9.5pt)[#link("https://github.com/Asfaloth25/xai-project")[github.com/Asfaloth25/xai-project]]
]
#v(1em)

= Motivación
Los métodos para explicar modelos de imagen suelen dar resultados pobres. Algunos de ellos, como RISE @petsiuk2018rise, devuelven un mapa de calor según la importancia de los píxeles de la imagen de entrada. Sobre el papel, esto puede parecer útil para analizar el comportamiento del modelo a partir de imágenes del dataset, pero (en mi experiencia personal) sólo suelen servir para ver si el modelo identifica un sujeto de interés dentro de una imagen. En caso contrario lo más probable es que se esté fijando únicamente en el contexto. Por ejemplo, para un conjunto de imágenes zoológicas, puede diagnosticar que una red se basa en la presencia de césped para predecir que un animal es una vaca. Más allá de esto, la explicación de estos métodos suele dejar un amplio margen a la imaginación.

La idea que inspiró este proyecto es la siguiente: ¿Sería posible adaptar un modelo tradicional para hacerlo más explicable por naturaleza? Se me ocurrió que, en vez de predecir directamente la etiqueta de una entrada, se podría predecir un vector intermedio de atributos que un humano pudiera no sólo interpretar sino formular por él mismo. Esta idea ya ha sido explorada y se llama _Concept Bottleneck Model_ @koh2020cbm.

Clasificar a través de atributos no es nuevo: Lampert et al. @lampert2014dap ya reconocían animales nunca vistos a partir de una tabla de atributos (_Direct Attribute Prediction_), y Koh et al. @koh2020cbm formalizaron los _Concept Bottleneck Models_ y mostraron que corregir conceptos en test mejora la predicción. Trabajos posteriores evitan anotar los conceptos a mano y los obtienen de modelos de visión y lenguaje como CLIP @yuksekgonul2023posthoc @oikarinen2023labelfree, mientras que otros advierten de que los conceptos aprendidos pueden no significar lo que se pretende @margeloiu2021intended.

En este proyecto describiré las decisiones de arquitectura que he tomado. Además, explicaré cómo he construido un conjunto de datos de fotografías y atributos de animales para entrenar un modelo clasificador zoológico de este tipo.

= Objetivos
La meta de este trabajo es dar respuesta a las siguientes preguntas:

+ En principio, si el modelo entrena bien debería predecir correctamente los atributos de los animales. No obstante, podría tomar algún atajo para aprenderlos. ¿Se fija el modelo en las partes de la imagen relevantes para predecir cada atributo? Y más importante: ¿es capaz de aprender representaciones generalizadas de cada atributo a partir del conjunto de imágenes y anotaciones?

+ La arquitectura de este modelo permite introducir nuevas especies a su base de conocimiento después de entrenarlo, como veremos luego. ¿Es capaz de predecir los atributos de estos nuevos animales y clasificarlos correctamente?

+ Si uno de los atributos predichos es erróneo y un usuario humano se da cuenta y lo corrige, ¿mejoran las predicciones del modelo?

= Conjunto de datos

== Anotaciones de atributos
Inicialmente, partí de una tabla de atributos de animales (Zoo de UCI @forsyth1990zoo) que cuenta con 101 animales y 16 atributos para cada uno. Tras unos pocos experimentos me di cuenta de que requería más atributos, ya que sólo 6 de ellos eran visuales. Los demás eran de contexto (airborne, aquatic) o no visuales (breathes, is\_venomous, is\_domestic). De este modo, añadí 25 atributos visuales de AwA2 @xian2019awa2. Algunos de ellos: patches, spots, stripes, tough\_skin, hooves, paws, claws... Algunos de estos atributos son de color (brown, red, white, black...). Hay animales, como el pato, que pueden tener varios colores (marrón, gris, negro, amarillo y verde). En estos casos, todos los colores que pueden tener están marcados como 1.

Más adelante, acabé añadiendo nuevas especies al conjunto de datos. Extraje 231 de ellas de iNaturalist (#link("https://www.inaturalist.org")[inaturalist.org] @inaturalist), y las anotaciones de sus atributos fueron realizadas por Claude. Cabe preguntarse, por supuesto, si estas anotaciones son correctas. Sobre todo, si uno tiene en cuenta que me fumé 15 pavos en tokens de la API de Anthropic para generarlas. Para verificarlo, generé también anotaciones de los atributos que ya tenía, y estudié la concordancia de éstas con las generadas. Como se puede ver, la mayoría de ellos son iguales al 90% o más:

#figure(image("attribute-concordance.png"), caption: [Concordancia entre Claudio y los atributos originales de Zoo.])

Los atributos en los que discrepan más, por lo que he comprobado manualmente, son los más confusos. Hay que tener en cuenta que algunos son criterios subjetivos (¿A partir de qué dureza decimos que la piel es dura?) y en otros casos el conjunto de datos original no establece una convención clara (el atributo "catsize" se define (sin coñas) como "el animal es igual de grande o más que un gato". Ahora bien, digo yo que hay gatos más grandes que otros, y no se establecen las dimensiones del "gato canónico" en ningún momento. Además, el tamaño de una especie puede tener una desviación típica considerable, y ¿qué se hace ahí?). Por estos motivos, me atrevo a ponerle al dataset sintético la pegatina de calidad "Looks Good To Me"; en adelante, LGTM#sym.trademark.

== Imágenes
Hasta ahora, sólo teníamos un conjunto de anotaciones. El lector avispado se habrá percatado que con esto no es suficiente para entrenar un modelo de clasificación de imágenes. Éstas fueron extraídas de iNaturalist (#link("https://www.inaturalist.org")[inaturalist.org] @inaturalist), después de asegurarme de que cada una tiene una licencia compatible con este trabajo. Me descargué 120 fotos de cada animal y rápidamente vi que muchas eran una basura: estaban en blanco y negro, el animal aparecía de fondo, estaba muerto o la fotografía era del excremento del animal en cuestión. Me siento obligado a mencionar una joya: algún capullo subió una foto de una hamburguesa bajo la categoría de "calf" (ternero). Para corregir esto, descarté las imágenes en escala de grises y utilicé un modelo ya entrenado (YOLO World @cheng2024yoloworld) para descartar las que no tuvieran un animal reconocible o éste cubriera una superficie minúscula de la imagen. Al final, descarté aproximadamente el 30% de las fotos, acabando con unas 24.300. Más adelante probé a recortar las imágenes según las bounding boxes de YOLO para estandarizar el tamaño de los animales, pero comprobé que el rendimiento del modelo era prácticamente idéntico así que deseché la idea.

#figure(image("figures/dataset_calf.jpg", width: 55%), caption: [Fotos de "calf" tras la detección con YOLO-World. Como se puede ver, aún se cuela alguna imagen errónea.])

== Partición
Por supuesto, para el test reservé un puñado de imágenes de cada clase (unas 12 por especie, el 15%). No obstante, dada la naturaleza del modelo aparté 15 de los animales para test y otros 15 para validación. Así, podremos evaluar si el modelo predice bien los atributos de especies desconocidas.


= Descripción del modelo
== Modelo base
He empleado un modelo ResNet-50 @he2016resnet preentrenado en ImageNet-1k @deng2009imagenet como modelo base en vez de partir de cero. Mi idea original era entrenar uno más pequeño desde el principio, pero vi que con el tamaño del conjunto de datos que he formado el modelo no tiene margen a aprender desde cero. En concreto, la ResNet-50 preentrenada alcanza un Top-1 en test del 58%, mientras que una ResNet-18 entrenada únicamente en mi conjunto de datos llega al 32%.

== Cálculo de similitud entre especies
Como he mencionado, la idea del _Concept Bottleneck_ es predecir la serie de atributos de los animales en vez de su especie. Una vez calculada la salida del modelo, en vez de entrenar un decodificador o similar para obtener la predicción del animal, calculo la similitud de esa salida con todos los vectores de atributos del conjunto de datos total (train + test + validación). En el entrenamiento, como la pérdida sólo tiene en cuenta que los atributos predichos sean correctos, sólo hace falta mirar los atributos de la clase correcta y calcular la entropía cruzada con ella.

La similitud se calcula de manera similar: utilizando la entropía cruzada, en este caso con el signo cambiado. Para el número de patas, como hay seis valores posibles hace falta añadir un término adicional (0, 2, 4, 5 u 8. Si te lo preguntabas, la estrella de mar es la única que tiene 5). De esta forma, la verosimilitud queda como:

$ s(x, k) = sum_(j=1)^(A) ( v_(k j) log p_j (x) + (1 - v_(k j)) log(1 - p_j (x)) ) + log q_(ell_k) (x) $

Donde $x$ es la foto, $p_j (x)$ es la probabilidad que da la red de que el atributo $j$
esté presente, $v_(k j) in {0, 1}$ indica si el animal $k$ tiene ese atributo según la
tabla. $ell_k$ es el número de patas del animal $k$ y
$q_(ell_k) (x)$ la probabilidad que da la red a ese número de patas. El animal predicho
es el de mayor similitud $s(x, k)$ entre los candidatos.

De manera indirecta, esta fórmula tiene en cuenta los atributos que aportan más información. Por ejemplo, hay menos especies que tienen pinzas que las que tienen cola. Si la red está segura de que el animal de una fotografía tiene pinzas, al tener esa entrada cercana a 1 es menos probable que escoja la mayoría de filas del dataset. Si el modelo cree que tiene cola, menos de estas filas verán su similitud reducida.

= Métricas del entrenamiento
En primer lugar, para salir de dudas, comparé el rendimiento del modelo preentrenado con uno más pequeño desde cero, en un subconjunto de 68 animales. Como se puede ver, el modelo preentrenado lo hace mejor:

#figure(
  table(
    columns: 3,
    align: (left, center, center),
    table.header([*Modelo*], [*Top-1 (%)*], [*Top-5 (%)*]),
    [Elección al azar (entre las especies de validación)], [6,25], [31,25],
    [ResNet-50 preentrenada], [57,6 ± 1,2], [90,2],
    [ResNet-18 desde cero], [29,3 ± 1,4], [63,1],
  ),
  caption: [Acierto en los 16 animales de test no vistos.
  Media ± desviación típica sobre 3 semillas. Subconjunto de 68 animales.],
)

También me parece interesante comparar el desempeño del modelo entrenado en el conjunto reducido frente al total de 300 animales. Mi hipótesis inicial era que, al disponer de más variedad de especies, el modelo sería capaz de aprender una representación mejor de cada uno de los atributos de manera más generalizada. Y mi hipótesis supuso, como he mencionado, un desembolso de 15 clenchos en la API de Anthropic. De momento, parece que es correcta:

#figure(
  table(
    columns: 3,
    align: (left, center, center),
    table.header([*Tabla de entrenamiento*], [*Top-1 validación (%)*], [*Top-1 test (%)*]),
    [Original (68 animales)], [47,5], [57,6],
    [300 animales], [64,8], [66,5],
  ),
  caption: [Top-1 de la ResNet-50 entre los animales no vistos (15 en validación,
  16 en test) según el número de animales de entrenamiento. Media de 3 semillas.],
)

#figure(image("figures/ext_paired.png", width: 85%), caption: [Diferencia de Top-1 frente a la tabla original, con intervalo de confianza del 95% por animales.])

= Análisis explicativo del modelo
Para este apartado, me decanté por RISE @petsiuk2018rise como método de explicabilidad para las predicciones por atributo. Antes de esto, sopesé utilizar otros métodos, como Grad-Cam @selvaraju2017gradcam e Integrated Gradients @sundararajan2017ig. Para compararlos, realicé una prueba de borrado de las secciones (misma cantidad de píxeles en cada una, por supuesto) que cada modelo consideraba más importante, y las predicciones del modelo se vieron más afectadas al eliminar las secciones de RISE.

#figure(image("figures/faithfulness.png"), caption: [Pruebas de borrado e inserción de píxeles para cada método.])

Estos son algunos de los casos más relevantes que he observado para dar una visión global de cómo funciona el modelo. He escogido uno favorable, otro al azar y otro en el que el modelo toma un atajo sistemático.

#figure(image("figures/rise_pheasant.jpg"), caption: [Caso correcto: faisán.])
- *Caso correcto: faisán.* Todos los mapas caen sobre el faisán y no sobre el fondo. `brown` marca el plumaje del cuerpo, que es lo esperable. Sin embargo, `tail`, `airborne` y `breathes` se concentran en la cabeza y el pecho: la larga cola, que es lo más llamativo de la foto, apenas aparece en el mapa de `tail`. Parece que el modelo reconoce "ave" por la cabeza y deduce de ahí el resto de atributos, en vez de localizar cada uno.

#figure(image("figures/rise_dogfish.jpg"), caption: [Caso promedio: pintarroja.])
- *Caso promedio, pintarroja.* Un caso mixto. "spots" marca justo las manchas del cuerpo y `aquatic` se fija en el animal, no en el agua. Pero `toothed` señala la mitad trasera del cuerpo en lugar de la boca, y `fins` reparte parte de la saliencia fuera de la caja. El modelo acierta los atributos, pero algunos (dientes, huevos, depredador) los deduce de "esto es un tiburón", no de verlos en la imagen.

#figure(image("figures/audit_rise.png", width: 80%), caption: [Fallos: cuernos en el poni y rayas en la serpiente marina.])
- *Fallos, poni y serpiente marina.* Dos fallos sistemáticos, obtenidos con un modelo que no había visto estos animales al entrenar. Al poni le asigna cuernos con probabilidad 1, y RISE muestra que mira las patas y el suelo, no la cabeza. Es un atajo porque muchos otros animales (vaca, antílope, búfalo, cabra) los tienen. En la serpiente marina ocurre lo contrario: las bandas son evidentes, pero el modelo da p ≈ 0,02 a stripes y la saliencia se va al coral y al agua. En conjunto, la saliencia cae un 36% más dentro del animal de lo que le correspondería por área, tanto con 68 como con 300 especies de entrenamiento.

= Corrección humana de atributos
En los casos en los que el modelo falla, ¿podría un experto corregir los atributos más informativos para la decisión y mejorar la predicción por similitud? Para simularlo, sustituyo 1, 3 o 5 de los atributos más relevantes si están mal de una entrada. Los resultados son los siguientes, para el subconjunto de 68 animales:

#figure(
  table(
    columns: 6,
    align: (left, center, center, center, center, center),
    table.header([*Modelo*], [*Sin corregir*], [*1 atributo*], [*3 atributos*], [*5 atributos*], [*5 al azar*]),
    [ResNet-50, tabla original], [57,6], [71,4], [89,0], [95,3], [76,8],
  ),
  caption: [Top-1 (%) en los 16 animales de test tras corregir $k$ atributos según la
  tabla, con un usuario simulado que revisa primero los atributos que deciden la
  elección. La última columna revisa 5 atributos elegidos al azar. Media de 3 semillas. Subconjunto de 68 animales.],
)

#figure(image("figures/intervention.png"), caption: [Top-1 en test según el número de atributos corregidos.])

Por supuesto, esta es una cota superior de la mejora, puesto que un experto también podría equivocarse o discrepar con los valores de la tabla. Se observa claramente cómo se dispara el Top-1 incluso con una única corrección. Para 3 de ellas, alcanza el 89%, frente al 57,6% original.

= Conclusiones
Los _Concept Bottleneck Models_ intentan ser explicables por construcción. No obstante, en este trabajo yo diría que sólo se cumple este objetivo parcialmente: aunque su salida sea más fácilmente interpretable por un humano, algunas de las explicaciones de RISE demuestran que el modelo falla sistemáticamente en algunas de las imágenes, y aprende algún atajo para aprender los atributos. Es interesante ver que, al aumentar el número de especies del conjunto de datos, la precisión del modelo aumenta. En el caso en el que un experto cambia alguna de las características a mano, el desempeño mejora significativamente.

#bibliography("refs.bib", title: "Referencias", style: "ieee")
