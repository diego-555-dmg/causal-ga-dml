# Formalización del pipeline

Complementa al README: aquí se justifica cada pieza del procedimiento.

## 1. Marco causal estructural

Un modelo causal estructural es una tupla $M = \langle U, V, F, P(U)\rangle$ donde cada
$V_i \in V$ se genera como $V_i = f_i(\mathrm{Pa}_i, U_i)$. El grafo inducido es un DAG $G$.

El efecto de $do(T = t)$ sobre $Y$ es identificable si existe un conjunto $Z$ que cumpla
el **criterio de la puerta trasera**: ningún nodo de $Z$ desciende de $T$, y $Z$ bloquea
todo camino entre $T$ e $Y$ que empiece con una flecha hacia $T$. Entonces
$$P(y \mid do(t)) = \sum_z P(y \mid t, z)\,P(z).$$

El conjunto de padres $\mathrm{Pa}(T)$ cumple siempre el criterio en un DAG causal. Por
eso descubrir la estructura equivale a descubrir un conjunto de ajuste, y la calidad del
descubrimiento puede medirse en lo que importa para la identificación: si
$\mathrm{Pa}(T)$ estimado contiene los confusores verdaderos y excluye a los
descendientes de $T$.

## 2. Datos y codificación

La red ALARM tiene variables categóricas. Para aplicar un score gaussiano, cada categoría
se codifica como un entero según su orden natural (`ZERO` < `LOW` < `NORMAL` < `HIGH`;
`FALSE` < `TRUE`). `INTUBATION` es nominal y conserva el orden declarado en la red.

En esa escala, el tratamiento `CO` y el resultado `BP` toman los valores 0, 1 y 2. El
parámetro que estima el DML es la pendiente parcial de `BP` sobre `CO`. Su valor exacto,
calculado por inferencia exacta en la red (`truth.py`), es **0,507** al ajustar
por los padres de `CO` y 0,433 sin ajuste. Las medias de intervención son
$E[BP \mid do(CO)]$ = 0,259 (LOW), 0,831 (NORMAL)
y 1,269 (HIGH).

## 3. Score gaussiano BIC descomponible

Para un nodo $X_i$ con padres $\mathrm{Pa}_i$:

$$\mathrm{score}(X_i \mid \mathrm{Pa}_i) = -\frac{n}{2}\log \hat{\sigma}^2_{i \mid \mathrm{Pa}_i} - \frac{\lambda}{2}\,k\,\log n,
\qquad k = |\mathrm{Pa}_i| + 1$$

La varianza residual se obtiene por complemento de Schur sobre la matriz de covarianza
$S$ de las variables estandarizadas:

$$\hat{\sigma}^2_{i \mid \mathrm{Pa}_i} = S_{ii} - S_{i,\mathrm{Pa}}\,S_{\mathrm{Pa},\mathrm{Pa}}^{-1}\,S_{\mathrm{Pa},i}$$

- **Descomponibilidad.** El score global es la suma de los locales.
- **Costo independiente de $n$.** Tras calcular $S$ una vez, cada evaluación cuesta
  $O(|\mathrm{Pa}|^3)$. En la corrida de referencia el AG hizo
  31,049 evaluaciones de score.
- **Equivalencia en score.** Dos DAG de la misma clase de equivalencia de Markov tienen
  el mismo score. Por eso los empates son frecuentes y deben resolverse con una regla
  fija (sección 8).

Con $\lambda = 1$ se recupera el BIC clásico. Se usa $\lambda = 3,5$ para
reducir los falsos positivos estructurales.

## 4. Algoritmo genético basado en ordenamientos

Cada individuo es una permutación $\pi$ de los nodos. Dado $\pi$, los padres de cada nodo
se eligen por avidez entre sus predecesores, hasta un grado de entrada máximo de
4. La aciclicidad se cumple por construcción.

| Operador | Elección | Razón |
|---|---|---|
| Cruce | Order Crossover (OX), $p = 0,90$ | Preserva la permutación sin reparación |
| Mutación | Intercambio de dos posiciones, $p = 0,30$ | Perturbación local mínima |
| Selección | Torneo de tamaño 3 | Presión selectiva moderada |
| Elitismo | 2 individuos | El mejor individuo nunca empeora |

## 5. Métodos de referencia

- **Hill-Climbing.** Mismo score; adición, borrado e inversión de aristas desde el grafo
  vacío. Aísla el efecto de la estrategia de búsqueda.
- **PC-stable.** Test Fisher-z ($\alpha = 0,01$, condicionante máximo
  3). El esqueleto usa las adyacencias fijadas al inicio de cada nivel
  (Colombo y Maathuis, 2014); luego se orientan los colisionadores y se aplican las
  reglas de Meek (1995). El resultado es un CPDAG. Para derivar un conjunto de ajuste
  con la misma regla que los demás métodos, el CPDAG se extiende a un DAG (Dor y Tarsi,
  1992). Las aristas que el CPDAG deja sin orientar no son identificables; la elección
  entre extensiones es arbitraria y se mide repitiendo la extensión en orden inverso.
- **Búsqueda aleatoria.** Evalúa 2,400 ordenamientos al azar, tantos como individuos
  evalúa el AG, con la misma decodificación. Comparte todo con el AG salvo la selección,
  el cruce y la mutación.

## 6. Double Machine Learning

Modelo parcialmente lineal:

$$Y = \theta_0 T + g_0(Z) + U, \qquad T = m_0(Z) + V$$

El estimador ortogonal de Neyman con cross-fitting es

$$\hat{\theta} = \frac{\sum_i \tilde{T}_i \tilde{Y}_i}{\sum_i \tilde{T}_i^2},
\qquad \tilde{Y} = Y - \hat{g}(Z), \quad \tilde{T} = T - \hat{m}(Z)$$

con $\hat{g}$ y $\hat{m}$ ajustados fuera de muestra con bosques aleatorios
(100 árboles, profundidad 6, 2 particiones). El
error estándar sale de la varianza sándwich de $\psi = (\tilde{Y} - \theta \tilde{T})\,\tilde{T}$.

El resultado $Y$ se excluye siempre del conjunto de ajuste: si un método orienta mal la
arista $T$–$Y$, condicionar sobre $Y$ degeneraría la estimación.

## 7. Métricas

| Métrica | Definición |
|---|---|
| SHD | aristas ausentes + sobrantes + invertidas |
| Precisión, recall y F1 dirigidos | sobre aristas orientadas |
| Precisión, recall y F1 de esqueleto | sobre adyacencias |
| Cobertura de confusores | $\lvert \mathrm{Pa}(T)_{\text{est}} \cap \mathrm{Pa}(T)_{\text{true}}\rvert / \lvert \mathrm{Pa}(T)_{\text{true}}\rvert$ |
| Contaminación por descendientes | $\mathbb{1}[\mathrm{Pa}(T)_{\text{est}} \cap \mathrm{De}(T) \neq \emptyset]$ |
| Sesgo vs. oráculo | $\lvert \hat{\theta}_{\text{método}} - \hat{\theta}_{\text{DAG verdadero}}\rvert$, promediado sobre réplicas |

En ALARM el único descendiente de `CO` es `BP`. La contaminación mide, por tanto, si la
arista tratamiento–resultado quedó invertida. Como `BP` se excluye del conjunto de
ajuste, la contaminación no afecta al efecto estimado en este diseño; se reporta como
indicador estructural.

El «sesgo» es una diferencia con el oráculo, que también es una estimación. Por eso se
reporta además el valor exacto del efecto.

## 8. Desempates

| Dónde | Regla |
|---|---|
| Score | Momentos exactos de datos enteros; complemento de Schur en Python puro |
| Aptitud de un ordenamiento | Suma exacta (`math.fsum`): el mismo DAG da la misma aptitud |
| Orden de la población del AG | Aptitud redondeada a 6 decimales; a igualdad, menor índice |
| Hill-Climbing | Movimientos a menos de 1e-9 del mejor: se elige uno con el generador de la réplica |
| PC | Recorrido de nodos y de conjuntos condicionantes en orden alfabético |

## 9. Refutadores

| Refutador | Manipulación | Criterio de aprobación | Resultado (30 réplicas) |
|---|---|---|---|
| Causa común aleatoria | Añade un confusor $N(0,1)$ irrelevante | Desvío relativo ≤ 15 % | 0,510 ± 0,030 |
| Tratamiento placebo | Permuta $T$ | $\lvert\hat{\theta}\rvert \le 0{,}15\,\lvert\hat{\theta}_{\text{base}}\rvert$ | 0,003 ± 0,013 |
| Submuestra al 80 % | Remuestrea sin reposición | Desvío relativo ≤ 15 % | 0,518 ± 0,039 |

Los refutadores se aplican al conjunto de ajuste derivado del AG. Los tres aprueban en el
100 % de las réplicas.

## Referencias de los métodos

- Colombo, D., & Maathuis, M. H. (2014). Order-independent constraint-based causal structure learning. *Journal of Machine Learning Research, 15*(1), 3741–3782.
- Dor, D., & Tarsi, M. (1992). *A simple algorithm to construct a consistent extension of a partially oriented graph* (Technical Report R-185). Cognitive Systems Laboratory, UCLA.
- Meek, C. (1995). Causal inference and causal explanation with background knowledge. En *Proceedings of the Eleventh Conference on Uncertainty in Artificial Intelligence* (pp. 403–410). Morgan Kaufmann.
