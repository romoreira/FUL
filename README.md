# Unlearning Federado por Propagação de Influência

**Teoria, exemplos numéricos passo a passo e protocolo experimental**

> Material de estudo. Todos os números deste documento foram calculados pelo script do Apêndice A (`toy_unlearning.py`, só numpy) e podem ser reproduzidos. Todo vetor vive em $\mathbb{R}^d$ (no exemplo, $d=2$); valores arredondados para 4–6 casas; vírgula como separador decimal.

---

## Sumário

0. A hipótese em uma página
1. Notação
2. O exemplo de brinquedo (usado em todo o material)
3. Fase 1 — *Learning*: o FedAvg como sistema dinâmico
4. Fase 2 — Rastreabilidade: o contrafactual e o estado de influência $I_k(t)$
5. Fase 3 — *Unlearning*: remoção da influência propagada
6. Fase 4 — Índices: intensidade, permeação, não-linearidade, confiança
7. Fase 5 — A lente de Lie: por que o *gradient ascent* falha
8. Protocolo experimental (o que o código faz e como ler os resultados)
9. Limitações e perguntas em aberto
10. Literatura relacionada
11. Glossário
- Apêndice A — Script de reprodução
- Apêndice B — Derivações completas

---

## 0. A hipótese em uma página

**Problema.** Um modelo foi treinado por *Federated Learning* (FedAvg) com $N$ clientes. O cliente $k$ pede para ser esquecido. O padrão-ouro é retreinar do zero sem $k$ (*retrain*), o que é caro. Queremos um modelo próximo do *retrain* sem refazer o treino.

**Observação central.** Remover $k$ **não** é subtrair os updates brutos de $k$. Dois fenômenos impedem isso:

1. **Renormalização.** Sem $k$, os pesos do FedAvg dos demais mudam ($n_i/N \to n_i/(N-n_k)$). O que $k$ realmente "injetou" foi o seu **desvio** em relação aos demais, não o update inteiro.
2. **Transporte (*knowledge permeation*).** O que $k$ injetou na rodada $t$ foi reprocessado pelos gradientes dos outros clientes em todas as rodadas seguintes: amplificado, dissipado ou girado.

**Hipótese.** A influência do cliente $k$ é um **estado dinâmico** que evolui como

$$
\boxed{I_k(t+1) = J_t\, I_k(t) + u_k^t}, \qquad I_k(0)=0,
$$

onde $u_k^t$ é a **injeção renormalizada** e $J_t$ é o **operador de transporte** dos demais clientes. O *unlearning* é a subtração da influência acumulada:

$$
\boxed{w_u = w_T - \hat I_k(T)}.
$$

**Previsões testáveis.**

| # | Previsão | O que a derrubaria |
|---|---|---|
| P1 | $w_u$ fica mais perto do *retrain* do que a subtração ingênua e o *gradient ascent* | propagada não vencer a ingênua nos clientes de alta permeação |
| P2 | o índice $\rho_k$ prevê o erro da subtração ingênua | $\hat\rho_k$ não correlacionar com $\rho_k^{\text{verdadeiro}}$ |
| P3 | o índice $\nu_k$ (não-linearidade) prevê o erro da subtração propagada | $\nu_k$ não separar quem precisa de rodadas de correção |
| P4 | o colchete de Lie $[X_k, X_{-k}]$ prevê o erro do *gradient ascent* | resíduo do GA não escalar com o colchete |

---

## 1. Notação

| Símbolo | Significado |
|---|---|
| $N$, $i$, $k$ | número de clientes; cliente genérico; cliente a remover |
| $n_i$ | nº de amostras do cliente $i$ |
| $p_i = n_i/\sum_j n_j$ | peso FedAvg com todos os clientes |
| $p'_i = n_i/\sum_{j\neq k} n_j$ | peso FedAvg renormalizado sem $k$ |
| $L_i(w)$, $g_i(w)=\nabla L_i(w)$, $H_i(w)=\nabla^2 L_i(w)$ | loss, gradiente e Hessiana locais |
| $\eta$, $E$ | taxa de aprendizado local; nº de passos locais por rodada |
| $w_t$ | modelo global **antes** da rodada $t$ ($t = 0,\dots,T-1$); $w_T$ é o final |
| $\Phi_i(w)$ | mapa de treino local: recebe $w$, devolve o modelo após $E$ passos |
| $\Delta_i^t = \Phi_i(w_t) - w_t$ | update do cliente $i$ na rodada $t$ |
| $\Delta_g^t = \sum_i p_i \Delta_i^t$ | update global |
| $\bar\Delta_{-k}^t = \sum_{i\neq k} p'_i \Delta_i^t$ | média renormalizada dos demais |
| $v_t$ | trajetória contrafactual (*retrain* sem $k$) |
| $I_k(t) = w_t - v_t$ | estado de influência de $k$ |
| $u_k^t$ | injeção renormalizada de $k$ na rodada $t$ |
| $J_t$ | Jacobiana do mapa de uma rodada **sem** $k$ (transporte) |
| $\Phi(T,s) = J_{T-1}J_{T-2}\cdots J_s$ | propagador da rodada $s$ até o fim; $\Phi(T,T)=I$ |
| $S_k = \sum_t u_k^t$ | soma ingênua das injeções (o que a subtração ingênua remove) |
| $X_i = -\nabla L_i$ | campo vetorial do cliente $i$ |
| $[X,Y]$ | colchete de Lie |

---

## 2. O exemplo de brinquedo

Parâmetro $w\in\mathbb{R}^2$, três clientes, loss quadrática $L_i(w) = \tfrac12 (w-c_i)^\top H_i (w-c_i)$.

| Cliente | ótimo local $c_i$ | curvatura $H_i$ | $n_i$ | $p_i$ | $p'_i$ (sem o 3) |
|---|---|---|---|---|---|
| 1 | $(1,\,0)$ | $\begin{pmatrix}2&0\\0&1\end{pmatrix}$ | 50 | 0,5 | 0,625 |
| 2 | $(0,\,1)$ | $\begin{pmatrix}1&0\\0&2\end{pmatrix}$ | 30 | 0,3 | 0,375 |
| **3 = k** | $(2,\,2)$ | $\begin{pmatrix}2&1\\1&2\end{pmatrix}$ | 20 | 0,2 | — |

Configuração: $\eta = 0{,}1$, $E = 1$ passo local (gradiente completo), $w_0 = (0,0)$, cliente removido $k=3$.

Com $E=1$, o update local é simplesmente $\Delta_i(w) = -\eta\, g_i(w) = -\eta H_i (w-c_i)$.

**Os dois ótimos que importam.**

- Com todos os clientes: $w^{\ast} = \bar H^{-1}\sum_i p_i H_i c_i$, com $\bar H = \sum_i p_i H_i = \begin{pmatrix}1{,}7&0{,}2\\0{,}2&1{,}5\end{pmatrix}$ e $\sum_i p_iH_ic_i = (2{,}2;\ 1{,}8)$, logo $w^{\ast}\approx(1{,}1713;\ 1{,}0438)$.
- Sem o cliente 3: $\bar H_{-k} = 0{,}625\,H_1 + 0{,}375\,H_2 = \mathrm{diag}(1{,}625;\ 1{,}375)$ e $v^{\ast} = \bar H_{-k}^{-1}(0{,}625\,H_1c_1 + 0{,}375\,H_2c_2) = (1{,}25/1{,}625;\ 0{,}75/1{,}375) \approx (0{,}7692;\ 0{,}5455)$.

O que o cliente 3 "ensinou" ao modelo convergido: $w^{\ast} - v^{\ast} \approx (0{,}402;\ 0{,}498)$. Ele puxa o modelo em direção a $(2,2)$.

**Variante não-linear** (usada para ver onde o método deixa de ser exato): $L_i(w) = \tfrac12 d^\top H_i d + \tfrac{\beta}{4}\|d\|^4$, com $d = w-c_i$ e $\beta=1$. Então $g_i = H_i d + \beta\|d\|^2 d$ e $H_i(w) = H_i + \beta(\|d\|^2 I + 2dd^\top)$: a curvatura **muda com $w$**.

> Por que este exemplo? No caso quadrático toda a dinâmica é afim, então a teoria é **exata** e dá para ver sua estrutura sem ruído. No caso quártico aparecem os erros de linearização, que são exatamente o que os índices devem detectar.

---

## 3. Fase 1 — *Learning*: o FedAvg como sistema dinâmico

### 3.1 Formalismo

Uma rodada do FedAvg é um mapa $G_t: w_t \mapsto w_{t+1}$:

$$
w_{t+1} = w_t + \sum_{i=1}^N p_i\, \Delta_i^t, \qquad \Delta_i^t = \Phi_i(w_t) - w_t .
$$

Com $E$ passos de SGD puro e batches $B_1,\dots,B_E$:

$$
\Phi_i(w) = w - \eta\sum_{s=0}^{E-1} \nabla L_{i,B_s}(w_s), \quad w_0 = w,\ w_{s+1} = w_s - \eta\nabla L_{i,B_s}(w_s).
$$

O treinamento é a **órbita** $w_0 \to w_1 \to \dots \to w_T$ de um sistema dinâmico discreto não-autônomo. *Learning* rastreável significa guardar o suficiente dessa órbita para reconstruí-la e decompô-la depois.

### 3.2 Rodada 0, à mão

Em $w_0 = (0,0)$:

| Cliente | $w_0 - c_i$ | $g_i = H_i(w_0-c_i)$ | $\Delta_i = -0{,}1\, g_i$ |
|---|---|---|---|
| 1 | $(-1,\,0)$ | $(-2,\,0)$ | $(0{,}2;\ 0)$ |
| 2 | $(0,\,-1)$ | $(0,\,-2)$ | $(0;\ 0{,}2)$ |
| 3 | $(-2,\,-2)$ | $(-6,\,-6)$ | $(0{,}6;\ 0{,}6)$ |

Agregação: $\Delta_g^0 = 0{,}5(0{,}2;0) + 0{,}3(0;0{,}2) + 0{,}2(0{,}6;0{,}6) = (0{,}22;\ 0{,}18)$, logo $w_1 = (0{,}22;\ 0{,}18)$.

### 3.3 As três primeiras rodadas

| $t$ | $w_t$ | $\Delta_1^t$ | $\Delta_2^t$ | $\Delta_3^t$ | $\Delta_g^t$ |
|---|---|---|---|---|---|
| 0 | $(0;\ 0)$ | $(0{,}2;\ 0)$ | $(0;\ 0{,}2)$ | $(0{,}6;\ 0{,}6)$ | $(0{,}22;\ 0{,}18)$ |
| 1 | $(0{,}22;\ 0{,}18)$ | $(0{,}156;\ -0{,}018)$ | $(-0{,}022;\ 0{,}164)$ | $(0{,}538;\ 0{,}542)$ | $(0{,}179;\ 0{,}1486)$ |
| 2 | $(0{,}399;\ 0{,}3286)$ | $(0{,}1202;\ -0{,}03286)$ | $(-0{,}0399;\ 0{,}13428)$ | $(0{,}48734;\ 0{,}49438)$ | $(0{,}145598;\ 0{,}12273)$ |
| 3 | $w_T = (0{,}544598;\ 0{,}45133)$ | | | | |

Repare que o cliente 3 tem os maiores updates: ele está longe do seu ótimo $(2,2)$ e tem curvatura alta.

### 3.4 O que precisa ser salvo (o "livro-razão" do *learning*)

| Grandeza | Para quê | Arquivo no código |
|---|---|---|
| $w_t$, $w_{t+1}$ | reconstruir a órbita | `rounds/round_TTTT.pt` → `w_t`, `w_tp1` |
| $\Delta_i^t$ (= par secante $s_i$) | calcular $u_k^t$ | `delta` |
| $g_i(w_t)$ e $g_i(w_t+\Delta_i)$ | colchete de Lie; pares secantes $y_i = g_{out}-g_{in}$ (L-BFGS) | `g_in`, `g_out` |
| $n_i$, $p_i$, participação | pesos e renormalização | `n`, `p`, `participation.json` |
| $H_i r$ para vetores aleatórios $r$ | espectro, traço de Hutchinson $\mathbb{E}[r^\top H r] = \mathrm{tr}\,H$ | `Hr`, `probes` |
| $\cos(\Delta_i,\Delta_g)$, $\cos(\Delta_i,\Delta_j)$, $\Vert{}u_i\Vert{}$ | alinhamento, *client drift*, grafo de influência | `metrics.jsonl` |

**Checagens de consistência** (devem dar zero, ou cerca de $10^{-7}$ em float32):

$$
\|w_t^{(t)} - w_{t+1}^{(t-1)}\| = 0 \ \ \text{(cadeia)}, \qquad \frac{\|w_{t+1} - w_t - \sum_i p_i\Delta_i^t\|}{\|\sum_i p_i\Delta_i^t\|} \approx 0 \ \ \text{(FedAvg)}, \qquad \sum_i p_i = 1 .
$$

### 3.5 Rastreamento clássico (o que já se faz)

Na prática, mostra-se que o FedAvg "aprendeu" observando: a loss global estabiliza, a acurácia de validação estabiliza e $\|w_{t+1} - w_t\| \to 0$. A teoria garante convergência a um ponto estacionário sob suavidade-$L$, taxa adequada e heterogeneidade limitada. **Isso não diz nada sobre quem contribuiu com o quê.** Esse é o passo seguinte.

---

## 4. Fase 2 — Rastreabilidade: o contrafactual e o estado de influência

### 4.1 O contrafactual

O *retrain* sem $k$, com a mesma inicialização e a mesma participação, é

$$
v_{t+1} = v_t + \sum_{i\neq k} p'_i\, \Delta_i(v_t), \qquad v_0 = w_0 .
$$

No exemplo:

| $t$ | $v_t$ (retrain sem o cliente 3) |
|---|---|
| 0 | $(0;\ 0)$ |
| 1 | $(0{,}125;\ 0{,}075)$ |
| 2 | $(0{,}229688;\ 0{,}139688)$ |
| 3 | $v_T = (0{,}317363;\ 0{,}19548)$ |

Em $t=1$: $v_1 = 0{,}625\,(0{,}2;0) + 0{,}375\,(0;0{,}2) = (0{,}125;\ 0{,}075)$.

### 4.2 Definição do estado de influência

$$
I_k(t) := w_t - v_t .
$$

É o quanto o modelo real está deslocado por causa de $k$ **naquela rodada**. É um vetor do espaço de parâmetros, um estado que evolui no tempo, e não um número.

No exemplo (verdade, calculada com o *retrain*):

| $t$ | $I_k^{\text{true}}(t) = w_t - v_t$ |
|---|---|
| 1 | $(0{,}095;\ 0{,}105)$ |
| 2 | $(0{,}169312;\ 0{,}188912)$ |
| 3 | $(0{,}227235;\ 0{,}25585)$ |

### 4.3 Derivação da recursão (o coração do método)

Escreva a rodada real separando $k$:

$$
w_{t+1} = w_t + p_k\Delta_k(w_t) + (1-p_k)\,\bar\Delta_{-k}(w_t), \qquad v_{t+1} = v_t + \bar\Delta_{-k}(v_t).
$$

Subtraindo, e somando e subtraindo $p_k\bar\Delta_{-k}(w_t)$:

$$
I_k(t+1) = I_k(t) + \big[\bar\Delta_{-k}(w_t) - \bar\Delta_{-k}(v_t)\big] + \underbrace{p_k\big(\Delta_k(w_t) - \bar\Delta_{-k}(w_t)\big)}_{u_k^t}.
$$

Pelo **teorema do valor médio na forma integral**, com $\bar M_{-k} = \nabla\bar\Delta_{-k}$:

$$
\bar\Delta_{-k}(w_t) - \bar\Delta_{-k}(v_t) = \underbrace{\int_0^1 \bar M_{-k}\big(v_t + s\,I_k(t)\big)\,ds}_{=: \ \bar J_t - I}\ I_k(t).
$$

Logo, **exatamente**:

$$
I_k(t+1) = \bar J_t\, I_k(t) + u_k^t .
$$

$\bar J_t$ depende de $v_t$, que não conhecemos. A aproximação computável a partir do histórico é avaliá-la na trajetória real:

$$
J_t := I + \nabla_w\bar\Delta_{-k}(w_t) = \sum_{i\neq k} p'_i\, \frac{\partial \Phi_i}{\partial w}(w_t), \qquad \|\bar J_t - J_t\| = O\big(M\,\|I_k(t)\|\big),
$$

onde $M$ é a constante de Lipschitz da Hessiana. **Toda a não-linearidade do problema mora nesse erro.**

### 4.4 A injeção renormalizada

$$
\boxed{u_k^t = p_k\big(\Delta_k^t - \bar\Delta_{-k}^t\big) = \frac{p_k}{1-p_k}\big(\Delta_k^t - \Delta_g^t\big)}
$$

A segunda forma só usa o que o servidor já tem ($\Delta_k$ e $\Delta_g$). A prova da equivalência está no Apêndice B.1.

**Exemplo, rodada 0:**

- $\bar\Delta_{-k}^0 = 0{,}625\,(0{,}2;0) + 0{,}375\,(0;0{,}2) = (0{,}125;\ 0{,}075)$
- $u_k^0 = 0{,}2\,\big[(0{,}6;0{,}6) - (0{,}125;0{,}075)\big] = (0{,}095;\ 0{,}105)$
- Conferência pela segunda forma: $\frac{0{,}2}{0{,}8}\big[(0{,}6;0{,}6) - (0{,}22;0{,}18)\big] = 0{,}25\,(0{,}38;\ 0{,}42) = (0{,}095;\ 0{,}105)$ ✓
- **Subtração bruta** (o que muitos métodos fazem): $p_k\Delta_k^0 = (0{,}12;\ 0{,}12)$

A diferença $(0{,}12;0{,}12) - (0{,}095;0{,}105) = (0{,}025;\ 0{,}015) = p_k\,\bar\Delta_{-k}^0$ é o que **os outros teriam feito no lugar de $k$** quando seus pesos são renormalizados. Subtrair o update bruto apaga também esse pedaço, que pertence ao *retrain*.

Injeções nas três rodadas:

| $t$ | $p_k\Delta_k^t$ (bruto) | $\bar\Delta_{-k}^t$ | $u_k^t$ (renormalizada) |
|---|---|---|---|
| 0 | $(0{,}12;\ 0{,}12)$ | $(0{,}125;\ 0{,}075)$ | $(0{,}095;\ 0{,}105)$ |
| 1 | $(0{,}1076;\ 0{,}1084)$ | $(0{,}08925;\ 0{,}05025)$ | $(0{,}08975;\ 0{,}09835)$ |
| 2 | $(0{,}097468;\ 0{,}098876)$ | $(0{,}060162;\ 0{,}029818)$ | $(0{,}085436;\ 0{,}092913)$ |

**Caso-limite que dá intuição:** se o cliente $k$ empurrasse exatamente como a média dos demais ($\Delta_k = \bar\Delta_{-k}$), então $u_k = 0$. Removê-lo não mudaria nada, só a velocidade. Um cliente só "ensina" o que tem de **diferente**.

### 4.5 O operador de transporte

Com $E=1$: $\partial\Phi_i/\partial w = I - \eta H_i$, então

$$
J_t = I - \eta\,\bar H_{-k}(w_t), \qquad \bar H_{-k} = \sum_{i\neq k}p'_iH_i .
$$

No exemplo quadrático, $J$ é constante:

$$
J = I - 0{,}1\cdot\mathrm{diag}(1{,}625;\ 1{,}375) = \mathrm{diag}(0{,}8375;\ 0{,}8625).
$$

Leitura: a cada rodada, os clientes 1 e 2 "reabsorvem" cerca de 16% da influência de $k$ na coordenada 1 e cerca de 14% na coordenada 2. É **dissipação**: o sistema esquece parte do que $k$ fez.

**Com $E$ passos locais**, o mapa local é uma composição e a Jacobiana vira um produto:

$$
\frac{\partial\Phi_i}{\partial w} = \prod_{s=E-1}^{0}\big(I - \eta H_{i,B_s}(w_s)\big).
$$

Exemplo: o cliente 1 com $E=2$ no caso quadrático dá $(I-0{,}1H_1)^2 = \mathrm{diag}(0{,}8^2;\ 0{,}9^2) = \mathrm{diag}(0{,}64;\ 0{,}81)$.

**Como o código calcula $J_t v$ sem montar matrizes** (modo `tangent`): cada cliente refaz sua trajetória local a partir de $w_t$ e propaga o vetor tangente passo a passo,

$$
v \leftarrow \big(I - \eta H_{B_s}(w_s)\big)v \quad (\text{um produto Hessiana-vetor por passo}),
$$

que é o JVP **exato** do SGD local. O servidor combina $J_t v = \sum_{i\neq k}p'_i J_i v$.

> **Achado de implementação.** A linearização "congelada" $J\approx I - \eta E\,H(w_t)$ é instável quando $\eta E\|H\| > 2$: na CNN de teste, a propagação explodiu. E, em redes ReLU/max-pool, o mapa de SGD é **descontínuo** (o gradiente salta nas fronteiras de ativação), então a diferença finita cruza saltos e também explode. O JVP tangente é a derivada "em quase todo ponto" e é o correto. Ele bate com a diferença finita em float64 até $10^{-7}$ quando o passo é minúsculo.

### 4.6 A solução fechada: princípio de Duhamel

Desenrolando a recursão (variação das constantes, em versão discreta):

$$
\boxed{I_k(T) = \sum_{t=0}^{T-1}\Phi(T,t+1)\,u_k^t}, \qquad \Phi(T,s) = J_{T-1}\cdots J_s .
$$

Cada injeção é **transportada** pelo produto das Jacobianas das rodadas posteriores. Uma injeção antiga atravessa mais rodadas, então é mais transformada.

**Exemplo ($T=3$):** $\Phi(3,1) = J^2 = \mathrm{diag}(0{,}701406;\ 0{,}743906)$, $\Phi(3,2) = J$, $\Phi(3,3) = I$.

| Termo | Cálculo | Valor |
|---|---|---|
| $\Phi(3,1)\,u^0$ | $(0{,}701406\cdot0{,}095;\ 0{,}743906\cdot0{,}105)$ | $(0{,}066634;\ 0{,}078110)$ |
| $\Phi(3,2)\,u^1$ | $(0{,}8375\cdot0{,}08975;\ 0{,}8625\cdot0{,}09835)$ | $(0{,}075166;\ 0{,}084827)$ |
| $\Phi(3,3)\,u^2$ | $u^2$ | $(0{,}085436;\ 0{,}092913)$ |
| **Soma $= \hat I_k(3)$** | | $(0{,}227236;\ 0{,}255850)$ |
| Verdade $w_3 - v_3$ | | $(0{,}227235;\ 0{,}255850)$ ✓ |

A injeção da rodada 0 encolheu de $(0{,}095;0{,}105)$ para $(0{,}067;0{,}078)$: **cerca de 30% dela foi "esquecida"** pelo sistema em duas rodadas.

Compare com a soma ingênua $S_k(3) = u^0+u^1+u^2 = (0{,}270186;\ 0{,}296263)$, que ignora o transporte e superestima a influência.

| $t$ | $\hat I_k(t)$ (propagado) | $I_k^{\text{true}}(t)$ | $S_k(t)$ (ingênuo) |
|---|---|---|---|
| 1 | $(0{,}095;\ 0{,}105)$ | $(0{,}095;\ 0{,}105)$ | $(0{,}095;\ 0{,}105)$ |
| 2 | $(0{,}169313;\ 0{,}188913)$ | $(0{,}169312;\ 0{,}188912)$ | $(0{,}18475;\ 0{,}20335)$ |
| 3 | $(0{,}227235;\ 0{,}25585)$ | $(0{,}227235;\ 0{,}25585)$ | $(0{,}270186;\ 0{,}296263)$ |

### 4.7 Exato no quadrático, aproximado no não-linear

No quadrático, a Hessiana é constante, logo $\bar J_t = J_t$ e a recursão é **exata** (as diferenças acima estão na 6ª casa decimal, por arredondamento). No quártico, $J_t$ muda com $w$ e passa a ter termos fora da diagonal, ou seja, há **rotação**:

$$
J_0 = \begin{pmatrix}0{,}6125&0\\0&0{,}6875\end{pmatrix},\quad
J_1 = \begin{pmatrix}0{,}741&0{,}048\\0{,}048&0{,}761\end{pmatrix},\quad
J_2 = \begin{pmatrix}0{,}720&0{,}033\\0{,}033&0{,}726\end{pmatrix}.
$$

| $t$ | $u_k^t$ | $\hat I_k(t)$ | $I_k^{\text{true}}(t)$ | erro relativo |
|---|---|---|---|---|
| 1 | $(0{,}4025;\ 0{,}4175)$ | $(0{,}4025;\ 0{,}4175)$ | $(0{,}4025;\ 0{,}4175)$ | 0 (sempre exato em $t=1$) |
| 2 | $(0{,}197194;\ 0{,}209525)$ | $(0{,}515461;\ 0{,}546721)$ | $(0{,}504823;\ 0{,}542120)$ | 1,6% |
| 3 | $(0{,}148374;\ 0{,}159126)$ | $(0{,}537506;\ 0{,}573036)$ | $(0{,}541933;\ 0{,}591128)$ | 2,3% |

O erro nasce porque $J_t$ é avaliado em $w_t$, e não no segmento entre $w_t$ e $v_t$.

### 4.8 Rastreabilidade *online* (livro-razão por cliente)

Nada impede manter $I_i(t)$ para **todos** os clientes durante o treino, com um JVP por cliente por rodada:

```
Algoritmo 1 — FedAvg com livro-razão de influência
para t = 0..T-1:
    cada cliente i: Δ_i ← Φ_i(w_t) − w_t           # treino local normal
    w_{t+1} ← w_t + Σ_i p_i Δ_i
    para cada cliente rastreado k:
        u_k ← p_k/(1−p_k) · (Δ_k − Δ_g)            # injeção renormalizada
        I_k ← J_{−k}(w_t) · I_k + u_k              # transporte + injeção (JVP dos demais)
```

Com isso, a qualquer momento, sabe-se **quanto do modelo atual vem de cada cliente**, e o *unlearning* vira uma consulta ao livro-razão.

---

## 5. Fase 3 — *Unlearning*: remoção da influência propagada

### 5.1 A operação

$$
w_u = w_T - \hat I_k(T) \quad \text{(propagada)}, \qquad w_{\text{naive}} = w_T - S_k \quad \text{(ingênua: sem transporte)}.
$$

```
Algoritmo 2 — Unlearning por propagação
I ← 0
para t = 0..T-1:                                    # replay do histórico salvo
    u ← p_k (Δ_k^t − Δ̄_{−k}^t)                      # só dados salvos
    I ← Σ_{i≠k} p'_i J_i(w_t) I + u                  # clientes restantes calculam J_i I
w_u ← w_T − I
(opcional) R rodadas de FedAvg sem k a partir de w_u
```

### 5.2 Medida de erro

$$
\varepsilon(w) = \frac{\|w - v_T\|}{\|w_T - v_T\|}.
$$

$\varepsilon = 1$ equivale a não fazer nada; $\varepsilon = 0$ é o *retrain* perfeito; $\varepsilon > 1$ é **pior do que não fazer nada**.

Duas identidades úteis, que valem sempre:

$$
\varepsilon(w_{\text{naive}}) = \frac{\|I_k^{\text{true}}(T) - S_k\|}{\|I_k^{\text{true}}(T)\|}, \qquad \varepsilon(w_u) = \frac{\|\hat I_k(T) - I_k^{\text{true}}(T)\|}{\|I_k^{\text{true}}(T)\|}.
$$

(Basta notar que $w_T - v_T = I_k^{\text{true}}(T)$.)

### 5.3 Resultado no exemplo quadrático, $T=3$

| Modelo | $w$ | $\varepsilon$ |
|---|---|---|
| original $w_T$ | $(0{,}544598;\ 0{,}45133)$ | 1 |
| ingênuo $w_T - S_k$ | $(0{,}274413;\ 0{,}155067)$ | **0,1723** |
| propagado $w_T - \hat I_k$ | $(0{,}317363;\ 0{,}19548)$ | **0,0000** |
| *retrain* $v_T$ | $(0{,}317363;\ 0{,}19548)$ | 0 |

Cálculo: $\|w_T - v_T\| = 0{,}34219$ e $\|w_{\text{naive}} - v_T\| = 0{,}058974$, logo $\varepsilon_{\text{naive}} = 0{,}1723$.

### 5.4 Horizonte longo: a subtração ingênua fica pior do que nada

Com $T=50$ (quadrático): $\varepsilon_{\text{naive}} = 6{,}80$ e $\varepsilon_{\text{prop}} = 0$.

Por quê? O sistema **contrai** ($\|J\|<1$): as injeções antigas foram quase totalmente reabsorvidas pelos demais clientes ($\|\hat I_k\|/\|S_k\| = 0{,}128$). A subtração ingênua remove $S_k$, ou seja, **subtrai de novo o que o sistema já tinha esquecido**, e empurra o modelo para longe do *retrain*.

### 5.5 No não-linear

| | $T=3$ | $T=50$ |
|---|---|---|
| $\varepsilon_{\text{naive}}$ | 0,354 | 13,69 |
| $\varepsilon_{\text{prop}}$ | **0,023** | **0,275** |

A propagação deixa de ser exata, mas continua de 15 a 50 vezes melhor do que a ingênua. O erro residual vem da linearização, e é isso que o índice $\nu_k$ mede (Seção 6.5).

### 5.6 Rodadas de correção

Depois da remoção, podem-se rodar $R$ rodadas de FedAvg só com os clientes restantes. Em problemas fortemente convexos, cada rodada contrai a distância ao ótimo $v^{\ast}$ por cerca de $\|J\|$ (aqui, $0{,}8625$).

Distância a $v^{\ast}$ após $R$ rodadas de correção ($T=50$):

| Ponto de partida | $R=0$ | $R=5$ | $R=10$ | $R=20$ |
|---|---|---|---|---|
| **Quadrático:** original $w_T$ | 0,6402 | 0,2898 | 0,1324 | 0,0283 |
| ingênuo | 4,3577 | 1,9473 | 0,8793 | 0,1844 |
| propagado | 0,0004 | 0,0002 | 0,0001 | 0,0000 |
| **Não-linear:** original $w_T$ | 0,6005 | 0,1530 | 0,0467 | 0,0047 |
| ingênuo | 8,2209 | **diverge** | — | — |
| propagado | 0,1651 | 0,0503 | 0,0158 | 0,0016 |

Três lições:

1. A remoção propagada economiza rodadas: ela começa onde as outras chegam depois de 10 a 20 rodadas.
2. **A subtração ingênua pode jogar o modelo numa região instável.** No quártico, longe do ótimo, a curvatura é enorme ($\eta\|H\| > 2$) e o FedAvg diverge.
3. Em problemas convexos, até "não fazer nada e continuar treinando sem $k$" converge para $v^{\ast}$. Ali o *unlearning* é uma questão de **custo**. Em redes não-convexas isso **não** é garantido: o modelo pode ficar numa bacia que ainda memoriza $k$.

---

## 6. Fase 4 — Índices: diagnóstico e gatilho

Cada índice responde a uma pergunta diferente.

| Índice | Pergunta | Fórmula |
|---|---|---|
| $P_k$ | quanto do modelo vem de $k$? | $\Vert{}\hat I_k\Vert{}/\Vert{}w_T - w_0\Vert{}$ |
| $\rho_k$, $\rho_k^\star$ | quanto os outros transformaram a contribuição de $k$? | Seções 6.2–6.4 |
| $\nu_k$ | a linearização é confiável? | Seção 6.5 |
| $C_k$ | quanto da remoção está garantida? | Seção 6.6 |
| $\lambda$ | o sistema esquece ou amplifica? | Seção 6.7 |
| $\theta_k$ (Lie) | quão não-comutativa é a interação de $k$ com os demais? | Seção 7 |

### 6.1 Intensidade

$$
P_k = \frac{\|\hat I_k(T)\|}{\|w_T - w_0\|}.
$$

Exemplo ($T=3$): $0{,}34219/0{,}70731 = 0{,}484$, isto é, cerca de 48% do deslocamento do modelo se deve ao cliente 3. Com $T=50$, $P_k = 0{,}408$.

### 6.2 Permeação: a forma direta

Sem transporte ($\Phi = I$), teríamos $I_k = S_k$. A permeação mede o quanto isso falha:

$$
\rho_k = \frac{\|\hat I_k(T) - S_k\|}{\|\hat I_k(T)\|}.
$$

Exemplo ($T=3$): $\|I - S\| = 0{,}058974$ e $\|I\| = 0{,}34219$, logo $\rho_k = 0{,}1723$. Pela identidade da Seção 5.2, isso é **exatamente** $\varepsilon_{\text{naive}}$: o índice prevê o erro da subtração ingênua por construção. O que se testa no experimento é se o $\hat\rho_k$ estimado se aproxima do $\rho_k^{\text{true}}$.

### 6.3 O defeito da forma direta: assimetria

Tome $S = (1,0)$:

| Caso | $I$ | $\rho = \Vert{}I-S\Vert{}/\Vert{}I\Vert{}$ |
|---|---|---|
| amplificação ×10 | $(10,\,0)$ | $9/10 = 0{,}9$ |
| dissipação ×10 | $(0{,}1;\ 0)$ | $0{,}9/0{,}1 = 9$ |

O mesmo fator 10 dá índices que diferem por 10 vezes. E a dissipação é justamente o caso típico perto da convergência.

### 6.4 Decomposição log-polar e o índice canônico $\rho^\star$

Separe magnitude e direção:

$$
A_k = \frac{\|\hat I_k\|}{\|S_k\|}\ \ (\text{amplificação}), \qquad a_k = \ln A_k, \qquad \theta_k = \arccos\frac{\langle \hat I_k, S_k\rangle}{\|\hat I_k\|\,\|S_k\|}\ \ (\text{rotação}).
$$

**Identidade exata** (lei dos cossenos, Apêndice B.2):

$$
\frac{\|\hat I_k - S_k\|^2}{\|\hat I_k\|\,\|S_k\|} = 2\big(\cosh a_k - \cos\theta_k\big).
$$

Para valores pequenos, $2(\cosh a - \cos\theta) \approx a^2 + \theta^2$. Isso sugere o índice

$$
\boxed{\rho_k^\star = \sqrt{a_k^2 + \theta_k^2}},
$$

que é a **distância geodésica** entre $\hat I_k$ e $S_k$ na geometria log-polar (dilatação × rotação). Em 2D, é $|\mathrm{Log}(I/S)|$ com números complexos. Ele trata amplificação e dissipação igualmente, não depende de escala (nem de $\eta$, nem de $\|u\|$) e separa a parte radial ($a$) da angular ($\theta$).

Exemplos:

| Caso | $\rho$ | $\rho_{\text{sym}} = \frac{\Vert{}I-S\Vert{}}{\Vert{}I\Vert{}+\Vert{}S\Vert{}}$ | $\rho^\star$ |
|---|---|---|---|
| amplificação ×10 | 0,9 | 0,818 | 2,303 |
| dissipação ×10 | 9 | 0,818 | 2,303 |
| rotação de 90°, mesma norma | 1,414 | 0,707 | 1,571 |
| **brinquedo, $T=3$** | 0,1723 | 0,0794 | 0,1590 |
| **brinquedo, $T=50$** | 6,80 | 0,773 | 2,056 |

Detalhe do brinquedo, $T=3$: $A = 0{,}34219/0{,}40096 = 0{,}8534$, $a = -0{,}1585$, $\cos\theta = 0{,}999913$, logo $\theta = 0{,}0132$ rad e $\rho^\star = \sqrt{0{,}02512 + 0{,}00017} = 0{,}159$.

Conferência da identidade: o lado esquerdo vale $0{,}058974^2/(0{,}34219\cdot0{,}40096) = 0{,}02535$ e o direito $2(\cosh(-0{,}1585) - \cos 0{,}0132) = 2(1{,}012589 - 0{,}999913) = 0{,}02535$ ✓.

Leitura: no brinquedo, a permeação é **quase toda radial** (dissipação), com quase nenhuma rotação, porque $J$ é quase isotrópico.

> **Cuidado com cancelamentos.** Medido sobre as somas, um transporte que amplifica uma contribuição e dissipa outra pode dar $\hat I \approx S$ por coincidência. A versão robusta mede por contribuição e agrega: $\rho_k = \sum_t \omega_t\, d\big(\Phi(T,t+1)u_k^t,\ u_k^t\big)$, com $\omega_t \propto \|u_k^t\|$.

### 6.5 Não-linearidade $\nu_k$

O que derruba a remoção propagada não é o transporte, que a fórmula captura, mas a **mudança de curvatura** ao longo do segmento de remoção:

$$
\nu_k = \frac{\big\|\bar H_{-k}(w_T)\,\hat I_k - \bar H_{-k}(w_u)\,\hat I_k\big\|}{\big\|\bar H_{-k}(w_T)\,\hat I_k\big\|}.
$$

| Cenário | $\nu_k$ | $\varepsilon_{\text{prop}}$ |
|---|---|---|
| quadrático (qualquer $T$) | 0 | 0 |
| quártico, $T=3$ | 0,279 | 0,023 |
| quártico, $T=50$ | 0,386 | 0,275 |

### 6.6 Certificado de confiança $C_k$

Se $F_{-k}$ é $\mu$-fortemente convexa, para qualquer $w$ vale $\|w - v^{\ast}\| \le \|\nabla F_{-k}(w)\|/\mu$. Daí:

$$
C_k = 1 - \min\!\left(1,\ \frac{\|\nabla F_{-k}(w_u)\|/\mu}{\|\hat I_k\|}\right),
$$

a fração da remoção que está garantida. O resíduo $\|\nabla F_{-k}(w_u)\|$ é calculável sem *retrain*: basta uma rodada em que os clientes restantes enviam gradientes. O código estima $\mu$ por um quociente de Rayleigh na direção removida, $\mu_{\text{dir}} = \hat I^\top \bar H_{-k}\hat I/\|\hat I\|^2$.

**Exemplo quadrático, $T=3$:** resíduo $0{,}878$, $\mu_{\text{dir}} = 1{,}485$, limite $0{,}591$, distância real $\|w_u - v^{\ast}\| = 0{,}572$ (o limite vale), e $C_k = 0$.

Por que zero, se $w_u = v_T$ exatamente? Porque **o certificado compara com o retrain convergido $v^{\ast}$**, e não com $v_T$. Com 3 rodadas, o próprio *retrain* ainda está a 0,57 de $v^{\ast}$. **Lição: $C_k$ só faz sentido quando o treino convergiu.**

**Exemplo quadrático, $T=50$:** resíduo $4{,}93\times10^{-4}$, $\mu_{\text{dir}} = 1{,}4736$, limite $3{,}35\times10^{-4}$, distância real $3{,}52\times10^{-4}$, e $C_k = 0{,}9995$. **O limite foi violado**, por pouco. O motivo é que $\mu_{\text{dir}} = 1{,}4736$ é maior do que o menor autovalor de $\bar H_{-k}$, $\mu_{\min} = 1{,}375$. Com $\mu_{\min}$, o limite é $3{,}58\times10^{-4}$ e vale.

**Lição: $C_k$ com $\mu_{\text{dir}}$ é otimista.** O rigoroso exige um limite inferior para $\mu$. No quártico ($T=3$), o limite também foi violado (0,382 contra 0,397 real), porque a curvatura muda.

### 6.7 Expoente de Lyapunov $\lambda$ (transportabilidade do sistema)

$$
\lambda = \lim_{T\to\infty}\frac1T\ln\|\Phi(T,0)\,z\| \quad (\text{estimado por iteração de potência com JVPs}).
$$

$\lambda < 0$ significa que o sistema contrai e esquece: uma contribuição de $\Delta t$ rodadas atrás é reduzida por um fator da ordem de $e^{\lambda\Delta t}$. $\lambda > 0$ significa amplificação: pequenas diferenças crescem e a inversão fica difícil.

**Exemplo:** $\bar H_{\text{todos}} = \begin{pmatrix}1{,}7&0{,}2\\0{,}2&1{,}5\end{pmatrix}$ tem autovalores $1{,}376$ e $1{,}824$. Então $J_{\text{todos}}$ tem autovalores $0{,}8624$ e $0{,}8176$, e $\lambda \to \ln 0{,}8624 = -0{,}148$. A estimativa com $T=50$ dá $-0{,}161$ (ainda há transiente). Em 10 rodadas, uma contribuição cai para cerca de $0{,}862^{10}\approx 23\%$. No quártico, $\lambda = -0{,}42$.

> $\lambda$ mede **estabilidade** (sensibilidade da trajetória), não permeação. Dois sistemas podem ter o mesmo $\lambda$ e permeações diferentes por cliente.

### 6.8 Proxy barato de Magnus (1ª ordem)

Para estimar $\rho$ sem multiplicar Jacobianas:

$$
\hat I_k - S_k \approx \sum_t (T-t-1)\big(J_t - I\big)u_k^t .
$$

Custa um JVP por rodada e é paralelizável. Funciona para horizontes curtos: com $T=3$, $\rho_{\text{magnus}} = 0{,}183$ contra $\rho = 0{,}172$. Falha em horizontes longos: com $T=50$, dá $1{,}35$ contra $6{,}80$. A condição de validade é $\eta(T-t)\|H\| \ll 1$.

### 6.9 Resumo dos índices nos quatro cenários

| Índice | Quad. $T=3$ | Quad. $T=50$ | Quártico $T=3$ | Quártico $T=50$ |
|---|---|---|---|---|
| $P_k$ | 0,484 | 0,408 | 0,620 | 0,294 |
| $\rho_k$ | 0,172 | 6,80 | 0,381 | 19,25 |
| $\rho_{\text{sym}}$ | 0,079 | 0,773 | 0,160 | 0,906 |
| $A_k$ (amplificação) | 0,853 | 0,128 | 0,724 | 0,049 |
| $\theta_k$ (rad) | 0,013 | 0,080 | 0,007 | 0,001 |
| $\rho^\star_k$ | 0,159 | 2,056 | 0,323 | 3,008 |
| $\rho_{\text{magnus}}$ | 0,183 | 1,352 | 0,742 | 1,122 |
| $\nu_k$ | 0 | 0 | 0,279 | 0,386 |
| $C_k$ | 0 | 0,9995 | 0,513 | 0,644 |
| $\lambda$ | −0,185 | −0,161 | −0,606 | −0,424 |
| $\varepsilon_{\text{naive}}$ | 0,172 | 6,80 | 0,354 | 13,69 |
| $\varepsilon_{\text{prop}}$ | 0 | 0 | 0,023 | 0,275 |

### 6.10 Regra de decisão (dois eixos)

$\rho_k$ diz **se você precisa de $\Phi$**; $\nu_k$ diz **se $\Phi$ basta**.

| | $\nu$ baixo | $\nu$ alto |
|---|---|---|
| **$\rho$ baixo** | subtração ingênua | ingênua + rodadas de correção |
| **$\rho$ alto** | subtração propagada | propagada + correção (ou reconstrução, como no FedRecover) |

No brinquedo: o quadrático com $T=50$ tem $\rho$ alto e $\nu = 0$, então a propagada basta ($\varepsilon=0$). O quártico com $T=50$ tem $\rho$ alto e $\nu$ alto, então a propagada mais correção resolve: em 10 rodadas, a distância a $v^{\ast}$ cai de 0,165 para 0,016.

---

## 7. Fase 5 — A lente de Lie: por que o *gradient ascent* falha

### 7.1 Clientes como campos vetoriais

Cada cliente define um campo $X_i(w) = -\nabla L_i(w)$. Treinar só com $i$ por um tempo $\tau$ é seguir o **fluxo** $\varphi^{X_i}_\tau$. O FedAvg aproxima o fluxo do campo médio $\sum_i p_iX_i$.

### 7.2 Colchete de Lie

$$
[X,Y] = (DY)\,X - (DX)\,Y .
$$

Para campos-gradiente:

$$
\boxed{A_k := [X_k, X_{-k}] = H_{-k}\,g_k - H_k\,g_{-k}}
$$

Ele é calculável com dois produtos Hessiana-vetor.

### 7.3 Teorema dos fluxos comutantes

$$
\varphi^X_s\circ\varphi^Y_t = \varphi^Y_t\circ\varphi^X_s\ \ \forall s,t \iff [X,Y] \equiv 0 .
$$

Consequência: se $A_k \equiv 0$ na região da trajetória, a ordem não importa, as contribuições se separam e **reverter o fluxo de $k$** (gradient ascent, com a renormalização) **é unlearning exato**. Permeação, nessa lente, é **não-comutatividade**, ou seja, curvatura.

**Exemplo com $A=0$ (parâmetros disjuntos):** $H_k = \mathrm{diag}(a,0)$ e $H_{-k} = \mathrm{diag}(0,b)$. Então $g_k = (a\,d_1;\ 0)$ e $g_{-k} = (0;\ b\,d_2)$, logo $H_{-k}g_k = 0$ e $H_kg_{-k} = 0$, e portanto $A = 0$. O cliente $k$ só mexe em parâmetros que ninguém mais usa.

### 7.4 BCH: o resíduo do *gradient ascent*

O treino é $e^{A+B}$, com $A = \tau p_kX_k$ e $B = \tau(1-p_k)X_{-k}$; o *gradient ascent* aplica $e^{-A}$. Pela fórmula de Baker–Campbell–Hausdorff:

$$
\log\big(e^{-A}e^{A+B}\big) = B - \tfrac12[A,B] + O(3) .
$$

Comparado com o contrafactual **escalado** $e^{B}$ (os demais andando à velocidade $1-p_k$, sem renormalização):

$$
\|w_{GA} - v^{\text{escalado}}_T\| \approx \tfrac12\,T^2\,p_k(1-p_k)\,\tau^2\,\|[X_k,X_{-k}]\| .
$$

A versão discreta usada no código é $\sum_t \tau^2 p_k(1-p_k)(T-t-1)\,A_t$. Leitura geométrica: o *unlearning* é um **laço no espaço de dados** (entra $k$, sai $k$), e o resíduo é a **holonomia**, ou seja, curvatura × área (Stokes). A área é o triângulo $\{s<t\}$ formado pelo tempo de atuação de $k$ e pelo tempo dos outros depois dele.

> O retrain **escalado** existe no protocolo justamente para isolar esse termo. Contra o retrain normal, o GA ainda carrega um erro de 1ª ordem, o "déficit de tempo" $T p_k X_{-k}$ da renormalização, que mascararia o colchete.

### 7.5 Exemplo numérico do colchete (em $w_0$)

| Grandeza | Valor |
|---|---|
| $g_k = H_3(w_0-c_3)$ | $(-6;\ -6)$ |
| $g_{-k} = 0{,}625\,g_1 + 0{,}375\,g_2$ | $(-1{,}25;\ -0{,}75)$ |
| $H_{-k}g_k = \mathrm{diag}(1{,}625;1{,}375)(-6;-6)$ | $(-9{,}75;\ -8{,}25)$ |
| $H_kg_{-k} = \begin{pmatrix}2&1\\1&2\end{pmatrix}(-1{,}25;-0{,}75)$ | $(-3{,}25;\ -2{,}75)$ |
| **$A = H_{-k}g_k - H_kg_{-k}$** (antissimétrica, permeação) | $(-6{,}5;\ -5{,}5)$, com $\Vert{}A\Vert{} = 8{,}515$ |
| **$S = H_{-k}g_k + H_kg_{-k} = \nabla\langle g_k, g_{-k}\rangle$** (simétrica, cooperação) | $(-13;\ -11)$, com $\Vert{}S\Vert{} = 17{,}029$ |
| $\theta_k = \Vert{}A\Vert{}/(\Vert{}A\Vert{}+\Vert{}S\Vert{})$ | 0,333 |
| $\cos(g_k, g_{-k})$ | **0,970** |

**Lição:** os gradientes estão quase alinhados (cosseno de 0,97), e mesmo assim um terço da interação de 2ª ordem é não-comutativa. **Cosseno alto não implica que $k$ seja fácil de esquecer**, porque o problema está na curvatura, não na direção. O cosseno e o TracIn medem a parte simétrica; a permeação é a antissimétrica.

### 7.6 *Gradient ascent* contra o contrafactual escalado (quadrático)

O GA do código é $w \leftarrow w - p_k\,\Delta_k(w)$, repetido em cada rodada de que $k$ participou.

| $T$ | resíduo real $\Vert{}w_{GA} - v^{\text{esc}}_T\Vert{}$ | previsto pelo colchete | $\varepsilon_{GA}$ (contra o retrain normal) |
|---|---|---|---|
| 3 | 0,0022 | 0,041 | 0,193 |
| 10 | 0,491 | 0,613 | 0,939 |
| 20 | 2,174 | 2,589 | 3,422 |
| 40 | 11,08 | 10,63 | 17,29 |

Leituras:

- O resíduo cresce aproximadamente com $T^2$ (×4,4 de 10 para 20 rodadas), como prevê a "área" do BCH.
- Para $T$ pequeno, a previsão erra, porque dominam os termos de discretização $O(\eta^2T)$, que não estão no colchete.
- A partir de $T\approx10$, o **GA fica pior do que não fazer nada** ($\varepsilon_{GA} > 1$). Ele também é instável por natureza: subir o gradiente de uma quadrática cresce como $(1+p_k\eta\lambda_{\max}(H_k))^T = 1{,}06^T$.

### 7.7 Hierarquia dos erros (unifica as duas lentes)

| Remoção | Aproximação implícita | Erro governado por | Índice |
|---|---|---|---|
| ingênua $\sum_t u_k^t$ | $\Phi \approx I$ | transporte | $\rho_k$ |
| *gradient ascent* em $w_T$ | $\Phi\approx I$ e $g_k(w_t)\approx g_k(w_T)$ | transporte + deriva de $g_k$ | colchete $[X_k,X_{-k}]$ |
| propagada $w_T - \hat I_k$ | $\bar J_t \approx J_t(w_t)$ | não-linearidade | $\nu_k$, $C_k$ |
| *influence functions* | $T\to\infty$, $H$ constante: $\eta\sum_j(I-\eta H)^j = H^{-1}$ | não-estacionariedade | — |

Os dois erros do GA são as **duas metades do colchete**: $H_{-k}g_k$ é o transporte de $k$ pelos demais, e $H_kg_{-k}$ é a deriva do gradiente de $k$ causada pelos demais. A subtração propagada usa os $u_k^t$ salvos, avaliados onde realmente aconteceram, então a segunda metade já vem embutida. Por isso, o primeiro termo de Magnus para $\rho$ envolve só a metade $H_{-k}g_k$.

**Conexão com *influence functions*:** a função de influência clássica, $H^{-1}\nabla L_k$, é o **limite estacionário** da soma de Duhamel (série de Neumann). A versão com horizonte finito $T$, que é o caso real do FL, é o termo transiente.

---

## 8. Protocolo experimental

### 8.1 Pipeline

| Etapa | Comando (modo) | Produz |
|---|---|---|
| 1. Baseline | `server.py --mode train` | trajetória $w_t$, $\Delta_i^t$, $g_i$, $Hr$, participação |
| 2. Gabarito | `--mode retrain --target k` | $v_t$ (contrafactual com renormalização) |
| 3. Piso de ruído | `--mode retrain --target k --tag b` | um segundo $v_t$ com outra ordem de batches |
| 4. Gabarito de Lie | `--mode retrain --target k --scaled` | $v^{\text{esc}}_t$ (sem renormalização) |
| 5. Unlearning | `--mode unlearn --target k` | $\hat I_k(t)$, $S_k$, índices, correções, GA |
| 6. Análise | `analyze.py` | $\varepsilon$, piso, $I^{\text{true}}$ vs $\hat I$, KL, acc em $D_k$, MIA |

O `run_pilot.sh` executa tudo isso para 3 alvos (maior, mediano e menor $\|u\|$ médio).

### 8.2 Métricas

| Métrica | Definição | Leitura |
|---|---|---|
| $\varepsilon_m$ | $\Vert{}w_m - v_T\Vert{}/\Vert{}w_T - v_T\Vert{}$ | menor é melhor; acima de 1, pior do que nada |
| piso | $\Vert{}v^a_T - v^b_T\Vert{}/\Vert{}w_T - v^a_T\Vert{}$ | ruído de SGD; nenhum método precisa ficar abaixo dele |
| erro de trajetória | $\Vert{}\hat I(t) - I^{\text{true}}(t)\Vert{}/\Vert{}I^{\text{true}}(t)\Vert{}$ | em $t=1$ é **ruído puro** (ali $\hat I$ é exato), então serve de régua |
| $\rho^{\text{true}}$ | $\Vert{}I^{\text{true}}(T) - S\Vert{}/\Vert{}I^{\text{true}}(T)\Vert{}$ | comparar com o $\hat\rho$ estimado |
| KL | $\frac1n\sum_x \mathrm{KL}\big(p_{\text{retrain}}(\cdot\mid x)\,\Vert{}\,p_m(\cdot\mid x)\big)$ | distância funcional ao retrain |
| acc em $D_k$ | acurácia nos dados do cliente removido | deve cair para o nível do retrain, não para zero |
| MIA AUC | $P(\ell_{\text{membro}} < \ell_{\text{não-membro}})$, por Mann–Whitney | o atacante diz "membro" quando a loss é baixa |
| gap de MIA | $\mathrm{AUC}_m - \mathrm{AUC}_{\text{retrain}}$ | o alvo é 0; em dados non-IID, o retrain **não** dá 0,5 |

> **Por que o alvo não é acurácia zero em $D_k$.** O retrain ainda generaliza para os dados de $k$, porque outros clientes têm classes parecidas. Esquecer significa ficar **igual ao retrain**, não destruir o desempenho. No teste do código com dados sintéticos, o GA zerou a acurácia em $D_k$ enquanto o retrain manteve cerca de 37%: isso está **errado**, não "esqueceu melhor".

### 8.3 Critérios de falsificação

1. A propagada não vence a ingênua nos clientes de $\rho$ alto → P1 cai.
2. $\hat\rho_k$ não se correlaciona com $\rho^{\text{true}}_k$ → P2 cai.
3. $\nu_k$ não separa quem precisa de correção → P3 cai.
4. O resíduo do GA contra o escalado não escala com o colchete → P4 cai.
5. **Estabilidade:** se $\rho_k$ e $\nu_k$ forem propriedades do cliente, devem variar pouco entre as 10 execuções para o mesmo $k$ e muito entre clientes diferentes.

### 8.4 Mapeamento teoria → artefato

| Objeto matemático | Onde está |
|---|---|
| $w_t, w_{t+1}, \Delta_i^t, g_i, p_i, n_i$ | `p01/rounds/round_TTTT.pt` |
| $v_t$ | `p01/retrain_kK/rounds/round_TTTT.pt` |
| $v^{\text{esc}}_t$ | `p01/retrain_kK_scaled/rounds/...` |
| $\hat I_k(t)$, $S_k(t)$, $u_k^t$, $A_t$, $S_t$, proxy de Magnus | `p01/unlearn_kK_tangent/propagation.pt` |
| $P_k, \rho_k, \rho^\star_k, \nu_k, C_k, \lambda, \theta_k$, GA previsto | `.../indices.json` |
| $w_u, w_{\text{naive}}, w_{GA}$, modelos corrigidos | `.../models.pt` |
| losses por amostra (MIA) e logits de teste (KL) | `.../persample.pt` |
| tudo consolidado | `summary.json` e `results.csv` |

### 8.5 Como ler o `results.csv`

Há uma linha por (execução, alvo, método). As colunas-chave são `model`, `eps`, `floor`, `kl_vs_retrain`, `test_acc`, `acc_target`, `mia_gap`, `rho` (estimado), `rho_true`, `rho_star`, `nu`, `C_k`, `lyapunov`, `bracket_theta_mean`, `ga_pred_norm` e `prop_rel_err_T`.

Gráficos naturais para depois:

- $\varepsilon$ por método, com o piso como faixa;
- $\hat\rho$ contra $\rho^{\text{true}}$ (dispersão; a diagonal é a previsão perfeita);
- $\nu$ contra $\varepsilon_{\text{prop}}$;
- curvas de $\varepsilon$ por rodada de correção, para cada ponto de partida;
- $\rho_k$ por cliente ao longo das 10 execuções (estabilidade).

---

## 9. Limitações e perguntas em aberto

- **Linearização.** O método é de 1ª ordem; $\nu_k$ mede o quanto isso pesa. Expoente de Lyapunov positivo indica que a inversão fica intrinsecamente difícil.
- **Não-convexidade.** O certificado $C_k$ só é rigoroso com um limite inferior para $\mu$. Em redes, ele é heurístico, e o retrain é aleatório: compara-se com o ponto estacionário mais próximo.
- **Ruído de SGD.** Sem fixar a ordem dos batches, $I^{\text{true}}$ inclui ruído. O piso mede isso; se ele for comparável ao $\varepsilon$ dos métodos, o experimento não tem poder.
- **Custo.** Um JVP tangente custa cerca de $(1+2\cdot\text{direções})$ vezes o treino local, por rodada. O livro-razão *online* custa um JVP por cliente rastreado.
- **O cliente $k$ online.** Na versão de pesquisa, $k$ participa do colchete, do Lyapunov, do GA e das métricas em $D_k$. A remoção propagada em si só precisa dos demais.
- **Remoções sequenciais.** Depois de remover $k$, os livros-razão dos outros foram calculados numa trajetória que continha $k$. Há um efeito cruzado de 2ª ordem a modelar.
- **Privacidade do histórico.** Guardar gradientes por cliente é um **risco**, porque gradientes podem ser invertidos para reconstruir dados. Um sistema real precisaria proteger ou descartar esse histórico, e isso entra em tensão com a rastreabilidade.
- **Pergunta aberta 1:** dá para **treinar para ser desaprendível**, penalizando só a parte antissimétrica $\|[X_i,X_{-i}]\|$ e mantendo a cooperação (parte simétrica)?
- **Pergunta aberta 2:** a generalização colaborativa **exige** não-comutatividade?

---

## 10. Literatura relacionada

| Trabalho | Relação |
|---|---|
| Koh & Liang (2017), *Understanding Black-box Predictions via Influence Functions*, ICML | $H^{-1}\nabla L$: limite estacionário da soma de Duhamel |
| Hara, Nitanda & Maehara (2019), *Data Cleansing for Models Trained with SGD*, NeurIPS | recursão linearizada pela trajetória de SGD (caso centralizado), o parente mais próximo da Fase 2 |
| Pruthi et al. (2020), TracIn, NeurIPS | influência ao longo dos checkpoints com $\Phi = I$ |
| Guo et al. (2020), *Certified Data Removal*, ICML; Neel et al. (2021), *Descent-to-Delete*, ALT | remoção certificada $(\epsilon,\delta)$ e uso da contração |
| Liu et al. (2021), FedEraser, IWQoS | usa updates históricos e calibração; não modela o transporte explicitamente |
| Cao et al. (2023), FedRecover, IEEE S&P | reconstrói a trajetória com L-BFGS sobre o histórico |
| Charles & Rush (2021), *Iterated Vector Fields and Conservatism, with Applications to FL* — [arXiv:2109.03973](https://arxiv.org/abs/2109.03973) | quando os campos são conservativos, o FedAvg é GD numa loss substituta |
| Smith et al. (2021), *On the Origin of Implicit Regularization in SGD*, ICLR | análise de erro retroativa; termos de 2ª ordem da ordem dos batches |
| *The training example Lie bracket* — [LessWrong](https://www.lesswrong.com/posts/KRwxPdq8zGX3jTF33/the-training-example-lie-bracket) | colchete entre exemplos de treino, medido em redes reais |
| *The Geometry of Sequential Learning: Lie-Bracket Prediction of Transfer Order* (2026) — [arXiv:2606.24993](https://arxiv.org/abs/2606.24993) | colchete para prever a ordem de transferência no aprendizado sequencial |
| Mavrothalassitis et al. (2025), *Ascent Fails to Forget* — [arXiv:2509.26427](https://arxiv.org/abs/2509.26427) | o GA falha pela dependência entre os conjuntos de forget e retain; o colchete é a versão geométrica disso |
| Liu et al., *A Survey on Federated Unlearning* — [arXiv:2310.20448](https://arxiv.org/abs/2310.20448) | panorama de FU |
| Maclaurin, Duvenaud & Adams (2015), *Reversible Learning*, ICML | inverter SGD com momentum de forma exata |

> Antes de afirmar novidade num artigo, faça uma revisão bibliográfica sistemática. As buscas feitas até aqui foram poucas.

---

## 11. Glossário

- **Contrafactual (*retrain*)**: a trajetória que teria acontecido sem o cliente $k$, com a mesma inicialização e a mesma participação.
- **Injeção renormalizada $u_k^t$**: o desvio de $k$ em relação à média renormalizada dos demais. É o que $k$ adicionou de fato na rodada $t$.
- **Transporte $J_t$ / propagador $\Phi$**: como as rodadas seguintes reprocessam uma perturbação no modelo.
- **Permeação**: o efeito do transporte sobre a contribuição de $k$ (amplificação, dissipação, rotação).
- **Princípio de Duhamel**: a solução de um sistema linear perturbado é a soma dos impulsos, cada um propagado do seu instante até o fim.
- **JVP (*Jacobian-vector product*)**: o produto $Jv$ calculado sem formar $J$.
- **HVP**: o produto Hessiana-vetor $Hv$ (dupla retropropagação).
- **Colchete de Lie**: mede o quanto dois fluxos deixam de comutar.
- **BCH**: a fórmula que expande $\log(e^Ae^B)$ em comutadores.
- **Holonomia**: o quanto um laço fechado deixa de voltar ao ponto inicial.
- **Expoente de Lyapunov**: a taxa média de crescimento (ou decaimento) de perturbações ao longo da trajetória.
- **Piso de ruído**: a diferença entre dois retrains idênticos a menos da ordem dos batches.

---

## Apêndice A — Script de reprodução (`toy_unlearning.py`)

```python
"""
toy_unlearning.py — exemplo de brinquedo (2 parâmetros, 3 clientes) que reproduz todos os números do material.
Só usa numpy.  python toy_unlearning.py
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------- problema
C = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([2.0, 2.0])]          # ótimos locais c_i
H = [np.diag([2.0, 1.0]), np.diag([1.0, 2.0]), np.array([[2.0, 1.0], [1.0, 2.0]])]  # curvaturas H_i
n = np.array([50, 30, 20])
p = n / n.sum()                       # (0.5, 0.3, 0.2)
k = 2                                 # cliente 3 (índice 2) será removido
rest = [0, 1]
pr = n[rest] / n[rest].sum()          # renormalizados (0.625, 0.375)
eta = 0.1
w0 = np.zeros(2)
BETA = 0.0                            # 0 = quadrático (exato); >0 = termo quártico (não linear)


def grad(i, w):
    d = w - C[i]
    return H[i] @ d + BETA * (d @ d) * d


def hess(i, w):
    d = w - C[i]
    return H[i] + BETA * ((d @ d) * np.eye(2) + 2 * np.outer(d, d))


def delta(i, w):                      # update local: 1 passo de GD (E = 1)
    return -eta * grad(i, w)


def fedavg(T, w=w0, clients=(0, 1, 2), weights=None, scale=1.0):
    weights = p if weights is None else weights
    traj = [w.copy()]
    for _ in range(T):
        w = w + scale * sum(a * delta(i, w) for a, i in zip(weights, clients))
        traj.append(w.copy())
    return traj


def run(T, verbose=False):
    W = fedavg(T)                                     # trajetória real
    V = fedavg(T, clients=rest, weights=pr)           # retrain sem k (gabarito)
    I, S, z = np.zeros(2), np.zeros(2), np.array([1.0, 0.0])
    rows, lyap, magnus, A_list = [], [], np.zeros(2), []
    for t in range(T):
        w = W[t]
        D = [delta(i, w) for i in range(3)]
        Dg = sum(p[i] * D[i] for i in range(3))
        Dbar = sum(pr[j] * D[i] for j, i in enumerate(rest))
        u = p[k] * (D[k] - Dbar)                       # injeção renormalizada
        u_alt = p[k] / (1 - p[k]) * (D[k] - Dg)        # forma equivalente
        Hm = sum(pr[j] * hess(i, w) for j, i in enumerate(rest))
        J = np.eye(2) - eta * Hm                       # transporte J_{-k}^t
        Jfull = np.eye(2) - eta * sum(p[i] * hess(i, w) for i in range(3))
        magnus += (T - t - 1) * (J @ u - u)
        gk = grad(k, w)
        gm = sum(pr[j] * grad(i, w) for j, i in enumerate(rest))
        A = Hm @ gk - hess(k, w) @ gm                  # colchete [X_k, X_{-k}]
        Sb = Hm @ gk + hess(k, w) @ gm
        A_list.append(A)
        I = J @ I + u
        S = S + u
        zz = Jfull @ z
        lyap.append(np.log(np.linalg.norm(zz)))
        z = zz / np.linalg.norm(zz)
        rows.append(dict(t=t, w=w, D=D, Dg=Dg, Dbar=Dbar, u=u, u_alt=u_alt, raw=p[k] * D[k], J=J, I=I.copy(),
                         S=S.copy(), I_true=W[t + 1] - V[t + 1], A=A, Sb=Sb))
    wT, vT = W[-1], V[-1]
    wu, wn = wT - I, wT - S
    return dict(W=W, V=V, rows=rows, I=I, S=S, wT=wT, vT=vT, wu=wu, wn=wn, lyap=lyap, magnus=magnus, A=A_list)


def indices(r, T):
    I, S, wT, vT, wu = r["I"], r["S"], r["wT"], r["vT"], r["wu"]
    nI, nS = np.linalg.norm(I), np.linalg.norm(S)
    eps = lambda x: np.linalg.norm(x - vT) / np.linalg.norm(wT - vT)
    cIS = I @ S / (nI * nS)
    a, th = np.log(nI / nS), np.arccos(np.clip(cIS, -1, 1))
    Hm = lambda w: sum(pr[j] * hess(i, w) for j, i in enumerate(rest))
    gm = lambda w: sum(pr[j] * grad(i, w) for j, i in enumerate(rest))
    HT, Hu = Hm(wT) @ I, Hm(wu) @ I
    mu = min(I @ HT, I @ Hu) / nI ** 2
    resid = np.linalg.norm(gm(wu))
    # ótimo do retrain convergido (F_{-k}), por Newton
    v = vT.copy()
    for _ in range(50):
        v = v - np.linalg.solve(Hm(v), gm(v))
    return dict(eps_naive=eps(r["wn"]), eps_prop=eps(wu), P=nI / np.linalg.norm(wT - w0),
                rho=np.linalg.norm(I - S) / nI, rho_sym=np.linalg.norm(I - S) / (nI + nS), amp=nI / nS, a=a,
                theta=th, rho_star=np.hypot(a, th), identity_lhs=np.linalg.norm(I - S) ** 2 / (nI * nS),
                identity_rhs=2 * (np.cosh(a) - np.cos(th)),
                rho_magnus=np.linalg.norm(r["magnus"]) / np.linalg.norm(S + r["magnus"]),
                nu=np.linalg.norm(HT - Hu) / np.linalg.norm(HT), mu=mu, resid=resid,
                C=1 - min(1, resid / (mu * nI)), dist_wu_vstar=np.linalg.norm(wu - v),
                bound=resid / mu, lam=np.mean(r["lyap"]), v_star=v)


def ga_vs_scaled(T):
    W = fedavg(T)
    w = W[-1].copy()
    for _ in range(T):                                  # fluxo reverso de k: w <- w - p_k Delta_k(w)
        w = w - p[k] * delta(k, w)
    Vs = fedavg(T, clients=rest, weights=pr, scale=1 - p[k])   # contrafactual escalado
    V = fedavg(T, clients=rest, weights=pr)
    r = run(T)
    tau = eta
    pred = sum(tau ** 2 * p[k] * (1 - p[k]) * (T - t - 1) * r["A"][t] for t in range(T))
    return dict(w_ga=w, vs=Vs[-1], resid=np.linalg.norm(w - Vs[-1]), pred=np.linalg.norm(pred),
                eps_ga=np.linalg.norm(w - V[-1]) / np.linalg.norm(W[-1] - V[-1]))


if __name__ == "__main__":
    for beta in (0.0, 1.0):
        BETA = beta
        print(f"\n######## BETA = {beta}  ({'quadrático' if beta == 0 else 'não linear'})")
        r = run(3)
        for row in r["rows"]:
            print(f"t={row['t']} w={row['w']} D1={row['D'][0]} D2={row['D'][1]} D3={row['D'][2]} Dg={row['Dg']} "
                  f"Dbar={row['Dbar']} u={row['u']} u_alt={row['u_alt']} raw={row['raw']}")
            print(f"     J=\n{row['J']}\n     I={row['I']} S={row['S']} I_true={row['I_true']} A={row['A']} Sb={row['Sb']}")
        print("wT", r["wT"], "vT", r["vT"], "wu", r["wu"], "wn", r["wn"])
        for T in (3, 50):
            ind = indices(run(T), T)
            print(f"T={T}", {kk: (np.round(vv, 5) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in ind.items()})
        for T in (3, 10, 20, 40):
            g = ga_vs_scaled(T)
            print(f"GA T={T} resid={g['resid']:.5f} pred={g['pred']:.5f} eps_ga={g['eps_ga']:.4f}")
```

Para reproduzir as tabelas de correção da Seção 5.6, chame `fedavg(R, w=ponto, clients=rest, weights=pr)` e meça a distância a `indices(...)["v_star"]`.

---

## Apêndice B — Derivações completas

### B.1 Equivalência das duas formas da injeção

Com $\Delta_g = p_k\Delta_k + (1-p_k)\bar\Delta_{-k}$, temos $\bar\Delta_{-k} = \dfrac{\Delta_g - p_k\Delta_k}{1-p_k}$. Então:

$$
p_k(\Delta_k - \bar\Delta_{-k}) = p_k\,\frac{(1-p_k)\Delta_k - \Delta_g + p_k\Delta_k}{1-p_k} = \frac{p_k}{1-p_k}(\Delta_k - \Delta_g).\ \square
$$

Caso-limite: se só $k$ participou de uma rodada ($p_k=1$), não há demais; então $\bar\Delta_{-k} := 0$ e $u_k = \Delta_k$ (o contrafactual não anda). O código trata esse caso.

### B.2 Identidade da lei dos cossenos

$$
\|I-S\|^2 = \|I\|^2 + \|S\|^2 - 2\|I\|\|S\|\cos\theta .
$$

Dividindo por $\|I\|\|S\|$, com $A = \|I\|/\|S\| = e^a$:

$$
\frac{\|I-S\|^2}{\|I\|\|S\|} = A + \frac1A - 2\cos\theta = e^a + e^{-a} - 2\cos\theta = 2(\cosh a - \cos\theta).\ \square
$$

E também $= 4\sinh^2(a/2) + 4\sin^2(\theta/2)$: a parte hiperbólica é a radial e a circular é a angular.

### B.3 Solução da recursão (Duhamel discreto)

Por indução: $I(1) = u^0$; supondo $I(t) = \sum_{s<t}\Phi(t,s+1)u^s$, segue que

$$
I(t+1) = J_tI(t) + u^t = \sum_{s<t}J_t\Phi(t,s+1)u^s + u^t = \sum_{s<t+1}\Phi(t+1,s+1)u^s,
$$

porque $J_t\Phi(t,s+1) = \Phi(t+1,s+1)$ e $\Phi(t+1,t+1) = I$. $\square$

### B.4 Limite estacionário: de Duhamel às *influence functions*

Se $J_t = I - \eta H$ é constante e $u^t = u$ é constante, então $I(T) = \sum_{j=0}^{T-1}(I-\eta H)^ju$. Para $T\to\infty$ e $0 < \eta\lambda(H) < 2$, a série de Neumann converge:

$$
\sum_{j\ge0}(I-\eta H)^j = (\eta H)^{-1},
$$

e com $u = -\eta\,p_k g_k$ (o passo de $k$ é $-\eta g_k$) obtém-se $I(\infty) = -p_k\,H^{-1}g_k$, logo $w_u = w_T + p_kH^{-1}g_k$: exatamente a correção de Newton/*influence function*. $\square$

### B.5 Certificado por convexidade forte

Se $F$ é $\mu$-fortemente convexa com mínimo $v^{\ast}$, então $\langle\nabla F(w) - \nabla F(v^{\ast}),\ w - v^{\ast}\rangle \ge \mu\|w - v^{\ast}\|^2$. Como $\nabla F(v^{\ast}) = 0$, Cauchy–Schwarz dá $\|\nabla F(w)\|\,\|w - v^{\ast}\| \ge \mu\|w - v^{\ast}\|^2$, ou seja, $\|w - v^{\ast}\| \le \|\nabla F(w)\|/\mu$. $\square$

Usar $\mu_{\text{dir}} > \mu_{\min}$ quebra a garantia (Seção 6.6).

### B.6 Segundo termo de BCH

Para operadores $X, Y$:

$$
\log(e^Xe^Y) = X + Y + \tfrac12[X,Y] + \tfrac1{12}\big([X,[X,Y]] + [Y,[Y,X]]\big) + \dots
$$

Com $X = -A$ e $Y = A+B$: $X+Y = B$ e $\tfrac12[-A, A+B] = -\tfrac12[A,B]$, porque $[A,A] = 0$. $\square$

Para fluxos de campos vetoriais, a convenção de ordem da composição pode inverter o sinal do comutador. As normas não mudam.
