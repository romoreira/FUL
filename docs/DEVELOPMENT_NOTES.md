# Unlearning Federado por Propagação de Influência

**Um guia para entender a ideia: primeiro a intuição e a teoria, depois os números.**

## Como ler este documento

O texto tem duas partes que percorrem **o mesmo caminho**:

- **Parte I — Entendendo o método.** Conta a história em linguagem simples e, em seguida, formaliza cada fase. Não tem contas.
- **Parte II — O exemplo numérico.** Refaz exatamente as mesmas fases com um problema pequeno (3 clientes, 2 parâmetros), conta por conta.

As seções se correspondem. Se uma fórmula da Parte I parecer abstrata, vá ao exemplo de mesmo número na Parte II.

| Fase | Pergunta que responde | Parte I | Parte II |
|---|---|---|---|
| 1. Learning | como o modelo é treinado e o que guardar? | Seção 1 | Exemplo 1 |
| 2. Rastreabilidade | quanto do modelo atual vem do cliente k? | Seção 2 | Exemplo 2 |
| 3. Unlearning | como tirar essa parte? | Seção 3 | Exemplo 3 |
| 4. Índices | em que remoção dá para confiar? | Seção 4 | Exemplo 4 |
| 5. Lente de Lie | por que "desfazer de trás para frente" falha? | Seção 5 | Exemplo 5 |
| 6. Protocolo | como testar tudo isso de verdade? | Seção 6 | — |

## Sumário

- Parte I — Entendendo o método
  - 0. A ideia em linguagem simples
  - 1. Fase 1 — Learning: o treino federado como uma trajetória
  - 2. Fase 2 — Rastreabilidade: a influência como um saldo que evolui
  - 3. Fase 3 — Unlearning: subtrair o saldo
  - 4. Fase 4 — Índices: em que remoção confiar
  - 5. Fase 5 — A lente de Lie: quando a ordem importa
  - 6. Protocolo experimental
  - 7. Limitações e perguntas em aberto
- Parte II — O exemplo numérico, fase a fase
  - Exemplo 0. O problema de brinquedo
  - Exemplo 1. Learning
  - Exemplo 2. Rastreabilidade
  - Exemplo 3. Unlearning
  - Exemplo 4. Índices
  - Exemplo 5. Lente de Lie
- Apêndices: A. Notação · B. Derivações · C. Glossário · D. Literatura

---

# Parte I — Entendendo o método

## 0. A ideia em linguagem simples

### 0.1 O problema

No *Federated Learning* (FL), vários clientes (hospitais, celulares, empresas) treinam juntos um modelo sem compartilhar seus dados. A cada rodada, o servidor envia o modelo atual, cada cliente o ajusta com os próprios dados e devolve o ajuste, e o servidor faz a média ponderada desses ajustes. O algoritmo mais comum é o **FedAvg**.

Um dia, um cliente pede para ser **esquecido**, seja por direito à privacidade (como prevê a LGPD), seja porque seus dados estavam corrompidos. A resposta "perfeita" é retreinar tudo do zero sem esse cliente, o chamado ***retrain***. Só que isso custa o treino inteiro de novo. O objetivo do *unlearning* é chegar perto do *retrain* gastando muito menos.

### 0.2 Por que "tirar o que o cliente mandou" não funciona

A ideia ingênua é guardar tudo o que o cliente $k$ enviou e, no fim, subtrair do modelo. Ela falha por três motivos, e cada um vira uma peça do método.

**Motivo 1: a média muda quando alguém sai (renormalização).** Pense numa turma que calcula a média das opiniões de seus alunos, com pesos proporcionais à experiência de cada um. Se um aluno sai, os pesos dos outros **aumentam**: eles passam a responder pela média sozinhos. Então o que aquele aluno realmente acrescentava não era a opinião dele inteira, era **a diferença entre a opinião dele e a da turma**. No FedAvg acontece o mesmo: a contribuição real do cliente $k$ em cada rodada é o seu **desvio** em relação aos demais. Chamaremos isso de **injeção**.

**Motivo 2: o que foi injetado não fica parado (transporte).** Pense numa conta bancária com juros. Cada depósito passa a render (ou a perder) juros nos meses seguintes. O saldo de hoje **não** é a soma dos depósitos: cada depósito foi corrigido pelas taxas de todos os meses posteriores.

No FL, os "depósitos" são as injeções do cliente $k$, e os "juros" são a reação dos **outros clientes**. Depois que $k$ empurra o modelo, os outros continuam treinando a partir desse ponto e reprocessam o empurrão: podem reabsorvê-lo em parte (juros negativos, ou **dissipação**), ampliá-lo (juros positivos, ou **amplificação**) ou mudar sua direção (**rotação**, que não existe na conta bancária mas existe em muitas dimensões).

Um exemplo de bolso: o cliente deposita 100 no mês 0 e mais 100 no mês 1, com juros de −10% ao mês. No fim do mês 1, o saldo é $0{,}9 \times 100 + 100 = 190$, e não 200. A subtração ingênua tiraria 200, ou seja, **10 a mais do que o cliente realmente deixou**. Esse fenômeno de a contribuição se espalhar e se misturar com a dos outros é o que a literatura chama de ***knowledge permeation***.

**Motivo 3: a ordem importa (não-comutatividade).** Calçar a meia e depois o sapato não é o mesmo que calçar o sapato e depois a meia. Girar um livro 90° em torno de um eixo e depois de outro dá um resultado diferente de fazer na ordem inversa. No treino acontece algo parecido: o cliente $k$ e os demais não só somam empurrões, **cada um muda o terreno onde o outro empurra**. Por isso, "desfazer o cliente $k$ de trás para frente" no fim do treino (o *gradient ascent*, uma técnica muito usada) não devolve o modelo que existiria sem ele.

### 0.3 A proposta em três frases

1. Tratar a influência do cliente $k$ como um **saldo**: um vetor que diz o quanto o modelo atual está deslocado por causa de $k$.
2. A cada rodada, esse saldo recebe uma **nova injeção** de $k$ e é **corrigido pelos "juros"** dos outros clientes.
3. Para esquecer $k$, **subtrair o saldo final** do modelo.

Em símbolos (cada termo é explicado na Seção 2):

```math
I_k(t+1) = J_t \, I_k(t) + u_k^t, \qquad I_k(0) = 0, \qquad w_u = w_T - \hat I_k(T).
```

### 0.4 O que queremos testar

A proposta é uma **hipótese**. Ela faz previsões que podem dar errado:

| # | Previsão | O que a derrubaria |
|---|---|---|
| P1 | subtrair o saldo propagado aproxima o *retrain* melhor do que a subtração ingênua e o *gradient ascent* | a propagada não vencer a ingênua justamente nos clientes muito "permeados" |
| P2 | um índice de permeação ($\rho_k$) prevê o erro da subtração ingênua | o $\rho_k$ estimado não acompanhar o verdadeiro |
| P3 | um índice de não-linearidade ($\nu_k$) prevê quando a subtração propagada precisa de ajustes | $\nu_k$ não separar os clientes que precisam de correção |
| P4 | o colchete de Lie prevê o erro do *gradient ascent* | o erro do GA não crescer com o colchete |

---

## 1. Fase 1 — Learning: o treino federado como uma trajetória

> **Em uma frase:** o treino é uma sequência de modelos $w_0, w_1, \dots, w_T$; para rastrear contribuições depois, é preciso guardar o suficiente dessa sequência para reconstruí-la e decompô-la.

### 1.1 Intuição

Imagine o modelo como uma bola numa paisagem de colinas e vales. Cada cliente tem a sua paisagem (a sua *loss*), com o vale no lugar que seus dados preferem. A cada rodada, cada cliente dá alguns passos morro abaixo na sua paisagem, e o servidor move a bola para a média ponderada desses passos. A sequência de posições da bola é a **trajetória** do treino. Ela termina perto do vale da paisagem média, que é um meio-termo entre os vales dos clientes.

### 1.2 Formalização

Cada cliente $i$ tem $n_i$ amostras e peso $p_i = n_i / \sum_j n_j$. Na rodada $t$, ele recebe $w_t$, faz $E$ passos de SGD e devolve o resultado $\Phi_i(w_t)$. Seu **update** é a diferença. O servidor faz a média:

```math
\Delta_i^t = \Phi_i(w_t) - w_t, \qquad w_{t+1} = w_t + \sum_{i=1}^{N} p_i \, \Delta_i^t .
```

Com SGD puro, passo $\eta$ e batches $B_0, \dots, B_{E-1}$:

```math
\Phi_i(w) = w - \eta \sum_{s=0}^{E-1} \nabla L_{i,B_s}(w_s), \qquad w_0 = w, \quad w_{s+1} = w_s - \eta \, \nabla L_{i,B_s}(w_s).
```

Matematicamente, o treino é a **órbita de um sistema dinâmico discreto**: um mapa $w_t \mapsto w_{t+1}$ aplicado $T$ vezes.

### 1.3 O que já se faz para "provar que aprendeu"

Na prática, mostra-se que o FedAvg convergiu observando que a loss global e a acurácia de validação estabilizam e que $\Vert w_{t+1} - w_t \Vert$ tende a zero. A teoria garante convergência a um ponto estacionário sob hipóteses de suavidade, taxa de aprendizado adequada e heterogeneidade limitada entre clientes.

**Nada disso diz quem contribuiu com o quê.** É essa lacuna que as próximas fases preenchem.

### 1.4 O que guardar (o "livro-razão" do treino)

| Grandeza | Para que serve |
|---|---|
| modelo antes e depois de cada rodada ($w_t$, $w_{t+1}$) | reconstruir a trajetória |
| update de cada cliente ($\Delta_i^t$) | calcular a injeção de cada cliente |
| gradiente de cada cliente antes e depois do treino local | colchete de Lie; pares secantes para aproximar a curvatura (L-BFGS) |
| nº de amostras, pesos e quem participou de cada rodada | pesos e renormalização |
| produtos da Hessiana por vetores aleatórios | espectro da curvatura; traço por Hutchinson |
| cossenos entre updates e normas das injeções | alinhamento, *client drift*, grafo de influência |

Duas checagens simples confirmam que o histórico está íntegro: o $w_t$ de cada rodada é o $w_{t+1}$ da anterior, e $w_{t+1} - w_t$ é exatamente $\sum_i p_i \Delta_i^t$.

---

## 2. Fase 2 — Rastreabilidade: a influência como um saldo que evolui

> **Em uma frase:** a influência de $k$ é a distância entre o mundo real e um mundo paralelo sem $k$; ela evolui recebendo injeções de $k$ e sendo transportada pelos outros clientes.

### 2.1 Dois mundos

Imagine dois treinos acontecendo lado a lado:

- **Mundo A (real):** todos os clientes participam. Trajetória $w_0, w_1, \dots, w_T$.
- **Mundo B (contrafactual):** o cliente $k$ nunca existiu. Mesma inicialização, mesmas rodadas, mesmos outros clientes. Trajetória $v_0, v_1, \dots, v_T$. Esse é o *retrain*.

No mundo B, os pesos dos demais são **renormalizados**: $p'_i = n_i / \sum_{j \neq k} n_j$.

```math
v_{t+1} = v_t + \sum_{i \neq k} p'_i \, \Delta_i(v_t), \qquad v_0 = w_0 .
```

### 2.2 O estado de influência

A influência de $k$ na rodada $t$ é a diferença entre os dois mundos:

```math
I_k(t) = w_t - v_t .
```

Ela é um **vetor** do espaço de parâmetros: tem tamanho e direção. Não é uma nota nem uma porcentagem. É um **estado** que muda a cada rodada, exatamente como o saldo da conta bancária. No fim, $I_k(T) = w_T - v_T$ é tudo o que precisaríamos subtrair para chegar ao *retrain*.

O problema é que não conhecemos o mundo B (é justamente o *retrain* que queremos evitar). Precisamos de uma regra que calcule $I_k$ **só com o que aconteceu no mundo A**.

### 2.3 Como o saldo evolui: injeção e transporte

Em cada rodada, a diferença entre os mundos muda por dois motivos:

1. **Injeção:** no mundo A, o cliente $k$ dá o seu empurrão; no mundo B, não. Isso cria uma diferença nova, $u_k^t$.
2. **Transporte:** os outros clientes treinam nos dois mundos, mas partindo de pontos diferentes, então reagem de forma um pouco diferente. Essa diferença de reação reprocessa a diferença que já existia. Quem descreve isso é a matriz $J_t$.

Juntando as duas coisas, temos a regra central do método:

```math
I_k(t+1) = J_t \, I_k(t) + u_k^t .
```

Uma intuição importante: os outros clientes puxam **os dois mundos** para o mesmo lugar (o vale deles). Por isso, a diferença entre os mundos tende a **encolher** com o tempo. Esse é o caso de dissipação, ou juros negativos, e é o comportamento típico perto da convergência.

### 2.4 A injeção renormalizada

Do Motivo 1 (Seção 0.2): o que $k$ acrescenta é o **desvio** em relação à média renormalizada dos demais. Com $\bar\Delta_{-k}^t = \sum_{i \neq k} p'_i \Delta_i^t$:

```math
u_k^t = p_k \left( \Delta_k^t - \bar\Delta_{-k}^t \right) = \frac{p_k}{1 - p_k} \left( \Delta_k^t - \Delta_g^t \right),
\qquad \Delta_g^t = \sum_i p_i \Delta_i^t .
```

A segunda forma é prática: só usa o update de $k$ e o update global, que o servidor já tem. A equivalência entre as duas está no Apêndice B.1.

Três leituras ajudam a fixar a ideia:

- **Subtrair o update bruto ($p_k \Delta_k^t$) apaga demais.** A diferença entre o bruto e a injeção é $p_k \bar\Delta_{-k}^t$, que é o que **os outros teriam feito no lugar de $k$**. Esse pedaço pertence ao *retrain* e não deve ser removido.
- **Um cliente igual à média não ensina nada.** Se $\Delta_k^t = \bar\Delta_{-k}^t$, então $u_k^t = 0$. Removê-lo não muda o destino do modelo, só a velocidade com que chega lá.
- **Se só $k$ participou de uma rodada,** o mundo B não anda nessa rodada, e a injeção é o update inteiro ($u_k^t = \Delta_k^t$).

### 2.5 O transporte

A matriz $J_t$ responde à pergunta: **"se o modelo estivesse um pouquinho deslocado na direção $v$, como os outros clientes reagiriam?"** Formalmente, é a Jacobiana do mapa de uma rodada **sem** $k$, avaliada no mundo real:

```math
J_t = \sum_{i \neq k} p'_i \, \frac{\partial \Phi_i}{\partial w}(w_t).
```

Com um único passo local ($E = 1$), $\partial \Phi_i / \partial w = I - \eta H_i$, onde $H_i$ é a Hessiana (a curvatura) da loss do cliente $i$. Logo:

```math
J_t = I - \eta \, \bar H_{-k}(w_t), \qquad \bar H_{-k} = \sum_{i \neq k} p'_i H_i .
```

Lendo a fórmula: onde os outros clientes têm curvatura alta (vale estreito), eles corrigem rápido qualquer desvio, e a influência de $k$ encolhe muito. Onde a curvatura é baixa (vale largo), o desvio sobrevive.

Com $E$ passos locais, a Jacobiana vira um produto, um fator por passo:

```math
\frac{\partial \Phi_i}{\partial w} = \prod_{s=E-1}^{0} \left( I - \eta \, H_{i,B_s}(w_s) \right).
```

**Como calcular sem montar matrizes.** Em redes neurais, $J_t$ teria milhões de linhas. O que se calcula é o produto $J_t v$ (um *Jacobian-vector product*, ou JVP). Cada cliente refaz sua trajetória local a partir de $w_t$ e, a cada passo, atualiza o vetor $v \leftarrow (I - \eta H_{B_s}(w_s)) v$, o que custa um produto Hessiana-vetor por passo. Isso é o JVP **exato** do SGD local. O servidor combina os resultados com os pesos $p'_i$.

**Dois achados da implementação:**

- A aproximação "congelada" $J \approx I - \eta E \, H(w_t)$ é barata, mas **instável** quando $\eta E \Vert H \Vert$ passa de 2: na CNN de teste, o saldo explodiu.
- Em redes com ReLU e max-pool, o mapa de SGD é **descontínuo** (o gradiente salta nas fronteiras de ativação). Estimar $J_t v$ por diferença finita cruza esses saltos e também explode. O JVP tangente é a derivada "em quase todo ponto" e é o correto.

### 2.6 Somando tudo: o princípio de Duhamel

Desenrolando a regra da Seção 2.3 rodada por rodada (prova no Apêndice B.3), o saldo final é a soma de todas as injeções, **cada uma corrigida pelos "juros" das rodadas seguintes**:

```math
I_k(T) = \sum_{t=0}^{T-1} \Phi(T, t+1) \, u_k^t,
\qquad \Phi(T, s) = J_{T-1} J_{T-2} \cdots J_s, \qquad \Phi(T, T) = I .
```

$\Phi(T, s)$ é o **propagador**: leva uma perturbação feita na rodada $s$ até o fim do treino. Uma injeção antiga atravessa mais rodadas, então é mais transformada. Na física e nas equações diferenciais, essa fórmula é o **princípio de Duhamel** (ou variação das constantes). Na conta bancária, é o saldo com juros compostos e variáveis.

Se não houvesse transporte ($\Phi = I$), o saldo seria a soma simples das injeções:

```math
S_k = \sum_{t=0}^{T-1} u_k^t .
```

É exatamente isso que a subtração ingênua remove.

### 2.7 Onde entra a aproximação

A regra $I_k(t+1) = J_t I_k(t) + u_k^t$ é **exata** se $J_t$ for a Jacobiana **média** ao longo do segmento entre os dois mundos (teorema do valor médio na forma integral, Apêndice B.4). Só que esse segmento depende do mundo B, que não conhecemos. Por isso, usamos $J_t$ calculada no mundo real, em $w_t$.

O erro dessa troca é proporcional ao quanto a curvatura **muda** entre os dois mundos: algo como $M \Vert I_k(t) \Vert$, onde $M$ mede a variação da Hessiana. Duas consequências:

- Se a loss for **quadrática**, a curvatura não muda e o método é **exato**.
- Quanto maior a influência e mais "torta" a paisagem, maior o erro. **Toda a não-linearidade do problema mora aqui.**

### 2.8 Rastreamento durante o treino

Nada impede manter o saldo de **todos** os clientes enquanto o modelo treina, com um JVP por cliente por rodada. Assim, a qualquer momento, sabe-se quanto do modelo atual vem de cada um.

```
Algoritmo 1 — FedAvg com livro-razão de influência
para cada rodada t = 0, ..., T-1:
    cada cliente i treina e devolve Δ_i = Φ_i(w_t) − w_t
    w_{t+1} ← w_t + Σ_i p_i Δ_i
    para cada cliente rastreado k:
        u_k ← p_k/(1 − p_k) · (Δ_k − Δ_g)        # injeção renormalizada
        I_k ← J_{−k}(w_t) · I_k + u_k            # transporte + injeção
```

---

## 3. Fase 3 — Unlearning: subtrair o saldo

> **Em uma frase:** esquecer $k$ é subtrair do modelo final o saldo propagado; a subtração ingênua subtrai depósitos sem juros e pode deixar o modelo pior do que antes.

### 3.1 A operação

```math
w_u = w_T - \hat I_k(T) \quad \text{(propagada)}, \qquad w_{\text{naive}} = w_T - S_k \quad \text{(ingênua)}.
```

O chapéu em $\hat I_k$ lembra que ele é uma estimativa (por causa da Seção 2.7).

```
Algoritmo 2 — Unlearning por propagação
I ← 0
para cada rodada salva t = 0, ..., T-1:        # replay do histórico
    u ← p_k (Δ_k − Δ̄_{−k})                      # só dados salvos
    I ← Σ_{i≠k} p'_i J_i(w_t) I + u              # clientes restantes calculam J_i I
w_u ← w_T − I
(opcional) algumas rodadas de FedAvg sem k a partir de w_u
```

O custo é um JVP por cliente restante por rodada salva, sem retreinar nada.

### 3.2 Como medir o acerto

```math
\varepsilon(w) = \frac{\Vert w - v_T \Vert}{\Vert w_T - v_T \Vert}.
```

$\varepsilon = 0$ é o *retrain* perfeito; $\varepsilon = 1$ equivale a não fazer nada; $\varepsilon > 1$ é **pior do que não fazer nada**.

Como $w_T - v_T = I_k(T)$, valem duas identidades úteis:

```math
\varepsilon(w_{\text{naive}}) = \frac{\Vert I_k(T) - S_k \Vert}{\Vert I_k(T) \Vert},
\qquad
\varepsilon(w_u) = \frac{\Vert \hat I_k(T) - I_k(T) \Vert}{\Vert I_k(T) \Vert}.
```

A primeira diz que o erro da ingênua é **exatamente o efeito do transporte**. A segunda diz que o erro da propagada é **exatamente o erro de estimar o saldo**.

### 3.3 Por que a ingênua falha (e pode piorar tudo)

No caso típico de dissipação, os outros clientes já reabsorveram boa parte das injeções antigas. A subtração ingênua tira essas injeções de novo, ou seja, **subtrai o que o sistema já tinha esquecido**. Em treinos longos, isso empurra o modelo para longe do *retrain*, e o erro passa de 1.

Pior: subtrair demais pode jogar o modelo numa região onde a curvatura é muito alta. Ali, um passo de treino normal ultrapassa o vale, e o treino **diverge**.

### 3.4 Rodadas de correção

Depois da remoção, podem-se rodar algumas rodadas de FedAvg **só com os clientes restantes** para "polir" o resultado. Em problemas fortemente convexos, cada rodada reduz a distância ao ótimo sem $k$ por um fator fixo (o maior autovalor de $J$). Duas observações:

- A remoção propagada economiza rodadas: começa perto de onde as outras só chegam depois de muitas rodadas.
- Em problemas convexos, até "não remover nada e continuar treinando sem $k$" chega lá, e o *unlearning* vira uma questão de custo. Em redes neurais (não-convexas), **não há essa garantia**: o modelo pode ficar preso num vale que ainda memoriza $k$.

---

## 4. Fase 4 — Índices: em que remoção confiar

> **Em uma frase:** cada índice responde a uma pergunta diferente: quanto de $k$ há no modelo, quanto os outros transformaram essa parte, se a aproximação é confiável e quanto da remoção está garantida.

| Índice | Pergunta |
|---|---|
| $P_k$ | quanto do modelo vem de $k$? |
| $\rho_k$, $\rho^{\star}_k$ | quanto os outros transformaram a contribuição de $k$? |
| $\nu_k$ | a linearização é confiável? |
| $C_k$ | quanto da remoção está garantida? |
| $\lambda$ | o sistema como um todo esquece ou amplifica? |
| $\theta_k$ | quão "não-comutativa" é a relação de $k$ com os demais? (Seção 5) |

### 4.1 Intensidade

Que fração do deslocamento total do modelo se deve a $k$:

```math
P_k = \frac{\Vert \hat I_k(T) \Vert}{\Vert w_T - w_0 \Vert}.
```

**Atenção:** intensidade não é permeação. Dois clientes com o mesmo $P_k$ podem exigir esforços de remoção completamente diferentes.

### 4.2 Permeação: a forma direta e seu defeito

Sem transporte, teríamos $\hat I_k = S_k$. A permeação mede o quanto isso falha:

```math
\rho_k = \frac{\Vert \hat I_k(T) - S_k \Vert}{\Vert \hat I_k(T) \Vert}.
```

Pela identidade da Seção 3.2, $\rho_k$ é **exatamente** o erro da subtração ingênua. O que se testa no experimento é se o $\rho_k$ **estimado** se aproxima do verdadeiro.

O defeito: a fórmula é **assimétrica**. Se o saldo for 10 vezes maior que a soma (amplificação), $\rho_k = 0{,}9$; se for 10 vezes menor (dissipação), $\rho_k = 9$. O mesmo fator 10 dá índices que diferem por 10 vezes, e a dissipação é justamente o caso mais comum.

### 4.3 O índice canônico: decomposição log-polar

A saída é separar **tamanho** e **direção**:

```math
A_k = \frac{\Vert \hat I_k \Vert}{\Vert S_k \Vert} \ \text{(amplificação)},
\qquad a_k = \ln A_k,
\qquad \theta_k = \arccos \frac{\langle \hat I_k, S_k \rangle}{\Vert \hat I_k \Vert \, \Vert S_k \Vert} \ \text{(rotação)}.
```

Vale uma identidade **exata**, que vem da lei dos cossenos (Apêndice B.2):

```math
\frac{\Vert \hat I_k - S_k \Vert^2}{\Vert \hat I_k \Vert \, \Vert S_k \Vert} = 2 \left( \cosh a_k - \cos \theta_k \right) \approx a_k^2 + \theta_k^2 .
```

Isso sugere o índice:

```math
\rho^{\star}_k = \sqrt{a_k^2 + \theta_k^2} .
```

Geometricamente, $\rho^{\star}_k$ é a distância entre $\hat I_k$ e $S_k$ numa geometria em que só importam **escala** (em logaritmo) e **ângulo**. Em 2D, é o módulo do logaritmo complexo de $\hat I_k / S_k$. Ele trata amplificar e dissipar pelo mesmo fator como igualmente graves, não depende da escala ($\eta$, tamanho das injeções) e diz se a permeação é radial ($a_k$) ou angular ($\theta_k$).

**Cuidado com cancelamentos:** medido sobre as somas, um transporte que amplifica uma injeção e dissipa outra pode dar $\hat I_k \approx S_k$ por coincidência. A versão robusta mede cada injeção separadamente e agrega com pesos proporcionais ao tamanho de cada uma.

### 4.4 Não-linearidade

O que derruba a remoção propagada **não é o transporte**, que a fórmula captura, mas a **mudança de curvatura** entre o modelo original e o modelo removido (Seção 2.7):

```math
\nu_k = \frac{\Vert \bar H_{-k}(w_T) \, \hat I_k - \bar H_{-k}(w_u) \, \hat I_k \Vert}{\Vert \bar H_{-k}(w_T) \, \hat I_k \Vert}.
```

Se $\nu_k$ é zero, a curvatura não mudou e a remoção é confiável. Se é grande, a remoção é só um primeiro chute e precisa de correção.

### 4.5 Certificado de confiança

Se a loss sem $k$ é $\mu$-fortemente convexa (um vale "redondo", com curvatura pelo menos $\mu$ em toda direção), então a distância de qualquer ponto ao ótimo é controlada pelo gradiente naquele ponto (Apêndice B.6):

```math
\Vert w - v^{\ast} \Vert \le \frac{\Vert \nabla F_{-k}(w) \Vert}{\mu}
\qquad \Rightarrow \qquad
C_k = 1 - \min \left( 1, \ \frac{\Vert \nabla F_{-k}(w_u) \Vert / \mu}{\Vert \hat I_k \Vert} \right).
```

$C_k$ é a fração da remoção que está **garantida**. O bom é que o gradiente em $w_u$ se calcula sem *retrain*: basta uma rodada em que os clientes restantes enviam gradientes.

Três cuidados, todos vistos no exemplo:

- O certificado compara com o **ótimo** sem $k$ ($v^{\ast}$), não com o *retrain* de $T$ rodadas. **Só faz sentido quando o treino convergiu.**
- O código estima $\mu$ na direção removida (quociente de Rayleigh). Esse valor pode ser **maior** do que a menor curvatura real, e aí o certificado fica otimista.
- Em redes neurais, não há convexidade forte global: $C_k$ é uma heurística.

### 4.6 Expoente de Lyapunov

Mede se o sistema como um todo **esquece** ou **amplifica** perturbações:

```math
\lambda = \lim_{T \to \infty} \frac{1}{T} \ln \Vert \Phi(T, 0) \, z \Vert .
```

Se $\lambda \lt 0$, uma contribuição de $\Delta t$ rodadas atrás é reduzida por um fator próximo de $e^{\lambda \Delta t}$, e o sistema esquece. Se $\lambda \gt 0$, pequenas diferenças crescem e inverter o treino fica intrinsecamente difícil.

**Atenção:** $\lambda$ mede **estabilidade** do sistema, não permeação de um cliente. Dois sistemas podem ter o mesmo $\lambda$ e permeações diferentes.

### 4.7 Um atalho barato

Para estimar a permeação sem multiplicar Jacobianas em cadeia, usa-se a primeira ordem da expansão de Magnus:

```math
\hat I_k - S_k \approx \sum_t (T - t - 1) \left( J_t - I \right) u_k^t .
```

Custa um JVP por rodada e é paralelizável, mas só vale para horizontes curtos ($\eta (T - t) \Vert H \Vert$ pequeno).

### 4.8 A regra de decisão

Os dois índices principais respondem a perguntas complementares: **$\rho_k$ diz se você precisa do transporte; $\nu_k$ diz se o transporte basta.**

| | $\nu_k$ baixo | $\nu_k$ alto |
|---|---|---|
| **$\rho_k$ baixo** | subtração ingênua basta | ingênua + rodadas de correção |
| **$\rho_k$ alto** | subtração propagada basta | propagada + rodadas de correção (ou reconstrução mais pesada) |

---

## 5. Fase 5 — A lente de Lie: quando a ordem importa

> **Em uma frase:** permeação é não-comutatividade; o colchete de Lie mede o quanto $k$ e os outros "mudam o terreno um do outro", e é isso que faz o *gradient ascent* falhar.

### 5.1 A intuição

Volte ao exemplo da meia e do sapato. Duas operações **comutam** quando a ordem não importa. Somar números comuta. Girar objetos em 3D não comuta.

No treino, cada cliente "puxa" o modelo para o seu vale. Se as puxadas comutassem, daria para separá-las: tirar a de $k$ no fim seria como se ela nunca tivesse existido. Elas não comutam porque, depois que $k$ puxa, os outros passam a puxar **de um ponto diferente**, com um gradiente diferente. E vice-versa.

### 5.2 Clientes como campos vetoriais

Cada cliente define um **campo vetorial** $X_i(w) = -\nabla L_i(w)$: em cada ponto do espaço de parâmetros, uma seta que aponta morro abaixo para aquele cliente. Treinar só com $i$ é seguir as setas, o que se chama **fluxo** do campo. O FedAvg segue (aproximadamente) o fluxo do campo médio.

### 5.3 O colchete de Lie

O **colchete de Lie** mede o quanto dois fluxos deixam de comutar:

```math
[X, Y] = (DY) \, X - (DX) \, Y .
```

Para campos que são gradientes, ele fica com uma forma bem concreta:

```math
A_k = [X_k, X_{-k}] = H_{-k} \, g_k - H_k \, g_{-k} .
```

Em palavras: **o quanto o gradiente dos outros muda quando se anda na direção de $k$, menos o quanto o gradiente de $k$ muda quando se anda na direção dos outros**. Calculá-lo custa dois produtos Hessiana-vetor.

### 5.4 O teorema que dá sentido a tudo

**Teorema dos fluxos comutantes:** dois fluxos comutam (a ordem nunca importa) **se e somente se** o colchete é zero.

Consequência direta: se $A_k = 0$ na região do treino, reverter o fluxo de $k$ no fim (gradient ascent, com a renormalização) é **unlearning exato**. Logo, nessa lente, **permeação é não-comutatividade**, que, em geometria, é um tipo de curvatura.

Um caso em que o colchete é zero: o cliente $k$ só mexe em parâmetros que nenhum outro cliente usa (parâmetros disjuntos). Aí não há interação, e remover $k$ é trivial.

### 5.5 Quanto o gradient ascent erra: BCH e holonomia

Para quantificar o erro, usa-se a **fórmula de Baker–Campbell–Hausdorff (BCH)**, que expande o "logaritmo" de uma composição. Se o treino é $e^{A+B}$ (com $A$ a parte de $k$ e $B$ a dos outros) e o *gradient ascent* aplica $e^{-A}$:

```math
\log \left( e^{-A} e^{A+B} \right) = B - \tfrac{1}{2} [A, B] + \dots
```

Com $A = T \tau p_k X_k$ e $B = T \tau (1 - p_k) X_{-k}$ ($\tau$ é o "tempo" de uma rodada):

```math
\Vert w_{GA} - v^{\text{esc}}_T \Vert \approx \tfrac{1}{2} \, T^2 \, p_k (1 - p_k) \, \tau^2 \, \Vert [X_k, X_{-k}] \Vert .
```

Aqui $v^{\text{esc}}$ é um contrafactual **escalado**, em que os demais andam à velocidade $1 - p_k$, sem renormalização. Ele existe no protocolo para **isolar o colchete**. Contra o *retrain* normal, o GA carrega ainda um erro de primeira ordem (o "tempo que faltou" por causa da renormalização), que esconderia o colchete.

Leitura geométrica: o *unlearning* é um **laço** no espaço dos dados (o cliente entra e depois sai). Num espaço curvo, percorrer um laço não devolve ao ponto de partida, e o desvio é a **holonomia**: curvatura (o colchete) vezes **área** do laço. A área cresce com $T^2$, por isso o erro do GA cresce rápido com o tamanho do treino.

### 5.6 Cooperação contra permeação

A interação de segunda ordem entre $k$ e os demais tem uma parte simétrica e uma antissimétrica:

```math
S = H_{-k} \, g_k + H_k \, g_{-k} = \nabla \langle g_k, g_{-k} \rangle \ \text{(cooperação)},
\qquad
A = H_{-k} \, g_k - H_k \, g_{-k} \ \text{(permeação)}.
```

A parte simétrica é o gradiente do alinhamento entre $k$ e os outros, que é o que o cosseno e métodos como o TracIn medem. A antissimétrica é o colchete. O índice $\theta_k = \Vert A \Vert / (\Vert A \Vert + \Vert S \Vert)$ diz que fração da interação é permeação.

**Lição central:** gradientes muito alinhados (cosseno alto) podem ter colchete grande. **Cosseno alto não significa que o cliente é fácil de esquecer.** O problema está na curvatura, não na direção.

### 5.7 Juntando as duas lentes: a hierarquia dos erros

| Remoção | O que ela supõe sem dizer | Erro vem de | Índice |
|---|---|---|---|
| ingênua ($S_k$) | que não há transporte ($\Phi = I$) | transporte | $\rho_k$ |
| *gradient ascent* | sem transporte e gradiente de $k$ constante no tempo | transporte + deriva do gradiente de $k$ | colchete |
| propagada ($\hat I_k$) | curvatura igual nos dois mundos | não-linearidade | $\nu_k$, $C_k$ |
| *influence functions* | treino infinito com curvatura constante | não-estacionariedade | — |

Os dois erros do GA são as **duas metades do colchete**: $H_{-k} g_k$ é o transporte de $k$ pelos outros, e $H_k g_{-k}$ é a deriva do gradiente de $k$ provocada pelos outros. A subtração propagada usa as injeções salvas, calculadas onde realmente aconteceram, então a segunda metade já vem embutida.

**Conexão com *influence functions*:** a correção clássica $H^{-1} \nabla L_k$ é o **limite** da soma de Duhamel quando o treino é infinito e a curvatura constante (série de Neumann, Apêndice B.5). A versão com $T$ finito, que é o caso real do FL, inclui o termo transiente.

---

## 6. Protocolo experimental

> **Em uma frase:** treinar normalmente salvando tudo, gerar o gabarito (*retrain*), aplicar os métodos e medir a distância de cada um ao gabarito, sem esquecer o ruído.

### 6.1 As etapas

| Etapa | O que faz | Para quê |
|---|---|---|
| 1. Baseline | FedAvg normal salvando todo o histórico | o mundo A |
| 2. Gabarito | *retrain* sem $k$, mesma inicialização e participação | o mundo B |
| 3. Piso de ruído | um segundo *retrain*, com outra ordem de batches | medir o ruído do SGD |
| 4. Gabarito de Lie | *retrain* escalado, sem renormalização | isolar o colchete |
| 5. Unlearning | propagação, remoção, índices, correções e GA | os métodos |
| 6. Análise | erros, piso, trajetória, métricas funcionais | o veredito |

### 6.2 As métricas

| Métrica | Ideia | Leitura |
|---|---|---|
| $\varepsilon$ | distância ao *retrain*, relativa a não fazer nada | menor é melhor; acima de 1, pior do que nada |
| piso | distância entre dois *retrains* que só diferem na ordem dos batches | nenhum método precisa ficar abaixo disso |
| erro de trajetória | $\hat I_k(t)$ contra $w_t - v_t$, rodada a rodada | na rodada 1 é ruído puro (ali a estimativa é exata), então serve de régua |
| $\rho$ verdadeiro | o mesmo índice calculado com o saldo verdadeiro | comparar com o estimado |
| KL | diferença entre as previsões do modelo e as do *retrain* | distância funcional |
| acurácia em $D_k$ | desempenho nos dados do cliente removido | deve ficar igual à do *retrain*, não zero |
| MIA (AUC) | chance de um atacante adivinhar que os dados de $k$ foram usados | deve ficar igual à do *retrain* |

**Por que a meta não é acurácia zero nos dados de $k$:** o *retrain* continua acertando boa parte deles, porque outros clientes têm dados parecidos. Esquecer é **ficar igual ao retrain**, não destruir o desempenho. No teste do código com dados sintéticos, o GA zerou a acurácia em $D_k$ enquanto o *retrain* mantinha cerca de 37%. Isso é um erro, não um "esquecimento melhor".

### 6.3 O ruído do SGD

Sem fixar a ordem dos batches, dois *retrains* idênticos não terminam no mesmo ponto. Então a "verdade" $w_t - v_t$ inclui ruído. O **piso** mede esse ruído. Se ele for comparável ao erro dos métodos, o experimento não consegue distingui-los: é preciso mais rodadas, mais repetições ou ordem de batches fixa.

### 6.4 Critérios de falsificação

1. A propagada não vence a ingênua nos clientes de $\rho$ alto: P1 cai.
2. O $\rho$ estimado não acompanha o verdadeiro: P2 cai.
3. $\nu$ não separa os clientes que precisam de correção: P3 cai.
4. O erro do GA contra o gabarito escalado não cresce com o colchete: P4 cai.
5. **Estabilidade:** se $\rho_k$ e $\nu_k$ são propriedades do cliente, devem variar pouco entre repetições para o mesmo $k$ e muito entre clientes diferentes.

---

## 7. Limitações e perguntas em aberto

- **É uma aproximação de primeira ordem.** O $\nu_k$ mede o quanto isso pesa. Com expoente de Lyapunov positivo, inverter fica intrinsecamente difícil.
- **Redes neurais não são convexas.** O certificado $C_k$ só é rigoroso com um limite inferior para a curvatura. Além disso, o próprio *retrain* é aleatório: compara-se com o ponto estacionário mais próximo.
- **Custo.** O JVP exato custa algumas vezes o treino local por rodada. O livro-razão *online* custa um JVP por cliente rastreado.
- **O cliente $k$ precisa estar disponível** na versão de pesquisa, para o colchete, o GA e as métricas em $D_k$. A remoção propagada em si só precisa dos clientes restantes.
- **Remoções em sequência.** Depois de remover $k$, os saldos dos outros foram calculados numa trajetória que continha $k$. Há um efeito cruzado a modelar.
- **Privacidade do histórico.** Guardar gradientes por cliente é um **risco**: gradientes podem ser invertidos para reconstruir dados. Um sistema real precisaria proteger ou descartar esse histórico, o que entra em tensão com a rastreabilidade.
- **Pergunta aberta 1:** dá para **treinar para ser desaprendível**, penalizando só a parte antissimétrica (o colchete) e mantendo a cooperação?
- **Pergunta aberta 2:** a generalização colaborativa **exige** não-comutatividade?

---

# Parte II — O exemplo numérico, fase a fase

Todos os números a seguir foram calculados em precisão dupla e arredondados para 4 a 6 casas. O separador decimal é a vírgula.

## Exemplo 0. O problema de brinquedo

Parâmetro $w$ com 2 coordenadas, 3 clientes, loss quadrática:

```math
L_i(w) = \tfrac{1}{2} (w - c_i)^{\top} H_i \, (w - c_i),
\qquad
H_1 = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix},
\quad
H_2 = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix},
\quad
H_3 = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}.
```

| Cliente | ótimo local $c_i$ | $n_i$ | $p_i$ | $p'_i$ (sem o cliente 3) |
|---|---|---|---|---|
| 1 | $(1;\ 0)$ | 50 | 0,5 | 0,625 |
| 2 | $(0;\ 1)$ | 30 | 0,3 | 0,375 |
| **3 = k** | $(2;\ 2)$ | 20 | 0,2 | — |

Configuração: passo $\eta = 0{,}1$, um passo local por rodada ($E = 1$, gradiente completo), início em $w_0 = (0;\ 0)$, e o cliente 3 é o que será removido.

Com $E = 1$, o update local é simplesmente $\Delta_i(w) = -\eta \, H_i (w - c_i)$.

**Os dois ótimos que importam:**

- Com todos os clientes: a curvatura média é $\bar H = \sum_i p_i H_i$, com linhas $(1{,}7;\ 0{,}2)$ e $(0{,}2;\ 1{,}5)$. Resolvendo $\bar H w = \sum_i p_i H_i c_i = (2{,}2;\ 1{,}8)$, obtém-se $w^{\ast} \approx (1{,}1713;\ 1{,}0438)$.
- Sem o cliente 3: $\bar H_{-k} = 0{,}625 \, H_1 + 0{,}375 \, H_2 = \mathrm{diag}(1{,}625;\ 1{,}375)$, e $v^{\ast} = (1{,}25 / 1{,}625;\ 0{,}75 / 1{,}375) \approx (0{,}7692;\ 0{,}5455)$.

O que o cliente 3 "ensinou" ao modelo convergido é $w^{\ast} - v^{\ast} \approx (0{,}402;\ 0{,}498)$: ele puxa o modelo para perto de $(2;\ 2)$.

**Variante não-linear**, para ver onde o método deixa de ser exato: soma-se um termo quártico.

```math
L_i(w) = \tfrac{1}{2} d^{\top} H_i \, d + \tfrac{1}{4} \Vert d \Vert^4, \quad d = w - c_i,
\qquad
\nabla L_i = H_i d + \Vert d \Vert^2 d,
\qquad
\nabla^2 L_i = H_i + \Vert d \Vert^2 I + 2 d d^{\top}.
```

Agora a curvatura **muda** com $w$.

> **Por que este exemplo?** No caso quadrático, tudo é linear e a teoria é exata: dá para ver a estrutura sem ruído. No quártico, aparecem os erros de linearização, que são exatamente o que os índices devem detectar.

---

## Exemplo 1. Learning (corresponde à Seção 1)

### Rodada 0, à mão

No ponto inicial $w_0 = (0;\ 0)$:

| Cliente | $w_0 - c_i$ | gradiente $g_i = H_i (w_0 - c_i)$ | update $\Delta_i = -0{,}1 \, g_i$ |
|---|---|---|---|
| 1 | $(-1;\ 0)$ | $(-2;\ 0)$ | $(0{,}2;\ 0)$ |
| 2 | $(0;\ -1)$ | $(0;\ -2)$ | $(0;\ 0{,}2)$ |
| 3 | $(-2;\ -2)$ | $(-6;\ -6)$ | $(0{,}6;\ 0{,}6)$ |

Para o cliente 3: $H_3 (-2;\ -2) = (2 \cdot (-2) + 1 \cdot (-2);\ 1 \cdot (-2) + 2 \cdot (-2)) = (-6;\ -6)$.

Média ponderada:

```math
\Delta_g^0 = 0{,}5 \, (0{,}2;\ 0) + 0{,}3 \, (0;\ 0{,}2) + 0{,}2 \, (0{,}6;\ 0{,}6) = (0{,}22;\ 0{,}18),
\qquad w_1 = (0{,}22;\ 0{,}18).
```

### As três primeiras rodadas

| $t$ | $w_t$ | $\Delta_1^t$ | $\Delta_2^t$ | $\Delta_3^t$ | $\Delta_g^t$ |
|---|---|---|---|---|---|
| 0 | $(0;\ 0)$ | $(0{,}2;\ 0)$ | $(0;\ 0{,}2)$ | $(0{,}6;\ 0{,}6)$ | $(0{,}22;\ 0{,}18)$ |
| 1 | $(0{,}22;\ 0{,}18)$ | $(0{,}156;\ -0{,}018)$ | $(-0{,}022;\ 0{,}164)$ | $(0{,}538;\ 0{,}542)$ | $(0{,}179;\ 0{,}1486)$ |
| 2 | $(0{,}399;\ 0{,}3286)$ | $(0{,}1202;\ -0{,}03286)$ | $(-0{,}0399;\ 0{,}13428)$ | $(0{,}48734;\ 0{,}49438)$ | $(0{,}145598;\ 0{,}12273)$ |
| 3 | $(0{,}544598;\ 0{,}45133)$ | | | | |

**O que observar:** o cliente 3 tem os maiores updates, porque está longe do seu ótimo $(2;\ 2)$ e tem curvatura alta. Ele "puxa" o modelo bem mais que os outros, apesar de ter o menor peso.

**Checagem do histórico:** na rodada 1, $0{,}5 \cdot 0{,}156 + 0{,}3 \cdot (-0{,}022) + 0{,}2 \cdot 0{,}538 = 0{,}078 - 0{,}0066 + 0{,}1076 = 0{,}179$. Bate com $\Delta_g^1$.

---

## Exemplo 2. Rastreabilidade (corresponde à Seção 2)

### 2.1 O mundo B (contrafactual)

Sem o cliente 3, com pesos $0{,}625$ e $0{,}375$:

| $t$ | $v_t$ |
|---|---|
| 0 | $(0;\ 0)$ |
| 1 | $(0{,}125;\ 0{,}075)$ |
| 2 | $(0{,}229688;\ 0{,}139688)$ |
| 3 | $(0{,}317363;\ 0{,}19548)$ |

Rodada 0: $v_1 = 0{,}625 \cdot (0{,}2;\ 0) + 0{,}375 \cdot (0;\ 0{,}2) = (0{,}125;\ 0{,}075)$.

### 2.2 O saldo verdadeiro

A distância entre os mundos, $I_k(t) = w_t - v_t$:

| $t$ | $I_k(t)$ verdadeiro |
|---|---|
| 1 | $(0{,}22 - 0{,}125;\ 0{,}18 - 0{,}075) = (0{,}095;\ 0{,}105)$ |
| 2 | $(0{,}169312;\ 0{,}188912)$ |
| 3 | $(0{,}227235;\ 0{,}25585)$ |

Esse é o alvo. A pergunta é se conseguimos chegar nele **sem** calcular o mundo B.

### 2.3 A injeção da rodada 0, passo a passo

1. Média renormalizada dos demais: $\bar\Delta_{-k}^0 = 0{,}625 \cdot (0{,}2;\ 0) + 0{,}375 \cdot (0;\ 0{,}2) = (0{,}125;\ 0{,}075)$.
2. Desvio do cliente 3: $(0{,}6;\ 0{,}6) - (0{,}125;\ 0{,}075) = (0{,}475;\ 0{,}525)$.
3. Injeção: $u_k^0 = 0{,}2 \cdot (0{,}475;\ 0{,}525) = (0{,}095;\ 0{,}105)$.
4. Conferência pela forma com o update global: $\frac{0{,}2}{0{,}8} \cdot [(0{,}6;\ 0{,}6) - (0{,}22;\ 0{,}18)] = 0{,}25 \cdot (0{,}38;\ 0{,}42) = (0{,}095;\ 0{,}105)$. ✓
5. **Comparação com o update bruto:** $p_k \Delta_k^0 = 0{,}2 \cdot (0{,}6;\ 0{,}6) = (0{,}12;\ 0{,}12)$.

A diferença $(0{,}12;\ 0{,}12) - (0{,}095;\ 0{,}105) = (0{,}025;\ 0{,}015)$ é exatamente $p_k \bar\Delta_{-k}^0 = 0{,}2 \cdot (0{,}125;\ 0{,}075)$: **o que os outros clientes teriam feito no lugar do cliente 3**. Subtrair o update bruto apagaria também esse pedaço.

Note também que $u_k^0$ coincide com o saldo verdadeiro da rodada 1. Na primeira rodada, o saldo é sempre só a primeira injeção.

| $t$ | update bruto $p_k \Delta_k^t$ | média dos demais $\bar\Delta_{-k}^t$ | injeção $u_k^t$ |
|---|---|---|---|
| 0 | $(0{,}12;\ 0{,}12)$ | $(0{,}125;\ 0{,}075)$ | $(0{,}095;\ 0{,}105)$ |
| 1 | $(0{,}1076;\ 0{,}1084)$ | $(0{,}08925;\ 0{,}05025)$ | $(0{,}08975;\ 0{,}09835)$ |
| 2 | $(0{,}097468;\ 0{,}098876)$ | $(0{,}060162;\ 0{,}029818)$ | $(0{,}085436;\ 0{,}092913)$ |

### 2.4 O transporte

Com um passo local e loss quadrática, $J$ é constante:

```math
J = I - 0{,}1 \cdot \mathrm{diag}(1{,}625;\ 1{,}375) = \mathrm{diag}(0{,}8375;\ 0{,}8625).
```

**Leitura:** a cada rodada, os clientes 1 e 2 reabsorvem cerca de 16% da influência do cliente 3 na primeira coordenada e cerca de 14% na segunda. É dissipação: juros negativos de 14% a 16% por rodada.

**Com dois passos locais**, a Jacobiana do cliente 1 seria $(I - 0{,}1 H_1)^2 = \mathrm{diag}(0{,}8^2;\ 0{,}9^2) = \mathrm{diag}(0{,}64;\ 0{,}81)$: um fator por passo.

### 2.5 O saldo pela fórmula de Duhamel

Para $T = 3$, os propagadores são:

```math
\Phi(3, 1) = J^2 = \mathrm{diag}(0{,}701406;\ 0{,}743906), \qquad \Phi(3, 2) = J, \qquad \Phi(3, 3) = I.
```

| Termo | Cálculo | Valor |
|---|---|---|
| injeção da rodada 0, propagada por 2 rodadas | $(0{,}701406 \cdot 0{,}095;\ 0{,}743906 \cdot 0{,}105)$ | $(0{,}066634;\ 0{,}078110)$ |
| injeção da rodada 1, propagada por 1 rodada | $(0{,}8375 \cdot 0{,}08975;\ 0{,}8625 \cdot 0{,}09835)$ | $(0{,}075166;\ 0{,}084827)$ |
| injeção da rodada 2, sem propagação | $u_k^2$ | $(0{,}085436;\ 0{,}092913)$ |
| **soma = saldo estimado** | | $(0{,}227236;\ 0{,}255850)$ |
| saldo verdadeiro | $w_3 - v_3$ | $(0{,}227235;\ 0{,}255850)$ ✓ |

**O que observar:** a injeção da rodada 0 encolheu de $(0{,}095;\ 0{,}105)$ para $(0{,}067;\ 0{,}078)$. Cerca de 30% dela foi "esquecida" pelo sistema em duas rodadas.

Rodada a rodada, comparando com a soma simples (sem juros):

| $t$ | saldo propagado $\hat I_k(t)$ | saldo verdadeiro | soma simples $S_k(t)$ |
|---|---|---|---|
| 1 | $(0{,}095;\ 0{,}105)$ | $(0{,}095;\ 0{,}105)$ | $(0{,}095;\ 0{,}105)$ |
| 2 | $(0{,}169313;\ 0{,}188913)$ | $(0{,}169312;\ 0{,}188912)$ | $(0{,}18475;\ 0{,}20335)$ |
| 3 | $(0{,}227235;\ 0{,}25585)$ | $(0{,}227235;\ 0{,}25585)$ | $(0{,}270186;\ 0{,}296263)$ |

No quadrático, a estimativa é **exata** (as diferenças estão na sexta casa, por arredondamento). A soma simples **superestima** o saldo, como no exemplo de bolso da conta bancária.

### 2.6 O que muda no caso não-linear

Com o termo quártico, a curvatura depende do ponto, e $J_t$ muda a cada rodada. A partir da rodada 1, aparecem termos fora da diagonal, ou seja, **rotação**:

```math
J_0 = \begin{pmatrix} 0{,}6125 & 0 \\ 0 & 0{,}6875 \end{pmatrix},
\qquad
J_1 = \begin{pmatrix} 0{,}741 & 0{,}048 \\ 0{,}048 & 0{,}761 \end{pmatrix},
\qquad
J_2 = \begin{pmatrix} 0{,}720 & 0{,}033 \\ 0{,}033 & 0{,}726 \end{pmatrix}.
```

| $t$ | injeção $u_k^t$ | saldo propagado | saldo verdadeiro | erro relativo |
|---|---|---|---|---|
| 1 | $(0{,}4025;\ 0{,}4175)$ | $(0{,}4025;\ 0{,}4175)$ | $(0{,}4025;\ 0{,}4175)$ | 0 |
| 2 | $(0{,}197194;\ 0{,}209525)$ | $(0{,}515461;\ 0{,}546721)$ | $(0{,}504823;\ 0{,}542120)$ | 1,6% |
| 3 | $(0{,}148374;\ 0{,}159126)$ | $(0{,}537506;\ 0{,}573036)$ | $(0{,}541933;\ 0{,}591128)$ | 2,3% |

**O que observar:** o erro nasce na rodada 2 e cresce devagar. Ele vem de usar $J_t$ calculada no mundo real em vez da média ao longo do segmento entre os mundos (Seção 2.7). A primeira rodada é sempre exata.

---

## Exemplo 3. Unlearning (corresponde à Seção 3)

### 3.1 Treino curto ($T = 3$), caso quadrático

| Modelo | parâmetros | erro $\varepsilon$ |
|---|---|---|
| original $w_T$ | $(0{,}544598;\ 0{,}45133)$ | 1 |
| ingênuo $w_T - S_k$ | $(0{,}274413;\ 0{,}155067)$ | **0,1723** |
| propagado $w_T - \hat I_k$ | $(0{,}317363;\ 0{,}19548)$ | **0** |
| *retrain* $v_T$ | $(0{,}317363;\ 0{,}19548)$ | 0 |

Cálculo do erro da ingênua: $\Vert w_T - v_T \Vert = 0{,}34219$ e $\Vert w_{\text{naive}} - v_T \Vert = 0{,}058974$, logo $\varepsilon = 0{,}058974 / 0{,}34219 = 0{,}1723$.

### 3.2 Treino longo ($T = 50$): a ingênua fica pior do que nada

| | $T = 3$ | $T = 50$ |
|---|---|---|
| erro da ingênua (quadrático) | 0,1723 | **6,80** |
| erro da propagada (quadrático) | 0 | 0 |

Com 50 rodadas, o sistema já reabsorveu quase todas as injeções antigas: o saldo verdadeiro é só 12,8% da soma simples. A ingênua subtrai a soma inteira, ou seja, **subtrai de novo o que já tinha sido esquecido**, e termina 6,8 vezes mais longe do *retrain* do que o modelo original.

### 3.3 Caso não-linear

| | $T = 3$ | $T = 50$ |
|---|---|---|
| erro da ingênua | 0,354 | 13,69 |
| erro da propagada | **0,023** | **0,275** |

A propagada deixa de ser exata, mas continua de 15 a 50 vezes melhor que a ingênua. O erro que sobra é o da linearização, que o índice $\nu_k$ detecta (Exemplo 4).

### 3.4 Rodadas de correção ($T = 50$)

Distância ao ótimo sem o cliente 3 ($v^{\ast}$) depois de $R$ rodadas de FedAvg só com os clientes 1 e 2:

| Ponto de partida | $R = 0$ | $R = 5$ | $R = 10$ | $R = 20$ |
|---|---|---|---|---|
| **Quadrático:** original | 0,6402 | 0,2898 | 0,1324 | 0,0283 |
| ingênuo | 4,3577 | 1,9473 | 0,8793 | 0,1844 |
| propagado | 0,0004 | 0,0002 | 0,0001 | 0,0000 |
| **Não-linear:** original | 0,6005 | 0,1530 | 0,0467 | 0,0047 |
| ingênuo | 8,2209 | **diverge** | — | — |
| propagado | 0,1651 | 0,0503 | 0,0158 | 0,0016 |

**O que observar:**

1. A remoção propagada começa onde as outras só chegam depois de 10 a 20 rodadas de correção.
2. No não-linear, a ingênua jogou o modelo tão longe que a curvatura ficou enorme, e o treino de correção **divergiu**.
3. No quadrático (convexo), até partir do original chega lá. Ali o *unlearning* economiza tempo, mas o destino é o mesmo. Em redes neurais, isso não é garantido.

---

## Exemplo 4. Índices (corresponde à Seção 4)

### 4.1 Intensidade

$P_k = 0{,}34219 / 0{,}70731 = 0{,}484$ no treino curto: cerca de 48% do deslocamento do modelo se deve ao cliente 3. Com $T = 50$, $P_k = 0{,}408$.

### 4.2 Permeação direta

$\rho_k = \Vert \hat I_k - S_k \Vert / \Vert \hat I_k \Vert = 0{,}058974 / 0{,}34219 = 0{,}1723$, igual ao erro da ingênua, como a teoria prevê.

**O defeito da assimetria**, com $S = (1;\ 0)$:

| Caso | saldo $I$ | $\rho$ |
|---|---|---|
| amplificação ×10 | $(10;\ 0)$ | $9 / 10 = 0{,}9$ |
| dissipação ×10 | $(0{,}1;\ 0)$ | $0{,}9 / 0{,}1 = 9$ |

### 4.3 Decomposição log-polar

No treino curto (quadrático):

1. Amplificação: $A = 0{,}34219 / 0{,}40096 = 0{,}8534$ (o saldo é 85% da soma, então houve dissipação).
2. Escala em logaritmo: $a = \ln 0{,}8534 = -0{,}1585$.
3. Rotação: o cosseno entre $\hat I_k$ e $S_k$ é $0{,}999913$, logo $\theta = 0{,}0132$ rad (quase nenhuma).
4. Índice: $\rho^{\star} = \sqrt{0{,}1585^2 + 0{,}0132^2} = \sqrt{0{,}02512 + 0{,}00017} = 0{,}159$.
5. Conferência da identidade exata: o lado esquerdo vale $0{,}058974^2 / (0{,}34219 \cdot 0{,}40096) = 0{,}02535$, e o direito vale $2 (\cosh(-0{,}1585) - \cos 0{,}0132) = 2 (1{,}012589 - 0{,}999913) = 0{,}02535$. ✓

**Leitura:** a permeação aqui é quase toda **radial** (dissipação), sem rotação, porque $J$ encolhe as duas coordenadas quase igualmente.

Comparando as três versões do índice:

| Caso | $\rho$ | $\rho_{\text{sym}} = \frac{\Vert I - S \Vert}{\Vert I \Vert + \Vert S \Vert}$ | $\rho^{\star}$ |
|---|---|---|---|
| amplificação ×10 | 0,9 | 0,818 | 2,303 |
| dissipação ×10 | 9 | 0,818 | 2,303 |
| rotação de 90°, mesmo tamanho | 1,414 | 0,707 | 1,571 |
| brinquedo, $T = 3$ | 0,1723 | 0,0794 | 0,1590 |
| brinquedo, $T = 50$ | 6,80 | 0,773 | 2,056 |

### 4.4 Não-linearidade

| Cenário | $\nu_k$ | erro da propagada |
|---|---|---|
| quadrático (qualquer $T$) | 0 | 0 |
| quártico, $T = 3$ | 0,279 | 0,023 |
| quártico, $T = 50$ | 0,386 | 0,275 |

No quadrático, a curvatura não muda, então $\nu_k = 0$ e a propagada é exata. No quártico, a curvatura muda cerca de 28% a 39% ao longo do segmento de remoção, e o erro aparece.

### 4.5 Certificado de confiança

**Treino curto (quadrático, $T = 3$):**

| Grandeza | Valor |
|---|---|
| gradiente dos restantes em $w_u$ | 0,878 |
| curvatura na direção removida ($\mu_{\text{dir}}$) | 1,485 |
| limite garantido para a distância a $v^{\ast}$ | $0{,}878 / 1{,}485 = 0{,}591$ |
| distância real de $w_u$ a $v^{\ast}$ | 0,572 (o limite vale) |
| $C_k$ | **0** |

Por que zero, se $w_u$ é exatamente o *retrain*? Porque o certificado compara com o **ótimo** $v^{\ast}$, e o *retrain* de 3 rodadas ainda está a 0,57 dele. **O certificado só faz sentido quando o treino convergiu.**

**Treino longo (quadrático, $T = 50$):**

| Grandeza | Valor |
|---|---|
| gradiente dos restantes em $w_u$ | $4{,}93 \times 10^{-4}$ |
| $\mu_{\text{dir}}$ | 1,4736 |
| limite com $\mu_{\text{dir}}$ | $3{,}35 \times 10^{-4}$ |
| distância real | $3{,}52 \times 10^{-4}$ (**o limite foi violado**) |
| limite com a menor curvatura real ($\mu_{\min} = 1{,}375$) | $3{,}58 \times 10^{-4}$ (vale) |
| $C_k$ | 0,9995 |

**Lição:** a curvatura medida na direção removida (1,4736) é maior que a menor curvatura real (1,375), e por isso o certificado fica ligeiramente otimista. O rigoroso exige um limite inferior para a curvatura. No quártico ($T = 3$), o limite também falhou (0,382 garantido contra 0,397 real), porque a curvatura muda.

### 4.6 Expoente de Lyapunov

A curvatura média com todos os clientes tem autovalores 1,376 e 1,824. Então $J$ do sistema completo tem autovalores 0,8624 e 0,8176, e

```math
\lambda \to \ln 0{,}8624 = -0{,}148 .
```

A estimativa com 50 rodadas dá −0,161 (ainda há efeito transiente). Em 10 rodadas, uma contribuição cai para cerca de $0{,}862^{10} \approx 23\%$. No quártico, $\lambda = -0{,}42$: o sistema esquece mais rápido.

### 4.7 O atalho de Magnus

| | $T = 3$ | $T = 50$ |
|---|---|---|
| $\rho$ (verdadeiro) | 0,172 | 6,80 |
| $\rho$ pelo atalho | 0,183 | 1,35 |

Funciona bem no treino curto e falha no longo, como a condição de validade prevê.

### 4.8 Resumo dos índices nos quatro cenários

| Índice | Quadrático, $T=3$ | Quadrático, $T=50$ | Quártico, $T=3$ | Quártico, $T=50$ |
|---|---|---|---|---|
| $P_k$ | 0,484 | 0,408 | 0,620 | 0,294 |
| $\rho_k$ | 0,172 | 6,80 | 0,381 | 19,25 |
| $\rho_{\text{sym}}$ | 0,079 | 0,773 | 0,160 | 0,906 |
| amplificação $A_k$ | 0,853 | 0,128 | 0,724 | 0,049 |
| rotação $\theta_k$ (rad) | 0,013 | 0,080 | 0,007 | 0,001 |
| $\rho^{\star}_k$ | 0,159 | 2,056 | 0,323 | 3,008 |
| atalho de Magnus | 0,183 | 1,352 | 0,742 | 1,122 |
| $\nu_k$ | 0 | 0 | 0,279 | 0,386 |
| $C_k$ | 0 | 0,9995 | 0,513 | 0,644 |
| $\lambda$ | −0,185 | −0,161 | −0,606 | −0,424 |
| erro da ingênua | 0,172 | 6,80 | 0,354 | 13,69 |
| erro da propagada | 0 | 0 | 0,023 | 0,275 |

### 4.9 A regra de decisão aplicada

- **Quadrático, $T = 50$:** $\rho$ alto e $\nu = 0$, então a subtração propagada basta. De fato, o erro é zero.
- **Quártico, $T = 50$:** $\rho$ alto e $\nu$ alto, então propagada mais correção. De fato, em 10 rodadas de correção, a distância a $v^{\ast}$ cai de 0,165 para 0,016.

---

## Exemplo 5. Lente de Lie (corresponde à Seção 5)

### 5.1 O colchete no ponto inicial

| Grandeza | Cálculo | Valor |
|---|---|---|
| gradiente do cliente 3, $g_k$ | $H_3 (w_0 - c_3)$ | $(-6;\ -6)$ |
| gradiente médio dos outros, $g_{-k}$ | $0{,}625 \, (-2;\ 0) + 0{,}375 \, (0;\ -2)$ | $(-1{,}25;\ -0{,}75)$ |
| curvatura dos outros aplicada a $g_k$ | $\mathrm{diag}(1{,}625;\ 1{,}375) \, (-6;\ -6)$ | $(-9{,}75;\ -8{,}25)$ |
| curvatura de $k$ aplicada a $g_{-k}$ | $H_3 \, (-1{,}25;\ -0{,}75)$ | $(-3{,}25;\ -2{,}75)$ |
| **colchete $A$ (permeação)** | diferença das duas linhas acima | $(-6{,}5;\ -5{,}5)$, norma 8,515 |
| **parte simétrica $S$ (cooperação)** | soma das duas linhas acima | $(-13;\ -11)$, norma 17,029 |
| fração não-comutativa $\theta_k$ | $8{,}515 / (8{,}515 + 17{,}029)$ | 0,333 |
| cosseno entre $g_k$ e $g_{-k}$ | $12 / (8{,}485 \cdot 1{,}458)$ | **0,970** |

**Lição:** os gradientes estão quase alinhados (cosseno de 0,97), e mesmo assim **um terço** da interação de segunda ordem é não-comutativa. Um método que olhasse só o cosseno concluiria que o cliente 3 "concorda" com os outros e seria fácil de remover. O colchete mostra que não.

### 5.2 Gradient ascent contra o gabarito escalado

O *gradient ascent* do experimento desfaz o cliente 3 no fim: em cada rodada de que ele participou, aplica $w \leftarrow w - p_k \Delta_k(w)$.

| $T$ | erro real do GA (contra o escalado) | previsto pelo colchete | erro $\varepsilon$ do GA (contra o *retrain* normal) |
|---|---|---|---|
| 3 | 0,0022 | 0,041 | 0,193 |
| 10 | 0,491 | 0,613 | 0,939 |
| 20 | 2,174 | 2,589 | 3,422 |
| 40 | 11,08 | 10,63 | 17,29 |

**O que observar:**

- O erro cresce aproximadamente com $T^2$ (fator 4,4 de 10 para 20 rodadas), como prevê a "área do laço" da Seção 5.5.
- Com $T$ pequeno, a previsão erra: ali dominam efeitos de discretização, que não estão no colchete.
- A partir de cerca de 10 rodadas, o GA fica **pior do que não fazer nada** ($\varepsilon \gt 1$). Além disso, ele é instável por natureza: subir o gradiente de uma quadrática faz o erro crescer como $1{,}06^T$, onde $1{,}06 = 1 + p_k \eta \lambda_{\max}(H_3) = 1 + 0{,}2 \cdot 0{,}1 \cdot 3$.

---

# Apêndices

## A. Notação

| Símbolo | Significado |
|---|---|
| $N$, $i$, $k$ | número de clientes; cliente genérico; cliente a remover |
| $n_i$, $p_i$, $p'_i$ | amostras; peso com todos; peso renormalizado sem $k$ |
| $L_i$, $g_i$, $H_i$ | loss, gradiente e Hessiana do cliente $i$ |
| $\eta$, $E$, $\tau$ | passo; nº de passos locais; "tempo" de uma rodada ($\eta E$) |
| $w_t$, $w_T$ | modelo antes da rodada $t$; modelo final |
| $\Phi_i$ | mapa de treino local do cliente $i$ |
| $\Delta_i^t$, $\Delta_g^t$, $\bar\Delta_{-k}^t$ | update do cliente; update global; média renormalizada sem $k$ |
| $v_t$, $v^{\ast}$ | trajetória do *retrain*; ótimo sem $k$ |
| $I_k(t)$, $\hat I_k(t)$ | saldo de influência verdadeiro; estimado |
| $u_k^t$ | injeção renormalizada |
| $J_t$, $\Phi(T, s)$ | transporte de uma rodada; propagador da rodada $s$ ao fim |
| $S_k$ | soma simples das injeções |
| $\varepsilon$ | erro relativo ao *retrain* |
| $P_k, \rho_k, \rho^{\star}_k, \nu_k, C_k, \lambda, \theta_k$ | índices da Seção 4 e 5 |
| $X_i$, $[X, Y]$ | campo vetorial do cliente; colchete de Lie |

## B. Derivações

### B.1 As duas formas da injeção são iguais

Como $\Delta_g = p_k \Delta_k + (1 - p_k) \bar\Delta_{-k}$, temos $\bar\Delta_{-k} = (\Delta_g - p_k \Delta_k) / (1 - p_k)$. Então:

```math
p_k \left( \Delta_k - \bar\Delta_{-k} \right)
= p_k \, \frac{(1 - p_k) \Delta_k - \Delta_g + p_k \Delta_k}{1 - p_k}
= \frac{p_k}{1 - p_k} \left( \Delta_k - \Delta_g \right).
```

Se só $k$ participou de uma rodada ($p_k = 1$), não há demais: define-se $\bar\Delta_{-k} = 0$, e a injeção é o update inteiro.

### B.2 A identidade da lei dos cossenos

Pela lei dos cossenos, $\Vert I - S \Vert^2 = \Vert I \Vert^2 + \Vert S \Vert^2 - 2 \Vert I \Vert \Vert S \Vert \cos\theta$. Dividindo por $\Vert I \Vert \Vert S \Vert$ e escrevendo $\Vert I \Vert / \Vert S \Vert = e^{a}$:

```math
\frac{\Vert I - S \Vert^2}{\Vert I \Vert \, \Vert S \Vert}
= e^{a} + e^{-a} - 2 \cos\theta
= 2 \left( \cosh a - \cos\theta \right)
= 4 \sinh^2 \tfrac{a}{2} + 4 \sin^2 \tfrac{\theta}{2}.
```

A parte hiperbólica é a radial (tamanho) e a circular é a angular (direção).

### B.3 Solução da recursão (Duhamel discreto)

Por indução. Para $t = 1$, $I(1) = u^0$. Supondo $I(t) = \sum_{s \lt t} \Phi(t, s+1) u^s$:

```math
I(t+1) = J_t I(t) + u^t = \sum_{s \lt t} J_t \Phi(t, s+1) u^s + u^t = \sum_{s \lt t+1} \Phi(t+1, s+1) u^s,
```

porque $J_t \Phi(t, s+1) = \Phi(t+1, s+1)$ e $\Phi(t+1, t+1) = I$.

### B.4 Por que a recursão é exata com a Jacobiana média

Subtraindo a rodada do mundo B da rodada do mundo A, e somando e subtraindo $p_k \bar\Delta_{-k}(w_t)$:

```math
I_k(t+1) = I_k(t) + \left[ \bar\Delta_{-k}(w_t) - \bar\Delta_{-k}(v_t) \right] + \underbrace{p_k \left( \Delta_k(w_t) - \bar\Delta_{-k}(w_t) \right)}_{u_k^t}.
```

Pelo teorema do valor médio na forma integral:

```math
\bar\Delta_{-k}(w_t) - \bar\Delta_{-k}(v_t) = \left( \int_0^1 \nabla \bar\Delta_{-k}\big(v_t + s \, I_k(t)\big) \, ds \right) I_k(t),
```

o que dá $I_k(t+1) = \bar J_t I_k(t) + u_k^t$ **exatamente**, com $\bar J_t$ a Jacobiana média no segmento entre os mundos. Na loss quadrática, a Jacobiana é constante, logo $\bar J_t = J_t$.

### B.5 Das somas de Duhamel às *influence functions*

Se $J = I - \eta H$ e a injeção $u = -\eta p_k g_k$ forem constantes, então $I(T) = \sum_{j=0}^{T-1} (I - \eta H)^j u$. Quando $T \to \infty$ e $0 \lt \eta \lambda(H) \lt 2$, a série de Neumann converge:

```math
\sum_{j \ge 0} (I - \eta H)^j = (\eta H)^{-1}
\quad \Rightarrow \quad
I(\infty) = -p_k H^{-1} g_k
\quad \Rightarrow \quad
w_u = w_T + p_k H^{-1} g_k ,
```

que é exatamente a correção de Newton das *influence functions*.

### B.6 O certificado por convexidade forte

Se $F$ é $\mu$-fortemente convexa com mínimo $v^{\ast}$, então:

```math
\langle \nabla F(w) - \nabla F(v^{\ast}), \ w - v^{\ast} \rangle \ge \mu \Vert w - v^{\ast} \Vert^2 .
```

Como $\nabla F(v^{\ast}) = 0$, a desigualdade de Cauchy–Schwarz dá $\Vert \nabla F(w) \Vert \, \Vert w - v^{\ast} \Vert \ge \mu \Vert w - v^{\ast} \Vert^2$, ou seja, $\Vert w - v^{\ast} \Vert \le \Vert \nabla F(w) \Vert / \mu$. Usar no lugar de $\mu$ um valor maior que a menor curvatura real quebra a garantia, como visto no Exemplo 4.5.

### B.7 O segundo termo da fórmula BCH

```math
\log \left( e^{X} e^{Y} \right) = X + Y + \tfrac{1}{2} [X, Y] + \tfrac{1}{12} \left( [X, [X, Y]] + [Y, [Y, X]] \right) + \dots
```

Com $X = -A$ e $Y = A + B$: $X + Y = B$ e $\tfrac{1}{2} [-A, A + B] = -\tfrac{1}{2} [A, B]$, porque $[A, A] = 0$. Para fluxos de campos vetoriais, a convenção de ordem pode inverter o sinal do comutador; as normas não mudam.

## C. Glossário

- **Retrain / contrafactual:** o treino que teria acontecido sem o cliente $k$, com a mesma inicialização e a mesma participação. É o gabarito.
- **Injeção renormalizada:** o desvio do cliente em relação à média renormalizada dos demais; o que ele realmente acrescenta em cada rodada.
- **Transporte / propagador:** como as rodadas seguintes reprocessam uma perturbação no modelo (os "juros").
- **Permeação (*knowledge permeation*):** o efeito do transporte sobre a contribuição de um cliente: dissipação, amplificação ou rotação.
- **Princípio de Duhamel:** a solução de um sistema linear perturbado é a soma dos impulsos, cada um propagado do seu instante até o fim.
- **JVP:** produto Jacobiana-vetor, calculado sem montar a Jacobiana.
- **Produto Hessiana-vetor:** $Hv$, calculado por dupla retropropagação.
- **Colchete de Lie:** mede o quanto dois fluxos deixam de comutar.
- **BCH:** fórmula que expande o logaritmo de uma composição em comutadores.
- **Holonomia:** o quanto um laço fechado deixa de voltar ao ponto de partida.
- **Expoente de Lyapunov:** taxa média de crescimento (ou decaimento) de perturbações ao longo da trajetória.
- **Piso de ruído:** a diferença entre dois *retrains* que só diferem na ordem dos batches.
- **MIA (*membership inference attack*):** ataque que tenta adivinhar se um dado foi usado no treino.

## D. Literatura relacionada

| Trabalho | Relação com este material |
|---|---|
| Koh e Liang (2017), *Understanding Black-box Predictions via Influence Functions*, ICML | a correção $H^{-1} \nabla L$, limite da soma de Duhamel |
| Hara, Nitanda e Maehara (2019), *Data Cleansing for Models Trained with SGD*, NeurIPS | recursão linearizada pela trajetória do SGD no caso centralizado; o parente mais próximo da Fase 2 |
| Pruthi et al. (2020), TracIn, NeurIPS | influência ao longo dos checkpoints, equivalente a supor que não há transporte |
| Guo et al. (2020), *Certified Data Removal*, ICML; Neel et al. (2021), *Descent-to-Delete*, ALT | remoção com garantia formal e uso da contração |
| Liu et al. (2021), FedEraser, IWQoS | usa os updates históricos com calibração, sem modelar o transporte |
| Cao et al. (2023), FedRecover, IEEE S&P | reconstrói a trajetória com L-BFGS sobre o histórico |
| Charles e Rush (2021), *Iterated Vector Fields and Conservatism, with Applications to Federated Learning* — [arXiv:2109.03973](https://arxiv.org/abs/2109.03973) | quando os campos dos clientes são conservativos, o FedAvg é gradiente descendente numa loss substituta |
| Smith et al. (2021), *On the Origin of Implicit Regularization in Stochastic Gradient Descent*, ICLR | termos de segunda ordem da ordem dos batches |
| *The training example Lie bracket* — [LessWrong](https://www.lesswrong.com/posts/KRwxPdq8zGX3jTF33/the-training-example-lie-bracket) | colchete entre exemplos de treino, medido em redes reais |
| *The Geometry of Sequential Learning: Lie-Bracket Prediction of Transfer Order* (2026) — [arXiv:2606.24993](https://arxiv.org/abs/2606.24993) | colchete para prever a ordem de transferência no aprendizado sequencial |
| Mavrothalassitis et al. (2025), *Ascent Fails to Forget* — [arXiv:2509.26427](https://arxiv.org/abs/2509.26427) | o GA falha pela dependência entre os dados a esquecer e a manter; o colchete é a versão geométrica disso |
| Liu et al., *A Survey on Federated Unlearning* — [arXiv:2310.20448](https://arxiv.org/abs/2310.20448) | panorama da área |
| Maclaurin, Duvenaud e Adams (2015), *Gradient-based Hyperparameter Optimization through Reversible Learning*, ICML | inverter o SGD com momentum de forma exata |

> Antes de afirmar novidade num artigo, faça uma revisão bibliográfica sistemática. As buscas feitas até aqui foram poucas.
