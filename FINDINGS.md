# FINDINGS 1 — O que descobrimos até agora

*Registro de 19/11/2026. Experimentos com CIFAR-10, CNN pequena, 10 clientes non-IID, FedAvg (Flower), 30 rodadas.*

---

## 1. Em uma frase

**O método remove um cliente sem retreinar e deixa o modelo funcionalmente quase igual ao retrain, mas hoje custa mais tempo do que retreinar.** A teoria se confirmou; a vantagem de custo ainda não existe.

---

## 2. O que estamos testando, sem fórmulas

Quando um cliente k participa do treino federado, ele deixa uma "marca" no modelo. A hipótese é que essa marca pode ser **rastreada e subtraída**:

1. **Injeção.** A cada rodada, o que k realmente acrescenta não é o update inteiro dele, e sim a **diferença** entre o update dele e a média dos outros. Se k empurrasse igual aos outros, removê-lo não mudaria nada.
2. **Transporte.** Depois que k empurra o modelo, os outros clientes continuam treinando a partir dali e **reprocessam** esse empurrão: podem diminuí-lo, aumentá-lo ou mudar sua direção. É como dinheiro numa conta com juros: o saldo de hoje não é a soma dos depósitos.
3. **Saldo.** Juntando injeções e transporte rodada a rodada, obtém-se o "saldo" de k: o quanto o modelo final está deslocado por causa dele.
4. **Remoção.** Subtrai-se esse saldo do modelo final.

A **subtração ingênua** faz o passo 4 sem o passo 2: soma as injeções como se não houvesse "juros". O **gradient ascent** tenta "desfazer" o cliente k no final, andando morro acima na loss dele.

---

## 3. O que significa "ficar igual ao retrain"

### O gabarito

O **retrain** é o modelo treinado do zero **sem** o cliente k. Para ser um gabarito justo, ele usa a mesma inicialização, as mesmas rodadas, os mesmos outros clientes e (a partir do piloto 2) **a mesma ordem de batches** do treino original. Assim, a única diferença entre o modelo original e o retrain é a ausência de k.

### Duas formas de comparar com o gabarito

**a) Nos pesos (distância em parâmetros, ε).** Mede o quão perto os pesos do modelo removido estão dos pesos do retrain:

- ε = 0: idêntico ao retrain;
- ε = 1: tão longe quanto o modelo original, ou seja, a remoção não fez nada;
- ε > 1: pior do que não fazer nada.

**b) No comportamento (métricas funcionais).** Medem se o modelo **se comporta** como o retrain:

| Métrica | O que mede | O que queremos |
|---|---|---|
| Acurácia de teste | se o modelo continua útil | igual à do retrain |
| Acurácia nos dados de k (D_k) | se o modelo ainda "lembra" os dados de k | igual à do retrain (**não** zero: o retrain também acerta parte deles, porque outros clientes têm dados parecidos) |
| Gap de MIA | a vantagem de um atacante que tenta adivinhar se os dados de k foram usados no treino | zero (mesma vantagem que contra o retrain) |
| KL | o quanto as previsões diferem das do retrain | perto de zero |

**Quando dizemos "ficou igual ao retrain", estamos falando das métricas funcionais.** Redes neurais têm muitos conjuntos de pesos diferentes que se comportam igual, então dois modelos podem estar longe nos pesos e quase idênticos no comportamento. Para privacidade e esquecimento, o que importa é o comportamento.

---

## 4. A história dos experimentos

### 4.1 Piloto 1: ordem de batches livre

O primeiro piloto já mostrava sinal: no cliente 3, a remoção derrubou o gap de MIA de +0,103 para +0,027. Mas havia um problema: **ruído**.

Sem fixar a ordem dos batches, dois retrains idênticos (só com a ordem trocada) terminam em pontos diferentes. Medimos essa variação natural, que chamamos de **piso de ruído**: deu 0,51, 0,75 e 1,11 (em unidades de ε). No cliente 7, o ruído era maior do que o próprio efeito do cliente, e o saldo estimado parecia não ter relação com o verdadeiro (cosseno de 0,07).

**Conclusão do piloto 1:** o sinal existia, mas estava enterrado no ruído do SGD.

### 4.2 A correção: ordem de batches fixa

Cada execução passou a sortear uma semente de ordem de batches, herdada pelo retrain. Com isso, o retrain virou o **contrafactual exato**: a diferença entre o treino original e o retrain é só a ausência de k.

Verificação: na primeira rodada, onde o saldo estimado deveria ser exato, o erro caiu de 0,84 para **0,000002**.

Também passamos a comparar as versões com rodadas extras de ajuste (fine-tuning) com um retrain que treina o mesmo número total de rodadas, e limitamos o tamanho dos passos do gradient ascent.

### 4.3 Piloto 2: ordem de batches fixa

Resultado da remoção propagada, **sem nenhuma rodada extra**, comparado com o modelo original e com o retrain:

| Cliente | Gap de MIA (original → propagada) | Acurácia em D_k (original → propagada; retrain) | Acurácia de teste (propagada; retrain) | KL (original → propagada) |
|---|---|---|---|---|
| 3 | +0,064 → **+0,001** | 0,572 → **0,449**; 0,451 | 0,623; 0,625 | 0,034 → 0,024 |
| 6 | +0,073 → **+0,004** | 0,685 → **0,560**; 0,563 | 0,611; 0,608 | 0,051 → 0,037 |
| 7 | +0,064 → −0,016 | 0,735 → 0,589; 0,623 | 0,593; 0,610 | 0,073 → 0,086 |

**Leitura:**

- **Clientes 3 e 6:** o gap de MIA caiu 95% a 98%, a acurácia em D_k ficou a menos de 0,4 ponto da do retrain, e a acurácia de teste foi preservada. Funcionalmente, quase igual ao retrain.
- **Cliente 7:** remoção parcial, que passou um pouco do ponto (gap de MIA negativo, acurácia em D_k abaixo do retrain, KL um pouco pior).
- **Subtração ingênua:** destruiu o modelo nos três clientes (acurácia de 19% a 26%, contra 61% a 63% do retrain).
- **Gradient ascent:** também destruiu o modelo (acurácia de 10%), mesmo com o passo limitado.

**Outras descobertas do piloto 2:**

- **O índice de permeação estimado acompanha o verdadeiro:** ρ estimado = 1,29, 1,21 e 1,10; ρ verdadeiro = 1,35, 1,24 e 1,09. A ordem entre os três clientes é a mesma.
- **O índice de não-linearidade apontou o cliente problemático:** ν = 3,66 no cliente 7 (o que passou do ponto), contra 1,64 e 1,26 nos outros dois.
- **Na CNN, a contribuição de k é principalmente girada pelos outros clientes** (65° a 70° entre o saldo verdadeiro e a soma ingênua), e não encolhida. Isso é o contrário do exemplo de brinquedo do material de estudo.
- **O sistema amplifica levemente as perturbações** a cada rodada (expoente de Lyapunov ≈ +0,03 por rodada).
- **A qualidade da estimativa cai com o tempo:** o cosseno entre o saldo estimado e o verdadeiro começa em 1,00 e chega a cerca de 0,67 na rodada 30, com a mesma curva nos três clientes. Isso indica uma propriedade do sistema (a amplificação), não de um cliente específico.

---

## 5. A questão do custo

### O que o unlearning promete

O objetivo do unlearning é chegar ao resultado do retrain **gastando menos do que retreinar**. Se custar o mesmo ou mais, é mais simples retreinar.

### Como o tempo foi medido

O servidor grava o horário de cada passo no arquivo `metrics.jsonl` (campo `elapsed_s`). Somando as durações, por fase, de uma remoção (cliente 3; os outros dois deram praticamente o mesmo):

| Fase | Tempo |
|---|---|
| Propagação do saldo (30 rodadas) | **290 s** (≈ 9,7 s por rodada) |
| Rodadas de ajuste (30 rodadas de treino normal) | 70 s (≈ 2,3 s por rodada) |
| Gradient ascent (30 passos de um só cliente) | ≈ 20 s |
| Sondas e avaliação | ≈ 10 s |

Uma rodada de treino normal leva ≈ 2,3 s, então **30 rodadas de retrain custam ≈ 70 s de treino**. A propagação levou 290 s: **cerca de 4 vezes mais**.

A comparação é feita **por rodada de cálculo**, porque o tempo total de cada etapa no log (por exemplo, ≈ 1 min 51 s para um retrain) inclui custos fixos que não dependem do método: subir os processos, carregar os dados, avaliar e salvar arquivos.

### Por que a propagação é tão cara

Para calcular como os outros clientes "transportam" o saldo na rodada t, **cada cliente refaz o treino local daquela rodada**, a partir do modelo salvo, e, a cada passo desse treino, faz contas extras de curvatura (produtos Hessiana-vetor, que custam mais ou menos o dobro de um passo normal):

| O que cada cliente calcula, por rodada | É essencial? |
|---|---|
| Refazer o treino local | sim |
| Transporte do saldo de k | **sim (é o método)** |
| Transporte de um vetor aleatório | não: diagnóstico (Lyapunov) |
| Transporte da injeção de k | não: diagnóstico (atalho de Magnus) |
| Duas passadas extras em todos os dados | não: diagnóstico (colchete de Lie) |

**Analogia:** para descobrir quanto do sabor de um bolo veio do ingrediente de k, a receita foi refeita passo a passo, testando a cada passo como ela reagiria a pequenas mudanças. Dá mais trabalho do que simplesmente fazer um bolo novo sem o ingrediente.

### Mesmo sem os diagnósticos

Tirando tudo o que é diagnóstico, sobram o treino local e o transporte do saldo. A propagação ainda **refaz as 30 rodadas com todos os clientes**, que é praticamente o mesmo trabalho de retreinar. **O custo ficaria parecido com o de um retrain, não menor.**

### Então o que temos?

**Um método que remove sem retreinar, mas que hoje dá o mesmo trabalho (ou mais) que retreinar.** Mesmo assim, ele entrega algo que o retrain não entrega: diz **quanto do modelo era de k** (P_k), **quanto os outros transformaram essa contribuição** (ρ) e **quando desconfiar da remoção** (ν).

### Como pode ficar barato

A ideia é calcular o transporte **só no servidor**, sem pedir nada aos clientes. Em cada rodada, já ficam salvos o update de cada cliente e o gradiente dele antes e depois do treino local. Com esses pares, dá para montar uma aproximação da curvatura de cada cliente (o método L-BFGS, usado em otimização). O transporte seria calculado com essa aproximação, a um custo quase zero.

Se essa versão mantiver boa parte do resultado funcional, o método passa a ser **barato e prático**. É o próximo teste, com os dados da primeira execução das 10 que estão rodando.

---

## 6. O que ainda não funciona ou não sabemos

- **Nos pesos, a remoção ainda está longe do retrain:** ε entre 0,78 e 0,86. Nos clientes 6 e 7, isso é mais longe do que a variação natural entre dois retrains com ordens de batches diferentes.
- **A estimativa piora com o número de rodadas** (cosseno de 1,00 para 0,67 em 30 rodadas). Em treinos mais longos, deve piorar mais.
- **O certificado de confiança C_k deu zero nos três clientes:** não serve para redes neurais.
- **A previsão do erro do gradient ascent pelo colchete de Lie falhou** por quatro ordens de grandeza. Nesta escala (cada rodada tem 79 passos de SGD), a aproximação matemática usada não vale.
- **Foi uma execução só, com 3 clientes.** As 10 execuções em andamento vão dizer se os resultados se repetem.

---

## 7. Glossário rápido

- **Retrain (oráculo, gabarito):** o modelo treinado do zero sem o cliente k.
- **Rodada:** um ciclo do FedAvg (o servidor envia o modelo, os clientes treinam, o servidor faz a média).
- **Passo local:** um passo de SGD dentro do treino local de um cliente (aqui, ≈ 79 por rodada).
- **ε (distância em parâmetros):** distância até o retrain, relativa à do modelo original.
- **Piso de ruído:** a distância entre dois retrains que só diferem na ordem dos batches; mostra quanto do ε é variação natural do treino.
- **Gap de MIA:** vantagem extra de um atacante que tenta adivinhar se os dados de k foram usados, comparada ao retrain.
- **KL:** diferença entre as previsões do modelo e as do retrain.
- **ρ (permeação):** o quanto os outros clientes transformaram a contribuição de k.
- **ν (não-linearidade):** o quanto a curvatura muda ao remover k; valor alto indica que a remoção é menos confiável.
- **λ (Lyapunov):** se o sistema amplifica (positivo) ou amortece (negativo) pequenas perturbações.
- **Produto Hessiana-vetor:** conta de curvatura usada no transporte; custa cerca de dois passos normais de treino.

---

## 8. O que está rodando e o que vem depois

**Rodando agora:** 10 execuções completas em `/mnt/d/ful_runs_p3`, com partição nova e 3 alvos escolhidos automaticamente na primeira execução. No final, o `paper_figures.py` gera 18 figuras (inglês, fonte 16), tabelas e legendas em `/mnt/d/ful_runs_p3/paper_figs/`.

**Próximos passos:**

1. Análise preliminar da primeira execução (prévia em `/mnt/d/ful_runs_p3/previa`).
2. Teste do transporte só no servidor (L-BFGS), para atacar o custo.
3. Análise das 10 execuções: os resultados se repetem? ρ e ν são estáveis por cliente?
4. Depois: uma execução com os 10 clientes como alvo (para testar melhor ρ e ν) e a comparação com métodos já publicados.
