# 🎉 FINDINGS 2 — Resultados das 10 execuções

*Registro de 21/11/2026 · CIFAR-10 · CNN pequena · 10 clientes non-IID · FedAvg (Flower) · 30 rodadas · ordem de batches fixa por execução*

> 🧪 **Escala do experimento:** 10 execuções independentes × 3 clientes removidos = **30 remoções**, cada uma comparada com o seu retrain exato. Todos os valores são média ± desvio-padrão entre as 10 execuções, salvo indicação.
>
> 🎯 **Clientes removidos** (escolhidos automaticamente pela injeção média ‖u‖): **cliente 2** (maior influência), **cliente 7** (mediana) e **cliente 6** (menor).

---

## 🏆 Os achados em uma tela

| | Achado | Evidência |
|---|---|---|
| 🔬 | **A influência de um cliente é rastreável** | o saldo propagado começa exato e termina **1,7× mais alinhado** com a verdade do que a soma ingênua |
| 🎯 | **Remoção funcionalmente igual ao retrain, sem retreinar** | cliente 6: gap de MIA de **−0,001** e acurácia em D_k a **0,2 ponto** do retrain, nas 10 execuções |
| 💥 | **Os baselines destroem o modelo; a propagada preserva** | ingênua e gradient ascent: acurácia de teste de **10% a 32%**; propagada: **58% a 60%** nos clientes 6 e 7 |
| 📏 | **A permeação pode ser medida sem retreinar** | ρ estimado × ρ verdadeiro: **r = 0,79**, erro médio de **0,09**, em 30 remoções |
| 🧭 | **O método indica quando não deve ser usado sozinho** | ν por cliente: **1,3 → 7,0 → 59,8**, a mesma ordem do erro da remoção |
| 🌀 | **Uma dinâmica consistente em todas as 30 remoções** | rotação de **71°**, transporte > 1 em **todas** as rodadas, Lyapunov **0,039 ± 0,005** |
| 🔧 | **Remover antes de ajustar é melhor do que só ajustar** | resíduo na acurácia em D_k **5 a 6× menor** do que com fine-tuning puro |

---

## 1. 🔬 A influência de um cliente é rastreável

*Figuras: `fig03_influence_state`, `fig04_traceability_cos`*

O "saldo" de influência propagado foi comparado, rodada a rodada, com a influência verdadeira (a diferença entre o treino original e o retrain exato).

- ✅ **Começa exato:** na primeira rodada, o cosseno com a verdade é **1,000** nas 30 remoções.
- ✅ **Fica muito acima da soma ingênua durante todo o treino**, com intervalos de confiança que não se sobrepõem:

| | Cosseno com a influência verdadeira na rodada 30 |
|---|---|
| **Saldo propagado (nosso)** | **0,517** |
| Soma ingênua (sem transporte) | 0,302 |

- ✅ **Vale para os três clientes**, com a mesma forma de curva. Na média das 30 remoções, por volta da rodada 8, o propagado está em ~0,7, contra ~0,5 da soma ingênua.
- ✅ **Nos clientes 6 e 7, até o tamanho da influência bate:** as curvas do saldo propagado e da influência verdadeira praticamente se sobrepõem ao longo das 30 rodadas.

💡 **Leitura:** modelar a influência como um estado que recebe injeções e é transportado pelos outros clientes explica muito mais da influência real do que somar as contribuições.

---

## 2. 🎯 Remoção funcionalmente igual ao retrain, sem retreinar

*Figuras: `fig09_mia_gap`, `fig10_acc_target`, `fig12_test_acc`*

Remoção propagada **sem nenhuma rodada extra de ajuste**:

| Métrica | Cliente 6: original → **propagada** (retrain) | Cliente 7: original → **propagada** (retrain) |
|---|---|---|
| Gap de MIA | +0,025 → **−0,001 ± 0,004** (0) | +0,039 → **−0,001 ± 0,010** (0) |
| Acurácia em D_k − retrain | +0,040 → **−0,002 ± 0,008** (0) | +0,064 → **−0,032** (0) |
| Acurácia de teste | 0,606 → **0,599** (0,601) | 0,606 → **0,577** (0,604) |
| KL até o retrain | 0,010 → **0,012** | 0,024 → **0,232**¹ |

¹ média puxada por uma execução, a mesma que o índice ν sinalizou (seção 5).

- ✅ **Cliente 6:** o gap de MIA caiu **96%** e a diferença na acurácia em D_k caiu **95%**. Nas 10 execuções, o desvio-padrão é mínimo (± 0,004 e ± 0,008): o resultado se repete toda vez.
- ✅ **Cliente 7:** o gap de MIA **zerou na média** (queda de 97%).
- ✅ **Utilidade preservada:** no cliente 6, a acurácia de teste ficou a **0,2 ponto** da do retrain.

💡 **Leitura:** para um atacante de *membership inference*, o modelo removido é **indistinguível do retrain**.

---

## 3. 💥 Os baselines destroem o modelo; a propagada preserva

*Figuras: `fig08_eps_single`, `fig12_test_acc`, `fig16_gradient_ascent`, `fig18_headline_summary`*

Acurácia de teste depois da remoção:

| Cliente removido | **Propagada (nossa)** | Subtração ingênua | Gradient ascent | Retrain |
|---|---|---|---|---|
| 6 | **0,599** | 0,292 | 0,193 | 0,601 |
| 7 | **0,577** | 0,315 | 0,115 | 0,604 |
| 2 | **0,354** | 0,187 | 0,100 | 0,596 |

- ✅ **A propagada vence os dois baselines nos três clientes**, em acurácia de teste, gap de MIA e acurácia em D_k.
- ✅ **A subtração ingênua e o gradient ascent zeram a acurácia em D_k** (0,3% a 7%), muito abaixo do retrain (45% a 61%). Isso não é esquecimento: é destruição do modelo.
- ✅ **O gradient ascent chega a 10% de acurácia** (acaso puro, em 10 classes), mesmo com os passos limitados.

💡 **Leitura:** ignorar o transporte (ingênua) ou "andar de ré" (gradient ascent) não funciona. **Modelar o transporte é o que faz a diferença.**

---

## 4. 📏 A permeação pode ser medida sem retreinar

*Figura: `fig15_index_validation` (esquerda)*

O índice de permeação ρ diz o quanto os outros clientes transformaram a contribuição de um cliente. Ele foi estimado **sem retrain** e comparado com o valor verdadeiro, calculado **com** o retrain:

| | Valor |
|---|---|
| Correlação entre estimado e verdadeiro | **r = 0,79** |
| Erro médio absoluto | **0,09** |
| Remoções avaliadas | **30** |

- ✅ **Os três clientes ficam na mesma ordem no estimado e no verdadeiro:** cliente 6 > cliente 7 > cliente 2 (verdadeiro: 1,30 · 1,27 · 1,20; estimado: 1,26 · 1,15 · 1,09).

💡 **Leitura:** dá para saber **quanto a contribuição de um cliente foi misturada** pelos outros sem pagar o custo de um retrain.

---

## 5. 🧭 O método indica quando não deve ser usado sozinho

*Figuras: `fig15_index_validation` (direita), `fig07_permeation_geometry`, `fig03_influence_state`*

O índice de não-linearidade ν foi criado para dizer **quando a remoção direta é confiável**. Nas 10 execuções:

| Cliente | ν (média) | Erro da remoção direta |
|---|---|---|
| 6 | **1,3** | praticamente zero |
| 7 | **7,0** | pequeno (uma execução problemática) |
| 2 | **59,8** | grande |

- ✅ **A ordem do ν é exatamente a ordem do erro.** A correlação entre ν e o erro funcional, nas 30 remoções, é **r = 0,52**.
- ✅ **Todos os casos com ν alto foram de fato problemáticos**, inclusive a única execução ruim do cliente 7.
- ✅ **A geometria também ajuda:** os pontos isolados do gráfico de permeação, com rotação acima de 80° e amplificação forte, pertencem aos clientes 2 e 7, justamente os que tiveram remoções problemáticas.

🔍 **O caso do cliente 2.** Ele é o cliente dominante: sozinho, responde por **86%** do deslocamento do modelo (P_k = 0,86, contra 0,11 e 0,23 dos outros dois). Para ele, a remoção direta **subtrai demais**: o saldo propagado cresce além da influência verdadeira, e a acurácia de teste cai para 0,354. Ainda assim, é bem melhor do que os baselines (0,187 e 0,100). Os sinais de alerta (ν alto, P_k alto, amplificação forte) aparecem **antes** de olhar o retrain. Em algumas execuções desse cliente o ν ficou baixo, e aí o sinal mais claro foi o P_k. Esse cliente também é o que puxa para baixo a média agregada ("All") das tabelas.

💡 **Leitura:** o método não só remove; ele **avisa quando a remoção direta não é recomendada**, usando grandezas que dispensam o retrain. Isso permite uma regra de decisão automática.

---

## 6. 🌀 Uma dinâmica consistente em todas as 30 remoções

*Figuras: `fig06_transport_dynamics`, `fig07_permeation_geometry`*

| Fenômeno | Valor (IC 95%) | O que significa |
|---|---|---|
| Rotação entre a influência propagada e a soma ingênua | **71° ± 2°** | os outros clientes **giram** a contribuição de um cliente, mais do que a encolhem ou aumentam |
| Ganho de transporte por rodada | **1,044 ± 0,009** | a influência é levemente **amplificada** a cada rodada, em **todas** as 30 rodadas |
| Expoente de Lyapunov | **0,039 ± 0,005** | o sistema amplifica pequenas perturbações |

- ✅ **Os pontos de rotação contra amplificação caem sobre uma única curva:** quanto mais a contribuição é girada, mais ela é amplificada. Parece haver uma relação estrutural entre as duas coisas.
- ✅ **Descoberta nova:** a amplificação de perturbações (Lyapunov) atinge o **pico por volta da rodada 9** e depois **diminui** conforme o treino converge. O sistema fica mais estável no fim do treino.

💡 **Leitura:** o *knowledge permeation*, que o survey descreve só qualitativamente, aqui tem **medida, direção e padrão temporal**, e eles se repetem em todas as remoções.

---

## 7. 🔧 Remover antes de ajustar é melhor do que só ajustar

*Figuras: `fig13_eps_finetune`, `fig14_finetuning_curves`, `fig18_headline_summary`*

Depois da remoção, foram feitas 10 rodadas de fine-tuning só com os clientes restantes, comparadas com um retrain do mesmo tamanho total (T+R):

| Cliente | Métrica | **Propagada + fine-tuning** | Só fine-tuning |
|---|---|---|---|
| 6 | Gap de MIA | **−0,000 ± 0,002** | +0,008 ± 0,004 |
| 6 | Acurácia em D_k − retrain | **+0,002 ± 0,005** | +0,012 ± 0,004 |
| 7 | Gap de MIA | **−0,000 ± 0,007** | +0,011 ± 0,010 |
| 7 | Acurácia em D_k − retrain | **+0,003 ± 0,004** | +0,015 ± 0,016 |

- ✅ **Com remoção + ajuste, o modelo fica igual ao retrain T+R:** gap de MIA zero e acurácia em D_k a 0,2–0,3 ponto.
- ✅ **O fine-tuning sozinho deixa o modelo "lembrando" do cliente:** resíduo de **5 a 6×** na acurácia em D_k, e gap de MIA positivo.

💡 **Leitura:** continuar treinando sem o cliente **não basta** para esquecê-lo. **Primeiro remover, depois ajustar** é o caminho.

---

## 8. ♻️ Os resultados se repetem

- ✅ **10 execuções independentes**, cada uma com uma inicialização e uma ordem de batches diferentes.
- ✅ **Desvios-padrão pequenos** nos clientes 6 e 7 (por exemplo, ± 0,004 no gap de MIA do cliente 6).
- ✅ **As grandezas da dinâmica** (rotação, transporte, Lyapunov) têm intervalos de confiança estreitos em todas as 30 remoções.
- ✅ **O retrain usado como gabarito é exato:** ele segue a mesma ordem de batches do treino original, então toda a diferença vem da ausência do cliente.

---

## ⏱️ O ponto pendente: custo

| | Por remoção | Por rodada |
|---|---|---|
| Retrain (30 rodadas) | **84,9 s** | 2,83 s |
| Propagação (versão de pesquisa) | **274,7 s** | 9,16 s |

A propagação custa **3,2×** o retrain nesta versão, porque cada cliente refaz o treino local de cada rodada com contas extras de curvatura (e mais três diagnósticos). O caminho para baratear é o **transporte calculado só no servidor**, com o histórico já salvo.

---

## 🗺️ Mapa das figuras para o texto

| Figura | Achado |
|---|---|
| `fig01_training` | contexto: curva de treino e retrains |
| `fig02_injection` | quanto cada cliente injeta; quem foi removido |
| `fig03_influence_state` | 🔬 a influência como estado; saldo propagado contra a verdade |
| `fig04_traceability_cos` | 🔬 rastreabilidade: propagado × soma ingênua |
| `fig05_traceability_err` | 🔬 erro de rastreamento ao longo das rodadas |
| `fig06_transport_dynamics` | 🌀 transporte > 1 e Lyapunov, com o pico na rodada ~9 |
| `fig07_permeation_geometry` | 🌀 rotação de 71° e a curva rotação–amplificação; 🧭 os pontos isolados |
| `fig08_eps_single` | 💥 distância em parâmetros dos métodos de uma etapa |
| `fig09_mia_gap` | 🎯 gap de MIA |
| `fig10_acc_target` | 🎯 acurácia em D_k em relação ao retrain |
| `fig11_kl` | 🎯 distância funcional |
| `fig12_test_acc` | 💥 utilidade preservada × destruída |
| `fig13_eps_finetune` | 🔧 métodos com fine-tuning |
| `fig14_finetuning_curves` | 🔧 fine-tuning rodada a rodada |
| `fig15_index_validation` | 📏 ρ estimado × verdadeiro; 🧭 ν × erro |
| `fig16_gradient_ascent` | 💥 o gradient ascent destrói o modelo |
| `fig17_cost` | ⏱️ custo |
| `fig18_headline_summary` | 🏆 resumo de todos os métodos |

---

## 🚀 Próximos passos

1. ⚡ **Transporte só no servidor (L-BFGS):** atacar o custo sem pedir nada aos clientes.
2. 🧭 **Regra de decisão automática:** usar ν, P_k e a amplificação para escolher, antes de remover, entre remoção direta, remoção + fine-tuning ou outra estratégia.
3. 📏 **Varredura com os 10 clientes como alvo:** testar ρ e ν com uma faixa maior de clientes.
4. 📚 **Comparação com métodos publicados** (FedEraser, FedRecover e outros).
