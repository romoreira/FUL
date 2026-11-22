# Fase 4: remoção mais barata

## O que tem de novo

| Arquivo | O que faz |
|---|---|
| `phase4.py` | Roda offline sobre as execuções já feitas (sem Flower e sem portas). Para cada execução e cada alvo, calcula tudo o que está listado abaixo. |
| `phase4_figures.py` | Gera as figuras fig19 a fig31 (en-US, fonte 16), as tabelas `table_*` (csv/md/tex) e o `captions.md`, com as legendas preenchidas a partir dos números. |
| `run_phase4.sh` | Etapa 1: alvos da Fase 3, depois as figuras. Etapa 2: todos os clientes como alvo, depois as figuras de novo. |

O que o `phase4.py` calcula para cada alvo k:

- ⚡ **Transporte só no servidor** (zero trabalho dos clientes). A curvatura dos clientes restantes vem dos pares secantes globais, s_j = w_{j+1} − w_j e y_j = média_{−k}[g_i(w_{j+1}) − g_i(w_j)], mais o traço de Hutchinson guardado no treino. O transporte é J ≈ exp(−τH). Uma ablação testa janela e curvatura fora do subespaço.
- 🎯 **Transporte exato esparso**: o mesmo JVP exato da Fase 3, só na direção de I, pedido aos clientes **apenas a cada m rodadas**. Nas outras rodadas o transporte é a identidade. São calculados m = 1, 2, 3, 5 e 10 numa passada só; o principal é m = 3.
- 🧭 **Índices antes de remover** (P̂_k, ln Â, ρ̂, ν) e **regra de decisão**: remoção direta, remoção + fine-tuning ou fallback (ingênua + FT). Os limiares foram fixados com os clientes 2, 6 e 7 da Fase 3, antes de ver os demais.
- 📚 **FedEraser** (Liu et al., 2021) e **FedRecover** (Cao et al., 2023), reimplementados no mesmo harness, com a mesma ordem de batches.
- 💰 **Custo** medido no mesmo processo, em três medidas: tempo de relógio, computação dos clientes (em passos de SGD) e rodadas com os clientes online. A referência é um retrain puro (só SGD, sem os diagnósticos que o retrain do Flower calculava), ou seja, uma referência mais difícil de bater que a da Fase 3.

Duas conferências aparecem no log:

- `replay da rodada 0: erro relativo`: o treino simulado comparado com o Δ salvo pelo Flower. Deve ficar perto de 0.
- `JVP vs Fase 3: dif. rel.`: o JVP refeito aqui comparado com o `propagation.pt` da Fase 3. Deve ficar perto de 0.

## O que o teste local mostrou

O teste usou um proxy de dígitos ruidosos (10 clientes, 16 rodadas, 16 remoções, na CPU) e **não substitui o CIFAR**. Serviu para escolher o desenho:

- O transporte só no servidor ficou igual à soma ingênua: cos 0.27 contra 0.28. A informação que gira a influência está numa curvatura que a trajetória global não explora.
- Com o JVP exato só a cada 3 rodadas, a rastreabilidade ficou igual à do JVP completo (cos 0.40 contra 0.40), a um terço do custo.
- O JVP completo amplifica demais e subtrai demais: |Δacc em D_k| de 0.098, contra 0.023 com m = 3. É o mesmo sintoma do cliente 2 na Fase 3.

## Regra de decisão calibrada (patch)

Os limiares a priori vinham da escala do JVP completo da Fase 3, em que o ν do cliente 2 chegava a cerca de 60. No transporte esparso, o ν do cliente 2 fica em cerca de 1, o que deixa esses limiares fora de escala.

O `phase4_figures.py` agora calibra os limiares só nos clientes da Fase 3 (2, 6 e 7), por três critérios em ordem:

1. mínimo de falhas mandadas para remoção direta;
2. mínimo de fine-tunings desnecessários;
3. menos índices em uso.

Os limiares ficam gravados em `phase4_figs/thresholds_calibrated.json`. Os clientes novos da varredura servem de teste fora da amostra. A regra com os limiares a priori continua nas figuras e tabelas, para comparação. Nada precisa ser rodado de novo: a regra é refeita a partir dos índices e resultados guardados.

## Como rodar

```bash
cd ~/VSCodeProject/FUL/phase4/fu
./run_phase4.sh                 # OUT=/mnt/d/ful_runs_p3 por padrão; etapa 1 e etapa 2
SWEEP=0 ./run_phase4.sh         # só os alvos da Fase 3
```

- Etapa 1: 30 remoções, cerca de 2 h. Etapa 2: mais 70 remoções, cerca de 6 h. O log mostra o tempo de cada alvo.
- É retomável: se parar, basta rodar de novo.
- Tudo é gravado em `/mnt/d/ful_runs_p3`:
  - `pNN/phase4/k*.json`: resultados;
  - `pNN/phase4/oracle_k*.pt`: cache do retrain, cerca de 20 MB cada;
  - `phase4_figs/`: figuras e tabelas;
  - `logs_phase4/`: logs.

Para refazer só as figuras, a qualquer momento:

```bash
python phase4_figures.py --out /mnt/d/ful_runs_p3
```

## O que mandar de volta

```bash
cd /mnt/d/ful_runs_p3 && tar czf ~/phase4_resultados.tgz phase4_figs logs_phase4 p*/phase4/*.json
```
