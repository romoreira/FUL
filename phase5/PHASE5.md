# Fase 5: histologia colorretal (Kather 2016)

O mesmo método e a mesma avaliação do CIFAR-10, agora numa base médica. A pergunta é se os achados se repetem: rastreabilidade, custo abaixo do retrain, regra de decisão e vantagem sobre o estado da arte.

## Configuração

| Item | Valor |
|---|---|
| Dados | `/mnt/d/DATASET_COLO/Kather_texture_2016_image_tiles_5000` (8 classes, 5.000 tiles 150×150, tamanho nativo) |
| Divisão | 80/20 estratificada, nova a cada execução |
| Clientes | 8, Dirichlet α = 0,5 (como no CIFAR), refeita a cada execução; cliente 0 = o que tem mais dados |
| Modelo | MobileNetV2 pré-treinada no ImageNet; BatchNorm congelado e dropout desligado, para o retrain continuar exato |
| Treino local | **SGD** (lr 0,01), batch 32, 1 época por rodada |
| Protocolo | FedAvg, T = 30 rodadas; fine-tuning R = 10 rodadas |
| Execuções | 10, cada uma com semente sorteada e gravada no `cfg.json` |
| Unlearning | os 8 clientes de cada execução (80 remoções), com os mesmos métodos, métricas e esquemas m do CIFAR |
| MIA | estratificado por classe (não-membros do teste com as mesmas classes do cliente removido) |
| Regra de decisão | (a) calibrada em 3 clientes da histologia; (b) com o limiar do CIFAR, sem recalibrar (teste de transferência) |

**Por que SGD e não Adam.** O JVP exato do Adam está implementado e conferido por diferenças finitas (erro de 1e-7). O problema está no próprio mapa do Adam:

- Nos primeiros passos, o update é quase o "sinal do gradiente". O termo 1/√v amplifica sem limite as coordenadas de gradiente quase nulo.
- No proxy, o transporte com Adam explodiu (erro relativo de 10³ a 10⁴), e até a subtração ingênua ficou fraca (cos entre −0,06 e 0,39). Com SGD, o mesmo teste repetiu o CIFAR: o esparso ficou acima da ingênua nos três clientes.
- Usar SGD também deixa a comparação com o CIFAR justa, porque é o mesmo otimizador.

O Adam continua disponível com `--optimizer adam`. Para o artigo, isso é um achado de escopo: o transporte vale para atualizações locais do tipo SGD.

## Como rodar

```bash
cd ~/VSCodeProject/FUL/phase5/fu
./run_phase5.sh
```

O script faz quatro etapas, nesta ordem:

1. treino federado das 10 execuções;
2. unlearning dos 8 clientes de cada execução;
3. figuras da histologia;
4. comparação CIFAR-10 × histologia.

Ele é retomável: se parar, basta rodar de novo. Na primeira vez, o torchvision baixa os pesos da MobileNetV2 (cerca de 14 MB).

Para um piloto rápido antes do completo, rode só 1 execução e os 3 clientes de calibração:

```bash
RUNS=1 EXTRA="--targets calib" ./run_phase5.sh
```

**No log do piloto, confira duas coisas:**

- `replay da rodada 0: erro relativo` deve ficar perto de 0.
- Em cada linha `k=...`, o `sparse3` deve ficar com cos claramente acima do `naive`.

Se isso aparecer, rode o completo com `./run_phase5.sh`. Ele aproveita o que o piloto já fez.

## Saídas (tudo em `/mnt/d/ful_runs_p5`)

| Pasta | Conteúdo |
|---|---|
| `pNN/` | histórico do treino (cerca de 2,4 GB por execução), `cfg.json`, `split.json`, `targets.txt` |
| `pNN/unlearn/k*.json` | resultados de cada remoção, no mesmo formato do CIFAR |
| `figs_calibrated/` | as mesmas figuras e tabelas do CIFAR, com a regra calibrada em 3 clientes da histologia |
| `figs_cifar_threshold/` | as mesmas figuras, com a regra usando o limiar do CIFAR (ν ≤ 0,623) |
| `figs_compare/` | CIFAR-10 × histologia: figM1 a figM6, `table_datasets`, `captions_datasets.md` |
| `logs/phase5.log` | log completo |

As figuras da comparação:

| Figura | O que mostra |
|---|---|
| figM1 | alinhamento com a influência verdadeira, por base |
| figM2 | erro de acurácia e de MIA de cada método em relação ao retrain da própria base |
| figM3 | tempo e rodadas online relativos ao retrain da própria base |
| figM4 | a geometria da permeação (rotação e amplificação verdadeiras) nas duas bases |
| figM5 | falhas, com um limiar só, calibrado no CIFAR |
| figM6 | a curva custo × qualidade do esquema m nas duas bases |

## O que mandar de volta

```bash
cd /mnt/d/ful_runs_p5 && tar czf /mnt/d/ful_runs_p5/phase5_resultados.tgz figs_calibrated figs_cifar_threshold figs_compare logs p*/unlearn/*.json p*/targets.txt p*/cfg.json
```
