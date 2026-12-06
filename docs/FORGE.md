# VORTEX Forge · produção autônoma

O VORTEX Forge expande a Dataset Factory com produtores automáticos e reaproveita, sem modificar, os portões de qualidade da Fase 3.1. Nenhum exemplo é escrito à mão. Um único comando, que usa só CPU, executa a produção, a validação e a exportação.

```sh
.venv/bin/python -m electronics_ai.factory.forge runs/forge-v1 --workers 8
```

Cada estágio retoma de onde parou. Opções:

- `--goal N` define a meta de aprovados registrada em `summary.json` (padrão 10.000).
- `--releases 1000 5000 …` define os tamanhos das releases exportadas.
- `--plan plano.json` sobrescreve a contagem de cada família procedural, e `--scale` multiplica o plano.

O processo pega um bloqueio exclusivo (`.lock`) **antes** de gerar ou baixar qualquer candidato. Uma segunda execução na mesma pasta é recusada. A variável `CUDA_VISIBLE_DEVICES` é esvaziada na importação do módulo, antes de qualquer `torch`, e os workers herdam esse valor. O processo também aborta se o CUDA estiver visível ou já inicializado. Tudo é gravado em `runs/`, que é ignorado pelo Git.

## Produtores

| Módulo | Componente | O que produz | Validação |
| --- | --- | --- | --- |
| `forge_procedural.py` | Forge + Lab | Dez famílias de circuitos com topologia aleatória e semente fixa: redes DC, diagnóstico de falha única, redes com diodos, filtros AC, transitórios RC multinó, redes térmicas, modelos Cauer, polarização de NPN, impedância de componentes reais e ondulação de buck | Solver Python independente (nodal exato, Newton com gmin, autovalores) comparado ao ngspice 36 em cada grandeza; tolerância explícita por métrica |
| `forge_oshw.py` | Forge + Bridge | Interpretação de netlist com contexto: cada enunciado traz o trecho da netlist em torno de um CI e pergunta pinagem, passivos ligados, desacoplamento ou pull-ups. A resposta depende do trecho, não da memória da placa | Licença verificada **por artefato**: cada `.kicad_sch` (raiz e folhas hierárquicas) e o `.kicad_pro` precisam estar sob um LICENSE igual ao SPDX esperado. Arquivos em submódulos ou com declarações conflitantes no title block/propriedades (CC-BY-SA, NC, GPL, CERN-OHL-S/W, "all rights reserved"…) e README que cite licença conflitante levam à quarentena. Netlist do `kicad-cli`, referências e valores conferidos por um parser independente (≥ 95 %) e respostas recalculadas por um segundo parser do próprio trecho |
| `forge_expansion.py` | Forge + Lab + Agent | Potência (PDN com trilhas e cargas, com ou sem diodo de proteção), digital (DAGs de portas com mintermos e caminho crítico, máquinas de Moore), embarcados (codificação e decodificação de campos de registrador, operações de bit), roteamento em grade de 1 ou 2 camadas com vias e trajetórias de ferramentas (`spice_simulate`, `register_encode`, `grid_route`, com casos de erro) | Duas implementações independentes por família (simulação de portas × avaliação de expressão, dicionário × matriz, shift/máscara × string de bits, Dijkstra × relaxação). PDN conferida pelo ngspice. Trajetórias gravam a saída real da ferramenta, conferida por uma segunda implementação |
| `forge_solvers.py` | Lab | Solvers DC/AC/transitório e executor de ngspice em lote | Testes unitários contra soluções fechadas |
| `forge.py` | Forge | Orquestrador: produtores → reagrupamento por topologia → fila industrial → releases | Esquema tipado, escopo de procedência, triagem contra holdouts (hash, forma e E5), deduplicação por enunciado sem números e por assinatura topológica canônica, splits por família, auditoria do tokenizer e manifestos com hashes |

Produção de 50.000 exemplos:

```sh
.venv/bin/python -m electronics_ai.factory.forge runs/forge-v2 --workers 8 \
  --plan configs/forge-50k.json --goal 50000 --releases 10000 25000 50000
```

## Regras de diversidade

- A fila industrial recusa variações que só mudam números. Por isso os geradores variam a **estrutura**: grafo, posição de fontes e diodos, tipo de elemento, pergunta e nó alvo.
- Uma assinatura canônica invariante a renomeação de nós descarta circuitos isomorfos antes da simulação.
- Famílias de topologia fixa (buck, NPN, Cauer) produzem poucos exemplos por desenho. O volume vem das famílias de topologia aleatória.
- Casos fisicamente irrealistas são descartados: junção acima de 150 °C, falha não distinguível por medição, atenuação abaixo de −60 dB e ondulação fora de CCM.

## Fontes externas

`datasets/factory/forge/oshw_sources.json` registra repositórios, SPDX esperado e a lista de licenças permitidas. O importador grava o commit resolvido e o hash da licença em `oshw-report.json` e `oshw-pins.json`. Uma licença divergente leva a fonte para quarentena. Os exemplos derivados mantêm atribuição no enunciado, na resposta e no campo `license`. Eles ficam fora do Git até uma decisão de redistribuição.

## Separação por topologia e auditoria

Antes da fila industrial, `forge.regroup` dá o mesmo grupo de origem a todo candidato cuja netlist SPICE tem a mesma topologia (hash Weisfeiler-Lehman por domínio, sem nomes nem valores). Circuitos isomorfos ficam, assim, num único split. Os exemplos de hardware aberto são agrupados por repositório. Os trechos de netlist são medidos pelo tokenizer real do E5 (orçamento de 500 tokens) e encolhidos até caber.

```sh
.venv/bin/python -m electronics_ai.factory.forge_audit runs/forge-v2.1/release-50000
```

A auditoria grava `<release>-audit.json` com a diversidade por subdomínio e os grupos que cruzam treino e validação por família, projeto, repositório, topologia e template. Ela reprova a release se algum grupo de família, projeto, repositório ou topologia cruzar os splits.

## Resultados

Os resultados medidos da primeira execução estão em [FORGE_RESULTADOS.md](FORGE_RESULTADOS.md), os da expansão em [FORGE_V2_RESULTADOS.md](FORGE_V2_RESULTADOS.md) e a consolidação (E5, quarentena, auditoria) em [FORGE_V21_CONSOLIDACAO.md](FORGE_V21_CONSOLIDACAO.md).
