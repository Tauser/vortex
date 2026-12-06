# VORTEX Forge · produção autônoma

O VORTEX Forge expande a Dataset Factory com produtores automáticos e reaproveita, sem modificar, os portões de qualidade da Fase 3.1. Nenhum exemplo é escrito à mão. Um único comando, que usa só CPU, executa a produção, a validação e a exportação.

```sh
.venv/bin/python -m electronics_ai.factory.forge runs/forge-v1 --workers 8
```

Cada estágio retoma de onde parou. A GPU fica oculta para o processo (`CUDA_VISIBLE_DEVICES=""`). Tudo é gravado em `runs/`, que é ignorado pelo Git.

## Produtores

| Módulo | Componente | O que produz | Validação |
| --- | --- | --- | --- |
| `forge_procedural.py` | Forge + Lab | Dez famílias de circuitos com topologia aleatória e semente fixa: redes DC, diagnóstico de falha única, redes com diodos, filtros AC, transitórios RC multinó, redes térmicas, modelos Cauer, polarização de NPN, impedância de componentes reais e ondulação de buck | Solver Python independente (nodal exato, Newton com gmin, autovalores) comparado ao ngspice 36 em cada grandeza; tolerância explícita por métrica |
| `forge_oshw.py` | Forge + Bridge | Perguntas de conectividade (membros de rede, pinagem de CIs) de projetos reais de hardware aberto em KiCad | Licença detectada no arquivo LICENSE do commit fixado e igual ao SPDX esperado; netlist exportada pelo `kicad-cli`; referências e valores conferidos por um parser independente dos `.kicad_sch` (≥ 95 %) |
| `forge_solvers.py` | Lab | Solvers DC/AC/transitório e executor de ngspice em lote | Testes unitários contra soluções fechadas |
| `forge.py` | Forge | Orquestrador: produtores → fila industrial → releases | Esquema tipado, escopo de procedência, triagem contra holdouts (hash, forma e E5), deduplicação por enunciado sem números e por assinatura topológica canônica, splits por família, auditoria do tokenizer e manifestos com hashes |

## Regras de diversidade

- A fila industrial recusa variações que só mudam números. Por isso os geradores variam a **estrutura**: grafo, posição de fontes e diodos, tipo de elemento, pergunta e nó alvo.
- Uma assinatura canônica invariante a renomeação de nós descarta circuitos isomorfos antes da simulação.
- Famílias de topologia fixa (buck, NPN, Cauer) produzem poucos exemplos por desenho. O volume vem das famílias de topologia aleatória.
- Casos fisicamente irrealistas são descartados: junção acima de 150 °C, falha não distinguível por medição, atenuação abaixo de −60 dB e ondulação fora de CCM.

## Fontes externas

`datasets/factory/forge/oshw_sources.json` registra repositórios, SPDX esperado e a lista de licenças permitidas. O importador grava o commit resolvido e o hash da licença em `oshw-report.json` e `oshw-pins.json`. Uma licença divergente leva a fonte para quarentena. Os exemplos derivados mantêm atribuição no enunciado, na resposta e no campo `license`. Eles ficam fora do Git até uma decisão de redistribuição.

## Resultados

Os resultados medidos da primeira execução estão em [FORGE_RESULTADOS.md](FORGE_RESULTADOS.md).
