# VORTEX Forge · resultados da execução `forge-v1`

Execução local no WSL2 em 5 de dezembro de 2026, apenas em CPU (8 workers, GPU oculta), com o comando `python -m electronics_ai.factory.forge runs/forge-v1 --workers 8`. Os dados ficam em `runs/forge-v1`, fora do Git.

## Resultado

| Indicador | Valor |
| --- | ---: |
| Candidatos na fila (pool da Fase 3.1 + Forge) | 13.126 |
| Aprovados | **12.152** |
| Duplicatas recusadas (enunciado sem números ou assinatura técnica) | 974 |
| Quarentena por holdout ou semelhança E5 ≥ 0,955 | 0 |
| Rejeitados por schema ou procedência | 0 |
| Treino / validação (por família) | 9.411 / 2.741 |
| Famílias de origem | 9.115 |
| Inglês / português | 6.142 / 6.010 |
| Tokens por exemplo (mín. / máx.) | 57 / 771 |

A meta de 10.000 exemplos validados foi atingida. As releases `release-1000`, `release-5000`, `release-10000` e `release-full-12152` foram gravadas em Parquet e JSONL com manifestos. O verificador industrial (`industrial_verify`) passou nas releases de 10.000 e 12.152: Parquet, JSONL, origem, tokens e máscaras conferem.

## Origem dos aprovados

| Método de validação | Aprovados |
| --- | ---: |
| Solver Python × ngspice (Forge procedural) | 8.816 |
| Netlist kicad-cli + parser independente de `.kicad_sch` (hardware aberto) | 1.547 |
| Pool anterior da Fase 3.1 (métodos inalterados) | 1.789 |

| Domínio | Aprovados | Domínio | Aprovados |
| --- | ---: | --- | ---: |
| fundamentos | 2.508 | pcb | 1.821 |
| analogica | 2.315 | diagnostico | 1.585 |
| componentes | 1.824 | digital | 290 |
| circuitos | 1.326 | embarcados | 210 |
| potencia | 143 | tools | 130 |

## Famílias procedurais

Todos os casos simulados passaram na comparação, exceto 17 filtros AC e 1 rede com diodos. Esses casos foram descartados antes da fila.

| Família | Casos simulados e aprovados | Observação |
| --- | ---: | --- |
| Redes DC aleatórias (tensão, corrente, potência, fonte) | 2.400 | 1.332 isomorfos descartados |
| Filtros AC em escada | 1.683 de 1.700 | |
| Redes com diodos (Shockley, gmin) | 1.499 de 1.500 | |
| Diagnóstico de falha única | 1.438 | 5.299 casos descartados por falha não distinguível |
| Transitórios RC multinó | 1.400 | |
| Impedância de componentes reais | 300 | |
| Redes térmicas | 67 | espaço estrutural pequeno |
| NPN, Cauer, buck | 15, 12, 2 | topologia fixa |

## Hardware aberto

Doze repositórios registrados. Nove passaram na licença (Apache-2.0 detectada no LICENSE do commit fixado) e na conferência ref/valor (1,0 em todos). Dois não têm projeto KiCad 6+ na raiz e um não estava acessível. Foram gerados 2.484 candidatos, e 1.547 ficaram após a deduplicação. Os commits estão fixados em `datasets/factory/forge/oshw_pins.json`.

## Revisão posterior

Depois da revisão técnica, as perguntas de hardware aberto da `forge-v1` passaram a ser consideradas inadequadas. Elas perguntavam conexões de uma placa específica sem fornecer contexto, o que favorece memorização. O gerador atual inclui o trecho da netlist no enunciado e audita a licença por artefato. A primeira importação nesse formato gerou 467 candidatos de 9 placas aprovadas. A `forge-v1` fica como registro histórico, e as próximas releases usam o novo formato.

## Limitações

- **Potência continua fraca (143).** A família térmica esgota rapidamente as estruturas distintas, e o buck tem topologia fixa. É preciso criar geradores estruturais de conversores e de dissipação.
- Digital, embarcados e tools não ganharam exemplos nesta execução.
- Os exemplos procedurais usam modelos ideais ou de parâmetros fixos (Shockley e Gummel-Poon sem Early). Não substituem componentes comerciais nem medição física.
- As perguntas de hardware aberto cobrem conectividade lógica do esquemático. Não validam layout, montagem ou funcionamento. A família `source:projeto` concentra até 387 exemplos de uma mesma placa no mesmo split.
- A liberação das fontes externas segue uma política automática: licença permissiva detectada e igual à esperada. A redistribuição dos dados derivados ainda depende de decisão humana. Por isso nada foi versionado.
- Nenhum treino foi executado com estas releases. O efeito sobre o modelo ainda não foi medido.
