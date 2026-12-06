# VORTEX Forge · resultados da execução `forge-v2` (meta de 50.000)

Execução local no WSL2 entre 5 e 6 de dezembro de 2026, em processo independente (`setsid`/`nohup`), só em CPU (8 workers, `CUDA_VISIBLE_DEVICES=""`). O `nvidia-smi` não registrou nenhum processo da Forge na GPU. O comando está em [FORGE.md](FORGE.md) e usa `configs/forge-50k.json`. Os dados ficam em `runs/forge-v2`, fora do Git.

## Resultado

| Indicador | Valor |
| --- | ---: |
| Candidatos na fila | 52.284 |
| Aprovados | **51.890** |
| Quarentena (enunciado acima do contexto do E5, todos de hardware aberto) | 335 |
| Duplicatas | 49 |
| Revisão (sequência acima de 1.024 tokens) | 10 |
| Treino / validação (por família) | 41.516 / 10.374 |
| Inglês / português | 26.008 / 25.882 |

Foram gravadas as releases `release-10000`, `release-25000`, `release-50000` e `release-full-51890`. O `industrial_verify` passou nas de 50.000 e 51.890. A release de 50.000 tem 48.825 famílias de origem, no máximo 33 exemplos por família e sequências de 57 a 1.024 tokens.

## Domínios

| Domínio | forge-v1 | forge-v2 |
| --- | ---: | ---: |
| digital | 290 | **10.290** |
| embarcados | 210 | **9.210** |
| potencia | 143 | **7.645** |
| tools | 130 | **6.123** |
| pcb (roteamento + netlist com contexto) | 1.821 | **5.391** |
| fundamentos | 2.508 | 3.581 |
| analogica | 2.315 | 3.109 |
| componentes | 1.824 | 2.673 |
| circuitos | 1.326 | 1.953 |
| diagnostico | 1.585 | 1.915 |

## Validação

| Método | Aprovados |
| --- | ---: |
| Duas implementações independentes (lógica, FSM, registradores, bits, roteamento) | 24.000 |
| Solver Python × ngspice (procedurais e PDN) | 19.991 |
| Trajetórias de ferramenta com saída real e conferência cruzada | 5.993 |
| Netlist com contexto, licença por artefato e re-parse independente | 117 |
| Pool anterior da Fase 3.1 | 1.789 |

## Limitações

- **Netlists reais: só 117 aprovadas.** 335 trechos ultrapassaram 512 tokens do encoder E5 e ficaram em quarentena rotulada (`encoder-context-exceeded`), sem derrubar a fila. **Corrigido na `forge-v2.1`** (362 aprovadas, quarentena zerada). A auditoria posterior também encontrou 1.246 topologias em treino e validação nesta execução. Ver [FORGE_V21_CONSOLIDACAO.md](FORGE_V21_CONSOLIDACAO.md).
- As ferramentas (`spice_simulate`, `register_encode`, `grid_route`) são executores locais determinísticos. Ainda não há trajetórias com servidores MCP reais nem com o KiCad interativo.
- As famílias de topologia fixa (térmica, Cauer, NPN, buck) continuam pequenas. O volume de potência vem das PDNs.
- O roteamento usa grade uniforme sem regras de espaçamento, impedância ou DRC. Os problemas digitais são combinacionais pequenos (até 4 entradas e 7 portas) e máquinas de Moore de até 5 estados.
- Nenhum treino foi executado com estas releases. O efeito no modelo não foi medido.
