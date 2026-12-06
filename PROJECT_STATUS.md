# Estado do projeto · VORTEX

Atualizado em 5 de dezembro de 2026.

| Fase | Estado | Evidência |
| --- | --- | --- |
| 0 · Auditoria | Concluída | Ubuntu 22.04 WSL2, diretório Linux nativo, Python 3.13.18 da `.venv`, RTX 4070 e multiplicação CUDA BF16 aprovada. |
| 1 · Infraestrutura | Concluída | Modelo oficial carregado em modo textual BF16, inferência inicial, passo SFT local, atualização e recuperação exata dos tensores LoRA, telemetria e testes. |
| 2 · ElectroBench e visão | Implementada e medida | Piloto congelado, comparativo textual, capacidade de contexto, smoke visual nativo e aceitação GGUF. |
| 3 · Dataset Factory e ElectroBench-Agent | Implementada e medida | 100 exemplos aprovados, release reproduzida byte a byte e 30 casos de ferramentas avaliados por checkpoint. |
| 3.1 · Dataset Factory industrial | A concluído, B pendente | Checkpoint A de 1.000, pool de 1.789 e ensaio LoRA BF16 com retomada. |
| 3.2 · VORTEX Forge | Meta de 50.000 atingida | `forge-v2`: 51.890 aprovados, com prioridade para potência (7.645), digital (10.290), embarcados (9.210), PCB e roteamento (5.391) e tools (6.123). Releases de 50.000 e 51.890 verificadas. Antes: | 12.152 exemplos aprovados (8.816 procedurais validados contra o ngspice e 1.547 de 9 placas abertas Apache-2.0), releases verificadas e 64 testes. Potência ainda está sub-representada. |
| 4 · Electronics Core | Aguardando revisão técnica | Revisar a cobertura da release industrial e o protocolo experimental supervisionado. |

Os experimentos da Fase 1 verificam a viabilidade do pipeline para exemplos curtos. O contexto de 512 tokens é o teto configurado. Os dados do ensaio chegaram a 69 tokens por exemplo. Os resultados e as condições de execução estão em [TRAINING_LOG.md](TRAINING_LOG.md).

O relatório da Fase 2 está em [FASE2_RESULTADOS.md](FASE2_RESULTADOS.md). Três questões abertas da avaliação final têm respostas aguardando revisão humana.

Resultados da preparação de dados, checagens de circuitos e linha de base de ferramentas estão em [FASE3_RESULTADOS.md](FASE3_RESULTADOS.md).

As validações e os checkpoints industriais constam em [FASE31_RESULTADOS.md](FASE31_RESULTADOS.md).

A produção autônoma do VORTEX Forge está descrita em [docs/FORGE.md](docs/FORGE.md). Os resultados estão em [docs/FORGE_RESULTADOS.md](docs/FORGE_RESULTADOS.md), [docs/FORGE_V2_RESULTADOS.md](docs/FORGE_V2_RESULTADOS.md) e, para a consolidação com splits por topologia, [docs/FORGE_V21_CONSOLIDACAO.md](docs/FORGE_V21_CONSOLIDACAO.md). A aquisição de documentação técnica real está em [docs/KNOWLEDGE_PIPELINE.md](docs/KNOWLEDGE_PIPELINE.md) e o piloto em [docs/KNOWLEDGE_PILOT.md](docs/KNOWLEDGE_PILOT.md). O mapa do ecossistema está em [VORTEX.md](VORTEX.md).
