# Estado do projeto · VORTEX

Atualizado em 7 de dezembro de 2026.

| Fase | Estado | Evidência |
| --- | --- | --- |
| 0 · Auditoria | Concluída | Ubuntu 22.04 WSL2, diretório Linux nativo, Python 3.13.18 da `.venv`, RTX 4070 e multiplicação CUDA BF16 aprovada. |
| 1 · Infraestrutura | Concluída | Modelo oficial carregado em modo textual BF16, inferência inicial, passo SFT local, atualização e recuperação exata dos tensores LoRA, telemetria e testes. |
| 2 · ElectroBench e visão | Implementada e medida | Piloto congelado, comparativo textual, capacidade de contexto, smoke visual nativo e aceitação GGUF. |
| 3 · Dataset Factory e ElectroBench-Agent | Implementada e medida | 100 exemplos aprovados, release reproduzida byte a byte e 30 casos de ferramentas avaliados por checkpoint. |
| 3.1 · Dataset Factory industrial | A concluído, B pendente | Checkpoint A de 1.000, pool de 1.789 e ensaio LoRA BF16 com retomada. |
| 3.2 · VORTEX Forge | Forge v2.1 verificado | 52.135 exemplos aprovados, releases de 50.000 e 52.135 verificadas e splits separados por família, projeto, repositório e topologia identificada. |
| 4 · Electronics Core | E1 iniciado | Release integral auditada, retomada exata validada na RTX 4070 e avaliação E0/E1 automatizada. [Protocolo e execução](docs/FASE4_TREINAMENTO.md). |
| 4.2 · Nova arquitetura e raciocínio | Avaliada, sem treino | Thinking do Qwen3.5-4B, Qwen4-35B-A3B UD-IQ4_XS local até 262k de contexto, dev-v2 independente, referência ngspice e piloto de professor. Recomendação híbrida. [Relatório](docs/FASE42_QWEN4.md). |
| 4.3 · Treino com o corpus de conhecimento | Avaliada, K6 é o melhor candidato | Seis LoRA (K1–K6) com corpus real e replay do Forge. K6: texto 15/20 e público 45/77 (E0 11 e 44), estrutural 5/25 (E0 2), ferramentas de desenvolvimento 10/10, informação insuficiente 10/10 e zero falhas de permissão. Ferramentas públicas 17/20 (E0 19). [Relatório](docs/FASE43_CONHECIMENTO.md). |

Os experimentos da Fase 1 verificam a viabilidade do pipeline para exemplos curtos. O contexto de 512 tokens é o teto configurado. Os dados do ensaio chegaram a 69 tokens por exemplo. Os resultados e as condições de execução estão em [TRAINING_LOG.md](TRAINING_LOG.md).

O relatório da Fase 2 está em [FASE2_RESULTADOS.md](FASE2_RESULTADOS.md). Três questões abertas da avaliação final têm respostas aguardando revisão humana.

Resultados da preparação de dados, checagens de circuitos e linha de base de ferramentas estão em [FASE3_RESULTADOS.md](FASE3_RESULTADOS.md).

As validações e os checkpoints industriais constam em [FASE31_RESULTADOS.md](FASE31_RESULTADOS.md).

A produção autônoma do VORTEX Forge está descrita em [docs/FORGE.md](docs/FORGE.md). Os resultados estão em [docs/FORGE_RESULTADOS.md](docs/FORGE_RESULTADOS.md), [docs/FORGE_V2_RESULTADOS.md](docs/FORGE_V2_RESULTADOS.md) e, para a consolidação com splits por topologia, [docs/FORGE_V21_CONSOLIDACAO.md](docs/FORGE_V21_CONSOLIDACAO.md). O mapa do ecossistema está em [VORTEX.md](VORTEX.md).
