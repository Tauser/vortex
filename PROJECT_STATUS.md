# Estado do projeto

Atualizado em 5 de dezembro de 2026.

| Fase | Estado | Evidência |
| --- | --- | --- |
| 0 · Auditoria | Concluída | Ubuntu 22.04 WSL2, diretório Linux nativo, Python 3.13.18 da `.venv`, RTX 4070 e multiplicação CUDA BF16 aprovada. |
| 1 · Infraestrutura | Concluída | Modelo oficial carregado em modo textual BF16, inferência inicial, passo SFT local, atualização e recuperação exata dos tensores LoRA, telemetria e testes. |
| 2 · ElectroBench e visão | Implementada e medida | Piloto congelado, comparativo textual, capacidade de contexto, smoke visual nativo e aceitação GGUF. |
| 3 · Dataset Factory | Aguardando revisão técnica | Usar o catálogo inicial e manter os conjuntos finais do ElectroBench fora da ingestão de treino. |

Os experimentos da Fase 1 verificam a viabilidade do pipeline para exemplos curtos. O contexto de 512 tokens é o teto configurado. Os dados do ensaio chegaram a 69 tokens por exemplo. Os resultados e as condições de execução estão em [TRAINING_LOG.md](TRAINING_LOG.md).

O relatório da Fase 2 está em [FASE2_RESULTADOS.md](FASE2_RESULTADOS.md). Três questões abertas da avaliação final têm respostas aguardando revisão humana.
