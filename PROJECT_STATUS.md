# Estado do projeto

Atualizado em 5 de dezembro de 2026.

| Fase | Estado | Evidência |
| --- | --- | --- |
| 0 · Auditoria | Concluída | Ubuntu 22.04 WSL2, diretório Linux nativo, Python 3.13.18 da `.venv`, RTX 4070 e multiplicação CUDA BF16 aprovada. |
| 1 · Infraestrutura | Concluída | Modelo oficial carregado em modo textual BF16, inferência inicial, passo SFT local, atualização e recuperação exata dos tensores LoRA, telemetria e testes. |
| 2 · Benchmark | Aguardando revisão técnica | Fixar o conjunto independente e medir a linha de base do checkpoint antes de ampliar o treinamento. |

Os experimentos desta entrega verificam a viabilidade do pipeline para exemplos curtos. O contexto de 512 tokens é o teto configurado. Os dados do ensaio chegaram a 69 tokens por exemplo. Os resultados e as condições de execução estão em [TRAINING_LOG.md](TRAINING_LOG.md).
