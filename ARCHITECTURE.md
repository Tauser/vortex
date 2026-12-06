# Arquitetura do VORTEX

O código vive no pacote `electronics_ai`. A correspondência com VORTEX Core, Forge, Bench, Vision, Agent, Bridge, Memory, Lab e Studio está em [VORTEX.md](VORTEX.md).

- `electronics_ai/__main__.py` oferece a CLI e controla execução offline, diagnóstico, aquisição e ensaios.
- `electronics_ai/config.py` valida parâmetros de experimentos e lê dados textuais JSONL. O arquivo TOML define o ID do modelo, o SHA, a seleção textual e os módulos LoRA.
- `electronics_ai/hardware.py` coleta inventário, verifica BF16 e amostra RAM, VRAM e temperatura. A telemetria NVIDIA tem escopo global. Os contadores do PyTorch medem o pico do alocador do processo.
- `electronics_ai/training.py` carrega os pesos via Unsloth e treina com AdamW 8-bit. A loss aplica-se aos tokens da resposta e ao marcador de fim do turno. Cada execução grava a configuração, o SHA-256 do dataset, a telemetria, o resultado e o adaptador local.
- `tests/` contém verificações de componentes executáveis sem CUDA. O comando `smoke` cobre a integração GPU.

Modelos compatíveis com o carregador podem ser testados trocando o ID, a revisão, os módulos LoRA e os parâmetros no TOML. A formatação textual usa o template do tokenizer e o delimitador de fim de turno da família Qwen. Um modelo de outra família pode exigir adaptação desse delimitador.

A arquitetura reserva as próximas fases para ingestão com procedência, versionamento de datasets e splits, avaliação e benchmarks congelados, além de exportação GGUF e integração Ollama. Os critérios de entrega constam no roadmap.

## Avaliação a partir da Fase 2

O ElectroBench separa questões congeladas, validação de schema, pontuação, inferência e relatórios. Cada resposta bruta é registrada em SQLite e pode ser reexportada para auditoria. O código em `electronics_ai/benchmark_*.py` mede a linha de base textual. O código em `electronics_ai/vision*.py` valida fixtures, executa a inferência nativa e mede regressão no modelo completo. O modo GGUF usa um processo local de llama.cpp com projetor explícito. Os manifestos de avaliação ficam em `benchmarks/electrobench/`, separados dos dados de treino.

## Dados a partir da Fase 3

`electronics_ai/factory/ingest.py` registra direitos por finalidade e adquire documentos limitados por tamanho, revisão e hash. `engineering.py` avalia receitas em SI e `examples.py` valida e constrói conversas e evidências. `quality.py` e `semantic.py` checam duplicatas, grupos, conjuntos reservados e máscaras. `pipeline.py` publica exportações auditáveis de mensagens e tensores com a fila de revisão sob `datasets/factory/v1/release`. A aceitação futura de amostras multimodais reutiliza o schema de mídia da Fase 2.

`electronics_ai/agent_benchmark.py` usa os casos reservados em `benchmarks/electrobench/agent-v0.1`. `lab_tools.py` oferece cálculos e bancada em memória, sem acesso a arquivos ou execução de comandos a partir de saídas do modelo.

## Produção industrial e desempenho

A Factory industrial separa uma fila SQLite persistente, validação em processos CPU, triagem semântica limitada em lotes e escrita Parquet/JSONL. Os splits são escolhidos por família e preservam as atribuições históricas. A verificação cruza representações e máscaras. Os contratos de ferramenta descrevem integração local, simulada ou planejada. A trilha de capacidade grava estado descartável do LoRA e do otimizador e restaura o ensaio para medir desempenho no checkpoint pós-treinado.
