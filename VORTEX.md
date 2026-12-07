# VORTEX — Engineering Intelligence

O projeto anteriormente denominado **Electronics AI** passa a se chamar oficialmente **VORTEX**. Repositório oficial: <https://github.com/Tauser/vortex>.

A mudança é de identidade textual. Diretórios físicos, o pacote Python `electronics_ai`, a CLI `python -m electronics_ai` e a `.venv` mantêm os nomes atuais nesta etapa. Nomes históricos como ElectroBench, Dataset Factory e Electronics Core permanecem em relatórios já publicados.

## Ecossistema

| Componente | Escopo | Código e artefatos atuais |
| --- | --- | --- |
| **VORTEX Core** | Modelo e treinamento | `electronics_ai/training.py`, `config.py`, `hardware.py`, `configs/`, `TRAINING_LOG.md` |
| **VORTEX Forge** | Dataset Factory | `electronics_ai/factory/`, `datasets/factory/`, `DATASET_FACTORY.md`, [docs/FORGE.md](docs/FORGE.md); Knowledge Pipeline em `electronics_ai/knowledge/` e [docs/KNOWLEDGE_PIPELINE.md](docs/KNOWLEDGE_PIPELINE.md) |
| **VORTEX Bench** | Benchmarks | `electronics_ai/benchmark_*.py`, `agent_benchmark.py`, `benchmarks/electrobench/`, `ELECTROBENCH.md` |
| **VORTEX Vision** | Inteligência multimodal | `electronics_ai/vision*.py`, `benchmarks/electrobench/vision-v1/` |
| **VORTEX Agent** | Harness, Tools, Skills e MCPs | `electronics_ai/lab_tools.py`, `datasets/factory/v1/tools_catalog.json`, `datasets/factory/industrial/tool_contracts.json` |
| **VORTEX Bridge** | Integração com programas EDA | `electronics_ai/factory/industrial_kicad.py` (KiCad CLI); Altium e demais ferramentas planejadas |
| **VORTEX Memory** | Memória e RAG | Planejado. Entrada pronta: coleções do Knowledge Pipeline (`electronics_ai/knowledge/`, `docs/KNOWLEDGE_PIPELINE.md`) |
| **VORTEX Lab** | Simulação e validação | `electronics_ai/factory/spice.py`, `industrial_spice.py`, `engineering.py`, `industrial_verify.py` |
| **VORTEX Studio** | Interface gráfica | Futuro |

## Correspondência com o roadmap

| Fase | Componente principal |
| --- | --- |
| 0–1 · Auditoria e infraestrutura | VORTEX Core |
| 2 · Benchmark do modelo original | VORTEX Bench, VORTEX Vision |
| 3 e 3.1 · Dataset Factory | VORTEX Forge, VORTEX Lab |
| 4 · Electronics Core | VORTEX Core |
| 5 · Circuit Designer | VORTEX Lab, VORTEX Core |
| 6 · PCB Engineer | VORTEX Bridge, VORTEX Core |
| 7 · Engineering Agent | VORTEX Agent, VORTEX Bridge, VORTEX Memory |
| 8 · Multimodal Engineer | VORTEX Vision |
| 9 · VORTEX 1.0 | Todos, com VORTEX Studio como interface |
