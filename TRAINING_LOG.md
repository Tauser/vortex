# Relatório técnico de treinamento

## 5 de dezembro de 2026 · Fases 0 e 1

### Ambiente medido

Ubuntu 22.04, kernel WSL2 5.15.153.1, workspace em `/home/tauser/projects/electronics-ai` no filesystem Linux. O WSL disponibilizou 24 CPUs lógicas, 21,50 GiB de RAM e 8 GiB de swap. Na auditoria inicial havia aproximadamente 948 GiB livres no filesystem.

Python 3.13.18 da `.venv`, PyTorch 2.14.1+cu132, CUDA 13.2, Unsloth 2026.12.3, Transformers 5.17.0, PEFT 0.22.0 e bitsandbytes 0.50.2. Driver NVIDIA 617.42, GPU RTX 4070 com 12.282 MiB reportados e compute capability 8.9. A multiplicação de matrizes BF16 na GPU e o teste CUDA do bitsandbytes passaram. As dependências existentes foram preservadas.

### Execuções

Os dois ensaios usaram `Qwen/Qwen3.5-4B-Base` na revisão `1001bb4d826a52d1f399e183466143f4da7b741b`, carregado como modelo textual em BF16 na GPU. O download público do snapshot teve cerca de 9,3 GB. A configuração manteve o contexto máximo de 512 tokens, um exemplo por microbatch, quatro microbatches acumulados, rank 8, alpha 16, LR 1e-4, checkpointing Unsloth, AdamW 8-bit e seed 3407. O modelo continha parâmetros BF16 e FP32 e 10.616.832 parâmetros LoRA treináveis.

| Execução | Loss | Tensores modificados / restaurados com igualdade exata | VRAM global (GiB) | PyTorch alocada (GiB) | PyTorch reservada (GiB) | Temperatura (°C) | RAM disponível mínima (GiB) | Duração (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen35-bf16-01` | 1,002001 | 256 / 256 | 10,91 | 8,15 | 8,33 | 46 | 14,71 | 89,09 |
| `qwen35-bf16-02` | 1,001915 | 256 / 256 | 10,88 | 8,15 | 8,30 | 46 | 17,25 | 73,85 |

As duas execuções começaram do mesmo checkpoint e fizeram um passo de otimização cada. O pico global é o maior valor observado pelo `nvidia-smi` em amostras aproximadamente a cada segundo e inclui os demais processos do sistema. O PyTorch mede seus próprios picos de alocação e reserva. A duração inclui carregamento, inferência, treino e recuperação do adaptador.

Na inferência inicial, os dois ensaios responderam corretamente que a unidade SI da capacitância é o farad (F). A geração terminou no limite de 24 tokens. Os quatro exemplos de treino, escritos para este projeto e conferidos por cálculos básicos, chegaram a 69 tokens. SHA-256 dos dados `ef4f6611c68b636d7795b93bf1bd015e9e23fa651f0103cb11380af2db4a0b80`. O ensaio demonstra integração para essa carga. A comparação de qualidade fica para a avaliação independente.

### Verificações e limitações

- Seis testes automatizados passaram. A CLI também confirmou o snapshot em cache e gravou amostras de RAM, VRAM e temperatura no modo independente.
- A recuperação leu os pesos do disco em um segundo slot PEFT sobre a mesma instância do modelo e comparou os 256 tensores. A revisão do modelo fica no TOML e em `result.json`, pois o PEFT deixou o campo `revision` do adaptador vazio. Mantenha o adaptador junto ao relatório da execução.
- O xFormers não carregou nessa combinação instalada. O Unsloth usou PyTorch Attention. Os kernels de `causal_conv1d` também usaram a implementação PyTorch. A compilação de kernels, os avisos sobre padding e o aviso do PEFT ao salvar foram observados sem impedir a recuperação.
- Os valores de loss variaram ligeiramente entre as duas execuções com a mesma seed. A sequência é reproduzível em configuração e entradas. O resultado numérico pode variar.

### Artefatos locais

`runs/qwen35-bf16-01/` e `runs/qwen35-bf16-02/` contêm `result.json`, `resources.jsonl` e `adapter/`. O snapshot fica no cache do Hugging Face. Os pesos, adaptadores e logs de telemetria foram excluídos do versionamento.

### Reprodução

```sh
.venv/bin/python -m electronics_ai diagnose
.venv/bin/python -m electronics_ai download
.venv/bin/python -m electronics_ai smoke runs/qwen35-bf16-novo
.venv/bin/python -m unittest discover -s tests -v
```

A próxima fase é congelar um benchmark de eletrônica com casos independentes do treino e medir a linha de base do checkpoint oficial. A ficha do modelo e a receita do Unsloth estão documentadas em [DECISIONS.md](DECISIONS.md).
