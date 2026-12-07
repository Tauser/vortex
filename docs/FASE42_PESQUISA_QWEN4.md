# VORTEX · Fase 4.2 · Pesquisa técnica do Qwen4-35B-A3B

Consulta feita em 6 de dezembro de 2026. As fontes primárias são o card oficial do Qwen, o repositório GGUF e a documentação da Unsloth, o blog da Hugging Face e os PRs do llama.cpp. Todas as revisões estão fixadas abaixo. Afirmações de terceiros sem confirmação estão marcadas como tal.

## Identidade e licença

| Artefato | Revisão | Observação |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | Apache-2.0, publicado em 4/12/2026, `Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`, transformers `5.26.0.dev0` |
| `unsloth/Qwen4-35B-A3B-GGUF` | `85a51187d937d87d799be9a10fa30732ee31432c` | Apache-2.0, Dynamic v3.1, cada quantização em dois arquivos; o segundo contém apenas a tabela n-gram |
| llama.cpp | tag `b13041`, commit `56354d960f6da37d0de1d52f3cc5254b24298423` | suporte Qwen4 desde `b12969` (PR #33626, merge `74e7f44`, 3/12/2026) |

A licença Apache-2.0 permite o uso pessoal e não comercial do VORTEX, incluindo o ajuste fino, sem restrições adicionais.

## Arquitetura

- **MoE.** São 35B de parâmetros principais e cerca de 3B ativos por token: 256 experts roteados por camada, com 8 ativos mais 1 compartilhado, e dimensão intermediária de 512. São 40 camadas com hidden de 2.048.
- **Atenção híbrida.** O padrão é 10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE). A QSA tem 16 cabeças Q e 2 KV de dimensão 256. O indexador MQA seleciona até 512 blocos de 4 tokens, ou seja, 2.048 tokens. Só 10 camadas mantêm cache KV, e as camadas DeltaNet têm estado de tamanho constante. O contexto nativo é de 1.048.576 tokens.
- **Engram, a tabela n-gram por camada (PLE).** Tem 20,5B de valores (`per_layer_token_embd.weight`, 128 × 160.003.584) com bigramas e trigramas na camada 2. Cada token lê 16 linhas da tabela. Por isso ela não exige computação densa: pode ficar no CPU e ser lida do SSD sob demanda.
- **Gated residual** com 4 ramos e rank 256. **MTP** de 1 camada, embutido em cada GGUF, para decodificação especulativa.
- **Visão.** Encoder de 27 camadas, patch 16 e merge 2 × 2, com projetor em `mmproj-{BF16,F16,F32}.gguf`. O modelo também aceita vídeo.

## Quantizações GGUF (Unsloth, revisão fixada)

| Quantização | Arquivo principal | Engram (IQ4_NL) | Total |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS | 11,88 GB | 11,52 GB | 23,4 GB |
| UD-IQ3_XXS | 17,21 GB | 11,52 GB | 28,7 GB |
| **UD-IQ4_XS** | **20,52 GB** | **11,52 GB** | **32,0 GB** |
| UD-Q4_K_XL | 24,72 GB | 11,52 GB | 36,2 GB |
| UD-Q5_K_XL | 27,84 GB | 15,36 GB (Q5_1) | 43,2 GB |

A tabela Engram também é publicada isoladamente em BF16 (40,96 GB), Q8_0 (21,76 GB), Q5_1 (15,36 GB) e IQ4_NL (11,52 GB). No llama.cpp, a flag `--ple` (PR #31185) permite trocá-la. Segundo a Unsloth, o UD-IQ4_XS tem KLD médio de 0,0532, top-1 de 91,83% e BFCL v3 AST de 0,868, contra 0,870 do UD-Q8_K_XL. A recomendação publicada para o UD-IQ4_XS é de 24 GB de RAM + VRAM. Para 18 GB, ela indica o UD-IQ3_XXS com contexto curto.

## Suporte no llama.cpp e verificação local

- **CUDA.** O `b13041` tem kernels CUDA para Gated DeltaNet, incluindo uma versão MMA, e fusão específica do `qwen4exp` (PR #33707, em `b13036`).
- **Offloading.** `-ot per_layer_token_embd=CPU` mantém o Engram fora da VRAM. `--load-mode mmap --lazy-mode on` lê do disco apenas as linhas consultadas da tabela, o que equivale ao offloading para SSD. `--n-cpu-moe N` mantém os experts das N primeiras camadas no CPU, e `--fit on` (padrão) escolhe esses valores para caber na VRAM. `--moe-cache-mib` cria um cache LRU dos experts do CPU na GPU.
- **Thinking.** O template embutido aceita `reasoning_effort` (`xhigh`, `high`, `low`, `off`). `enable_thinking=False` equivale a `off`. Na API, o thinking é extraído por `--reasoning-format deepseek`.
- **Tool calling.** O template Qwen4 usa o formato XML `<tool_call><function=…><parameter=…>` herdado do qwen3-coder. Os argumentos precisam ser objetos (dict).
- **Multimodal.** O projetor é carregado com `--mmproj` via libmtmd.
- **Binários.** Os binários pré-compilados oficiais (`llama-b13041-bin-ubuntu-cuda-12.8-x64.tar.gz`) exigem glibc 2.38, e o Ubuntu 22.04 tem a 2.35. A execução falhou com `GLIBC_2.38 not found`. A alternativa foi compilar a mesma tag a partir do código-fonte, num ambiente isolado em `~/vortex-qwen4/env-build` (micromamba 2.10.0, conda-forge `cuda-nvcc` 12.8, `cuda-cudart-dev`, `libcublas-dev`, `cuda-nvml-dev`, cmake e ninja), com `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`. Não foram usados sudo nem pacotes do sistema, e a `.venv` do VORTEX não foi alterada. A primeira compilação falhou por falta de `nvml.h`, corrigida com `cuda-nvml-dev`.

## Thinking e amostragem documentados

| Modelo | Thinking | Sem thinking |
| --- | --- | --- |
| Qwen3.5-4B | T 1,0, top-p 0,95, top-k 20, min-p 0, presence 1,5 | T 0,7, top-p 0,8, top-k 20, presence 1,5 |
| Qwen4-35B-A3B | T 1,0, top-p 0,95, top-k 20, min-p 0, presence 0 | T 0,7, top-p 0,8, top-k 20, presence 1,5 |

Os cards recomendam orçamentos longos de saída: 32.768 tokens no Qwen3.5 e 262.144 de raciocínio no Qwen4 para tarefas agênticas. O protocolo local justifica o orçamento usado na [Fase 4.2](FASE42_QWEN4.md).

## LoRA e QLoRA

- **Recomendação oficial da Unsloth.** O guia de treino do Qwen4 recomenda LoRA BF16 (`load_in_4bit=False`) apenas na atenção (`finetune_attention_modules=True`, `finetune_mlp_modules=False`). Visão, experts roteados e Engram ficam congelados, o router fica desativado por padrão, e a configuração usa r=16, α=16 e checkpointing `unsloth`. O carregamento exige memória para o checkpoint completo, incluindo o Engram. O guia não publica requisitos de VRAM do Qwen4. As únicas medições com troca de blocos são do Qwen3.8-Flash-Next-FP8: 75,4 a 82,8 GiB de VRAM numa GPU de 96 GB, com 1.024 tokens.
- **QLoRA 4-bit em MoE.** A Unsloth desaconselha: “Training MoE models in 4-bit QLoRA isn't recommended right now because BitsandBytes doesn't support it”. No transformers v5, os experts são um único `nn.Parameter` fundido, fora do alcance do bitsandbytes 4-bit (bitsandbytes #1849, aberto).
- **LoRA sobre GGUF.** As notas da Unsloth v0.1.929-beta anunciam “Train a LoRA on a downloaded GGUF”, com exportação do adaptador como LoRA GGUF do llama.cpp. A lista de `gguf_packed = True` cita o Qwen3.8-Flash-Next, mas não o Qwen4-35B-A3B. A compatibilidade com o Qwen4 não foi confirmada em código.
- **Ambiente local.** A `.venv` tem transformers 5.17.0 e PEFT 0.22.0. O registro de configurações não contém `qwen4_moe`, só `qwen4_exp*`. Treinar exigiria um ambiente separado com transformers ≥ 5.26.

A análise de viabilidade no hardware local está em [FASE42_QWEN4.md](FASE42_QWEN4.md#etapa-5--viabilidade-de-especialização).

## Fontes

- [Card oficial Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Unsloth GGUF e README do Engram](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Unsloth: como executar o Qwen4](https://unsloth.ai/docs/models/qwen4), [guia de treino](https://unsloth.ai/docs/models/qwen4/train), [MTP](https://unsloth.ai/docs/models/mtp.md), [MoE mais rápido](https://unsloth.ai/docs/basics/faster-moe.md)
- [Notas de versão da Unsloth v0.1.929-beta](https://github.com/unslothai/unsloth/releases)
- [Blog Hugging Face: Qwen4](https://huggingface.co/blog/qwen4)
- [llama.cpp PR #33626 (Qwen4)](https://github.com/ggml-org/llama.cpp/pull/33626), [PR #31185 (`--ple`)](https://github.com/ggml-org/llama.cpp/pull/31185), [releases](https://github.com/ggml-org/llama.cpp/releases)
- [Card do Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
