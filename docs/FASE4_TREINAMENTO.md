# VORTEX · Fase 4 · Primeiro treinamento especializado

## Requisitos e auditoria

Use Ubuntu 22.04 WSL2, o filesystem Linux e a `.venv` do projeto. O protocolo consome a release integral `forge-v2.1/release-full-52135` da worktree do Forge, em modo de leitura. O manifesto aceito tem SHA-256 `942630b603c2d178b2bec9e4a0d3dc2f9511d72ba41a70e3fa042f2628b5d923`.

A auditoria conferiu os hashes dos cinco arquivos da release, a correspondência dos registros no JSONL e no Parquet e os tokens, máscaras e limites de todos os exemplos. Reaplicou o tokenizer oficial a 259 exemplos estratificados, incluindo trajetórias de ferramentas e as sequências mais longas. O checkpoint e o tokenizer usam a revisão imutável `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. O hash do template é `12de9034d5269e8b1fe6012b3538374fcb3941bf93c81b0cf5acf3f08ce4`.

A inspeção dos recibos conferiu licenças, revisões e hashes dos arquivos-fonte de 362 exemplos de nove projetos Apache-2.0. Há também 49.984 exemplos procedurais autorais do Forge, 1.787 exemplos autorais internos e duas paráfrases do manual KiCad sob CC-BY-3.0. Os hashes registrados dos benchmarks protegidos e o índice privado conferiram.

| Split | Exemplos | Famílias | Tokens totais | Supervisionados | Comprimento mediano / p95 / máx. |
| --- | ---: | ---: | ---: | ---: | ---: |
| Treino | 41.678 | 33.932 | 10.835.158 | 3.479.419 | 196 / 703 / 1.024 |
| Validação | 10.457 | 8.462 | 2.760.789 | 880.642 | 194 / 724 / 1.020 |

A auditoria encontrou zero cruzamentos de famílias, projetos, repositórios e topologias identificadas. Há 115 templates de pergunta compartilhados. Isso permite medir generalização para circuitos novos dentro de formatos conhecidos. O split tem apenas 90 casos profissionais e dois documentais no treino. O E1 tem dois casos profissionais e zero documentais. Sua composição principal é digital, embarcados, potência, ferramentas e PCB. As distribuições por domínio, complexidade, idioma, tarefa, família e tamanho ficam no relatório local `prepared/audit.json`.

## Protocolo congelado

A ordem de seleção intercala estratos proporcionais de domínio, complexidade, idioma, tipo de tarefa e faixa de 128 tokens. A seed 3407 fixa a ordem dentro dos estratos. Cada seleção é um prefixo da mesma lista de IDs do split de treino. O E1 usa exatamente 1.000 exemplos de 983 famílias, com 503 em inglês, 497 em português e 118 trajetórias nativas de ferramenta. A seleção e os hashes ficam em `prepared/subsets.json` e `prepared/audit.json`.

| Experimento | Exemplos por época | Passos de otimização | Tokens totais | Tokens supervisionados |
| --- | ---: | ---: | ---: | ---: |
| E0 · Qwen3.5-4B pós-treinado original | 0 | 0 | 0 | 0 |
| E1 | 1.000 | 250 | 260.616 | 84.022 |
| E2 | 5.000 | 1.250 | 1.303.234 | 417.602 |
| E3 | 10.000 | 2.500 | 2.601.877 | 835.095 |
| E4 | 41.678 | 10.420 | 10.835.158 | 3.479.419 |

A primeira rodada cobre uma época, com batch 1, acumulação de até quatro exemplos, LoRA textual r=8 e α=16, contexto de 1.024, BF16, gradient checkpointing Unsloth, AdamW do PyTorch, LR de 1e-4, warmup de 5% e decaimento cosseno. A média da loss pondera os tokens supervisionados do passo. O último passo usa os exemplos restantes. Há checkpoints automáticos a cada 25 passos e avaliação da loss a cada 50 em 128 exemplos estratificados de validação. O orçamento de uma época mantém a exposição por exemplo. O número de atualizações e a supervisão total crescem com o tamanho do conjunto. Early stopping fica desativado no E1 para preservar o orçamento predefinido.

### Avaliação

O processo compara E0 e E1 nas mesmas questões e parâmetros de geração. Usa ElectroBench textual e ElectroBench-Agent nas partições públicas de desenvolvimento e regressão, e ElectroBench-Vision com o encoder nativo. A comparação visual exige os mesmos pesos da torre visual e identifica casos perdidos. A avaliação de ferramentas segue o template oficial e pontua seleção, ordem, argumentos e resposta final.

O desenvolvimento estrutural usa 32 circuitos de famílias distintas do split de validação do Forge. São 16 casos de tensão nodal pontuados contra o ngspice e 16 de diagnóstico com componente e modo de falha. Cada categoria inclui oito casos em português e oito em inglês. A pontuação de diagnóstico exige o identificador e o modo no formato solicitado. Os relatórios contam erros técnicos entre casos pontuáveis e mantêm questões de rubrica aberta pendentes de revisão humana. O conjunto final privado permanece reservado. Ganho de especialização requer resultados de avaliação e revisão técnica.

## Teste de desempenho e retomada

Dois testes com AdamW 8-bit divergiram numericamente já nas execuções contínuas com a mesma seed. A configuração que passou manteve Qwen e LoRA em BF16 e o checkpointing Unsloth. Usou AdamW do PyTorch, algoritmos CUDA determinísticos, compilação Unsloth desativada e recomputação sem salto automático de camadas. A execução retomada no passo 2 reproduziu exatamente o terceiro passo contínuo, incluindo adaptador atualizado, otimizador, scheduler, RNGs, sequência e loss por passo.

| Medição na RTX 4070 | Valor |
| --- | ---: |
| Pico global de VRAM | 10.887 MiB |
| Pico alocado / reservado pelo PyTorch | 8,32 / 8,45 GiB |
| Temperatura máxima | 51 °C |
| RAM disponível mínima | 18,07 GiB |
| Throughput após o primeiro passo | 801,1 tokens/s |
| Throughput supervisionado após o primeiro passo | 281,9 tokens/s |
| Tempo mediano por passo após o primeiro passo | 1,958 s |
| Primeiro passo da execução de referência | 3,256 s |

| Experimento | Projeção pelos tokens | Projeção pelos passos |
| --- | ---: | ---: |
| E1 | 5 min 25 s | 8 min 09 s |
| E2 | 27 min 07 s | 40 min 47 s |
| E3 | 54 min 08 s | 1 h 21 min 35 s |
| E4 | 3 h 45 min 25 s | 5 h 40 min 01 s |

As projeções usam os dois passos quentes do teste, que incluíram sequências mais longas do E1, e o orçamento real de cada seleção. São duas extrapolações do trabalho de otimização, sem incluir carregamento, checkpoints ou avaliações. O E1 foi iniciado como processo independente após a aprovação do teste. E2–E4 ficam retidos até a avaliação do E1.

## Operação local

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m electronics_ai.phase4 prepare ../electronics-ai-claude/runs/forge-v2.1/release-full-52135
.venv/bin/python -m electronics_ai.phase4 probe
.venv/bin/python -m electronics_ai.phase4 start
.venv/bin/python -m electronics_ai.phase4 status
.venv/bin/python -m electronics_ai.phase4 resume
```

Use `probe --retry` para preservar os resultados de um teste anterior e repetir o teste com os inputs já auditados. O comando `start` requer a aprovação do teste de três passos para o mesmo código de treino, TOML e auditoria. Use `status` para obter PID, etapa e cursor do último checkpoint. `resume` recupera o estado da última atualização gravada, com os pesos LoRA, otimizador, scheduler, RNGs e histórico, ou continua a avaliação após um treino concluído. Um `SIGTERM` enviado ao PID durante o treino solicita parada no próximo limite de atualização. Uma interrupção abrupta preserva o último checkpoint integral. Execute os comandos no workspace do VORTEX.

| Artefato local | Caminho sob `runs/phase4-forge-v21/` |
| --- | --- |
| Auditoria e seleção | `prepared/audit.json`, `prepared/subsets.json` |
| Prova de exatidão, telemetria e projeções | `probe-result.json`, `probe-reference/`, `probe-resume/` |
| PID, progresso e log do E1 | `E1/status.json`, `E1/progress.json`, `E1/process.log` |
| Checkpoint, adaptador e proveniência | `E1/state.pt`, `E1/adapter/`, `E1/result.json` |
| Avaliação automatizada e relatório consolidado | `E0/`, `E1/bench/`, `E1/comparison/`, `E1/report.json` |

Os artefatos da execução e os pesos permanecem em `runs/`. O código e a configuração do protocolo no PR são reprodutíveis com a mesma release e dependências.

O diagnóstico das regressões do E1 e a comparação das configurações com taxas menores estão no relatório da [Fase 4.1](FASE41_CALIBRACAO.md). O início do E2 depende de aprovação explícita.
