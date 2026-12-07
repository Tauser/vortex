# VORTEX · Fase 4.2 · Nova arquitetura e raciocínio

Execução de 6 a 7 de dezembro de 2026, em RTX 4070 12 GB, 32 GB DDR5 (o WSL2 vê 21,5 GiB), Ubuntu 22.04 no WSL2 e SSD. Nenhum treinamento foi iniciado, e E2–E4 continuam bloqueados. Os artefatos das Fases 4 e 4.1 e o Forge v2.1 foram lidos sem modificação: os SHA-256 de 304 arquivos originais e das 6 peças da release `forge-v2.1/release-full-52135` foram conferidos antes e depois da fase, sem diferenças. A pesquisa de documentação está em [FASE42_PESQUISA_QWEN4.md](FASE42_PESQUISA_QWEN4.md).

## Resumo

| Pergunta | Resposta curta |
| --- | --- |
| O Qwen4-35B-A3B roda neste hardware? | Sim. UD-IQ4_XS com Engram lido do SSD sob demanda e 22 camadas de experts no CPU: 35–45 tok/s, ~11,4 GB de VRAM, contexto de até 262.144 tokens verificado |
| É uma base muito melhor que o Qwen3.5-4B? | Não de forma uniforme. É muito mais rápido com raciocínio, melhor em agentes, visão, contexto e uso de ferramentas, mas o Qwen3.5-4B com thinking acerta mais o formato e empata ou supera no cálculo curto |
| O thinking ajuda o Qwen3.5-4B? | Muito em cálculo curto (text-development 11/20 → 18/20), ao custo de 25–100 s por questão. No estrutural, esgota o orçamento e não ajuda |
| O Qwen4 pode ser especializado aqui? | Não localmente. LoRA BF16 exige carregar ~111 GB de pesos; QLoRA 4-bit em MoE não é suportado; o transformers local não tem `qwen4_moe` |
| Qwen4 como professor? | Viável com validação independente: 27/40 soluções aceitas pelo ngspice, ~85 por hora; todas as rejeições foram detectadas pelo validador |
| Recomendação | **Híbrida**: Qwen4 + ferramentas determinísticas como runtime; Qwen3.5-4B continua como base treinável; Qwen4 como professor com validação obrigatória |

## Protocolo

- **Modelos.** Qwen3.5-4B original (`Qwen/Qwen3.5-4B@851bf6e`, “E0”), E1.1-B (mesmo checkpoint com o adaptador `runs/phase41/E1.1-B/adapter`) e Qwen4-35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF@85a5118`, UD-IQ4_XS, base `Qwen/Qwen4-35B-A3B@849378c`). Os 4B rodam em BF16 com Transformers/Unsloth; o Qwen4 roda no `llama-server` b13041 compilado localmente.
- **Template oficial.** O prompt é gerado pelo template de cada modelo (`apply_chat_template` ou `/apply-template`) e conferido token a token. No Qwen4, o modo sem thinking usa `enable_thinking=false`; o modo thinking usa o padrão do servidor com `reasoning_effort="high"`.
- **Orçamento.** Thinking até 4.096 tokens, encerrado naturalmente em `</think>`. Se o limite é atingido, é inserida a frase oficial de encerramento forçado do Qwen e a resposta é gerada em separado com até 256 tokens. Contamos tokens de raciocínio, de resposta, encerramentos forçados e respostas no limite.
- **Amostragem.** Thinking segue os cards: T 1,0, top-p 0,95, top-k 20, min-p 0, presence 1,5 (Qwen3.5) ou 0 (Qwen4), com seed por caso derivada de SHA-256. Sem thinking, decodificação gulosa, para manter a comparabilidade com a Fase 4.1.
- **Correção técnica × contrato.** O status estrito é o da rubrica congelada. Em paralelo, o veredito técnico (`electronics_ai/phase42/technical.py`) aceita a resposta certa fora do formato: unidade omitida em escala SI, valor final dentro de texto explicativo, letra única de múltipla escolha, componente e modo de falha únicos. As respostas de thinking-off da Fase 4.1 foram re-pontuadas somente com o veredito técnico, sem regravar nada.
- **Conjuntos.** `text-development` (20) e `agent-development` (10) são os splits de desenvolvimento do ElectroBench; `structural-independent` (25) é o estrutural independente da Fase 4.1; `vision` (8) é a regressão visual. Os conjuntos novos `dev-v2-text` (32) e `dev-v2-agent` (10) estão em `benchmarks/electrobench/dev-v2/`, gerados com referência calculada em Python, gabaritos de múltipla escolha balanceados e similaridade máxima de bigramas de 0,62 contra os benchmarks existentes. **Os benchmarks privados não foram usados.**
- **Referência determinística.** `electronics_ai/phase42/assisted.py` resolve o estrutural com parser de netlist + ngspice (análise nodal) e enumeração exaustiva de falhas únicas (diagnóstico). O mesmo módulo expõe `spice_dc` e `calculate` como ferramentas para a variante assistida dos modelos.

## Etapa 1 · Thinking no Qwen3.5-4B

| Modelo | Modo | text-development | structural-independent | agent-development | dev-v2-text | dev-v2-agent |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | off (Fase 4.1) | 11/20 (12) | 2/25 (2) | 9/10 (10) | 9/32 (9) | 9/10 (10) |
| E0 | think | 18/20 (20) | 4/25 (5) | 9/10 (10) | 27/32 (28) | 9/10 (10) |
| E1.1-B | off (Fase 4.1) | 12/20 (13) | 1/25 (2) | 8/10 (10) | 7/32 (9) | 8/10 (9) |
| E1.1-B | think | 18/20 (20) | 0/25 (4) | 6/10 (7) | 27/32 (30) | 9/10 (9) |

Células: acertos na rubrica congelada / n, com o veredito técnico entre parênteses. As colunas dev-v2 do modo off foram geradas nesta fase com o mesmo protocolo guloso.

| Modelo · modo | Suíte | Tokens de thinking (mediana / p90) | Encerramentos forçados | Latência mediana |
| --- | --- | ---: | ---: | ---: |
| E0 · think | text-development | 855 / 4.087 | 1/20 | 20,7 s |
| E0 · think | structural-independent | 4.096 / 4.096 | 25/25 | 104,6 s |
| E0 · think | dev-v2-text | 3.469 / 4.096 | 13/32 | 83,4 s |
| E0 · think | dev-v2-agent | 233 / 372 | 0 | 7,0 s |
| E1.1-B · think | text-development | 1.061 / 3.805 | 1/20 | 25,9 s |
| E1.1-B · think | structural-independent | 4.096 / 4.096 | 25/25 | 100,5 s |
| E1.1-B · think | dev-v2-text | 2.863 / 4.096 | 9/32 | 73,7 s |
| E1.1-B · think | dev-v2-agent | 204 / 408 | 3 | 10,1 s |
| E0/E1.1-B · off | todas | 0 | — | 0,1–1,7 s |

Leitura:

- O thinking corrige quase todos os erros técnicos de cálculo curto: o E0 passa de 12 para 20 acertos técnicos em text-development e de 9 para 28 em dev-v2-text (E1.1-B: 9 → 30). A decodificação é de 35–41 tok/s; o custo é a latência, 20 a 100 vezes maior.
- No estrutural, o raciocínio não converge em 4.096 tokens (25/25 encerramentos forçados nos dois 4B) e o encerramento forçado produz chutes: E0 4/25, E1.1-B 0/25. Sistemas nodais de 3–5 incógnitas não cabem no raciocínio livre do 4B.
- Em agentes, o thinking não muda o E0 (9/10 nos dois conjuntos) e piora o E1.1-B em agent-development (8/10 → 6/10), que às vezes calcula sozinho em vez de chamar a ferramenta.
- Com thinking, o E1.1-B fica igual ao E0 em text-development (18/20) e dev-v2-text (27/32): o adaptador não melhora nem destrói o raciocínio, coerente com a decisão da Fase 4.1 de não aprovar E2.

## Etapa 2 · Documentação

Resumida em [FASE42_PESQUISA_QWEN4.md](FASE42_PESQUISA_QWEN4.md): arquitetura MoE com Engram, quantizações GGUF, flags de offloading do llama.cpp, thinking, tool calling, visão e o estado de LoRA/QLoRA. Todas as ferramentas foram validadas antes do uso: micromamba e GGUF com SHA-256 publicados, llama.cpp em tag e commit fixos.

## Etapa 3 · Ambiente e limites do hardware

O ambiente fica fora do repositório, em `~/vortex-qwen4/` (micromamba isolado, llama.cpp b13041 compilado com CUDA arch 89, modelos com SHA-256 verificados). A `.venv` do VORTEX não foi tocada. Os binários oficiais exigem glibc 2.38 (o sistema tem 2.35), por isso a compilação local.

**Divisão de experts.** Sem `--fit` (que aborta com `-ngl`/`-ot`), usamos `-ngl 999 --n-cpu-moe N -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`. A varredura a 16k definiu N=22 como melhor decodificação (~34–40 tok/s) dentro de 12 GB; N=16–18 lota a VRAM e fica mais lento.

| Contexto | N CPU-MoE | VRAM após carga | Prompt (tok/s) | Decodificação (tok/s) | TTFT a 90% | Agulha |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4.096 | 22 | 10,9 GB | 316–823 | 32–40 | 4,2 s | 3/3 |
| 8.192 | 22 | 11,0 GB | 597–826 | 36–41 | 8,6 s | 3/3 |
| 16.384 | 22 | 11,2 GB | 721–884 | 35–40 | 16,2 s | 3/3 |
| 32.768 | 22 | 11,6 GB | 739–866 | 33–39 | 33,3 s | 3/3 |
| 65.536 | 26 | 10,7 GB | 690–745 | 24–34 | 77 s | 3/3 |
| 131.072 | 26 | 11,9 GB | — | — | — | falhou (`CUDA error: device not ready`) |
| 131.072 | 32 | 9,8 GB | 570–609 | 28–31 | 189 s | 3/3 |
| 262.144 | 36 | 11,3 GB | 303–531 | 15–26 | 442 s | 3/3 |

Medições com cache de prompt desligado, agulha em 25%, 50% e 90% do contexto. Variantes a 16k:

| Perfil | Decodificação | Observação |
| --- | ---: | --- |
| Padrão (N=22, Engram lazy) | 35–40 tok/s | carga a quente 4–6 s |
| MTP (`--spec-type draft-mtp`, 2 rascunhos) | 32–59 tok/s | +55% em respostas curtas; 11,6 GB de VRAM |
| `--moe-cache-mib 1536` (N=26) | 31–56 tok/s | ganho instável |
| Engram residente (`--lazy-mode off`) | 31–38 tok/s | lê 18 GB do disco na carga (20 s) sem ganho |

**Memória e estabilidade.** Pico global de VRAM 11,0–11,9 GB; RSS do processo ~20 GB, quase tudo páginas de arquivo mapeadas (RssAnon 0,2–2 GB), com ~19,5 GB de RAM ainda disponíveis para o sistema. Temperatura máxima da GPU de 59 °C. A única instabilidade foi o 128k com N=26, resolvida com mais experts no CPU. Nenhum reinício do WSL foi necessário.

**Incompatibilidade encontrada e corrigida.** O `llama-server` omite tokens de controle do texto de `/completion` sem `--special`. No Qwen4, `<tool_call>` e `</think>` são tokens de controle: a primeira passada do Qwen4 marcou chamadas válidas como erro de parse (agent-development 1/10) e nunca encerrou o thinking naturalmente. O backend agora usa `--special` (o backend HF já decodificava com `skip_special_tokens=False`) e remove a peça de fim de geração. As passadas inválidas ficam em `runs/phase42/qwen4-iq4xs/*.no-special/`, fora da matriz. O endpoint de chat usado na visão preserva esses tokens por `preserved_tokens` e não foi afetado.

## Etapa 4 · Comparação

| Modelo | Modo | text-development | structural-independent | agent-development | dev-v2-text | dev-v2-agent | vision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B (E0) | off | 11/20 (12) | 2/25 (2) | 9/10 (10) | 9/32 (9) | 9/10 (10) | 7/8 |
| Qwen3.5-4B (E0) | think | 18/20 (20) | 4/25 (5) | 9/10 (10) | 27/32 (28) | 9/10 (10) | — |
| E1.1-B | off | 12/20 (13) | 1/25 (2) | 8/10 (10) | 7/32 (9) | 8/10 (9) | 8/8 |
| E1.1-B | think | 18/20 (20) | 0/25 (4) | 6/10 (7) | 27/32 (30) | 9/10 (9) | — |
| Qwen4-35B-A3B | off | 13/20 (18) | 2/25 (7) | 9/10 (9) | 14/32 (24) | 10/10 (10) | 8/8 |
| Qwen4-35B-A3B | think | 13/20 (19) | 7/25 (13) | 6/10 (10) | 17/32 (28) | 5/10 (9) | 8/8 |
| Qwen3.5-4B (E0) | off + ferramentas | 17/20 (18) | 10/25 (11) | — | 22/32 (24) | — | — |
| Qwen4-35B-A3B | off + ferramentas | 12/20 (19) | 16/25 (16) | — | 28/32 (31) | — | — |
| Oráculo (parser + ngspice) | determinístico | — | 25/25 | — | — | — | — |

A visão do Qwen3.5 vem da regressão visual da Fase 4.1 (gulosa). No Qwen4, a visão usa o projetor `mmproj-BF16` e recuperou `component-2`, o único erro do E0.

| Modelo · modo | Latência mediana (text-dev / estrutural / dev-v2-text) | Thinking mediano (estrutural) |
| --- | --- | ---: |
| Qwen4 · off | 0,8 s / 6,4 s / 0,9 s | 0 |
| Qwen4 · think | 1,8 s / 95,5 s / 3,1 s | 4.096 (14/25 forçados) |
| E1.1-B · think | 25,9 s / 100,5 s / 73,7 s | 4.096 (25/25 forçados) |
| E0 · think | 20,7 s / 104,6 s / 83,4 s | 4.096 (25/25 forçados) |
| Qwen4 · off + ferramentas | 1,8 s / 7,3 s / 2,1 s | 0 |
| E0 · off + ferramentas | 0,2 s / 11,3 s / 1,4 s | 0 |

Leitura:

- **Contrato de saída.** O Qwen4 erra o formato com frequência: em dev-v2-text, 10 das 18 falhas sem thinking são só de formato (unidade, texto extra, negrito). A rubrica estrita penaliza isso; um ajuste de prompt ou pós-processamento resolveria a maior parte, mas não foi aplicado para não alterar as rubricas.
- **Correção técnica.** Sem thinking, o Qwen4 é muito melhor que o 4B (text-dev 18 × 12; dev-v2-text 24 × 9; estrutural 7 × 2). Com thinking, o 4B alcança o Qwen4 em cálculo curto (dev-v2-text: E0 28, E1.1-B 30, Qwen4 28 técnicos; 27 × 17 estritos) gastando ~25 vezes mais tempo.
- **Thinking do Qwen4.** Com `reasoning_effort=high`, o Qwen4 pensa muito pouco em questões curtas (mediana de 29–58 tokens) e o ganho é modesto. No estrutural, pensa até o limite e melhora de 7 para 13 acertos técnicos. O esforço `xhigh` não foi testado.
- **Agentes.** O Qwen4 sem thinking acerta 10/10 em dev-v2-agent e 9/10 em agent-development; com thinking, o formato final (`Final: <número>`) falha mais (5/10 estrito, 9/10 técnico).
- **Estrutural.** Nenhum modelo resolve análise nodal sozinho de forma confiável. O fator decisivo é a ferramenta: o oráculo faz 25/25, o Qwen4 com `spice_dc` faz 16/25 e o 4B com ferramentas faz 10/25. As falhas assistidas do 4B são, em grande parte, respostas que estouram o limite (11/25).

## Etapa 5 · Viabilidade de especialização

**LoRA/QLoRA do Qwen4 neste hardware: inviável.**

| Requisito | Necessário | Disponível |
| --- | --- | --- |
| Pesos BF16 do backbone (35B × 2 B) | ~70 GB | 12 GB de VRAM + 21,5 GiB de RAM |
| Engram BF16 (20,5B × 2 B) | ~41 GB | — |
| QLoRA 4-bit dos experts | não suportado (experts fundidos em `nn.Parameter`, bitsandbytes #1849) | — |
| `transformers` com `qwen4_moe` | ≥ 5.26.dev | 5.17.0 na `.venv` (não alterada) |
| LoRA sobre GGUF (Unsloth v0.1.929) | lista de arquiteturas cita Qwen3.8-Flash-Next, não Qwen4 | não confirmado |

Mesmo com a receita oficial (LoRA só na atenção, experts e Engram congelados), o carregamento exige o checkpoint completo. Troca de blocos para SSD não é suportada pela Unsloth para o Qwen4, e as únicas medições públicas com troca de blocos usam GPUs de 96 GB. Serviços pagos estão fora do escopo. Conclusão: o Qwen4 só pode ser usado como está, eventualmente com prompts e ferramentas.

**Qwen4 como professor.** Gerador próprio de circuitos resistivos (`electronics_ai/phase42/teacher.py`, seed 4242, espaço disjunto dos benchmarks), 20 problemas nodais e 20 de diagnóstico com falha unicamente identificável. O Qwen4 escreve a solução comentada terminando em `Final answer:`, e a aceitação é decidida pelo ngspice (nodal) e pela enumeração de falhas (diagnóstico). Nada disso é dado de treino.

| Piloto | Aceitas | Nodal | Diagnóstico | Tempo por aceita | Aceitas por hora |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking, resposta de 512 tokens | 8/40 | 0/20 | 8/20 | 430 s | 8 |
| Sem thinking, resposta de 2.048 tokens | 27/40 | 17/20 | 10/20 | 43 s | 85 |

No primeiro piloto, 39 das 40 soluções foram truncadas antes da linha final, por isso ele foi refeito com um orçamento maior. No segundo, das 13 rejeições, 8 estouraram 2.048 tokens, 4 tinham a resposta errada e 1 era um acerto com ponto final. **Todos os erros foram barrados pelo validador**; sem ele, 4 de 31 soluções completas (13%) seriam supervisão errada. O diagnóstico é o ponto fraco: o modelo frequentemente “confirma” um componente errado com contas aproximadas.

## Recomendação: híbrida

1. **Manter o Qwen3.5-4B como base de especialização.** É o único modelo treinável neste hardware, o thinking mostra que o conhecimento existe (text-dev 18/20, dev-v2-text 27/32 com E1.1-B), e o gargalo é formato e eficiência, que é o que a especialização ataca.
2. **Usar o Qwen4-35B-A3B como runtime generalista local**, sem thinking ou com thinking curto, sempre com ferramentas determinísticas (`spice_dc`, `calculate`). Ele é 10–40 vezes mais rápido que o 4B com thinking, chama ferramentas corretamente, tem visão 8/8 e contexto longo verificado. Para respostas curtas, ligar o MTP.
3. **Usar o Qwen4 como professor apenas com validação independente obrigatória** (ngspice, enumeração, cálculo em Python), com orçamento de resposta ≥ 2.048 tokens. Com ~85 soluções aceitas por hora, gerar alguns milhares de exemplos validados é factível em dias. Isso exige aprovação antes de virar dado de treino.
4. **Não migrar a especialização para o Qwen4** enquanto não houver suporte confirmado a LoRA em GGUF ou hardware com ≥ 96 GB.

Próximos passos sugeridos, sem iniciar nada: testar `reasoning_effort=xhigh` e um prompt de contrato de saída no Qwen4; propor um E2 com dados do professor validados, separados dos conjuntos de avaliação.

## Limitações

- Uma execução por configuração, com seed fixa; conjuntos de 8 a 32 casos. Diferenças de 1–3 acertos não são significativas.
- O thinking usa amostragem (os cards) e o modo off é guloso; isso segue a documentação, mas mistura dois efeitos.
- O orçamento de 4.096 tokens de thinking é bem menor que o recomendado (32k no Qwen3.5, até 262k no Qwen4). Ele foi escolhido para caber no tempo da fase; no estrutural, mais orçamento poderia mudar o resultado.
- O Qwen4 roda quantizado (UD-IQ4_XS, KLD 0,053) e o 4B em BF16.
- O veredito técnico é heurístico e pode aceitar respostas corretas por acaso ou rejeitar formatos inesperados. A rubrica estrita continua sendo a referência.
- O conjunto dev-v2 é novo e não foi revisado por especialista humano. Ele foi gerado por código e verificado de forma determinística.
- O código de avaliação mudou durante a fase (`--special`, linha `Final answer:`); cada execução registra os hashes do código que a produziu.

## Reprodução

Código em `electronics_ai/phase42/`; saídas em `runs/phase42/` (fora do Git). Matriz consolidada: `python -m electronics_ai.phase42 report` gera `runs/phase42/matrix.{json,md}`.

```bash
python -m electronics_ai.phase42 hf E0 think text-development structural-independent agent-development dev-v2-text dev-v2-agent
python -m electronics_ai.phase42 llama qwen4-iq4xs off text-development structural-independent agent-development dev-v2-text dev-v2-agent vision
python -m electronics_ai.phase42 assisted llama qwen4-iq4xs off
python -m electronics_ai.phase42 probe qwen4-iq4xs --contexts 4096 8192 16384 32768
python -m electronics_ai.phase42 teacher qwen4-iq4xs off --answer-budget 2048
python -m electronics_ai.phase42 oracle
```
