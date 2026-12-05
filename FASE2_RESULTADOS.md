# Electronics AI · Resultados da Fase 2

Executada em 5 de dezembro de 2026 no Ubuntu 22.04 WSL2, com a RTX 4070 e a `.venv` da Fase 1. As avaliações de modelos foram locais. Os únicos passos de treino foram ensaios textuais sintéticos de capacidade e verificação da infraestrutura.

## ElectroBench textual

O piloto congelado tem 100 questões, 10 domínios e dois idiomas. Foram reservadas 20 questões para desenvolvimento e 80 para avaliação final. O validador verificou o schema e a integridade dos arquivos. A busca lexical de duplicatas não sinalizou sobreposição com os quatro exemplos de treino da Fase 1 ou entre os splits. O manifesto tem SHA-256 `a7fdeff0139fa49b81e17119348a186200ef817fc28cda52d544de9dd0c66cd4`.

| Modelo | Acertos objetivos | Questões de avaliação executadas | Casos de dados insuficientes | Mediana por resposta | Pico global GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B-Base, BF16 | 39/77 (50,6%) | 80/80 | 9/10 | 166 ms | 10,60 GiB |
| Qwen3.5-4B pós-treinado, BF16 | 44/77 (57,1%) | 80/80 | 10/10 | 107 ms | 10,53 GiB |

As revisões fixadas foram `1001bb4d826a52d1f399e183466143f4da7b741b` (Base) e `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (pós-treinado). Cada modelo rodou em modo texto, sem assistência, com geração gulosa e orçamento de 32 tokens para itens objetivos e 64 para rubricas. A velocidade média agregada de geração foi 26,93 tokens/s no Base e 19,86 tokens/s no pós-treinado. A telemetria global inclui outros processos do sistema.

| Domínio | Base | Pós-treinado |
| --- | ---: | ---: |
| Fundamentos | 4/8 | 3/8 |
| Analógica | 3/8 | 3/8 |
| Digital | 5/8 | 6/8 |
| Potência | 3/8 | 2/8 |
| Componentes e datasheets | 3/8 | 4/8 |
| Esquemáticos e circuitos | 5/8 | 4/8 |
| PCB | 4/7 | 5/7 |
| Embarcados | 4/8 | 4/8 |
| Diagnóstico | 3/7 | 6/7 |
| Fabricação, EMI e EMC | 5/7 | 7/7 |

| Dificuldade | Base | Pós-treinado |
| --- | ---: | ---: |
| Fundamental | 4/6 | 3/6 |
| Intermediária | 14/30 | 16/30 |
| Avançada | 7/25 | 10/25 |
| Profissional | 14/16 | 15/16 |

Os dois modelos responderam a todas as questões. Três questões abertas, em PCB, diagnóstico e fabricação/EMC, aguardam revisão humana por rubrica. Seus resultados e a taxa de afirmações sem suporte permanecem pendentes. A pontuação objetiva exige o formato definido, incluindo unidade quando solicitada. Houve 10 erros de unidade no Base e 18 no pós-treinado, incluindo unidades omitidas. Houve 17 ocorrências do teto de geração no Base e uma no pós-treinado. Os JSON detalham erros numéricos por dimensão, formato, incompletude e indicadores críticos.

O PCBGo V1 4B Q4_K_M acertou 5/7 no subconjunto de PCB, com uma rubrica pendente e mediana de 1,22 s na CPU. O Base BF16 acertou 4/7 e o pós-treinado BF16, 5/7 nesses sete itens. A execução do PCBGo usou llama.cpp b12977, revisão `afadbb2c61bb3ec42cf5b823b81b7e89db846b1d` e perguntas sem assistência. A comparação é exploratória por causa da diferença de precisão e runtime. Um fluxo de PCB assistido exige as ferramentas e o protocolo próprios do modelo. [Ficha do PCBGo V1](https://huggingface.co/abdelhayali91/pcbgo-v1)

O Qwen pós-treinado é a referência inicial recomendada para uso interativo e candidato ao primeiro ajuste textual pequeno. Neste piloto obteve cinco acertos adicionais e truncou menos respostas. Preserve o Base como controle e compare ambos sob a mesma adaptação antes de escolher definitivamente o ponto de partida de treino.

## Capacidade de contexto em LoRA BF16

Um passo independente de LoRA por configuração, com acumulação de quatro microbatches e sequência sintética de tamanho verificado após o template e a tokenização. O teste de 1.024 tokens foi executado depois de observar margem acima de 768 MiB no teste de 512 tokens.

| Tokens reais | Resultado | VRAM global | PyTorch alocada | PyTorch reservada | Temperatura máxima |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Aprovado | 10,86 GiB | 8,04 GiB | 8,12 GiB | 41 °C |
| 256 | Aprovado | 10,86 GiB | 8,09 GiB | 8,17 GiB | 50 °C |
| 512 | Aprovado | 10,80 GiB | 8,05 GiB | 8,13 GiB | 56 °C |
| 1.024 | Aprovado | 10,91 GiB | 8,15 GiB | 8,32 GiB | 58 °C |

O maior comprimento validado foi 1.024 tokens para esta configuração e carga. A ocupação do Windows altera a margem de VRAM disponível no WSL.

## Visão nativa e preservação no LoRA textual

Os snapshots completos têm 297 tensores catalogados na torre visual, incluindo encoder e projetor, com 333.514.240 parâmetros carregados na torre visual. As execuções de treino com `text_only=true` carregam somente a linguagem. Na rota multimodal, o processador produziu 140 tokens de imagem em cada fixture, e os hooks confirmaram execução da torre visual. Os controles sem imagem registraram zero tokens e zero chamadas ao encoder.

| Modelo | Esquemáticos | PCB | Componentes | Gráficos | Total | Mediana por imagem | Pico global GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen pós-treinado, tudo na GPU | 2/2 | 2/2 | 1/2 | 2/2 | 7/8 | 0,39 s | 10,97 GiB |
| Qwen Base, torre visual na CPU | 2/2 | 0/2 | 1/2 | 0/2 | 3/8 | 1,16 s | 10,39 GiB |
| Qwen Base + LoRA textual, torre visual na CPU | 2/2 | 0/2 | 1/2 | 0/2 | 3/8 | 1,41 s | 10,39 GiB |

No pós-treinado, o PyTorch alocou até 8,58 GiB. O único erro visual do pós-treinado foi confundir a representação sintética de TO-220 com DIP. O posicionamento CPU/GPU distinto limita a comparação direta de latência entre Base e pós-treinado.

Após aplicar os 256 tensores LoRA da Fase 1, os pesos do encoder e do projetor do Base mantiveram o SHA-256 `c21baef47bdd85da431c42dcb0dde34a55e7419de88edeb38e53cbb067f625d9`. Os três casos que o Base acertava permaneceram corretos. Isso confirma a retenção nessa suíte e nesse adaptador de um passo. O teste compara casos individualmente, para detectar uma perda mesmo quando o total fica igual. As primeiras tentativas de dividir o modelo entre CPU e GPU expuseram falhas de colocação de tensores no Transformers/Accelerate. A execução final usou colocação explícita, validada com e sem adaptador. As imagens são originais e sintéticas. O conjunto visual tem SHA-256 de manifesto `5878c0ab1bb206bcd0e5d9bd20963edd323443f4b9045305fbe1f00f9281e9f0`.

## Aceitação GGUF multimodal

O teste de aceitação foi validado de ponta a ponta com a conversão publicada por ggml-org, revisão `8d43d974efc48399cb58957ad49c8b26bf5a109c`, cuja origem registrada é o mesmo checkpoint Qwen pós-treinado usado na linha de base nativa. A execução em llama.cpp b12977, CPU, usou pesos de linguagem Q8_0 com `mmproj` BF16. Acertou os mesmos 7/8 casos, com mediana de 3,24 s por imagem. O relatório registra hashes separados para o modelo e o projetor. Cada futura exportação do projeto deve passar o mesmo teste com seu próprio par de artefatos. [Conversão GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) · [Runtime multimodal](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)

## Validações e reprodução

A suíte tem 21 testes aprovados. O smoke textual final também passou com a proteção contra adaptação do encoder e do projetor ativa, loss de 1,003393 e 256 tensores atualizados e restaurados. A retomada foi exercitada na execução textual final e reutilizou as respostas gravadas. Os comandos de reprodução e o contrato para revisão humana e futuras exportações estão em [ELECTROBENCH.md](ELECTROBENCH.md). O catálogo versionado tem 10 fontes de referência e candidatas, com procedência, direitos e possibilidades de validação. A ingestão para treino é a Fase 3.

As respostas brutas e a telemetria ficam nos diretórios locais `runs/electrobench-{base,post,compare,pcbgo}-final`, `runs/electrobench-context-v1`, `runs/electrobench-vision-{post,base,adapter}-final` e `runs/electrobench-vision-gguf-q8`. Binários, pesos e dados de execução ficam fora do commit.
