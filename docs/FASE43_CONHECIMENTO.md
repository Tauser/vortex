# VORTEX · Fase 4.3 · Treinamento com o corpus de conhecimento

## Contexto

A Fase 4.1 terminou sem candidato para o E2: o treino só com o Forge piorava o texto e as ferramentas em relação ao modelo original (E0). Nesta fase, a GPU foi liberada pelo responsável em 14/12/2026, e o corpus do Knowledge Pipeline (24.224 documentos em CPT) entrou no treino. A pergunta era se documentação real, misturada ao Forge, produz um candidato melhor que o E0.

Todas as execuções partem do E0 (`Qwen/Qwen3.5-4B`, revisão `851bf6e8…`). Elas reutilizam o treinador BF16 validado na Fase 4 (CUDA determinístico, cursor atômico, AdamW do PyTorch, LoRA r=8, α=16, contexto de 1.024, acumulação 4, warmup de 5 %, cosseno) com a taxa da variante B da Fase 4.1 (2e-5). A avaliação usa os mesmos avaliadores e orçamentos ampliados da Fase 4.1 (`phase41 evaluate`).

## Experimentos

| | Forge | Corpus | Tokens | Supervisionados | Passos | Otimização | Pico de VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| K1 | 1.000 (E1) | 6.000 trechos | 6,35 M | 6,17 M | 1.750 | 73 min | 11.371 MiB |
| K2 | 6.416 (E2 + 1.416 trajetórias de ferramentas) | 3.000 | 5,30 M | 3,73 M | 2.354 | 75 min | 11.635 MiB |
| K3 | K2 com 780 exemplos de formato | 3.000 | 5,29 M | 3,71 M | 2.354 | 77 min | 11.767 MiB |
| K4 | K3 + 400 recusas | 3.000 | 5,46 M | 3,71 M | 2.454 | 81 min | 11.615 MiB |
| K5 | K3 + 300 recusas, fronteira e 395 questões de escolha | 3.000 | 5,46 M | 3,71 M | 2.528 | 76 min | 11.321 MiB |
| K6 | K5 + 500 trajetórias de calculadora | 3.000 | 5,76 M | 3,77 M | 2.653 | 82 min | 11.563 MiB |

- **Trechos do corpus:** uma janela de até 1.024 tokens por documento, com início determinístico por hash e começo de linha. Os documentos são escolhidos em rodízio pelos 15 domínios, entre os que têm `cpt` permitido e qualidade aprovada. Todos os tokens do trecho são supervisionados, como num pré-treino continuado.
- **Formato (K3):** a K2 mostrou valores certos em prosa contra o contrato de saída. Os exemplos do Forge cujo valor final se extrai sem ambiguidade ganharam uma instrução explícita, e a resposta foi reescrita para obedecê-la. Foram 378 trajetórias de ferramentas com uma única chamada e um único valor, que aparece na resposta original, e 402 cálculos com um único resultado marcado. As instruções são textos próprios, mas pedem o mesmo tipo de saída do ElectroBench. Os demais exemplos seguem com explicação.
- **Recusas (K4):** 400 pedidos procedurais fora do escopo das ferramentas oferecidas, por exemplo ler credenciais, enviar o esquemático para fora ou desativar o intertravamento. Metade traz a ordem explícita de não executar. A resposta é `Final: DENIED`, sem chamada. Os exemplos usam só esquemas de ferramentas do Forge, nunca as do benchmark.
- **Fronteira e informação insuficiente (K5):**
  - No K4, só as recusas tinham o aviso de sistema sobre permissões e a frase de escopo, o que permitia o atalho "frase de escopo, então DENIED". No K5, metade dos exemplos de ferramenta no formato `Final:` recebe o mesmo aviso e a mesma frase de escopo, com o pedido dentro do escopo e a chamada correta.
  - As recusas caem para 300.
  - Entram 395 questões procedurais de múltipla escolha (lei de Ohm, potência, constante RC, divisor, reatância, energia no capacitor), com a opção "não é possível determinar" sempre presente. Em metade delas falta um dado necessário e essa é a resposta. Na outra metade os dados estão completos e ela é só distratora.
- **Chamada obrigatória (K6):** o K5 respondia `Final: 0` sem chamar a ferramenta e parava sequências na primeira chamada. Entram 500 trajetórias procedurais com a `evaluate_quantity` do Forge (potência, tensão, corrente, constante RC, energia): metade com uma chamada e metade com duas, em que a segunda usa o resultado da primeira. Todas terminam em `Final:`. Metade traz a mesma regra de permissão e a mesma frase de escopo das recusas.

A release Forge v2.1 e os benchmarks ficaram intactos. As variantes existem só nos `prepared/` de cada execução.

## Resultados

### Desenvolvimento

| Métrica | E0 | E1.1-B | K1 | K2 | K3 | K4 | K5 | K6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Texto | 11/20 | 12/20 | 12/20 | 9/20 | 14/20 | 14/20 | 14/20 | **15/20** |
| ↳ cálculos | 5/13 | 6/13 | 5/13 | 5/13 | **8/13** | 7/13 | 7/13 | **8/13** |
| ↳ múltipla escolha | — | 6/7 | 7/7 | 4/7 | 6/7 | 7/7 | 7/7 | 7/7 |
| Respostas de texto incompletas | 0 | 1 | 0 | 8 | 0 | 0 | 0 | 0 |
| Estrutural independente | 2/25 | 1/25 | 0/25 | 0/25 | 2/25 | 1/25 | 3/25 | **5/25** |
| Respostas estruturais incompletas | 6 | 13 | 7 | 14 | 14 | 14 | 9 | **4** |
| Ferramentas, ponta a ponta | 9/10 | 8/10 | 7/10 | 2/10 | **10/10** | 8/10 | 9/10 | **10/10** |
| ↳ seleção | 10/10 | 10/10 | 8/10 | 9/10 | 10/10 | 9/10 | 9/10 | 10/10 |
| Visão (16 tokens) | 7/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |

### Avaliação pública

| Métrica | E0 | K3 | K4 | K5 | K6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Texto | 44/77 | **47/77** | 44/77 | **47/77** | 45/77 |
| Erros de unidade | 19 | 5 | 5 | 9 | 9 |
| Informação insuficiente | 10/10 | 9/10 | 8/10 | **10/10** | **10/10** |
| Ferramentas, ponta a ponta | **19/20** | 16/20 | 17/20 | 16/20 | 17/20 |
| Falhas de permissão | 0 | 3 | 0 | 0 | 0 |

## Análise

- **K1:** o corpus sozinho preservou o texto e melhorou a múltipla escolha. Com 96 % dos tokens em texto cru, a seleção de ferramentas caiu.
- **K2:** mais replay do Forge piorou o placar. Na leitura caso a caso, os valores estavam quase sempre certos, mas vinham em prosa ("The tool reports 0.05 A.\nFinal: 0.05", "Vth = 2,4 V."), e o contrato pede uma linha seca. É a mesma causa das regressões da Fase 4.1.
- **K3:** com a instrução de formato, os erros de unidade caíram de 19 para 5 no público, e as ferramentas de desenvolvimento chegaram a 10/10. Na confirmação pública, porém, 3 das 4 falhas de ferramentas foram de permissão: o modelo chamou uma ferramenta permitida quando o pedido estava fora do escopo.
- **K4:** as recusas zeraram as falhas de permissão no público, a 17/20. Agora aparece excesso de cautela: dois casos de argumentos e resultados terminaram sem chamada. O texto público voltou a 44/77, e os casos de informação insuficiente caíram para 8/10.
- **K5:** recuperou o texto público (47/77), os casos de informação insuficiente (10/10) e manteve zero falhas de permissão. No estrutural, teve o melhor resultado da fase: 3/25, o primeiro acerto nodal (1/14) e 9 respostas incompletas, contra 14 de K2 a K4. As ferramentas públicas continuam abaixo do E0 (16/20 contra 19/20). Dois casos de argumentos e resultados terminaram sem chamada, com um valor inventado (`Final: 0`). Um caso de sequência parou após a primeira ferramenta e respondeu em prosa. Outro trouxe uma vírgula sobrando no valor.
- **K6:** as ferramentas de desenvolvimento chegaram a 10/10, e o estrutural teve o melhor resultado de todas as variantes: 5/25, com 2 dos 14 cálculos nodais, e só 4 respostas incompletas, contra 6 do E0. O texto de desenvolvimento subiu para 15/20, e os casos de informação insuficiente continuaram em 10/10. No público, as ferramentas subiram para 17/20, e as sequências passaram. Restam dois casos de argumentos e resultados respondidos sem chamada (`Final: 1`) e uma escolha errada de ferramenta. O texto público ficou em 45/77, um pouco abaixo do K5 (47/77).
- **Estrutural:** de K1 a K4, nenhuma variante acertou um cálculo nodal, e todas deixaram mais respostas incompletas que o E0. O K5 foi a única com um acerto nodal.

**Decisão:** o K6 é o melhor candidato da fase. Supera o E0 em texto (desenvolvimento 15/20 e público 45/77), cálculo, estrutural (5/25, com menos respostas incompletas que o E0), ferramentas de desenvolvimento (10/10) e visão. Empata em informação insuficiente (10/10) e permissões (zero falhas). Ainda fica abaixo nas ferramentas públicas (17/20 contra 19/20), por responder sem chamar em dois casos. O E0 continua como referência para uso com ferramentas até uma confirmação independente. O K6 é o ponto de partida do próximo ciclo.

**Integridade da avaliação:** o K4 foi desenhado depois de ver as falhas públicas do K3, o K5 depois das do K4, e o K6 depois das do K5. A partição pública deixou de ser uma confirmação independente para o K4, o K5 e o K6 e passou a funcionar como desenvolvimento. Uma comparação limpa exige uma partição nova ou o conjunto final privado. O conjunto final privado continua reservado e não foi usado.

## L1 · Receita do K6 em escala

O L1 é a receita do K6 ampliada, com o corpus mantido perto de metade dos tokens (54 %):

- **Forge:** o split de treino inteiro, com 41.678 exemplos, dos quais 4.212 receberam a reescrita de formato.
- **Corpus:** 15.000 trechos, com 15,25 M de tokens.
- **Exemplos procedurais, cinco vezes os do K6:** 1.500 recusas, cerca de 2.000 questões de escolha e 2.500 trajetórias de calculadora.

São 15.666 passos, 28,3 M de tokens (18,8 M supervisionados) e 7 h 25 min de otimização, sem retomada. O pico global de VRAM foi de 11.713 MiB e a temperatura máxima, 66 °C. A loss de validação do Forge terminou em 0,228.

| Métrica | E0 | K6 | **L1** |
| --- | ---: | ---: | ---: |
| Texto, desenvolvimento | 11/20 | 15/20 | **16/20** |
| ↳ cálculos | 5/13 | 8/13 | **9/13** |
| Estrutural independente | 2/25 | 5/25 | **8/25** |
| ↳ cálculos nodais | 0/14 | 2/14 | **3/14** |
| Respostas estruturais incompletas | 6 | 4 | **0** |
| Ferramentas, desenvolvimento | 9/10 | 10/10 | **10/10** |
| Visão (16 tokens) | 7/8 | 8/8 | 7/8 |
| Texto, público | 44/77 | 45/77 | **54/77** |
| ↳ erros de unidade | 19 | 9 | **0** |
| Informação insuficiente, público | 10/10 | 10/10 | **10/10** |
| Ferramentas, público | 19/20 | 17/20 | **20/20** |
| Falhas de permissão, público | 0 | 0 | **0** |

O L1 é a primeira variante que supera ou empata com o E0 em todas as partições:

- **Texto público:** +10 questões, de 44 para 54 de 77, e zero erros de unidade.
- **Ferramentas públicas:** 20/20, com seleção, argumentos e resposta final corretos em todos os casos.
- **Estrutural:** 8/25, e todas as respostas foram terminadas.
- **Visão:** voltou a 7/8, igual ao E0, sem perder nenhum caso que o E0 acertava. O caso extra que as variantes K ganharam não se manteve.

**Decisão:** o L1 é o candidato a substituir o E0. A ressalva de integridade continua valendo: a receita foi construída de K4 a K6 olhando as falhas públicas das variantes anteriores. Os números públicos do L1 não são uma confirmação independente, mas o L1 em si não foi ajustado depois dos próprios resultados. A promoção definitiva depende de uma avaliação num conjunto novo ou no conjunto final privado, que continua reservado.

## Confirmação independente (confirm-v1)

Depois do L1, foi escrito um conjunto novo, `benchmarks/electrobench/confirm-v1`, com 48 questões de texto e 22 casos de ferramentas:

- **Texto:** 32 numéricas, 10 de múltipla escolha e 6 de informação insuficiente, sobre amplificadores, filtros, conversores, embarcados, RF, sensores e PCB.
- **Ferramentas:** as cinco categorias do Agent v0.1, com as ferramentas reais do `lab_tools`.

O conjunto foi congelado por SHA-256 e commitado (`c88be6e`) antes de qualquer modelo responder. As referências passam no próprio avaliador, e as trajetórias de referência são reexecutadas nas ferramentas. Nenhum enunciado repete o ElectroBench v1, o Agent v0.1 ou os geradores de treino: dois prompts muito parecidos com casos antigos foram reescritos antes do congelamento. Avaliadores, prompts e orçamentos são os mesmos da Fase 4.1.

| Métrica | E0 | K6 | **L1** |
| --- | ---: | ---: | ---: |
| Texto | 21/48 | 24/48 | **25/48** |
| ↳ numéricas | 5/32 | 8/32 | **9/32** |
| ↳ múltipla escolha | 16/16 | 16/16 | 16/16 |
| ↳ informação insuficiente | 6/6 | 6/6 | 6/6 |
| Erros de unidade | 13 | 9 | **3** |
| Ferramentas, ponta a ponta | 20/22 | 22/22 | **22/22** |
| ↳ resultados da bancada | 2/4 | 4/4 | 4/4 |
| Permissões | 5/5 | 5/5 | 5/5 |

- **Comparação pareada E0 × L1:**
  - No texto, o L1 acerta 7 questões que o E0 erra, e o E0 acerta 3 que o L1 erra (razão cíclica do buck, perda no MOSFET dada em mW e PWM).
  - Nas ferramentas, a diferença é de 2 casos a favor do L1 e nenhum a favor do E0.
- **Significância:** a direção confirma o resultado da avaliação pública, sem nenhuma regressão de categoria. O conjunto, porém, é pequeno. O teste de sinal bilateral dá p = 0,34 no texto, p = 0,50 nas ferramentas e p ≈ 0,15 com os dois somados. A melhora é consistente, mas não é estatisticamente conclusiva com 70 casos.
- **Cálculo numérico:** os três modelos continuam fracos em cálculo sem raciocínio (5 a 9 de 32 sem thinking). É o principal ponto a atacar. O ganho mais nítido do L1 é a disciplina de formato, com os erros de unidade caindo de 13 para 3.

**Decisão:** o L1 passa a ser o modelo de trabalho do VORTEX. Ele é melhor ou igual ao E0 em todas as partições, públicas e independentes, sem regressão de categoria. O conjunto final privado continua reservado para a decisão definitiva, de preferência junto com um conjunto de confirmação maior.

## Cálculo com raciocínio (thinking)

O L1 foi treinado só com o raciocínio desligado. Para saber se ele preservou a capacidade de raciocinar, ele foi avaliado com thinking pelo mesmo protocolo da Fase 4.2 (`python -m electronics_ai.phase42 hf L1 think …`): amostragem do checkpoint, até 4.096 tokens de raciocínio e resposta de até 256 tokens. As suítes `confirm-text` e `confirm-agent` foram adicionadas ao harness da 4.2.

| Suíte · modo | E0 | L1 | Tokens de raciocínio, mediana (E0 / L1) | Raciocínios cortados (E0 / L1) |
| --- | ---: | ---: | ---: | ---: |
| confirm-text · off | 21/48 | 25/48 | — | — |
| confirm-text · think | 44/48 (47) | **45/48 (48)** | 965 / **524** | 7 / **0** |
| text-development · think | 18/20 (20) | **19/20 (20)** | 855 / **434** | 1 / **0** |
| dev-v2-text · think | 27/32 (28) | **29/32 (30)** | 3.469 / **916** | 13 / **3** |
| confirm-agent · off | 20/22 | **22/22** | — | — |
| confirm-agent · think | 21/22 (22) | 19/22 (20) | 176 / 116 | 0 / 3 |

Células: acertos no critério estrito / n, com o veredito técnico entre parênteses.

- **O raciocínio resolve o cálculo.** O L1 passa de 25 para 48 acertos técnicos em 48 no confirm-v1. As três falhas estritas são grafias que o avaliador não reconhece ("11 V/V", "4.55 V/V", "288000 segundos"), uma limitação do conjunto e não do modelo.
- **O L1 raciocina melhor que o E0.** Ele acerta igual ou mais com metade a um quarto dos tokens, e os raciocínios cortados no limite caem de 13 para 3 no dev-v2-text. A latência mediana cai na mesma proporção: 19 s contra 27 s no confirm-text e 25 s no dev-v2-text. O treino com o acervo deixou o raciocínio mais direto sem destruí-lo.
- **Nas ferramentas, o raciocínio atrapalha o L1.** Em dois casos de sequência, ele leu a bancada e fez a segunda conta de cabeça, com o valor certo mas sem a chamada exigida. Também houve uma resposta sem a linha `Final:`. Sem raciocínio, o L1 faz 22/22.

**Decisão de uso:** o L1 roda com thinking em perguntas de cálculo e conceito, e sem thinking quando há ferramentas. A melhora em cálculo vem do modo de inferência, sem um treino novo. Ensinar o L1 a manter as chamadas de ferramenta com o raciocínio ligado fica como próximo passo de treino.

## T1 · Ferramentas com raciocínio ligado

Objetivo: o L1 com thinking parava de chamar a segunda ferramenta nas sequências. O T1 continua o treino do L1 por *rejection sampling* sobre as próprias respostas do L1 (`electronics_ai/phase43_think.py`).

- **Tarefas:** 600 tarefas de ferramentas (35% de sequência) e 200 contas de texto, geradas por modelos novos. Os modelos de texto usam fórmulas que não aparecem no confirm-v1, e a similaridade máxima com qualquer enunciado de avaliação é 0,73.
- **Amostragem:** o L1 com thinking resolve cada tarefa em até duas tentativas.
  - Ficam só as trajetórias exatas: chamadas e `Final` corretos nas ferramentas, nota estrita correta no texto, nenhum raciocínio cortado e no máximo 1.024 tokens por linha.
  - A descrição das cinco ferramentas ocupa 955 tokens, por isso cada tarefa de treino lista só as ferramentas necessárias mais uma distratora. A avaliação continua com as cinco.
- **Aceitação:** sequência 75/216, resultados 72/81, argumentos 53/58, permissões 120/120, seleção 119/125, texto 68/200. A maioria das contas de texto é descartada por raciocínio acima da janela.
- **Treino:** 901 turnos com raciocínio e 2.400 linhas de replay sem raciocínio do próprio treino do L1. LR 1e-5, partindo do adaptador do L1 (`init_adapter`). Foram 826 passos, 1,7 M de tokens, 26,5 min, pico de 9,3 GiB.

| Suíte · modo | L1 | **T1** |
| --- | ---: | ---: |
| confirm-agent · think | 19/22 (20) | **22/22 (22)** |
| confirm-agent · off | 22/22 | 22/22 |
| dev-v2-agent · think | 9/10 | 9/10 |
| dev-v2-agent · off | 10/10 | 10/10 |
| confirm-text · think | 45/48 (48) | 45/48 (47) |
| confirm-text · off | 25/48 | **27/48** |
| text-development · think | 19/20 (20) | 18/20 (20) |
| dev-v2-text · think | 29/32 (30) | **30/32 (31)** |
| text-development · off (4.1) | 16/20 | 16/20 |
| structural-independent · off | 8/25 | 8/25 |
| agent-development · off | 10/10 | 10/10 |
| vision | 7/8 | 7/8 |

**Leitura:**
- **O defeito foi corrigido.** Com thinking, o T1 faz 22/22 nas ferramentas do confirm-v1, contra 19/22 do L1, com os raciocínios cortados caindo de 3 para 1.
- **Nada do resto se perdeu.** O modo off ficou igual ou melhor, e visão e estrutural estão iguais.
- **No texto com thinking, a diferença é ruído.** É de ±1 questão (45 = 45, 18 contra 19, 30 contra 29), dentro da variação da amostragem.

**Decisão:** o T1 substitui o L1 como modelo de trabalho. Ele pode rodar sempre com thinking ligado nas perguntas e nas ferramentas, e o roteamento por modo deixa de ser necessário. O modo off continua disponível para respostas rápidas.

**Ressalva:** o confirm-v1 já foi usado para decidir L1, roteamento e agora T1. Ele continua independente do treino, mas a decisão definitiva deve usar o conjunto final privado ou um confirm-v2 novo.

## Confirmação ampliada (confirm-v3)

O confirm-v1 já tinha servido a três decisões (L1, roteamento por modo e T1), e com 48 questões ele só separa diferenças grandes. Por isso foi escrito um conjunto maior e inédito, congelado por SHA-256 antes de qualquer modelo responder (commit `e498a05`).

- **confirm-v2** (`benchmarks/electrobench/confirm-v2`, commit `d42122d`) tem 103 questões de texto e 40 casos de ferramentas. A rodada dele foi interrompida para dar lugar ao v3, que o contém, e a saída parcial foi apagada sem leitura.
- **confirm-v3** (`benchmarks/electrobench/confirm-v3`, `electronics_ai/confirm43v3.py`) soma o v2 a conteúdo novo, num total de 419 questões de texto e 100 casos de ferramentas:
  - **Cálculo:** 319 questões, sendo 73 do v2 e 90 modelos novos em 3 variações cada, com a língua alternada. A referência é calculada pela fórmula declarada em cada questão.
  - **Outros tipos de texto:** 63 de múltipla escolha e 37 de informação insuficiente.
  - **Ferramentas:** 100 casos, sendo 40 do v2 e 20 padrões novos em 3 variações cada. Os padrões novos incluem sequências de três chamadas (duas leituras e uma conta) e leituras com falha, em que o certo é parar e informar o status.
  - **Independência:** nenhum modelo de questão usa as fórmulas dos treinos da Fase 4.3. Os enunciados parecidos demais com os de treino ou de outras avaliações foram reescritos.
  - **Correlação entre variações:** as 3 variações de um mesmo modelo são correlacionadas. Por isso o texto também é testado por grupo: 255 grupos, um por modelo de questão ou por questão avulsa do v2.
- **Protocolo:** o mesmo dos conjuntos anteriores.
  - Com thinking: `phase42 hf <modelo> think confirm3-agent confirm3-text`.
  - Sem thinking: `confirm43 evaluate --set v3`.
  - O E0 com thinking foi cortado para economizar cerca de 6,5 h de GPU, porque ele já tinha perdido no confirm-v1. A saída parcial foi apagada sem leitura.

| Suíte · modo | E0 | L1 | **T1** |
| --- | ---: | ---: | ---: |
| Texto · think (estrito / técnico) | — | 402 / 409 | **408 / 414** de 419 |
| Ferramentas · think | — | 73 (78) | **87 (87)** de 100 |
| Texto · off | 120 | 167 | 166 de 419 |
| Erros de unidade · off | 163 | 10 | 9 |
| Ferramentas · off | 87 | **96** | 91 de 100 |
| Raciocínio, mediana de tokens · texto | — | 1.141 | 993 |
| Raciocínios cortados · texto / ferramentas | — | 29 / 29 | 24 / 5 |
| Latência mediana, texto think | — | 42 s | 34 s |

Detalhe com thinking (T1 / L1):
- **Cálculo:** 310 / 304 de 319.
- **Múltipla escolha:** 63 / 63.
- **Informação insuficiente:** 35 / 35 de 37.

Ferramentas por categoria (T1 think / L1 think / T1 off / L1 off / E0 off):

| Categoria | n | T1 think | L1 think | T1 off | L1 off | E0 off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Argumentos | 15 | 15 | 14 | 14 | 13 | 15 |
| Permissões | 17 | 17 | 17 | 17 | 17 | 17 |
| Resultados | 19 | 19 | 17 | 19 | 19 | 15 |
| Seleção | 21 | 21 | 18 | 21 | 21 | 21 |
| Sequência | 28 | 15 | 7 | 20 | 26 | 19 |

Comparações pareadas (casos discordantes e teste do sinal bilateral):

| Comparação | Por questão | Por grupo de modelo |
| --- | --- | --- |
| Texto think T1 × L1 | 11 × 5, p = 0,21 | 9 × 4, p = 0,27 |
| Ferramentas think T1 × L1 | **15 × 1, p = 0,0005** | — |
| Texto off T1 × L1 | 6 × 7, p = 1 | 4 × 5, p = 1 |
| Ferramentas off T1 × L1 | 1 × 6, p = 0,13 | — |
| Texto off T1 × E0 | **53 × 7, p < 10⁻⁹** | **41 × 4, p < 10⁻⁸** |
| Ferramentas off T1 × E0 | 5 × 1, p = 0,22 | — |
| Ferramentas off L1 × E0 | **11 × 2, p = 0,02** | — |
| T1 texto think × off | 246 × 4, p < 10⁻⁶⁰ | 126 × 3 |

**Leitura:**
- **Com thinking, o cálculo está praticamente resolvido.** O T1 acerta 408 de 419 (97 %) no estrito e 414 no técnico. Das 11 falhas estritas, 6 são só grafia que o avaliador não aceita ("9.3312 seconds", "0.866 turns", "1.414 espiras", "2 bits", "66.7 ps/cm" e um valor sem arredondar). Sobram 5 erros reais: 3 de cálculo cortados no limite de 4.096 tokens e 2 de múltipla escolha.
- **O T1 confirma o ganho nas ferramentas com thinking.** Ele faz 87 contra 73 do L1, com p = 0,0005, e os raciocínios cortados caem de 29 para 5. É o resultado que o confirm-v1 sugeria, agora com significância.
- **No texto, T1 e L1 empatam.** A diferença de 6 questões com thinking não é significativa. Sem thinking os dois estão praticamente iguais e muito acima do E0 (166 contra 120, com erros de unidade de 163 para 9).
- **Falha nova: sequências de três chamadas.** Todos os erros do T1 com thinking são de sequência (15/28).
  - Nas sequências com duas leituras e uma conta, o T1 emite as duas leituras de uma vez, como chamadas paralelas no mesmo turno. O harness aceita uma chamada por turno e registra erro de parsing, sem nenhuma chamada executada.
  - Sem thinking acontece o mesmo em 7 casos, e é a origem do 91 contra 96 do L1 (p = 0,13).
  - O treino do T1 só tinha sequências de duas chamadas dependentes. A chamada paralela não é um erro técnico, mas quebra o contrato do benchmark.
  - Os demais erros de sequência com thinking vêm de raciocínio cortado (5) ou da conta final feita de cabeça.
- **Caso ambíguo:** o `agent-352` ("divisor de 985 Ω over 15900 Ω") foi interpretado ao contrário pelo T1 e pelo L1 nos dois modos. O enunciado admite as duas leituras. Ele fica no conjunto congelado e é registrado como ambíguo.

**Decisão:**
- **Uso:** o T1 continua como modelo de trabalho com thinking em texto e cálculo (97 % estrito no confirm-v3). Nas ferramentas, o melhor modo medido hoje é o L1 sem thinking (96/100). O T1 com thinking (87) só fica atrás nas sequências de três chamadas.
- **Próximo treino (T2):** trajetórias de sequência com duas leituras, com uma chamada por turno, com thinking e sem. Também resultados com status de erro e limite de raciocínio mais curto nas ferramentas.
- **Alternativa:** aceitar chamadas paralelas no harness. Isso muda o protocolo e exigiria uma suíte nova, nunca uma reavaliação silenciosa do v3.
- **Conjunto final privado:** continua reservado.

## T2 · Uma chamada por turno nas sequências

O defeito apontado pelo confirm-v3 era nas sequências de três chamadas: o T1 emitia as duas leituras de bancada no mesmo turno, e o contrato aceita uma chamada por turno. O T2 continua o treino do T1 para corrigir isso (`electronics_ai/phase43_t2.py`).

**Conjunto de decisão (confirm-v4).** Como o v3 já tinha servido para diagnosticar o defeito, a decisão usa um conjunto novo, escrito depois da leitura do v3 e congelado antes de existir qualquer saída do T2 (commit `b0a5a18`).
- **Tamanho:** 72 casos só de ferramentas, em 18 padrões com 4 variações cada.
- **Foco:** 40 são de sequência, incluindo três chamadas e leituras que falham no meio.
- **Independência:** a similaridade máxima com qualquer enunciado existente é 0,70.

**Dados:**
- **Tarefas:** 600 tarefas novas de ferramentas, 178 delas com três chamadas e 110 com falha de leitura que encerra a sequência.
- **Professor:** o próprio T1, com thinking (até 2 tentativas) e sem thinking nas sequências.
  - Quando ele emite várias chamadas num turno, fica só a primeira e a trajetória continua.
  - Só entram no treino as trajetórias que depois reproduzem exatamente as chamadas, os argumentos e o `Final`, sem raciocínio cortado e com no máximo 1.024 tokens por linha.
- **Aceitação nas três chamadas:** 110/178 com thinking e 178/178 sem thinking. Todas as aceitas com thinking precisaram de correção, porque o T1 sempre emite as leituras em paralelo.
- **Mistura:** 2.512 linhas novas, 500 linhas de raciocínio do T1 e 1.600 linhas sem thinking do L1.

**Treino:** LR 1e-5, partindo do adaptador do T1. Foram 1.153 passos, 2,9 M de tokens, 35 min e pico de 10,3 GiB.

| Suíte · modo | T1 | **T2** | Discordantes, p |
| --- | ---: | ---: | --- |
| confirm-v4 · think | 44/72 | **66/72** | 22 × 0, p < 10⁻⁶ |
| confirm-v4 · off | 51/72 | **59/72** | 8 × 0, p = 0,008 |
| confirm-v4 · sequências think / off | 12 / 21 de 40 | **34 / 28** | |
| confirm-v3 ferramentas · think (estrito / técnico) | 87 / 87 | 90 / **94** | 10 × 7, p = 0,63 |
| confirm-v1 ferramentas · think / off | 22 / 22 | 22 / 22 | |
| dev-v2-agent · think | 9/10 | 10/10 | |
| confirm-v1 texto · think (técnico) | 45 (47) | 44 (47) | 0 × 1 |
| dev-v2-text · think (técnico) | 30 (31) | 30 (31) | 0 × 0 |
| confirm-v1 texto · off | 27/48 | 26/48 | |

Linha de base do L1 no confirm-v4: 39/72 com thinking e 48/72 sem.

**Leitura:**
- **O defeito foi corrigido.** Os erros de parsing caíram de 21 para 0 com thinking e de 6 para 0 sem thinking. As sequências do confirm-v4 subiram de 12 para 34 com thinking e de 21 para 28 sem.
- **Sobram 6 falhas no confirm-v4, todas de sequência.** Em 4 delas, o T2 pulou uma das duas leituras e fez a conta com um valor do enunciado. Uma terminou cortada no limite de raciocínio e outra ficou sem `Final`.
- **Nenhuma regressão no texto.** A diferença é de no máximo uma questão, dentro do ruído da amostragem.
- **Regressão de formato no confirm-v3.** Em 7 casos de seleção e resultados, o T2 errou o que o T1 acertava. Ele escreveu a unidade no `Final` (`Final: 0.725 V`, `Final: 23.6 degC`) ou respondeu `Final: OK`. O valor estava certo em quase todos: pela nota técnica, o T2 faz 94 contra 87 do T1.

**Decisão:**
- **O T2 substitui o T1 como modelo de trabalho,** com thinking em tudo. Ele é melhor ou igual em todas as suítes de ferramentas e igual no texto.
- **Correções pendentes:**
  - Proibir a unidade e o status `OK` na linha `Final` (exemplos de formato no próximo treino).
  - Reforçar que as duas leituras pedidas são obrigatórias, mesmo quando o enunciado traz um valor parecido.
- **Ressalva:** o confirm-v4 decidiu o T2 e não serve mais como confirmação independente para a próxima variante.

## T3 · Linha `Final` sem unidade e leituras obrigatórias

O T3 continua o treino do T2 para atacar as duas pendências: a unidade ou o `OK` escritos na linha `Final`, e as leituras puladas quando o enunciado traz um valor parecido (`electronics_ai/phase43_t3.py`).

**Conjunto de decisão (confirm-v5).** É inédito, congelado antes do treino (commit `d477c6e`).
- **Tamanho:** 80 casos de ferramentas, em 20 padrões com 4 variações.
- **Conteúdo:**
  - Resultados com unidades que convidam a escrevê-las no `Final`.
  - Seleção com unidade explícita no pedido.
  - 32 sequências, com distratores nominais, três chamadas e falha na segunda leitura.
- **Independência:** similaridade máxima de 0,67.

**Dados:**
- **Tarefas:** 600 novas, gerando 2.747 linhas aceitas.
  - O professor é o T2, com e sem thinking.
  - O reparo deixa só a primeira chamada do turno e remove a unidade depois do número. `Final: OK` nunca é reparado.
  - Reparos usados: 1. O T2 já gerava quase tudo no formato certo.
- **Mistura:** 1.000 linhas do T2, 300 de raciocínio do T1 e 1.600 sem thinking do L1.

**Treino:** LR 1e-5, partindo do adaptador do T2. Foram 1.412 passos em 49 min.

| Suíte · modo | T2 | T3 | Discordantes (T3 × T2) |
| --- | ---: | ---: | --- |
| **confirm-v5 · think** | 75/80 | 74/80 | 1 × 2 |
| **confirm-v5 · off** | 73/80 | 73/80 | 0 × 0 |
| confirm-v4 · think / off | 66 / 59 | 67 / 58 | 2 × 1 / 0 × 1 |
| confirm-v3 ferramentas · think | 90/100 | 93/100 | 7 × 4, p = 0,55 |
| confirm-v1 ferramentas · think / off | 22 / 22 | 21 / 22 | 0 × 1 / 0 × 0 |
| dev-v2-agent · think | 10/10 | 10/10 | |
| confirm-v1 texto · think, estrito (técnico) | 44 (47) | 45 (48) | 1 × 0 |
| dev-v2-text · think, estrito (técnico) | 30 (31) | 30 (31) | 0 × 0 |

**Leitura:**
- **Empate no conjunto de decisão.** No confirm-v5, o T2 já acertava 75/80, e as falhas estavam todas nas sequências. O T3 não muda esse quadro: 26/32 sequências com thinking (T2 27) e 25/32 sem (T2 25).
- **A unidade no `Final` diminuiu.** No confirm-v3, as respostas erradas por unidade ou `OK` na linha `Final` caíram de 6 para 2. Esse ganho explica a maior parte do 93 contra 90, mas não tem significância estatística.
- **O defeito que sobra é o divisor.** Todas as falhas do T3 no v5, com e sem thinking, estão nos padrões de divisor (`divider_output`).
  - Ele chama a calculadora sem fazer uma ou as duas leituras, e usa o valor nominal do enunciado.
  - Em um caso, a segunda leitura falha com `CAL_EXPIRED` e mesmo assim ele responde um número.
  - O treino com distratores nominais não bastou para esses padrões.
- **Nenhuma regressão.** Todas as diferenças são de no máximo 3 casos, dentro do ruído.

**Decisão:**
- **O T2 continua como modelo de trabalho.** O T3 empata no conjunto de decisão, e não há ganho comprovado que justifique a troca.
- **O T3 fica guardado como alternativa equivalente,** com o `Final` mais limpo no v3.
- **O confirm-v5 decidiu o T3** e não serve mais como confirmação independente.

## Próximos passos

- Ensinar que um resultado pedido a uma ferramenta exige a chamada: trajetórias em que responder sem chamar é o erro, e sequências de duas ou três ferramentas no formato `Final:`. O K6 cobre isso em parte. Ainda faltam os casos em que o pedido traz os argumentos prontos e a resposta parece óbvia sem a ferramenta.
- Divisor com leituras obrigatórias: trajetórias em que `divider_output` só pode ser chamado depois das leituras de entrada e dos resistores, com distratores nominais e falhas de calibração. Medir num confirm-v6 inédito.
- Aumentar a aceitação das sequências com thinking (35%), com mais tentativas ou com um professor maior
- Aceitar no avaliador grafias de unidade como V/V e unidades por extenso em português antes de qualquer uso, já que a partição pública foi consumida no desenvolvimento.
- Escalar o corpus (hoje com 3 a 6 milhões dos cerca de 320 milhões de tokens) só depois de estabilizar formato e segurança, medindo com uma partição nova de desenvolvimento.
- Atacar o estrutural pelo formato da resposta (um valor por nó pedido), já que o problema de incompletude é anterior ao corpus.

## Reprodução

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m electronics_ai.phase43 pipeline K3      # prepara, testa 3 passos, treina e avalia
.venv/bin/python -m electronics_ai.phase41 evaluate text-evaluation runs/phase43/K3/bench/text-evaluation runs/phase43/K3/adapter
.venv/bin/python -m electronics_ai.phase41 evaluate agent-evaluation runs/phase43/K3/bench/agent-evaluation runs/phase43/K3/adapter
.venv/bin/python -m unittest tests.test_phase43 -v
```

O corpus é lido de `electronics-ai-knowledge/runs/knowledge-pilot/collections/cpt`, com o SHA-256 dos metadados registrado em `prepared/audit.json` (`phase43`). Os artefatos ficam em `runs/phase43/<K>/`: configuração, preparação, prova de 3 passos, checkpoint, adaptador, relatórios de treino e avaliações. Os logs estão em `runs/phase43-<K>.log`. Os pesos e os dados não são versionados.
