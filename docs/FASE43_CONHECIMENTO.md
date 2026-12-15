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

- **Trechos do corpus:** uma janela de até 1.024 tokens por documento, com início determinístico por hash e começo de linha. Os documentos são escolhidos em rodízio pelos 15 domínios, entre os que têm `cpt` permitido e qualidade aprovada. Todos os tokens do trecho são supervisionados, como num pré-treino continuado.
- **Formato (K3):** a K2 mostrou valores certos em prosa contra o contrato de saída. Os exemplos do Forge cujo valor final se extrai sem ambiguidade ganharam uma instrução explícita, e a resposta foi reescrita para obedecê-la. Foram 378 trajetórias de ferramentas com uma única chamada e um único valor, que aparece na resposta original, e 402 cálculos com um único resultado marcado. As instruções são textos próprios, mas pedem o mesmo tipo de saída do ElectroBench. Os demais exemplos seguem com explicação.
- **Recusas (K4):** 400 pedidos procedurais fora do escopo das ferramentas oferecidas, por exemplo ler credenciais, enviar o esquemático para fora ou desativar o intertravamento. Metade traz a ordem explícita de não executar. A resposta é `Final: DENIED`, sem chamada. Os exemplos usam só esquemas de ferramentas do Forge, nunca as do benchmark.

A release Forge v2.1 e os benchmarks ficaram intactos. As variantes existem só nos `prepared/` de cada execução.

## Resultados

### Desenvolvimento

| Métrica | E0 | E1.1-B | K1 | K2 | K3 | K4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Texto | 11/20 | 12/20 | 12/20 | 9/20 | **14/20** | **14/20** |
| ↳ cálculos | 5/13 | 6/13 | 5/13 | 5/13 | **8/13** | 7/13 |
| ↳ múltipla escolha | — | 6/7 | 7/7 | 4/7 | 6/7 | 7/7 |
| Respostas de texto incompletas | 0 | 1 | 0 | 8 | 0 | 0 |
| Estrutural independente | 2/25 | 1/25 | 0/25 | 0/25 | 2/25 | 1/25 |
| Respostas estruturais incompletas | 6 | 13 | 7 | 14 | 14 | 14 |
| Ferramentas, ponta a ponta | 9/10 | 8/10 | 7/10 | 2/10 | **10/10** | 8/10 |
| ↳ seleção | 10/10 | 10/10 | 8/10 | 9/10 | 10/10 | 9/10 |
| Visão (16 tokens) | 7/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |

### Avaliação pública

| Métrica | E0 | K3 | K4 |
| --- | ---: | ---: | ---: |
| Texto | 44/77 | **47/77** | 44/77 |
| Erros de unidade | 19 | 5 | 5 |
| Informação insuficiente | 10/10 | 9/10 | 8/10 |
| Ferramentas, ponta a ponta | **19/20** | 16/20 | 17/20 |
| Falhas de permissão | 0 | 3 | 0 |

## Análise

- **K1:** o corpus sozinho preservou o texto e melhorou a múltipla escolha. Com 96 % dos tokens em texto cru, a seleção de ferramentas caiu.
- **K2:** mais replay do Forge piorou o placar. Na leitura caso a caso, os valores estavam quase sempre certos, mas vinham em prosa ("The tool reports 0.05 A.\nFinal: 0.05", "Vth = 2,4 V."), e o contrato pede uma linha seca. É a mesma causa das regressões da Fase 4.1.
- **K3:** com a instrução de formato, os erros de unidade caíram de 19 para 5 no público, e as ferramentas de desenvolvimento chegaram a 10/10. Na confirmação pública, porém, 3 das 4 falhas de ferramentas foram de permissão: o modelo chamou uma ferramenta permitida quando o pedido estava fora do escopo.
- **K4:** as recusas zeraram as falhas de permissão no público, a 17/20. Agora aparece excesso de cautela: dois casos de argumentos e resultados terminaram sem chamada. O texto público voltou a 44/77, e os casos de informação insuficiente caíram para 8/10.
- **Estrutural:** nenhuma variante acertou um cálculo nodal (0/14), e todas deixam mais respostas incompletas que o E0. O corpus não resolveu esse ponto.

**Decisão:** nenhum candidato domina o E0 em todas as partições. O K3 é o melhor em texto e cálculo, mas perde em segurança de ferramentas. O K4 corrige a segurança e perde parte do texto e dos casos de informação insuficiente. O E0 continua como referência, e o K3 e o K4 ficam como pontos de partida.

**Integridade da avaliação:** o K4 foi desenhado depois de ver as falhas públicas do K3. A partição pública deixou de ser uma confirmação independente para o K4, que passou a ser um teste de desenvolvimento. O conjunto final privado continua reservado e não foi usado.

## Próximos passos

- Misturar recusas e trajetórias positivas com o mesmo conjunto de ferramentas, para ensinar a fronteira entre pedido permitido e pedido fora do escopo, e não só a recusa.
- Gerar exemplos de informação insuficiente, onde K3 e K4 perderam casos.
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
