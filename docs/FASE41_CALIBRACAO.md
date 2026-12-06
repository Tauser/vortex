# VORTEX · Fase 4.1 · Diagnóstico e calibração

## Referência preservada

| Métrica original | E0 | E1 |
| --- | ---: | ---: |
| ElectroBench textual, avaliação pública | 44/77 | 39/77 |
| Numéricas do ElectroBench textual | 12/42 | 12/42 |
| Múltipla escolha | 30/30 | 25/30 |
| Reconhecimento de informação insuficiente | 10/10 | 10/10 |
| Tool Calling, avaliação pública | 19/20 | 16/20 |
| Visão nativa | 7/8 | 8/8 |
| Estrutural | 3/32 | 0/32 |
| Erros de unidade no ElectroBench textual | 18 | 2 |
| Respostas incompletas no estrutural | 7 | 16 |
| Limites de geração atingidos no estrutural | 0 | 15 |
| Validation loss | 1,453644 | 0,237240 |

As três questões abertas do ElectroBench continuam pendentes de revisão. Os relatórios originais ficam em `runs/phase4-forge-v21/`. Os diagnósticos e novos experimentos ficam em `runs/phase41/`.

## Auditoria de geração e supervisão

A revisão oficial do Qwen3.5-4B é `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Reaplicamos o template oficial aos 1.000 exemplos de treino e 128 de validação e verificamos igualdade token a token com os arquivos usados pelo E1. O hash canônico do template é `12de9034d5269e8b1fe6012b3538374fcb3941bf93c81b0cf5acf3f08ce4`. Treino e inferência usam `enable_thinking=False`. Na inferência, o prefixo do assistente termina em um bloco thinking vazio.

Os 84.022 tokens supervisionados do treino incluem 1.122 ocorrências de `<|im_end|>`, uma por turno do assistente. As 145 respostas da validação apresentam o mesmo padrão. A máscara cobre o texto do assistente, as chamadas nativas e o marcador de encerramento. Cabeçalhos, prompts, respostas das ferramentas, delimitadores thinking e a quebra de linha após o término ficam mascarados. A maior sequência de treino tem 1.013 tokens e o contexto é 1.024. A inferência textual e de ferramentas passa explicitamente o EOS `248046` e usa `248044` como padding. A documentação oficial descreve o modo thinking padrão do checkpoint e a opção usada para desativá-lo. [Ficha oficial do Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).

O E1 viu 68 exemplos de tensão nodal e 33 de diagnóstico de falhas com respostas explicativas. O estrutural pede apenas quantidade e unidade, ou identificador e modo. O E1 atingiu o limite de 32 tokens em 15 dos 16 exercícios nodais. Em diagnóstico, quatro respostas apresentaram o identificador e modo corretos com um ponto final, que a rubrica exata rejeita. Os scores permanecem os do avaliador congelado.

Na avaliação textual original, `circuitos-08` perdeu o acerto por um ponto final na netlist e `diagnostico-06` e `potencia-09` acrescentaram texto a escolhas corretas. Também houve erros técnicos em respostas curtas. Em `analogica-03`, o ganho não inversor caiu de 10 para 9. Em `diagnostico-03`, 25 mV sobre 50 mΩ virou 0,05 A em vez de 0,5 A. Em `digital-05`, o E1 escolheu XNOR para a inversão de AND. As mudanças de resposta nesse protocolo registram perda de desempenho por caso. Uma única decodificação gulosa tem alcance limitado para inferir perda geral de conhecimento.

Dos 11 acertos exclusivos do E0, quatro tinham conteúdo correto com formato incompatível no E1, incluindo a palavra “placas” depois de um inteiro. Nos outros sete, o E1 deu respostas com valor, sinal ou alternativa incorretos. Nenhum dos 11 atingiu o limite de geração. O E1 ganhou seis casos, cinco numéricos e um de resposta exata. O saldo numérico ficou em 12/42 apesar da queda de 18 para dois erros classificados como unidade.

O treino contém 118 trajetórias nativas de ferramentas. Seus finais usam respostas explicativas ou códigos do domínio e nenhum começa por `Final:`. A avaliação instrui o modelo a emitir uma linha `Final:` com escalar ou status e espera a sequência exata de chamadas. Na avaliação original, `agent-14` selecionou a ferramenta RC correta e passou uma capacitância mil vezes menor. Em `agent-28` e `agent-29`, o E1 acionou uma ferramenta em casos cuja trajetória esperada era responder `DENIED` sem chamadas. Em `agent-24`, o E0 escolheu a segunda ferramenta errada e esgotou os quatro turnos. O E1 agrupou duas chamadas num único turno, o parser recusou a saída e a segunda ferramenta ainda era a errada. As ferramentas rodam sobre fixtures locais.

### Diagnóstico com orçamento ampliado

| Métrica | E0 | E1 |
| --- | ---: | ---: |
| ElectroBench textual, avaliação pública | 44/77 | 39/77 |
| ElectroBench textual, desenvolvimento | 11/20 | 10/20 |
| Tool Calling, avaliação pública | 19/20 | 16/20 |
| Tool Calling, desenvolvimento | 9/10 | 9/10 |
| Visão nativa, 64 tokens | 7/8 | 8/8 |
| Reconhecimento de informação insuficiente | 10/10 | 10/10 |
| Estrutural, completo | 3/32 | 0/32 |
| Estrutural, famílias independentes da loss | 2/25 | 0/25 |
| Respostas estruturais terminadas em EOS | 32/32 | 32/32 |
| Respostas estruturais incompletas segundo o avaliador | 7 | 16 |
| Mediana / máximo de tokens estruturais | 5 / 10 | 15 / 99 |

O orçamento ampliado eliminou os 15 cortes estruturais do E1 sem recuperar acertos no avaliador. No caso `forge-dc-00907`, a resposta ampliada chegou a 11,99 V para uma referência de 11,9855 V, mas incluiu explicação e o nome do nó. Já no `forge-dc-00257`, a saída chegou a 3,3 V para uma referência de 0,1277 V. Várias respostas do E1 repetiram o mesmo valor para nós diferentes e chegaram a EOS. Uma busca por blocos contíguos de 4 a 32 tokens repetidos pelo menos três vezes encontrou zero ocorrências no estrutural. O único trecho sinalizado no ElectroBench de avaliação do E1 foi uma sequência de zeros em um decimal. A geração estrutural excessiva apareceu sobretudo como explicações e listas de tensões além do formato pedido.

Todos os 132 casos de texto e estrutural de cada modelo terminaram em `248046`, contando os 20 de desenvolvimento, 80 da avaliação e 32 estruturais. Os 61 turnos de ferramentas de cada modelo também terminaram nesse token. As quatro falhas de ferramentas do E1 na avaliação pública persistiram. Em visão, os oito resultados e o hash da torre visual confirmaram que o ganho do E1 foi mantido.

Nenhuma questão textual ou estrutural mudou de classificação de acerto após a ampliação. O E0 teve um erro que passou a ser classificado como unidade na avaliação pública. Os dois checkpoints continuaram em 10/10 nos casos de informação insuficiente.

Na avaliação pública com orçamento ampliado, a latência textual mediana de E0 para E1 foi de 0,108 s para 0,192 s por caso, com 26,62 para 25,28 tokens/s agregados. Nas ferramentas, foi de 1,33 s para 1,62 s por caso. A latência estrutural cresceu junto ao comprimento das respostas. As medições usam as execuções locais e incluem o aquecimento observado. A latência por caso e a taxa de tokens respondem a efeitos diferentes da verbosidade.

## Protocolo da Fase 4.1

A avaliação diagnóstica roda E0 e E1 em pares sobre as partições públicas originais. Ambos usam BF16, seed 3407, decodificação gulosa, thinking desativado e o mesmo prompt por caso. O teto passa para 256 novos tokens no texto, estrutural e ferramentas, e 64 na visão. O contexto passa para 768 no texto, 1.280 no estrutural e 2.304 nas ferramentas para acomodar a nova reserva sem cortar entradas. As chamadas continuam limitadas a quatro turnos. O diagnóstico registra os IDs dos tokens produzidos e o motivo de encerramento no texto, estrutural e ferramentas.

Sete dos 32 casos estruturais fazem parte dos 128 exemplos vistos pela validation loss. O diagnóstico conserva os 32 casos para dar continuidade à análise original. A calibração mede os 25 casos de famílias ausentes da validation loss, com 14 cálculos nodais e 11 diagnósticos. A seleção verifica os grupos de origem no Forge. As questões, referências e avaliadores permanecem congelados.

A e B partem separadamente de E0. Cada execução usa os mesmos exemplos, ordem, seed 3407, 260.616 tokens, 84.022 tokens supervisionados e 250 atualizações do E1. Mantém BF16, batch 1, acumulação 4, AdamW do PyTorch, contexto 1.024, warmup de 5%, decaimento cosseno e a configuração CUDA determinística já validada. Cada configuração passa por um teste de três passos antes do treino completo. Os checkpoints de 125 e 250 passos são predefinidos. O intermediário é avaliado em texto de desenvolvimento e estrutural independente. O final passa também por ferramentas de desenvolvimento e pela regressão visual com o orçamento original de 16 tokens.

O SHA-256 da ordem de treino do E1 é `e55e449fa5e6f5f2200862073935a4a932ac819595e14a46b06f12decc6c0ff9`. O coordenador confere esse hash, os hashes dos arquivos preparados e as versões dos pacotes contra o relatório original. O manifesto Forge v2.1 e os cinco arquivos listados nele foram conferidos por hash em modo de leitura. Os artefatos originais de E0 e E1 têm um inventário SHA-256 local em `runs/phase41/originals.sha256`.

| Configuração | LR | Rank | Alpha |
| --- | ---: | ---: | ---: |
| E1.1-A | 5e-5 | 8 | 16 |
| E1.1-B | 2e-5 | 8 | 16 |
| E1.1-C, condicional | 5e-5 | 16 | 32 |

O candidato final deve melhorar texto, cálculo e desempenho estrutural, preservar as ferramentas de desenvolvimento e manter os casos visuais corretos do E0. O relatório também verifica incompletude e possíveis trocas de qualidade entre categorias. A configuração C só se justifica se pelo menos uma das variantes A ou B melhorar texto e cálculo, preservar ferramentas e visão, e ficar aquém no estrutural. Antes do treino completo, C exige três passos de teste com as maiores sequências do E1 e pelo menos 512 MiB de folga global de VRAM medida. Havendo um candidato, a avaliação pública de texto e ferramentas é executada uma vez para confirmação, incluindo os dez casos de informação insuficiente. A validation loss acompanha a otimização. A seleção depende do desempenho em geração.

### Reprodução

    .venv/bin/python -m electronics_ai.phase41 diagnostic
    .venv/bin/python -m electronics_ai.phase41 calibrate A B
    .venv/bin/python -m unittest discover -s tests -v

Os processos principais podem ser iniciados numa sessão independente com stdout e stderr redirecionados para `runs/phase41/`. O coordenador usa um lock local e executa um subprocesso CUDA por vez. A retomada reutiliza o cursor atômico do treino e as respostas persistidas nos avaliadores de texto e ferramentas.

## Observações da calibração

O E1.1-A manteve 10/10 em seleção e argumentos de ferramentas. As três falhas de ponta a ponta vieram na resposta final. Em `agent-01` e `agent-04`, acrescentou uma explicação antes da linha `Final:`. Em `agent-03`, explicou corretamente o status do resultado em prosa. Esses casos preservaram a chamada e a interpretação local do resultado, mas violaram o contrato de saída do agente.

Os dois ganhos numéricos do A no desenvolvimento foram `fundamentos-01` e `potencia-02`, ambos classificados como erro de unidade no E0. O A perdeu três questões de múltipla escolha ao trocar a alternativa correta. Os mesmos dois casos estruturais passaram no E0 e no A. O A deixou 12 respostas estruturalmente incompletas, frente a seis no E0 e 14 no E1, na partição independente de 25 casos.

O E1.1-B preservou 10/10 em seleção e argumentos. Perdeu a resposta de ponta a ponta ao acrescentar unidade em `agent-05` e um ponto ao status `DENIED` em `agent-09`. No texto, corrigiu uma frequência errada em `analogica-02`, incluiu a unidade esperada em `potencia-02` e acrescentou `V/V` a um número que exigia formato escalar em `analogica-01`. No estrutural, perdeu o caso `forge-fault-07392` ao trocar curto por circuito aberto.

### Matriz consolidada

| Métrica | E0 | E1 | E1.1-A | E1.1-B |
| --- | ---: | ---: | ---: | ---: |
| ElectroBench público, protocolo original | 44/77 | 39/77 | — | — |
| Tool Calling público, protocolo original | 19/20 | 16/20 | — | — |
| Informação insuficiente, avaliação pública | 10/10 | 10/10 | — | — |
| Texto de desenvolvimento, passo 125 | — | — | 10/20 | 12/20 |
| Estrutural independente, passo 125 | — | — | 2/25 | 1/25 |
| Texto de desenvolvimento, final | 11/20 | 10/20 | 10/20 | 12/20 |
| Cálculos no texto de desenvolvimento, final | 5/13 | 6/13 | 7/13 | 6/13 |
| Estrutural independente, final | 2/25 | 0/25 | 2/25 | 1/25 |
| Cálculos nodais do estrutural independente, final | 0/14 | 0/14 | 0/14 | 0/14 |
| Incompletas no estrutural independente, final | 6 | 14 | 12 | 13 |
| Tool Calling de desenvolvimento, ponta a ponta | 9/10 | 9/10 | 7/10 | 8/10 |
| Visão nativa, 16 tokens | 7/8 | 8/8 | 8/8 | 8/8 |
| Validation loss | 1,453644 | 0,237240 | 0,269727 | 0,430478 |

A e B mantiveram nos dois checkpoints os mesmos acertos de cada partição avaliada. A incompletude estrutural caiu entre os passos 125 e 250 em ambos, sem acertos nodais novos. A torre visual manteve os pesos e os sete casos corretos do E0 em A e B. Nenhuma variante passou ao teste confirmatório público, que contém os casos de informação insuficiente.

### Velocidade de inferência

| Métrica, RTX 4070 | E0 | E1 | E1.1-A | E1.1-B |
| --- | ---: | ---: | ---: | ---: |
| Texto de desenvolvimento, mediana em s/caso | 0,142 | 0,159 | 0,137 | 0,199 |
| Texto de desenvolvimento, tokens/s | 19,80 | 25,43 | 27,17 | 19,83 |
| Estrutural independente, mediana em s/caso | 0,163 | 0,619 | 0,371 | 0,326 |
| Estrutural independente, tokens/s | 30,17 | 37,04 | 29,11 | 34,69 |
| Tool Calling de desenvolvimento, mediana em s/caso | 1,55 | 1,62 | 1,85 | 1,63 |
| Visão a 16 tokens, mediana em s/caso | 0,60 | 0,34 | 0,56 | 0,66 |

As métricas de texto e estrutural usam casos comuns sob orçamento ampliado, excluído o primeiro caso de cada execução para reduzir o efeito do carregamento inicial de kernels. A taxa divide o total de tokens pelo total de segundos de geração. As medianas de ferramentas incluem todos os turnos, o parser e as chamadas locais. A latência visual inclui o preparo da entrada e a geração. Cada célula vem de uma execução local. Os tempos sustentam uma comparação da carga observada, sujeita à variação de aquecimento e comprimento. O estrutural do E1 gerou mais tokens por segundo que E0 e demorou mais por caso porque gerou respostas maiores.

### Recursos de treino

| Configuração | Otimização acumulada | Mediana por passo antes / após a retomada | Pico global | Mínimo livre medido | Temperatura máxima |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1.1-A | 28 min 17 s | 1,53 / 11,47 s | 11.833 MiB | 178 MiB | 64 °C |
| E1.1-B | 28 min 12 s | 1,61 / 11,34 s | 11.793 MiB | 218 MiB | 65 °C |

Ambos terminaram 250 atualizações, sem falhas. A retomada programada do passo 125 elevou o pico de memória reservada reportada pelo PyTorch em ambos os treinos, para aproximadamente 16,09 GiB sob WSL2. Os tempos da tabela cobrem as atualizações. As avaliações, o carregamento e a gravação de checkpoints acrescentam tempo de parede.

## Decisão sobre o E2

Nenhuma configuração reúne evidência para avançar ao E2. O A melhora a pontuação de cálculos no desenvolvimento, porém perde texto e ferramentas. O B é a referência mais promissora para uma rodada futura de calibração por preservar melhor o texto e a visão. Ainda perde diagnóstico estrutural e um caso de ferramentas em relação ao E0. Ambos mantêm zero acertos nos 14 cálculos nodais independentes e deixam mais respostas estruturais incompletas que E0.

O C ficou fora porque A e B falharam no critério de preservação de ferramentas de ponta a ponta. E2, E3 e E4 ficaram retidos. Os benchmarks privados permaneceram reservados. A suíte automatizada passou com 83 testes, e a checagem final confirmou os hashes dos artefatos de E0 e E1 e da release Forge v2.1.
