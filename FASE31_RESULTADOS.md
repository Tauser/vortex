# VORTEX · Resultados da Fase 3.1

Execução local no WSL2 em 5 de dezembro de 2026. A Fase 3.1 ampliou a produção, verificou a escala da fila e mediu LoRA BF16 no checkpoint pós-treinado. Os adaptadores de desempenho são descartáveis.

## Releases e validação

| Entrega | Exemplos | Treino | Validação | Famílias |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint A final | 1.000 | 775 | 225 | 290 |
| Exportação integral verificada | 1.789 | 1.411 | 378 | 290 |

A segunda expansão processou 1.826 candidatos, aprovou 1.789 e descartou 37 duplicatas após normalização dos valores ou comparação da assinatura técnica. A fila esgotou os candidatos desta versão. O Checkpoint B ficou pendente ao encerrar a Fase 3.1, a 8.211 exemplos aprovados da meta. A expansão posterior está registrada na [Fase 3.2](PROJECT_STATUS.md). Há cobertura menor em fundamentos, componentes e potência, com respectivamente 10, 10 e 62 exemplos no pool integral. Isso limita a especialização pretendida mesmo que se amplie apenas a quantidade de variações analógicas e digitais. As fontes externas pesquisadas ainda dependem de decisão e verificação no nível do artefato para entrar na produção industrial.

A exportação integral inclui 894 exemplos em português, 895 em inglês e sequências de 57 a 771 tokens. A rodada ampliada adicionou 137 casos de diagnóstico e 14 com medições ngspice. A distribuição de validação do pool está registrada abaixo.

| Validação por exemplo | Aprovados |
| --- | ---: |
| Cálculo independente com dimensões SI | 426 |
| Redes com verificação KCL e balanço de potência | 600 |
| Tabelas-verdade por duas implementações | 280 |
| FIFO por simulação e conservação | 200 |
| Diagnóstico por tabela de falha e máscara independente | 137 |
| Trajetórias determinísticas em bancada virtual | 120 |
| Ferramentas tipadas herdadas do piloto | 10 |
| Medições ngspice com referência analítica | 14 |
| Paráfrases documentais atribuídas do piloto | 2 |

O Parquet e o JSONL da release de 1.000 foram reproduzidos byte a byte a partir da fila. As máscaras e a separação das famílias foram verificadas no conjunto de 1.789. A fila também retomou depois do primeiro lote de 96 candidatos no ensaio operacional. No teste sintético da fila, 1 milhão de registros de **metadados** foram inseridos em 1,54 s, com pico de RSS de 71,0 MiB e consulta indexada. Essa medição cobre a fila, sem incluir inferência semântica, tokenização ou validação de engenharia de um milhão de exemplos.

## Simulação, EDA e proteção

O ngspice 36 passou em **40 de 40 configurações** e **80 de 80 comparações**, com 12 análises DC, 16 AC e 12 transientes. A suíte inclui oito cantos de tolerância DC e nove casos de defeito controlado. Os modelos são idealizados e têm escopo explícito. O KiCad CLI 9.0.7 passou nos quatro testes sintéticos. As duas fixtures regulares deram zero violações, a ERC aberta deu dois `pin_not_connected`, e o DRC com trilhas cruzadas deu dois `tracks_crossing`.

Foram auditadas 15 fontes, 12 com revisões imutáveis, e selados 24 casos finais novos em diretório privado. A auditoria encontrou zero coincidências exatas ou fortes na release integral e revisou 18 pares semelhantes. A similaridade máxima foi 0,946447. O gabarito continua fora dos dados de treino. Os três itens abertos da Fase 2 continuam identificados como pendentes de revisão humana. [Pesquisa e auditoria de fontes](docs/FASE31_PESQUISA.md)

## Ensaio de LoRA BF16

Dois ensaios descartáveis rodaram no `Qwen/Qwen3.5-4B` pós-treinado (revisão `851bf6e`) em BF16 com LoRA r = 8, α = 16, contexto de 1.024 tokens, acumulação 4, taxa de aprendizado 1e-4, seed 3407 e 50 passos. Cada ensaio parou no passo 3, recarregou adaptador, otimizador e estados aleatórios e terminou na retomada. Os valores abaixo vêm dos relatórios em `runs/` (`report-*.json`, `result.json` e regressões visuais).

| Ensaio | Split de treino (SHA-256 de `train.tokens.jsonl`) | Retomada | Tokens/s | Tokens supervisionados/s | Passo mediano | Pico global de VRAM | Temperatura máx. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint A final | `56ce2163…` (release-1000) | passo 3 → 50 | 928,5 | 285,2 | 0,593 s | 10.965 MiB | 61 °C |
| Release do pool expandido | `dff87290…` (release-1000) | passo 3 → 50 | 929,6 | 273,9 | 0,659 s | 10.902 MiB | 62 °C |

A loss média de treino caiu de 1,84 para 0,61 no primeiro ensaio e de 1,97 para 0,72 no segundo, comparando os 10 primeiros com os 10 últimos passos. Essa loss foi medida no próprio split de treino e **não mede qualidade**. No segundo ensaio, a mediana de gravação do checkpoint foi de 0,285 s. A retomada observou 17,59 GiB de RAM disponível no ponto mínimo. O PyTorch atingiu 8,48 GiB alocados e 8,61 GiB reservados.

| Exemplos | Tempo projetado por época |
| ---: | ---: |
| 1.000 | 3 min 52 s |
| 10.000 | 38 min 37 s |
| 50.000 | 3 h 13 min |
| 100.000 | 6 h 26 min |
| 250.000 | 16 h 05 min |
| 500.000 | 32 h 11 min |

A projeção usa 215,4 tokens por sequência e 929,6 tokens/s, medidos no segundo ensaio com 200 microbatches do split de treino. O tempo total depende também da distribuição real de comprimentos, da carga do modelo, dos checkpoints e da avaliação.

Na regressão visual, com o adaptador aplicado só ao backbone de linguagem, o primeiro ensaio manteve 7 de 8 acertos da linha de base e o segundo chegou a 8 de 8, sem perder nenhum caso. Os quatro controles sem imagem do segundo ensaio erraram, como esperado. Com oito casos, o teste detecta apenas regressão grosseira. Os adaptadores continuam experimentais e não foram promovidos.

## Preparação da Fase 4

A configuração experimental prepara uma comparação com o Qwen pós-treinado original e subconjuntos do split de treino de 80, 256 e 775 exemplos. As ablações propostas separam mistura por domínio, currículo, replay autorizado e uma etapa agentic. Continued pretraining usa um corpus distinto e uma decisão posterior sobre licença e custo. O protocolo de seleção usa desenvolvimento. A avaliação final permanece reservada até que o protocolo esteja congelado. [Configuração experimental](configs/phase4-experiments.toml)

53 testes automatizados passaram. O uso de 14 exemplos com ngspice e a checagem ERC/DRC de fixtures demonstra o fluxo nessas condições. Integrações reais amplas, imagens de campo e modelos comerciais de componentes têm validação pendente. O ensaio mediu desempenho e foi mantido como descartável. [Operação e reprodução](docs/FASE31_OPERACAO.md)
