# Electronics AI · Resultados da Fase 3.1

Execução local no WSL2 em 5 de dezembro de 2026. A Fase 3.1 ampliou a produção, verificou a escala da fila e mediu LoRA BF16 no checkpoint pós-treinado. Os adaptadores de desempenho são descartáveis.

## Releases e validação

| Entrega | Exemplos | Treino | Validação | Famílias |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint A final | 1.000 | 775 | 225 | 290 |
| Exportação integral verificada | 1.789 | 1.411 | 378 | 290 |

A segunda expansão processou 1.826 candidatos, aprovou 1.789 e descartou 37 duplicatas após normalização dos valores ou comparação da assinatura técnica. A fila esgotou os candidatos desta versão. O Checkpoint B continua **pendente**, a 8.211 exemplos aprovados da meta. Há cobertura menor em fundamentos, componentes e potência, com respectivamente 10, 10 e 62 exemplos no pool integral. Isso limita a especialização pretendida mesmo que se amplie apenas a quantidade de variações analógicas e digitais. As fontes externas pesquisadas ainda dependem de decisão e verificação no nível do artefato para entrar na produção industrial.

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

{{PROBE}}

## Preparação da Fase 4

A configuração experimental prepara uma comparação com o Qwen pós-treinado original e subconjuntos do split de treino de 80, 256 e 775 exemplos. As ablações propostas separam mistura por domínio, currículo, replay autorizado e uma etapa agentic. Continued pretraining usa um corpus distinto e uma decisão posterior sobre licença e custo. O protocolo de seleção usa desenvolvimento. A avaliação final permanece reservada até que o protocolo esteja congelado. [Configuração experimental](configs/phase4-experiments.toml)

53 testes automatizados passaram. O uso de 14 exemplos com ngspice e a checagem ERC/DRC de fixtures demonstra o fluxo nessas condições. Integrações reais amplas, imagens de campo e modelos comerciais de componentes têm validação pendente. O ensaio mediu desempenho e foi mantido como descartável. [Operação e reprodução](docs/FASE31_OPERACAO.md)
