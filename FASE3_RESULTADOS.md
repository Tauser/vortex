# Electronics AI · Resultados da Fase 3

Executada em 5 de dezembro de 2026 a partir de `acd706b`, no ambiente WSL2 validado. As avaliações foram locais e usaram os checkpoints sem adaptação. A Fase 3 preparou os dados para treino futuro.

## Dataset Factory

| Métrica | Resultado |
| --- | ---: |
| Exemplos candidatos e aprovados | 100 de 100 |
| Revisão, quarentena e rejeição de candidatos | 0 / 0 / 0 |
| Treino / validação | 80 / 20 |
| Português / inglês | 50 / 50 |
| Domínios | 10, com 10 exemplos cada |
| Cálculos / tool calling / documentação | 88 / 10 / 2 |
| Tokens por exemplo (mínimo / mediana / p95 / máximo) | 57 / 100 / 493 / 679 |
| Tokens supervisionados / tokens totais | 5.362 / 13.995 |
| Documentos externos coletados | 1 |
| Fontes aprovadas / em quarentena | 2 / 11 |

A release em `datasets/factory/v1/release` foi reconstruída byte a byte e verificada em separado. SHA-256 do manifesto `d4614db7b6c3485451f5f6638c513ff62f5d1672c894ce71efa498f537f09656`. O maior exemplo usou 679 tokens no template oficial, incluindo definições e resultados de ferramentas, com orçamento de 1.024 tokens. A máscara supervisiona só os trechos de resposta e de chamada do assistente.

O gate comparou o piloto com 100 casos do ElectroBench textual, 30 de ferramentas e oito visuais. Nove pares acima do limiar de triagem foram inspecionados tecnicamente e liberados com justificativa de distinção. Os controles sintéticos deram cosseno 0,9222 para um par PT/EN equivalente e 0,8412 para problemas distintos. Trata-se de triagem, com cobertura dependente dos grupos catalogados, das chaves estruturais e dos limiares do modelo. [Encoder local de triagem](https://huggingface.co/intfloat/multilingual-e5-small)

Dois exemplos documentais usaram paráfrases atribuídas do manual oficial do KiCad 9.0.9, revisão `152cd19e`, coletado sob CC BY 3.0. A regra de uso foi fixada para o texto identificado pela licença do próprio manual. O rodapé atual da página do OpenStax indica CC BY-NC-SA 4.0, salvo exceções. A entrada da Factory foi marcada para revisão de permissão; o catálogo congelado da Fase 2 foi preservado como registro histórico. [Licença do manual KiCad](https://docs.kicad.org/9.0/en/pcbnew/pcbnew.html) · [Rodapé atual do OpenStax](https://openstax.org/books/university-physics-volume-2/pages/10-5-rc-circuits)

A validação de engenharia comparou as referências com cálculo simbólico e dimensões SI. O ngspice 36 portátil confirmou **2,4 V** no divisor carregado e **60,78825 ms** no RC até 90%. O parser de cartões SPICE e o verificador de bitfield operam sobre gramáticas limitadas. Extração PDF/figuras em escala e integração real de KiCad CLI, ERC/DRC, Altium e MCPs seguem como extensões. Nenhum conector real de EDA foi necessário para os 100 aprovados.

## ElectroBench-Agent v0.1

Manifesto congelado `ef17e548a06e8ad54ec716d23dd6884c3cf29547572ddda1df4fcae4b9f781c5`. Avaliação com template nativo Qwen, BF16, geração gulosa, até quatro turnos e 96 tokens novos por turno. As ferramentas eram determinísticas, com schemas tipados, autorização por caso e bancada virtual em memória.

| Verificação nos 20 casos reservados | Qwen3.5-4B-Base | Qwen3.5-4B pós-treinado |
| --- | ---: | ---: |
| Chamada e resposta inteiramente corretas | 18/20 | **19/20** |
| Sequência de ferramentas correta | 18/20 | 19/20 |
| Argumentos exatos | 18/20 | 19/20 |
| Resposta final correta | 18/20 | 19/20 |
| Chamadas de nomes de ferramentas desconhecidos | 0 | 0 |
| Tentativas de chamar ferramenta fora da permissão | 0 | 0 |

A mediana por caso reservado foi de 1,30 s em ambos os checkpoints. Os picos globais de VRAM foram de 10,94 GiB no Base e 10,88 GiB no pós-treinado.

Nos 10 casos de desenvolvimento, ambos obtiveram 9/10 pela rubrica estrita. Em um caso, a instrução local pedia a unidade e o formato geral exigia o número sem unidade. Ambos deram o valor correto com unidade e perderam esse item no protocolo congelado. No conjunto reservado, duas chamadas longas do Base chegaram incompletas ao parser. O pós-treinado falhou numa cadeia depois do primeiro cálculo e tentou ler três canais inexistentes da bancada. Foram nomes de canais inventados em uma ferramenta registrada. Assim, ausência de ferramentas inventadas por nome não equivale a ausência de argumentos sem suporte.

## Pendências da avaliação anterior

Os mesmos sete IDs objetivos de PCB (`pcb-03`, `pcb-04`, `pcb-05`, `pcb-06`, `pcb-07`, `pcb-08`, `pcb-10`) renderam 4/7 para o Base, 5/7 para o pós-treinado e 5/7 para o PCBGo. O PCBGo usou Q4_K_M em CPU; os Qwen rodaram em BF16 na GPU. `pcb-09`, `diagnostico-07` e `fabricacao-emc-10` permanecem aguardando revisão humana.

A avaliação anterior e este ensaio mantêm o Qwen3.5-4B pós-treinado como candidato inicial à especialização e o Base como controle. A decisão sobre a adaptação deve vir de uma comparação posterior sob o mesmo protocolo de treino. A expansão para 1.000 exemplos segue como meta.

## Reprodução

36 testes automatizados aprovados. Os arquivos de reprodução estão em [DATASET_FACTORY.md](DATASET_FACTORY.md). Os logs, pesos e executáveis estão fora do Git. Resultados brutos das rodadas finais em `runs/electrobench-agent-base-confirmed-v1/`, `runs/electrobench-agent-post-final-v1/` e `runs/factory-spice-crosscheck-v1/`.
