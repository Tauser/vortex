# Fase 3.1 · Fontes, segregação e avaliação final

A auditoria de 5 de dezembro de 2026 registrou 15 fontes e fixou 12 revisões imutáveis por metadados públicos dos mantenedores. O catálogo documenta licença declarada, procedência, finalidade e verificações por artefato. Esta rodada examinou metadados, termos e amostras públicas dos cards. A aquisição industrial de conteúdo externo permanece pendente de aprovação no nível do artefato. [Catálogo versionado](../datasets/factory/industrial/sources.json)

## Fontes e usos propostos

| Fonte | Evidência e licença | Uso e condições de admissão |
| --- | --- | --- |
| OpenROAD EDA-Corpus | CC BY 4.0 no repositório | Candidato SFT agentic ou RAG. Separar material humano e aumentado, verificar componentes transitivos de OpenROAD e reproduzir scripts em workspace descartável. [Repositório e licença](https://github.com/OpenROAD-Assistant/EDA-Corpus) |
| AnalogGenie | MIT declarado no card dos arrays processados | Quarentena para revisão de origem, splits, vocabulário de netlists e cobertura de validação. Os arrays são candidatos a estudo de topologia após a auditoria. [Card](https://huggingface.co/datasets/JianGao666/AnalogGenie) |
| AnalogGym e SGAnalog | BSD-3-Clause no AnalogGym e Apache-2.0 declarado para o benchmark SGAnalog, com registro de atribuições | Reservar para avaliação externa. Registrar PDK, versão do ngspice, falhas e cobertura. O AnalogGym pede ngspice 42 ou superior para as suas tarefas. [AnalogGym](https://github.com/CODA-Team/AnalogGym) · [SGAnalog](https://github.com/Li-Yueting/SGAnalog) |
| CircuitNet | BSD-3-Clause declarado no card e metadados distintos por subset | Quarentena por origem/licenças e detalhes dos artefatos. VLSI de congestionamento, IR drop e temporização. Considerar CPT representacional após inspeção de subset e correções DEF. [Card](https://huggingface.co/datasets/CircuitNet/CircuitNet) · [Dados e formatos](https://circuitnet.github.io/intro/download.html) |
| PCBench de roteamento | Arquivos KiCad, JSON, metadados e visualizações de 164 projetos | Quarentena, com decisão de integração por placa e licença upstream. Colocar augments sob a mesma família. [Descrição e arquivos](https://github.com/PCBench/PCBench) |
| PCBSchemaGen e Analog Design Bench | PCBSchemaGen declara MIT e publica as tarefas em `test`. Analog Design Bench indica Apache-2.0 para software e CC BY-NC 4.0 para o conteúdo | Avaliação externa reservada. Respeitar o pedido de exclusão do treino e o canário do Analog Design Bench. [PCBSchemaGen](https://huggingface.co/datasets/Hzou9/PCBSchemaGen-Benchmarks#license) · [Analog Design Bench](https://huggingface.co/datasets/Arcadia-2026/analog-design-bench) |
| KiCad Netlist SFT Dataset | Apache-2.0 declarado no card, netlists com fontes upstream por registro | Quarentena até verificar licença/commit de cada projeto, dependências, possíveis interseções com avaliações públicas e execução das trajetórias SKiDL. [Card e linhas de origem](https://huggingface.co/datasets/AbijahKaj/kicad-netlist-sft-dataset) |
| NVIDIA CDF PCB USD e Antmicro Artix DC-SCM | Derivados OpenUSD em CC BY 4.0; CAD upstream Apache-2.0 | Candidatos para pesquisa visual e RAG. Vincular CAD e renders ao mesmo grupo de origem. Atribuir autores e distinguir valores geométricos derivados de medições. [NVIDIA](https://huggingface.co/datasets/nvidia/cdf-pcb-usd-dataset#licenseterms-of-use) · [Licença upstream](https://github.com/antmicro/artix-dc-scm/blob/b9856f78179fce0739a4955dd4ed5f912619efe6/LICENSE) |
| CAD do Raspberry Pi Pico e Pico SDK Examples | Concessão ampla para os arquivos CAD Pico/Pico H especificados. BSD-3-Clause no repositório de exemplos | Candidatos sob escopo de arquivo. Fixar versão, avaliar dependências de exemplos e validar o importador do CAD. [CAD e condições](https://datasheets.raspberrypi.org/pico/pico_datasheet.pdf#page=6) · [Pico Examples](https://github.com/raspberrypi/pico-examples/blob/0d62f75bafc2c8120d3276c3343d1a9195e909e9/LICENSE.TXT) |
| Texas Instruments e KiCad | TI publica condições que restringem extração e reuso; a documentação KiCad oferece GPL-3.0+ ou CC BY 3.0+, com termos distintos para bibliotecas | TI em quarentena. Expandir KiCad por documento e atribuição, com licença e hash próprios. [Termos TI](https://www.ti.com/en-us/legal/terms-conditions/terms-of-use) · [Licenças KiCad](https://www.kicad.org/about/licenses/) |

SFT requer pares ou trajetórias com verificação técnica e revisão de procedência. CPT usa um corpus bruto separado, deduplicado, licenciado para a finalidade e com validação de formatos. RAG usa índices versionados, escopo de consulta e atribuição por artefato. Planejar revisões e armazenamento por finalidade deixa remoção e reindexação rastreáveis.

## Estratégias a comparar na Fase 4

- Usar o Qwen pós-treinado intacto como controle e comparar SFT LoRA BF16 com subconjuntos por família. Fixar seed, revisão, parâmetros, política de máscaras e critérios de regressão. Medir também tokens supervisionados, pois volumes equivalentes em exemplos podem aportar sinais diferentes. [PEFT LoRA](https://huggingface.co/docs/peft/main/package_reference/lora) · [TRL SFT](https://huggingface.co/docs/trl/main/sft_trainer)
- Testar mistura equilibrada de domínios e eventual replay de exemplos gerais autorizados com o mesmo orçamento de tokens para isolar regressão. Usar uma segunda etapa agentic somente em experimento comparativo, medindo chamada, execução e interpretação separadamente.
- Reservar *continued pretraining* para corpus documental aprovado e uma comparação própria. A literatura demonstra a metodologia em outros domínios e modelos. Sua eficácia para eletrônica e Qwen permanece uma hipótese experimental. [Gururangan et al., ACL 2020](https://aclanthology.org/2020.acl-main.740/)

## Novo conjunto final

Foram selados 24 casos autorais independentes, com quatro em cada um dos seis domínios, metade em português e metade em inglês. O auditor verificou IDs, famílias e unicidade dos enunciados, com zero coincidências exatas contra o ElectroBench textual anterior e a release v1. Os casos não foram usados para seleção, treino ou pontuação de modelos nesta fase.

Os enunciados, referências, rubricas e manifesto privado estão em `runs/factory31-heldout/`, ignorado pelo Git. O diretório é 0700 e os arquivos de avaliação são 0600. Este isolamento é do filesystem e permite acesso ao proprietário da conta local. Só a auditoria de avaliação deve abrir os casos. O índice versionado contém IDs, famílias e hashes dos enunciados normalizados e das suas formas estruturais. [Índice para triagem](../datasets/factory/industrial/heldout_index.json)

```sh
.venv/bin/python runs/factory31-heldout/seal.py verify
```


## Auditoria de sobreposição nas exportações finais

A auditoria comparou os 24 enunciados privados apenas com os enunciados dos registros aprovados, sem carregar gabaritos no encoder. Usou hashes de texto e forma, famílias de origem, Jaccard estrutural e `intfloat/multilingual-e5-small` na revisão `614241f622f53c4eeff9890bdc4f31cfecc418b3`. A revisão manual abrangeu todos os pares com cosseno a partir de 0,920. Os limiares fortes foram cosseno 0,955 e Jaccard estrutural 0,84.

| Exportação | Registros | Diretos | Fortes | Pares revisados | Cosseno máximo | SHA-256 do manifesto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | 1.000 | 0 | 0 | 6 | 0,927464 | `19d99005c9291050a4983bb9e027b82e6cdac8aae5bd51fb70dda0f288779f7c` |
| Integral | 1.638 | 0 | 0 | 18 | 0,946447 | `db5288e9b7a5a300036b4705c4260e911f6911cee8f24a82b349504b923d597d` |

Os 12 pares adicionais da exportação integral compartilham relações físicas na geometria de fabricação de PCB. A revisão distinguiu cálculo direto de uma razão geométrica e dimensionamento inverso sujeito a um limite. Entre os seis pares do A, a maior proximidade também compartilha uma relação física, com objetivos de engenharia distintos. O Jaccard estrutural máximo nos 18 pares foi 0,106383. Os detalhes permanecem nos relatórios privados `final-release-overlap.json` e `full-release-overlap.json`. Cada nova exportação exige nova triagem pelo manifesto dos candidatos.

## Auditoria da rodada ampliada

A rodada ampliada foi comparada aos mesmos 24 casos privados, com o encoder e os limiares anteriores. A exportação ampliada de 1.000 registros é uma versão distinta do conjunto A original.

| Exportação ampliada | Registros | Diretos | Fortes | Pares revisados | Cosseno máximo | SHA-256 do manifesto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Seleção | 1.000 | 0 | 0 | 5 | 0,925623 | `87716d9dc8b1da6de77ac931b71172ad3ccf7718f626abd1a574900b7f75ed29` |
| Integral | 1.789 | 0 | 0 | 18 | 0,946447 | `5cb38616d6e5594c774dc2a5f7fd5dfc5885bd98f8adc21c6d05f49d74439159` |

Os 18 pares da integral são os mesmos da rodada de 1.638 e os 5 da seleção já constavam nessa revisão. O Jaccard estrutural máximo na integral permaneceu em 0,106383. Os relatórios privados são `expanded-1000-overlap.json` e `expanded-1789-overlap.json`.

## Validação ngspice

O ngspice 36 aprovou 40 de 40 fixtures geradas pelo código e 80 de 80 métricas comparadas com referências analíticas. A suíte cobriu 12 casos DC, 16 AC e 12 transientes, incluindo 9 defeitos controlados e 8 combinações extremas de tolerância. As referências usam leis de circuito DC, fasores complexos RLC e a resposta de primeira ordem RL. Os resultados cobrem o comportamento elétrico dos modelos lineares ideais nessas condições. O relatório `runs/factory31-spice-final/report.json` registra os resultados e hashes dos netlists e logs. [Implementação](../electronics_ai/factory/industrial_spice.py)
