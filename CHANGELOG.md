# Histórico de mudanças

## 2026-12-05 · Infraestrutura inicial

- CLI para diagnóstico CUDA/BF16, monitoramento, download fixado e ensaio local de treinamento.
- Configuração TOML, corpus pequeno autoral, telemetria por execução e verificação de restauração LoRA.
- Documentação, roadmap e testes automatizados.

## 2026-12-05 · Fase 2

- ElectroBench v1 congelado com 100 questões, avaliadores determinísticos, revisão humana por rubrica, retomada transacional e exportações Markdown, JSON e CSV.
- Linhas de base textuais dos dois Qwen, teste exploratório PCBGo e ensaios BF16 com 128, 256, 512 e 1.024 tokens reais.
- Inferência visual em oito amostras organizadas em pares, schema multimodal, regressão do LoRA textual e aceitação GGUF com projetor.

## 2026-12-05 · Fase 3

- Dataset Factory com registro de direitos, aquisição pontual, geradores e validação técnica, triagem bilíngue e release de 100 exemplos.
- Validação analítica em SI, checagem de dois circuitos no ngspice, exportação tokenizada do Qwen e catálogo de integrações futuras.
- ElectroBench-Agent v0.1 com 30 casos congelados e resultados locais dos dois checkpoints.

## 2026-12-05 · Fase 3.1

- Produção industrial com fila/retomada, geradores adicionais, Parquet, JSONL e triagem de grupos.
- Checkpoint de 1.000 e pool integral de 1.789 exemplos aprovados.
- Simulações ngspice, testes ERC e DRC do KiCad, contratos de ferramentas e bancada virtual ampliada.
- Ensaio sustentado com retomada do LoRA BF16 e regressão visual.

## 2026-12-05 · VORTEX e VORTEX Forge

- Projeto renomeado para VORTEX — Engineering Intelligence, com o mapa do ecossistema em `VORTEX.md`. O pacote e os diretórios continuam com os nomes anteriores.
- VORTEX Forge com geradores procedurais validados por solver Python e ngspice, importador de hardware aberto KiCad com controle de licença e orquestrador autônomo sobre a fila industrial.
- Execução `forge-v1` com 12.152 exemplos aprovados e releases de 1.000, 5.000, 10.000 e 12.152 verificadas.

## 2026-12-06 · VORTEX Forge v2

- Correções da revisão: meta e releases configuráveis, bloqueio antes da geração, isolamento da GPU, licença por artefato, netlists com contexto, `{{PROBE}}` preenchido com medições e `.gitignore` para manifestos.
- Famílias de expansão: PDN, lógica combinacional, FSM, registradores, operações de bit, roteamento em grade e trajetórias de ferramentas.
- Execução `forge-v2` com 51.890 exemplos aprovados e releases de 10.000, 25.000, 50.000 e 51.890.

## 2026-12-06 · VORTEX Forge v2.1 (consolidação)

- Trechos de netlist dimensionados pelo tokenizer real do E5 (orçamento de 500 tokens, encolhimento progressivo). Os 335 exemplos em quarentena foram recuperados: 362 netlists reais aprovadas, contra 117.
- `forge_audit.py`: diversidade por subdomínio e cruzamento treino/validação por família, projeto, repositório, topologia (Weisfeiler-Lehman) e template.
- A auditoria encontrou 1.246 topologias nos dois splits da `forge-v2`. O reagrupamento por topologia e por repositório zerou o vazamento na `forge-v2.1`, que tem 52.135 aprovados e releases de 50.000 e 52.135 verificadas.


## 2026-12-07 · Fase 4.2 (avaliação de arquitetura e raciocínio)

- `electronics_ai/phase42`: protocolo thinking com orçamento e encerramento forçado, backends HF e `llama-server`, veredito técnico separado da rubrica congelada, oráculo parser + ngspice, ferramentas `spice_dc`/`calculate`, sonda de capacidade e piloto de professor validado.
- ElectroBench dev-v2 (32 textuais + 10 de ferramentas) gerado e verificado por código, sem uso dos benchmarks privados.
- Qwen4-35B-A3B UD-IQ4_XS com llama.cpp b13041 compilado em ambiente isolado; resultados e recomendação em `docs/FASE42_QWEN4.md`.

## 2026-12-15 · Fase 4.3 · Treino com o corpus de conhecimento

- `electronics_ai.phase43`: pré-treino continuado com LoRA BF16 em trechos do corpus do Knowledge Pipeline, com replay do Forge. Reutiliza o treinador da Fase 4 e os avaliadores da Fase 4.1.
- Variantes K1–K4: só o corpus, mais replay, instrução de formato (780 exemplos reescritos) e recusas procedurais (400).
- K3: texto público 47/77 contra 44/77 do E0, erros de unidade de 19 para 5 e ferramentas de desenvolvimento 10/10, mas 3 falhas de permissão no público. K4: zero falhas de permissão, texto público 44/77. O E0 continua como referência. Relatório em `docs/FASE43_CONHECIMENTO.md`.
- K5: exemplos de fronteira com a mesma regra de permissão das recusas e 395 questões procedurais com e sem dado faltando. Texto público 47/77, informação insuficiente 10/10, zero falhas de permissão e estrutural 3/25. As ferramentas públicas continuam em 16/20.
- K6: 500 trajetórias procedurais de calculadora (uma e duas chamadas). Ferramentas de desenvolvimento 10/10, estrutural 5/25 com 4 respostas incompletas, texto público 45/77, informação insuficiente 10/10 e ferramentas públicas 17/20.
- L1: a receita do K6 em escala (Forge completo, 15.000 trechos do corpus, 28 M de tokens, 7,4 h na RTX 4070). Texto público 54/77, zero erros de unidade, ferramentas públicas 20/20, estrutural 8/25 sem respostas incompletas, informação insuficiente 10/10 e visão 7/8. Primeiro candidato que supera ou empata com o E0 em todas as partições.
- Confirmação independente `confirm-v1` (48 questões de texto e 22 de ferramentas, congeladas antes da avaliação): L1 25/48 e 22/22, contra 21/48 e 20/22 do E0, com erros de unidade de 13 para 3 e nenhuma regressão de categoria. O L1 passa a ser o modelo de trabalho.
- L1 com thinking: confirm-v1 com 48/48 técnico (45/48 estrito), text-development 19/20 e dev-v2-text 29/32 (E0: 44/48, 18/20, 27/32), com metade a um quarto dos tokens de raciocínio. Nas ferramentas o thinking piora o L1 (19/22 contra 22/22 sem thinking), por isso o modo é roteado por tipo de tarefa. Suítes `confirm-text` e `confirm-agent` adicionadas ao harness da Fase 4.2.
- T1: treino contínuo do L1 com 901 turnos de raciocínio verificados por rejection sampling, mais 2.400 linhas de replay. Com thinking, as ferramentas do confirm-v1 passam de 19/22 para 22/22. O resto fica igual ou melhor (confirm-text off de 25 para 27, dev-v2-text think de 29 para 30). O T1 é o novo modelo de trabalho. `phase4_train` ganha `init_adapter` para treino contínuo.
- confirm-v2 (143 casos) e confirm-v3 (519 casos: 419 de texto e 100 de ferramentas), congelados antes da avaliação. T1 com thinking: texto 408/419 estrito (L1 402, p = 0,21) e ferramentas 87/100 (L1 73, p = 0,0005). Sem thinking: texto T1 166, L1 167 e E0 120 (p < 10⁻⁹), ferramentas T1 91, L1 96 e E0 87. Defeito aberto: nas sequências de três chamadas, o T1 emite leituras paralelas no mesmo turno.
- confirm-v4 (72 casos de ferramentas, 40 de sequência), congelado antes do T2. T2: treino contínuo do T1 com 2.512 turnos verificados, uma chamada por turno, com e sem thinking (`electronics_ai/phase43_t2.py`, 35 min). No confirm-v4: 66/72 com thinking (T1 44, p < 10⁻⁶) e 59/72 sem (T1 51, p = 0,008), erros de parsing de 21 para 0. Texto igual ao T1. O T2 passa a ser o modelo de trabalho. Pendente: unidade na linha `Final` em 7 casos do confirm-v3.
- confirm-v5 (80 casos de ferramentas, 32 de sequência), congelado antes do T3. T3: treino contínuo do T2 com 2.747 turnos verificados (`electronics_ai/phase43_t3.py`, 49 min). No confirm-v5, empate com o T2: 74 contra 75/80 com thinking e 73 contra 73/80 sem. No confirm-v3, os erros de unidade ou `OK` no `Final` caem de 6 para 2 (93 contra 90/100). Nenhuma regressão. O T2 continua como modelo de trabalho. Defeito aberto: leituras puladas antes de `divider_output`.
