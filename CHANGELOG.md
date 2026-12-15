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

## 2026-12-06 · VORTEX Knowledge Pipeline

- `electronics_ai/knowledge/`: descoberta (seeds, sitemaps, páginas de links e API OpenStax), aquisição com robots.txt, limites por host e requisições condicionais, cache endereçado por hash, leitor de PDF em Python puro, extração de texto, tabelas, fórmulas, figuras e sumário com página, classificação, quase-duplicatas por SimHash, controle de qualidade, checkpoints e relatórios.
- Catálogo de 16 fontes (`datasets/knowledge/sources.json`) e decisões de licença por fonte, finalidade e revisão (`decisions.json`). Coleções independentes para RAG, CPT, SFT, multimodal e quarentena.
- Piloto de 100 documentos: 91 baixados, 5.041 páginas e 24 documentos liberados para RAG (4.048 chunks). Os 67 documentos de fabricantes ficaram em quarentena até a decisão de licença. Reprocessamento reprodutível byte a byte.

## 2026-12-06 · Knowledge Pipeline: poppler e expansão para 1.000

- Backend de PDF com poppler 22.02 portátil (`knowledge/poppler.py`, subprocessos com limites). Comparado ao leitor próprio, extrai em 2,4 vezes menos CPU, encontra mais tabelas, fórmulas e figuras e zera os glifos sem Unicode. Também junta equações empilhadas e subscritos e renderiza as páginas com esquemáticos para a coleção multimodal. O leitor próprio continua como fallback.
- Sitemaps sem namespace (TI), amostragem determinística por hash e seleção com teto de 30 % por fonte. Novas fontes: TI reference designs, TI datasheets e 21 cursos de EE do MIT OCW.
- Expansão para 1.000: 989 documentos, 29.548 páginas e zero erros. RAG cresceu para 240 documentos (6.073 chunks). Os 729 documentos de fabricantes aguardam decisão de licença.
- Revisão de licenças: os termos da TI, da Altium e da Espressif proíbem scraping, e essas fontes foram pausadas (documentos mantidos em revisão). NXP e onsemi tiveram CPT, SFT, multimodal e redistribuição negados em `decisions.json`.
- Fontes abertas: ModEL, *Lessons In Electric Circuits* e *Lessons In Industrial Instrumentation* (Kuphaldt, CC BY 4.0, 176 documentos). Com o uso pessoal declarado, NXP e onsemi entram no RAG, mas não no treinamento. Coleções: RAG 682 documentos (47.533 chunks), CPT 186, SFT 186 (35.625 unidades).
- MIT OCW liberado para CPT e SFT por decisão de uso pessoal: CPT e SFT com 399 documentos (42.537 unidades de SFT). Mudanças no catálogo ou nas decisões agora reavaliam também os documentos já exportados.

## 2026-12-07 · Knowledge Pipeline: permissões e expansão industrial

- Perfil `personal-noncommercial`: licenças SA, NC e copyleft liberam treinamento para uso pessoal, sem jamais anular proibições expressas. Decisões revistas: onsemi liberado para treinamento, NXP só RAG, cópias da TI, Altium e Espressif feitas por robô negadas, com o `inbox` manual como canal autorizado.
- Livro-razão de permissões por documento, hash, revisão e finalidade.
- OCR com Tesseract portátil nas páginas escaneadas, com confiança por página.
- Adaptadores `git`, `inbox`, `openalex` e `doaj`, e extração de reStructuredText/Markdown e de símbolos KiCad. Novas fontes: OpenAlex, Zephyr, ESP-IDF, SkyWater PDK, KiCad symbols e TU Delft.
- Catálogo com 31.639 referências. Acervo com 8.552 documentos, 6.119 em CPT e 3.645 multimodais.

## 2026-12-14 · Knowledge Pipeline: ampliação, importações e decisão do responsável

- Hosts revistos por robots.txt e termos: MDPI, IAES ijpeds/ijape, Atlantis Press e KTU liberados. IEEE, IOP, ScienceDirect, SpringerOpen, Research Square, Wiley e Hindawi continuam fora do download automático.
- Fonte `openalex-ee-hosts` (passadas Springer Nature, Frontiers e Zenodo, sem a passada geral), adaptador `arxiv_match` (cópias autorizadas no arXiv por DOI, com título conferido no OAI-PMH, 208 documentos) e `Client.post_json`. Também: novas tentativas para JSON truncado do OpenAlex, 413 de volta à fila quando o `max_mb` aumenta e referências promovidas a candidato contadas uma só vez.
- Inbox com `_meta.json` e `acquired_by`. Importações `ti-manual` (86), `ti-bulk` (3.924) e `articles-bulk` (2.392), com a procedência automatizada registrada como tal.
- `owner_override`: o responsável liberou todo o acervo para treinamento pessoal. A base anterior fica no livro-razão, e a redistribuição continua negada.
- Acervo com 24.491 documentos (542.502 páginas): RAG 24.243, CPT 24.224, SFT 24.243 (1,12 milhão de unidades), multimodal 21.078 e quarentena 124.
