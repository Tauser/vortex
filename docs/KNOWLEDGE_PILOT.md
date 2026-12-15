# VORTEX Knowledge Pipeline · piloto de 100 e expansão para 1.000 documentos

Execução local no WSL2 em 6 de dezembro de 2026, em processo independente (`setsid`/`nohup`), só em CPU, com 6 processos de extração e uma thread por host. Os dados ficam em `runs/knowledge-pilot`, fora do Git. O comando e a arquitetura estão em [KNOWLEDGE_PIPELINE.md](KNOWLEDGE_PIPELINE.md).

```sh
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --limit 100 --workers 6
```

## Aquisição

| Indicador | Valor |
| --- | ---: |
| Candidatos descobertos (11 fontes ativas, 5 desativadas com motivo) | 772 |
| Selecionados (rodízio entre fontes e tipos, com cotas) | 100 |
| Baixados | 91 (258 MB) |
| Bloqueados por robots.txt | 6 (Microchip, Nexperia, Würth: robots.txt responde 403) |
| Rejeitados | 3 (2 números de literatura TI inexistentes: 404; 1 livro OpenStax de 263 MB acima do limite de 250 MB) |
| Tempo total da primeira execução | ≈ 5 min, limitado pelos intervalos por host (3 a 10 s) |

O `Crawl-delay` de cada host foi respeitado (10 s na Espressif e na onsemi). Nenhuma requisição saiu de um host com robots.txt ilegível ou proibitivo. A única exceção foi registrada no catálogo com justificativa: `assets.openstax.org` é um bucket S3 que responde ao robots.txt com 403 `AccessDenied` (arquivo inexistente). Para esse host, o 403 é lido como "indisponível", conforme a RFC 9309 §2.3.1.3. Os PDFs desse host são os downloads oficiais listados pela API da editora.

## Extração

| Indicador | Valor |
| --- | ---: |
| Documentos extraídos | 91 (72 PDF, 19 HTML) |
| Páginas | 5.041 (máximo de 875 num livro) |
| Caracteres | 11,3 milhões |
| Tempo de CPU de extração | 103 s no total, 20,7 s no maior documento |
| Tabelas | 1.175 |
| Fórmulas | 3.618 |
| Figuras com legenda e página | 3.641 |
| Número de documento identificado | 39 |
| Revisão identificada | 38 |
| Reprovados no controle de qualidade | 0 (1 sinalizado por palavras coladas, nota 0,8) |

Tipos: 40 application notes, 19 documentações de EDA, 12 materiais de curso, 7 manuais, 6 datasheets, 6 livros e guias e 1 reference design. Domínios principais: analógica 19, embarcados 19, layout de PCB 13, potência 12, ferramentas EDA 10, fundamentos 7, térmica 6, passivos 2, RF 1, interfaces 1 e não classificado 1.

## Licenciamento e coleções

| Coleção | Documentos | Conteúdo exportado |
| --- | ---: | --- |
| RAG | 24 | 4.048 chunks com página e seção |
| Continued pretraining | 10 | texto integral por página |
| SFT | 10 | 700 unidades (fórmulas e tabelas ancoradas em página) |
| Multimodal | 0 | nenhuma fonte tem multimodal liberado |
| Quarentena | 67 | todos os documentos de fabricantes |

| Fonte | Documentos | Coleções | Base da decisão |
| --- | ---: | --- | --- |
| KiCad docs | 9 | RAG, CPT, SFT | GPL-3.0+ ou CC BY 3.0+, aviso conferido em cada página |
| OpenStax *Physics* | 1 | RAG, CPT, SFT | CC BY 4.0 declarado pela API da editora |
| OpenStax *University Physics* 2 e 3 | 2 | RAG | CC BY-NC-SA 4.0: CPT e SFT ficam em revisão |
| MIT OCW 6.002 e 6.012 | 12 | RAG | CC BY-NC-SA 4.0, conferido na página de cada recurso |
| TI, onsemi, NXP, Espressif, Altium | 67 | quarentena | nenhuma licença concede uso: `store`/`rag` em revisão até decisão humana |

Avisos encontrados nos documentos: o aviso da TI que restringe o uso a projetos com produtos TI (8), "reproduction prohibited" (9), "all rights reserved" (9), licença não comercial (2). Três avisos de "may not be reproduced" nos livros OpenStax foram reconhecidos como exceção de marca (nomes e logotipos fora da licença) e não restringiram o conteúdo.

Para liberar documentos de fabricantes para consulta interna via RAG, registre a decisão em `datasets/knowledge/decisions.json` (fonte, finalidade, revisão opcional, responsável, data, justificativa e evidência) e reexecute `route`/`export`. Nada precisa ser baixado de novo.

## Problemas encontrados e corrigidos durante a validação

A primeira execução (preservada em `runs/knowledge-pilot-r1`) expôs problemas que foram corrigidos antes da execução final:

| Problema | Correção |
| --- | --- |
| A Altium lista a mesma página em 12 idiomas no sitemap, e o detector de idioma confundia russo, polonês, francês e italiano | Filtro de URL só para a versão em inglês e detecção de cirílico, francês, italiano e polonês |
| Revisões falsas ("s", "3", "e") e ano do carimbo de copyright (2026) no lugar da data do documento | Expressão de revisão sensível a maiúsculas, prioridade a "Revised …" e exclusão dos anos de copyright |
| `SPRA953` não reconhecido | Padrão geral da literatura TI (`S` + 3 letras + 3–4 dígitos + revisão) |
| A tabela de marcas d'água da Espressif ("Draft \| Confidential") era lida como documento confidencial | Só marcações explícitas contam ("company confidential", "under NDA"…) |
| Os PDFs do OCW não trazem a licença, que só aparece na página do recurso | O adaptador `links` grava a evidência de licença da página de destino e o título dela |
| A exceção de marca do OpenStax bloqueava CPT e SFT de um livro CC BY | Contexto de marca, logotipo ou nome desconsidera o aviso, que fica registrado como `carve_out` |
| Reprocessar o mesmo acervo dava manifestos diferentes: o desempate do número de documento dependia da semente de hash de cada processo | Desempate determinístico (número na URL, depois frequência, depois primeira ocorrência). Três reprocessamentos seguidos agora geram manifestos byte a byte idênticos |

## Reprodução e retomada

- `--reextract` reprocessa todos os blobs guardados (extração, deduplicação, roteamento e exportação) em ≈ 22 s de relógio para os 91 documentos, sem rede. Três reprocessamentos consecutivos produziram o mesmo `collections/manifest.json`.
- Uma segunda execução de `run` sobre a mesma pasta não faz nenhuma requisição de documento: tudo já está no checkpoint. Isso é coberto por `tests/test_knowledge.py`.
- `events.jsonl` guarda 1.424 eventos (descoberta, download, robots, extração, duplicatas, estágios).

## Extração profissional com poppler

O piloto foi reprocessado (`--reextract`, sem rede) com o backend poppler 22.02 portátil, autorizado em 6/12/2026, para comparar com o leitor próprio. Os relatórios ficam em `runs/knowledge-pilot/report-purepython.json` e `report-poppler-100.json`.

| Indicador (91 documentos) | Python puro | Poppler |
| --- | ---: | ---: |
| Tempo de CPU de extração | 103,1 s | 43,8 s |
| Maior documento | 20,7 s | 6,8 s |
| Tabelas | 1.175 | 1.468 |
| Fórmulas | 3.618 | 3.853 |
| Figuras com legenda e página | 3.641 | 3.864 |
| Documentos com mais de 0,5 % de glifos sem Unicode | 6 | 0 |

O roteamento não mudou (RAG 24, CPT 10, SFT 10, quarentena 67). A ordem de leitura do poppler junta as equações empilhadas numeradas. Na SLVA477, por exemplo, sai `I_MAXOUT = I_LIM(min) - ⏎ ΔI_L ⏎ 2 ⏎ (3)`, e os subscritos são reconstruídos pelas caixas de palavras. O leitor próprio continua como fallback.

## Expansão para 1.000 documentos

Mesma pasta, seleção cumulativa, 8 processos de extração. A execução foi independente da sessão, com log em `runs/knowledge-1000b.log` e relatório em `runs/knowledge-pilot/report-1000.json`.

```sh
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot discover --refresh
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --limit 1000 --workers 8
```

| Indicador | Valor |
| --- | ---: |
| Candidatos descobertos | 6.466 |
| Selecionados / baixados | 1.000 / 989 (1,2 GB) |
| Bloqueados por robots.txt / rejeitados / conteúdo duplicado | 6 / 3 / 2 |
| Páginas / caracteres | 29.548 / 52,8 milhões |
| CPU de extração | 291 s no total, 8,4 s no maior documento |
| Tempo de relógio | 38 min, limitado pelos intervalos por host |
| Erros de download ou extração | 0 |

A TI passou a ser descoberta pelos sitemaps oficiais de literatura e datasheets. Eles não declaram o namespace XML, o que exigiu ajustar o parser. A amostragem por hash evita pegar só os primeiros documentos em ordem alfabética.

| Fonte | Documentos | Coleções |
| --- | ---: | --- |
| MIT OCW (21 cursos de EE) | 246 | 228 RAG, 3 quarentena, 15 duplicatas |
| TI application notes | 203 | quarentena |
| onsemi | 146 | quarentena |
| NXP | 125 | quarentena |
| TI datasheets | 104 | quarentena |
| TI reference designs | 85 | quarentena |
| Altium | 58 | quarentena |
| Espressif | 10 | quarentena |
| KiCad docs | 9 | RAG, CPT, SFT |
| OpenStax | 3 | RAG (1 também CPT e SFT) |

Tipos: 419 application notes, 245 materiais de curso, 127 datasheets, 89 reference designs, 67 documentações de EDA, 27 manuais e 15 livros. Domínios: analógica 227, potência 161, embarcados 150, fundamentos 86, passivos e magnéticos 83, EDA 54, layout 47, interfaces 35, motores 31, RF 29, térmica 19, conversão de dados 17, sensores 16, EMC 14 e 20 não classificados.

Coleções exportadas: RAG 240 documentos e 6.073 chunks; CPT 10; SFT 10 (728 unidades); multimodal 0; quarentena 732. Motivos da quarentena: licença (729 sem `store` permitido), 17 duplicatas e 11 por qualidade (22 com `needs-ocr` e 20 com `too-little-text`, sobretudo slides escaneados do OCW).

O acervo cresceu 11 vezes, mas a parte utilizável para treino não mudou: CPT e SFT dependem de licenças abertas que permitam essas finalidades, e o OCW (CC BY-NC-SA) libera só RAG. Os 729 documentos de fabricantes estão baixados, extraídos e prontos. Para liberá-los, basta registrar decisões em `decisions.json` e rodar `route`/`export`, sem baixar nada de novo.

## Revisão de licenças dos fabricantes (6/12/2026)

Os termos de uso dos sites foram lidos (URLs e trechos em `datasets/knowledge/sources.json`, campo `terms`), e as decisões do responsável pelo projeto foram registradas:

| Fonte | O que os termos dizem | Decisão |
| --- | --- | --- |
| TI (3 fontes, 392 documentos) | Só uso pessoal ou não comercial, sem modificação; proíbe "data mining, robots, or similar data scraping" | Fontes pausadas (`adapter.type = disabled`, configuração anterior guardada em `previous`). Documentos mantidos em quarentena para análise jurídica |
| Altium (58) | Proíbe cópia, espelhamento e "data scraping" sem consentimento | Pausada, documentos mantidos em revisão |
| Espressif (10) | Proíbe "scraping the Services without our prior consent" e uso comercial | Pausada, documentos mantidos em revisão |
| NXP (125) | Reprodução só para uso pessoal não comercial; os termos do servidor MCP proíbem usar a documentação "to train AI systems or models" | `store` e `rag` liberados (uso pessoal declarado); `cpt`, `sft`, `multimodal` e `redistribute` negados |
| onsemi (144) | Só uma cópia para uso pessoal não comercial | Idem NXP |

O responsável declarou que o VORTEX é de uso pessoal e não comercial. Isso libera a consulta local (RAG) dos documentos da NXP e da onsemi, mas não o treinamento: a NXP o proíbe expressamente, e a onsemi só autoriza guardar uma cópia. TI, Altium e Espressif continuam pausadas, porque os termos proíbem a coleta automatizada, seja qual for o uso. Na escala de 10.000, as fontes pausadas não recebem novas requisições. O robots.txt sozinho não basta para autorizar coleta, e os termos de cada nova fonte precisam ser lidos antes de ativá-la.

## Fontes com licença aberta (Kuphaldt)

Três obras de Tony R. Kuphaldt, hospedadas na ibiblio (biblioteca digital pública), com o robots.txt permitindo e `Crawl-delay` de 2 s respeitado. A licença foi conferida dentro de cada PDF (`verify_pattern`).

| Fonte | Documentos | Páginas | Licença | Coleções |
| --- | ---: | ---: | --- | --- |
| ModEL (Modular Electronics Learning) | 169 módulos | 23.170 | CC BY 4.0, apêndice de cada módulo | RAG, CPT, SFT |
| *Lessons In Electric Circuits* (6 volumes) | 6 | 2.779 | CC BY 4.0, apêndice A3 | RAG, CPT, SFT |
| *Lessons In Industrial Instrumentation* | 1 | 3.311 | CC BY 4.0 | RAG, CPT, SFT |

Os PDFs de cronograma de curso (`ietti*`) e os esquemáticos avulsos (`apps/`) ficaram de fora porque não trazem a licença no arquivo. Sete módulos tiveram a conexão encerrada pelo servidor e foram baixados na nova tentativa automática.

### Acervo depois das fontes abertas e da decisão de uso pessoal

| Coleção | Antes | Agora |
| --- | ---: | ---: |
| RAG | 240 documentos, 6.073 chunks | **682 documentos, 47.533 chunks** |
| CPT | 10 documentos | **186 documentos** |
| SFT | 10 documentos, 728 unidades | **186 documentos, 35.625 unidades** |
| Quarentena | 732 | 466 (TI 392, Altium 58, Espressif 10, mais duplicatas e reprovados) |

O acervo tem 1.165 documentos e 58.808 páginas, e o relatório fica em `runs/knowledge-pilot/report-open.json`. A política ganhou a entrada `CC-BY-1.0`, equivalente às outras versões CC BY, e um teste garante que só CC BY e Apache liberam CPT e SFT, ao contrário de CC BY-SA e CC BY-NC-SA.

### MIT OCW liberado para treinamento (uso pessoal)

O OCW é CC BY-NC-SA 4.0, e a política padrão o limita a RAG. Com o uso pessoal declarado, o responsável liberou `cpt` e `sft` em `decisions.json`. A justificativa registrada diz que o modelo e os dados derivados não são distribuídos. Se isso mudar, o "compartilha igual" exige publicar as adaptações sob a mesma licença, e a decisão precisa ser revista.

| Coleção | Antes | Agora |
| --- | ---: | ---: |
| CPT | 186 | **399** |
| SFT | 186 documentos, 35.625 unidades | **399 documentos, 42.537 unidades** |

Entraram 213 dos 228 documentos do OCW. Os outros 15 trazem "all rights reserved" no próprio arquivo (material de terceiros nas notas de aula) e continuam só no RAG, porque um aviso no documento só pode restringir.

Essa decisão expôs um defeito: mudar o catálogo ou as decisões e rodar `route` não reavaliava documentos já exportados. Agora o pipeline guarda o hash do catálogo e das decisões usado no último roteamento (`routed_catalog_sha256`). Quando o hash muda, todos os documentos são reavaliados. O teste de ponta a ponta cobre esse caso.

## Revisão de permissões e expansão industrial (6–7/12/2026)

Premissa do responsável: o VORTEX é de uso exclusivamente pessoal, privado e local, sem finalidade comercial e sem redistribuir dados, documentos ou pesos. "Professional" se refere à competência técnica. O catálogo registra isso em `use_profile: personal-noncommercial` (ver [KNOWLEDGE_PIPELINE.md](KNOWLEDGE_PIPELINE.md#perfil-de-uso-e-finalidades)).

### Reavaliação dos documentos de fabricantes

| Fonte | Antes | Agora | Base |
| --- | --- | --- | --- |
| onsemi | store, rag | **store, rag, cpt, sft, multimodal** | os termos não proíbem IA nem robôs. Uma cópia pessoal é permitida |
| NXP | store, rag | store, rag | os termos dizem "You may not use the NXP documentation ... to train AI". A proibição expressa é respeitada |
| TI, Altium, Espressif (cópias do robô) | review | store em revisão. rag e treinamento negados | os termos proíbem robôs. Os arquivos ficam, mas a aquisição foi indevida |
| TI por canal autorizado (`ti-manual`) | — | store, rag | download manual para `inbox/ti-manual/`. O aviso da TI no documento limita o uso |
| MIT OCW | rag (cpt/sft por decisão) | rag, cpt, sft, multimodal | perfil pessoal (NC-SA cumprido sem distribuição) |

Dos 729 documentos de fabricantes em quarentena, 309 (onsemi) foram para treinamento. A NXP (1.566 documentos) ficou no RAG pessoal. Os 450 da TI, Altium e Espressif continuam em quarentena e voltam pelo `inbox` quando o responsável baixar os arquivos à mão. Nenhum fabricante ficou bloqueado por inteiro.

### Novas fontes e adaptadores

| Fonte | Canal | Licença | RAG | CPT | Multimodal |
| --- | --- | --- | ---: | ---: | ---: |
| OpenAlex (37 tópicos de EE, mais a passada arXiv) | API + PDF em hosts revisados (arXiv, Nature/Springer TDM, Zenodo, Frontiers) | CC por documento | 2.294 | 2.279 | 2.250 |
| Zephyr RTOS (docs e boards) | git `--depth 1` esparso | Apache-2.0 | 2.098 | 2.090 | 465 |
| ESP-IDF (docs/en) | git | Apache-2.0 | 416 | 416 | 90 |
| KiCad symbols 9.0.9.1 | git | CC BY-SA 4.0 | 217 | 217 | — |
| SkyWater PDK | git | Apache-2.0 | 67 | 67 | 3 |
| TU Delft Open Textbooks | página do catálogo, licença lida na página da editora | CC BY / BY-NC-SA | 12 | 11 | 11 |

A API do DOAJ responde 403 a este cliente e a fonte ficou `disabled` com o motivo. O OpenAlex sem chave só pagina por número (`page=N`); com cursor, responde 401 depois da primeira página. A cota gratuita bastou, e nenhuma API paga foi usada. Obras em MDPI, IOP e ScienceDirect (robots.txt proíbe) e em IEEE e Wiley (termos não revisados) entram só como referência catalogada, sem download.

### OCR

O Tesseract 4.1.1 portátil leu 931 páginas em 216 documentos, com confiança média de 65,6. Os documentos `needs-ocr` caíram de 22 para 2. Outros 77 têm `low-ocr-confidence` (< 60) e são marcados na qualidade. O texto do poppler é sempre o primeiro, e o OCR só substitui uma página quando traz mais texto.

### Resultado

| | Antes da missão | Agora |
| --- | ---: | ---: |
| Catálogo (referências + candidatos) | não separado | **31.639** (19.443 só referência, 12.196 candidatos) |
| Documentos processados | 1.165 (58.808 páginas) | **8.552 (292.077 páginas)** |
| RAG | 682 documentos, 47.533 chunks | **7.733 documentos, 332.143 chunks** |
| CPT | 399 | **6.119** |
| SFT | 399 documentos, 42.537 unidades | **6.123 documentos, 216.072 unidades** |
| Multimodal | 0 | **3.645 documentos, 36.351 figuras** |
| Quarentena | 466 | 762 |
| Livro-razão de permissões | — | 8.550 registros |

As metas foram cumpridas: mais de 10.000 referências (31.639) e mais de 1.000 documentos novos elegíveis para treinamento (5.720). Os 3.625 candidatos ainda pendentes são todos URLs da TI (`ti`, `ti-datasheets`, `ti-reference-designs`) descobertas pelo robô antes da pausa. Como os termos da TI proíbem robôs, eles não serão baixados, e a seleção parou em 8.571 de 9.000. As demais fontes foram processadas por inteiro. O conteúdo da TI só entra pelo `inbox` manual.

Na quarentena, 177 documentos do OpenAlex têm a licença CC declarada só nos metadados, sem confirmação no texto nem host autoritativo. Ficam em revisão por desenho.

Relatório: `runs/knowledge-pilot/report-industrial.json`. Execuções: `runs/knowledge-industrial.log` e `runs/knowledge-industrial2.log`. Tudo rodou em CPU (`CUDA_VISIBLE_DEVICES=`), e a worktree do Codex não foi tocada.

### Próximos passos para 100.000

- Uma chave gratuita do OpenAlex habilita a paginação por cursor. Exige um e-mail, que o responsável precisa fornecer.
- Fontes ainda não ativadas: CERN OHWR e projetos OSHW (licenças CERN-OHL já estão na política), modelos SPICE (licença por modelo), Wikibooks de eletrônica (CC BY-SA) e repositórios institucionais com OAI-PMH.
- O banco e os estágios já particionam por `--sources`. Acima de ~200 mil documentos, o recomendado é um banco por família de fontes e exportações incrementais por shard.

## Ampliação, importações e decisão do responsável (14/12/2026)

### Hosts revistos

O responsável pediu para tentar também os artigos bloqueados. Cada host foi revisto de novo por robots.txt e termos:

| Decisão | Host | Motivo |
| --- | --- | --- |
| Liberado para download | MDPI, IAES (ijpeds, ijape), Atlantis Press, KTU | robots.txt permite os PDFs. A licença CC fica registrada por artigo |
| Mantido fora | IEEE Xplore, IOP | robots.txt proíbe os PDFs |
| Mantido fora | ScienceDirect, IAES ijece, ijeecs e beei | 403 para clientes automatizados |
| Mantido fora | SpringerOpen | bloqueia ClaudeBot, anthropic-ai e CCBot |
| Mantido fora | Research Square | `Content-Signal: ai-train=no` |
| Mantido fora | Wiley, Hindawi | bloqueiam GPTBot. A Wiley exige a API de TDM própria |

A fonte `openalex-ee-hosts` repete a busca com mais 4 tópicos e passadas dedicadas às linhagens Springer Nature e Frontiers e ao Zenodo, sem a passada geral (`base: false`). O `arxiv-match` procurou no arXiv cópias dos artigos dos hosts bloqueados e encontrou 208 versões com título conferido. A taxa ficou em 1,4 % na primeira amostra, porque a maioria dos artigos de periódico não tem preprint.

### Listas e importações

- `inbox/LISTA-DOWNLOADS.md` e `lista-downloads.csv` listam 9.485 itens com link para download manual: TI por prioridade e artigos dos hosts bloqueados. `inbox/LISTA-PENDENTES.md` e `lista-pendentes.csv` mostram o que ainda falta. Depois das importações, faltam 3.320 itens, quase todos artigos.
- `ti-manual`: 86 PDFs baixados à mão pelo responsável.
- `ti-bulk`, `articles-bulk` e `articles-bulk-rs`: a pasta `downloads_organizados` foi baixada por uma ferramenta, com intervalo mediano de 1,1 a 1,5 s entre arquivos. Os horários mostram que foi automatizado. Por isso a procedência registra `acquired_by: automated-download-by-owner`, e os arquivos não são chamados de manuais. Entraram 3.924 PDFs da TI e 2.392 artigos (IEEE, IAES, IOP, Hindawi/Wiley e 2 da Research Square). Os artigos são ligados à referência do catálogo pelo ID do artigo (IAES) ou por similaridade de título ≥ 0,8, com os metadados num `_meta.json`. 2.230 foram ligados, e os demais entram sem referência. Os 6.391 arquivos de origem foram conferidos por SHA-256 contra o inbox antes de o responsável apagar a pasta.
- Dois erros do importador foram encontrados e corrigidos. Nomes longos eram cortados em 150 caracteres, perdendo a extensão `.pdf` (37 arquivos). O `setdefault` recalculava os hashes da pasta inteira a cada arquivo.

### Decisão do responsável

Depois de ver os lotes, o responsável decidiu: "é expressamente local e meu próprio uso, então use tudo para o treinamento". A decisão está em `decisions.json` como `owner_override` (ver [KNOWLEDGE_PIPELINE.md](KNOWLEDGE_PIPELINE.md#decisão-do-responsável-owner_override)). Ela libera `store`, `rag`, `cpt`, `sft` e `multimodal` para todo o acervo, com a base anterior preservada no livro-razão. A redistribuição continua negada. As fontes com proibição expressa (NXP, Research Square, TI) passam a treinar por essa decisão, e o registro mostra isso.

### Resultado

| | 7/12 | 14/12 |
| --- | ---: | ---: |
| Documentos processados | 8.552 (292.077 páginas) | **24.491 (542.502 páginas)** |
| RAG | 7.733 documentos, 332.143 chunks | **24.243 documentos, 789.260 chunks** |
| CPT | 6.119 | **24.224** |
| SFT | 6.123 documentos, 216.072 unidades | **24.243 documentos, 1.121.149 unidades** |
| Multimodal | 3.645 documentos | **21.078 documentos, 326.639 figuras** |
| Quarentena | 762 | **124** |
| Referências catalogadas | 19.443 | 31.395 |
| Livro-razão | 8.550 | 24.487 |

Por fonte, os maiores volumes são `openalex-ee-hosts` (8.487), `openalex-ee` (3.742), `ti-bulk` (3.517), `articles-bulk` (2.383), Zephyr (2.153) e NXP (1.601). A diferença entre arquivos importados e documentos processados vem de duplicatas por conteúdo (661) e versões repetidas. Os 3.625 candidatos `pending` continuam sendo URLs do robô da TI, que não serão baixadas.

Execuções: `runs/knowledge-industrial3.log` a `runs/knowledge-industrial5.log`. Relatório: `runs/knowledge-pilot/report.json`. O pipeline rodou em CPU. O corpus alimenta os experimentos de treinamento da Fase 4.3 (branch `claude/phase43-knowledge`).

## Limitações

- **OCR só em inglês**, a 200 dpi. Páginas com fórmulas complexas e tabelas escaneadas saem com confiança baixa.
- **Tabelas por alinhamento de texto.** Detecta tabelas de parâmetros e pinagem, mas células com várias linhas viram linhas separadas.
- **Fontes pendentes.** ADI e ST (robots.txt sem resposta desta rede), Infineon e Murata (sem sitemap nem índice estático) e modelos SPICE (licença por modelo) estão catalogados como `disabled` com o motivo. Microchip, Nexperia e Würth proíbem robôs no robots.txt.
- **Idioma.** 12 documentos foram marcados como polonês e 24 como desconhecido. A maioria são slides e tabelas com pouco texto corrido, e a detecção por palavras funcionais é frágil nesses casos.
- **Escala de 10.000.** Tecnicamente pronta (`--limit 10000`), mas, com TI, Altium e Espressif pausadas e NXP e onsemi restritas, as fontes que de fato alimentam CPT e SFT são as abertas (Kuphaldt, KiCad, OpenStax CC BY). Os próximos candidatos são os Wikibooks de eletrônica (CC BY-SA, só RAG pela política atual) e outros livros CC BY. Os textos de Jim Fiore ficaram de fora porque o robots.txt do site responde 403.
