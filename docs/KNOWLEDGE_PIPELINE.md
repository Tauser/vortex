# VORTEX Knowledge Pipeline

O Knowledge Pipeline estende o VORTEX Forge para adquirir **documentação técnica real**: application notes, reference designs, datasheets, guias de projeto, manuais, livros abertos, material universitário e documentação de EDA. O Forge produz exemplos sintéticos validados. Este pipeline constrói um acervo rastreável de documentos e separa o que cada um pode alimentar: RAG, continued pretraining, SFT ou dados multimodais.

Tudo roda localmente em CPU, sem APIs externas de IA e sem processar documentos um a um pelo Claude. Os documentos, as extrações e as coleções ficam em `runs/`, fora do Git. Nada é publicado.

## Comandos

```sh
# piloto (100 documentos diversificados), processo independente da sessão
setsid nohup env CUDA_VISIBLE_DEVICES= .venv/bin/python -m electronics_ai.knowledge.pipeline \
  runs/knowledge-pilot run --limit 100 --workers 6 > runs/knowledge-pilot.log 2>&1 &

# ampliar o mesmo acervo para 1.000 e depois 10.000 (seleção cumulativa, retoma do checkpoint)
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --limit 1000 --workers 6
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --limit 10000 --workers 8

# um estágio isolado, uma fonte, ou redescoberta
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot extract --workers 6
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --sources kicad-docs openstax --limit 150
.venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot discover --refresh

# testes
.venv/bin/python -m unittest tests.test_knowledge -v
```

Os estágios são `discover → select → fetch → extract → dedup → route → export → report`. Cada um lê e grava o estado em `knowledge.sqlite3` item a item, então uma interrupção (Ctrl-C, queda de rede, reinício do WSL) é retomada sem refazer o que terminou. Um bloqueio exclusivo (`.lock`) impede duas execuções na mesma pasta. `CUDA_VISIBLE_DEVICES` é esvaziada na importação e o processo aborta se ela estiver definida.

## Módulos

| Módulo | Função |
| --- | --- |
| `knowledge/catalog.py` | Carrega `datasets/knowledge/sources.json` e `decisions.json`, valida o esquema e resolve a permissão de cada fonte por finalidade (`store`, `rag`, `cpt`, `sft`, `multimodal`, `redistribute`). Avisos encontrados no documento só restringem |
| `knowledge/fetch.py` | Cliente HTTP educado: robots.txt (403 = proibido, salvo hosts listados no catálogo com a leitura da RFC 9309; falha = proibido), `Crawl-delay`, intervalo mínimo por host, `Retry-After`, redirecionamentos conferidos salto a salto, `ETag`/`If-Modified-Since`, limite de bytes e tipos aceitos. URLs `file://` só são lidas dentro de `runs/<run>/git` e `runs/<run>/inbox`. User-Agent genérico, sem dados pessoais. `post_json` faz consultas em lote (Semantic Scholar) com a mesma checagem de robots e espera exponencial em 429/5xx. Uma resposta 413 (arquivo acima do limite) volta para a fila quando o `max_mb` da fonte aumenta |
| `knowledge/discover.py` | Adaptadores: `seeds` (lista fixa), `sitemap` (índices e `.xml.gz`, com ou sem namespace, filtros de inclusão/exclusão e amostragem determinística por hash `sample: "hash"` em vez dos primeiros N em ordem alfabética), `links` (página índice, com salto opcional até o PDF) `openstax` (API do CMS, com a licença declarada por livro), `git` (clone raso e esparso de um repositório público na revisão fixada, com o commit registrado), `inbox` (arquivos baixados à mão para `runs/<run>/inbox/<fonte>/`), `openalex` (busca por tópico, com paginação numerada sem chave e passadas extras por filtro) e `doaj`. Também há `arxiv_match`: para artigos catalogados em hosts bloqueados, procura pelo DOI, em lote, a versão do mesmo trabalho no arXiv (API batch do Semantic Scholar, `POST` de 500 DOIs). Confere o título pelo OAI-PMH do arXiv, com similaridade mínima de 0,85, lê ali a licença e baixa de `arxiv.org/pdf`. O `export.arxiv.org` não é usado porque o robots.txt dele proíbe tudo. O `inbox` aceita um `_meta.json` ao lado dos arquivos (nome → metadados da referência) e grava o canal declarado pela fonte em `acquired_by`. O `openalex` aceita `"base": false` para rodar só as passadas filtradas, e uma resposta JSON truncada é refeita três vezes. Os dois últimos só baixam o PDF quando a licença CC do local está na lista da fonte e o host está numa lista revisada (`fetch_hosts`, com o trecho dos termos como evidência). As outras obras viram apenas referências catalogadas (`status = reference`), nunca selecionadas |
| `knowledge/poppler.py` | Backend principal de PDF: poppler-utils 22.02 portátil em `.cache/poppler` (ou `$VORTEX_POPPLER`), nunca instalado no sistema. `pdftotext -bbox-layout` (ordem de leitura e caixas de palavras), `pdfinfo`, `pdfimages -list` e `pdftoppm`, cada chamada em subprocesso com timeout e limites de memória (3 GB) e CPU (600 s), porque os PDFs não são confiáveis. OCR com Tesseract 4.1.1 portátil (`.cache/tesseract` ou `$VORTEX_TESSERACT`, inglês, 200 dpi, um thread) nas páginas sem camada de texto |
| `knowledge/pdf.py` | Leitor de PDF em Python puro, mantido como fallback (`VORTEX_PDF_BACKEND=pure` ou poppler ausente; o registro guarda `backend_fallback`) (só `zlib`): objetos com precedência de atualização incremental, object streams, filtros Flate/LZW/ASCII85/ASCIIHex/RunLength com preditores PNG, criptografia padrão com senha vazia (RC4, AES-128 e AES-256 R5), fontes simples e compostas com CMaps ToUnicode, interpretador de texto com posições e Form XObjects |
| `knowledge/extract.py` | Linhas, colunas (detecção de calhas), tabelas por alinhamento, fórmulas (inclusive equações empilhadas numeradas e subscritos reconstruídos pelas caixas de palavras), legendas de figuras e tabelas com página, classificação de figura (esquemático, diagrama de blocos, figura), sumário (bookmarks) com página, HTML (títulos, tabelas, legendas, `alt`) identificação de número de documento, revisão e ano, documentação em reStructuredText/Markdown (uma página por seção, blocos `math`, tabelas e figuras) e bibliotecas de símbolos do KiCad (uma tabela de pinagem por componente) |
| `knowledge/analyze.py` | Idioma, domínio técnico (14 domínios por densidade de termos), tipo de documento, controle de qualidade com sinalizadores, SimHash de 64 bits com bandas para quase-duplicatas |
| `knowledge/store.py` | Estado SQLite (WAL) e armazenamento endereçado por conteúdo (`blobs/ab/cd/<sha256>`), extrações comprimidas ao lado do blob e log de eventos `events.jsonl` |
| `knowledge/pipeline.py` | Orquestração, seleção diversificada, roteamento para coleções, exportação em shards JSONL com manifesto de hashes e relatório |

Os resultados do piloto estão em [KNOWLEDGE_PILOT.md](KNOWLEDGE_PILOT.md).

A `.venv` não tem `pypdf`, `pdfminer` nem PyMuPDF, e as dependências não mudam. Por isso o backend principal é um poppler portátil (pacotes `poppler-utils`, `libpoppler118`, `libopenjp2-7`, `libnss3` e `libnspr4` do Ubuntu 22.04, extraídos em `.cache/poppler`, fora do Git), autorizado pelo usuário em 6/12/2026. A versão do poppler fica em cada extração (`backend`). A comparação com o leitor próprio e os resultados da expansão estão em [KNOWLEDGE_PILOT.md](KNOWLEDGE_PILOT.md).

## Procedência e versão

- Cada URL registra a descoberta (fonte, adaptador, metadados), o status HTTP, a URL final, `ETag`, `Last-Modified`, o tamanho, o horário e o SHA-256 do conteúdo.
- O documento é identificado pelo SHA-256 dos bytes. Duas URLs com o mesmo conteúdo viram uma entrada só (`duplicate-content`), e a URL original fica registrada.
- Número de documento e revisão são extraídos do texto (padrões TI, onsemi, NXP, ST, ADI, Infineon e Microchip) e formam o grupo de versões `editora:número`. A revisão mais nova marca as outras com `superseded_by`. As antigas continuam no acervo e no RAG, mas saem do corpus de pretraining.
- Cada chunk, unidade de SFT e referência de figura carrega `sha256`, revisão, URL e intervalo de páginas. Qualquer trecho pode ser citado como "documento X, revisão Y, página N".
- O manifesto de cada exportação registra o SHA-256 do catálogo e das decisões usadas e o hash de cada shard.

## Licenciamento e coleções

Nenhuma finalidade é presumida. A permissão de cada documento é calculada assim:

1. **Licença da fonte.** Só uma licença aberta verificada concede finalidades, e apenas as previstas em `catalog.OPEN_LICENSES`. CC BY 4.0, por exemplo, libera RAG, CPT e SFT, mas deixa multimodal e redistribuição em revisão. CC BY-NC-SA 4.0 libera só RAG. Fontes de fabricantes começam com tudo em `review` e redistribuição `denied`.
2. **Catálogo.** Pode restringir a licença, nunca ampliar.
3. **Decisão humana** em `datasets/knowledge/decisions.json`, por fonte, finalidade e (opcionalmente) revisão, com `decided_by`, data, justificativa e evidência. É o único caminho para liberar documentos de fabricantes.
4. **Evidência no documento.** O texto é varrido por avisos restritivos ("Other reproduction and display of these resources is prohibited", "may not be reproduced", "confidential", "all rights reserved", "non-commercial"), que rebaixam as finalidades afetadas. Quando a fonte declara uma licença verificada, o aviso correspondente precisa aparecer no documento (`verify_pattern`). Se não aparecer, tudo volta para `review`. Uma licença aberta declarada pela própria editora em metadados confiáveis (API do OpenStax) vale por livro.

### Perfil de uso e finalidades

O catálogo declara `use_profile: personal-noncommercial`: o VORTEX é de uso pessoal, privado e local, sem redistribuição de dados nem de pesos. O perfil só eleva finalidades em licenças cujas condições continuam cumpridas nesse uso (`catalog.PERSONAL_UPGRADES`). CC BY-SA, CC BY-NC, CC BY-NC-SA, GPL e CERN-OHL-S/W passam a liberar `cpt`, `sft` e `multimodal`, e as permissivas (CC BY, Apache, MIT, BSD, CERN-OHL-P) liberam também `multimodal`. `redistribute` nunca é elevado. O perfil não toca proibições expressas: uma decisão `denied` ou um aviso restritivo no documento continuam valendo.

As finalidades são independentes: `store` (cópia local), `rag` (consulta com citação), `cpt`, `sft`, `multimodal` e `redistribute`. Um fabricante pode ficar só com `store` e `rag`, por exemplo a NXP, cujos termos proíbem o uso em treinamento de IA. Uma fonte pausada por aquisição automatizada proibida (TI, Altium, Espressif) pode voltar por um canal autorizado, como o `inbox` para arquivos baixados à mão.

### Decisão do responsável (`owner_override`)

Em 14/12/2026, o responsável decidiu usar todo o acervo local no treinamento pessoal: "é expressamente local e meu próprio uso, então use tudo para o treinamento". A decisão está no topo de `decisions.json` (`owner_override`), com as finalidades `store`, `rag`, `cpt`, `sft` e `multimodal`, data e justificativa. `catalog.apply_owner_override` é aplicada por último no roteamento. Ela eleva para `allowed` as finalidades listadas e grava a base anterior (`owner-override:2026-12-14(was review:...)`). Assim, o livro-razão continua mostrando a proibição que foi sobreposta, entre elas a cláusula de IA da NXP, o `ai-train=no` da Research Square, os avisos da TI e as proibições de robôs. `redistribute` nunca entra. A decisão não muda o que pode ser baixado: o cliente HTTP continua respeitando robots.txt e termos, e o material bloqueado só entra pelo `inbox`.

### Licença por documento

Nas fontes acadêmicas (`document_license: per-document`) a licença vem do OpenAlex ou do DOAJ. Ela só vale se for autoritativa (arXiv, página da editora lida pelo `license_from_landing`) ou se o aviso CC aparecer no texto. Sem isso, o documento fica em revisão.

### Livro-razão de permissões

Cada exportação grava `collections/ledger/permissions-*.jsonl`, um registro por documento com SHA-256, fonte, número, revisão, URL, canal de aquisição (`acquired_by`, por exemplo `automated-download-by-owner` nos lotes baixados por ferramenta do responsável), finalidades com nível e base, coleções, licença, verificação, termos, avisos encontrados e o hash do catálogo. É a evidência por documento, hash, revisão e finalidade.

O roteamento grava cinco coleções independentes em `runs/<run>/collections/`:

| Coleção | Conteúdo | Requisitos |
| --- | --- | --- |
| `rag/` | `documents-*.jsonl` e `chunks-*.jsonl` (≈1.600 caracteres, com páginas e seção do sumário) | qualidade aprovada, `store` e `rag` permitidos |
| `cpt/` | `documents-*.jsonl` e `text-*.jsonl` (texto por página) | idem, com `cpt` permitido. Revisões superadas ficam fora |
| `sft/` | `documents-*.jsonl` e `units-*.jsonl` (fórmulas e tabelas ancoradas em página, insumo para geradores determinísticos) | `sft` permitido. Nenhum exemplo é escrito à mão nem por IA |
| `multimodal/` | `documents-*.jsonl`, `figures-*.jsonl` (rótulo, legenda, tipo, página) e `renders/<sha16>-pNNNN.png` (até 8 páginas por documento com esquemático ou diagrama de blocos, 110 dpi) | `multimodal` permitido e figuras presentes |
| `quarantine/` | `documents-*.jsonl` com os motivos | qualidade reprovada, `store` não permitido ou nenhuma finalidade permitida |

Documentos com `store = denied` têm o arquivo bruto apagado após a extração e ficam só como metadados. Documentos em revisão continuam no cache local para a decisão humana e não são exportados para fora da pasta da execução.

## Qualidade

`analyze.quality` mede caracteres por página, glifos sem mapeamento Unicode, proporção de letras, páginas vazias (sinal de PDF escaneado: `needs-ocr`), palavras coladas falhas de página e, nas páginas lidas por OCR, a confiança média do Tesseract (`low-ocr-confidence` abaixo de 60). A pontuação parte de 1,0 e cada sinalizador desconta um valor fixo. Um documento passa com pontuação ≥ 0,6 e sem `too-little-text` ou `needs-ocr`. Os reprovados vão para a quarentena com o sinalizador como motivo.

Uma página com menos de 40 caracteres que tenha imagem raster (ou nenhum texto) passa pelo OCR, até `VORTEX_OCR_MAX_PAGES` páginas por documento (400). O resultado só substitui o texto do poppler quando traz mais texto. A página guarda `ocr_confidence`, e a extração guarda `ocr` com motor, páginas, dpi e confiança média. Assim a citação continua chegando à página original.

## Escala

- O estado fica em SQLite com índices por status, texto normalizado e grupo de versão. A seleção e cada estágio trabalham por consultas incrementais, sem carregar o acervo na memória. Centenas de milhares de documentos cabem num único banco. Para milhões, os estágios já são particionáveis por fonte (`--sources`), cada partição com seu banco.
- Os blobs são endereçados por hash em dois níveis de diretório (65.536 pastas), e cada extração é um `.json.gz` ao lado do seu blob.
- Referências sem PDF autorizado ficam no mesmo banco com `status = reference`. O catálogo cresce sem custo de download, e o relatório separa `references_only` de `fetch_candidates`.
- A busca de quase-duplicatas usa bandas de SimHash indexadas (4 × 16 bits): o custo por documento é constante, sem comparação par a par.
- A rede roda uma thread por host, com intervalo próprio. A extração usa processos (`spawn`) e a quantidade é configurável.
- As exportações são em shards de 50.000 registros com manifesto de hashes.
- A seleção é cumulativa (`--limit`): ampliar de 100 para 1.000 só busca, extrai e roteia o que é novo. As cotas do catálogo são proporções. Depois delas, uma fase de preenchimento em rodízio completa o limite com no máximo 30 % por fonte (`max_share`), para que uma fonte grande (NXP, TI) não domine o acervo.

## Integração futura com o VORTEX Memory

O Memory (RAG) não foi implementado nesta missão. O contrato de entrada já está fixado pelas coleções:

1. **Ingestão.** O Memory lê `collections/rag/chunks-*.jsonl`. Cada chunk tem `chunk_id` estável, `sha256` do documento, revisão, URL, páginas, seção, domínio, tipo e idioma. O manifesto informa quais shards mudaram.
2. **Indexação.** Os embeddings serão gerados em CPU com o encoder fixado do projeto (`intfloat/multilingual-e5-small`, revisão travada, limite de 512 tokens medido pelo tokenizer real) no prefixo `passage:`. Isso exige subdividir os chunks maiores pelo tokenizer, como o Forge já faz nos trechos de netlist. Um índice léxico (BM25) complementa para números de peça e parâmetros.
3. **Atualização.** Quando um documento ganha revisão nova (`superseded_by`), o Memory mantém as duas, prioriza a mais nova e cita a revisão usada. Quando o catálogo ou as decisões mudam, o `catalog_sha256` do manifesto muda, e chunks cuja permissão caiu precisam ser removidos.
4. **Citação.** A resposta do VORTEX Agent cita `publisher · doc_number rev · página`, reconstruída do chunk, e o caminho até o blob permite abrir a página original localmente.
5. **Multimodal.** `figures-*.jsonl` aponta página e legenda dos esquemáticos, e `renders/` traz a página rasterizada pelo poppler para o VORTEX Vision. Só documentos com `multimodal` permitido são renderizados.
6. **Isolamento das avaliações.** Antes de indexar, os chunks passam pela mesma triagem de holdouts da Forge (hash, forma e E5), para que o Memory não vaze questões do ElectroBench.
