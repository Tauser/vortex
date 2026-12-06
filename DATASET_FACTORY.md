# VORTEX Forge · Dataset Factory v1

A Factory registra fontes, verifica permissões, adquire documentos selecionados, prepara receitas de engenharia, valida referências e exporta exemplos reproduzíveis. Use o Python da `.venv` no Ubuntu WSL2.

## Operação

```sh
.venv/bin/python -m electronics_ai.factory catalog
.venv/bin/python -m electronics_ai.factory tools
.venv/bin/python -m electronics_ai.factory collect kicad-pcb-9 runs/factory-kicad-9-replay
.venv/bin/python -m electronics_ai.factory build runs/factory-replay \
  --document runs/factory-kicad-9-replay/document.json
.venv/bin/python -m electronics_ai.factory verify datasets/factory/v1/release
diff -qr datasets/factory/v1/release runs/factory-replay
```

Para provisionar a triagem semântica em outro ambiente, baixe apenas o snapshot fixado e os arquivos usados pelo Transformers.

```sh
.venv/bin/hf download intfloat/multilingual-e5-small \
  config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
```

Reutilize a aquisição arquivada em `runs/factory-kicad-9-raw/` se a página publicada mudar. Uma aquisição nova exige o hash registrado e os marcadores de licença e revisão. O indexador HTML preserva seções, texto de linhas de tabela e referências a imagens. Markdown, JSON, JSONL e CSV têm parsing local. PDF usa `pdftotext` quando disponível para extrair texto de layout. Imagens têm metadados e hash verificáveis. Netlists, SPICE, código Python/SKiDL e arquivos KiCad podem ser arquivados como fonte estruturada a analisar. A extração de layout, OCR e execução EDA precisam da ferramenta ou da revisão correspondente.

O registro `sources.json` separa permissões de treino, redistribuição e RAG. Uma entrada em quarentena aparece no catálogo e é bloqueada na aquisição. O arquivo bruto e o documento extraído ficam em `runs/`. A release inclui as paráfrases autorizadas com atribuição, sem os arquivos de terceiros.

## Geração e validação

As receitas têm enunciado parametrizado, grandezas, fórmulas, hipótese e valor de referência mantido separadamente do cálculo. O avaliador percorre uma gramática aritmética restrita, resolve com SymPy e propaga dimensões SI. Cada receita tem um grupo de origem estável. Variantes mantêm o grupo e aguardam uma referência técnica independente.

```sh
.venv/bin/python -m electronics_ai.factory generate rc-percent-rise --param "r=10 kohm"
.venv/bin/python -m electronics_ai.factory.spice --ngspice /caminho/ngspice runs/factory-spice-replay
```

O verificador ngspice escreve somente dois circuitos de referência gerados pelo código. Para a distribuição portátil usada no ensaio, acrescente `--library-dir .cache/ngspice36/portable/usr/lib/x86_64-linux-gnu` e use o binário `.cache/ngspice36/portable/usr/bin/ngspice`. O catálogo de ferramentas diferencia funções testadas localmente de conectores e integrações planejados. A checagem de cartões resistivos e expressões de bitfield usa gramáticas restritas, com entradas e vetores explícitos.

## Proteção dos conjuntos reservados

O gate combina IDs de família, correspondência textual, estrutura normalizada e similaridade semântica bilíngue local com multilingual-E5-small fixado por revisão. Pares acima de 0,92 entram em triagem. Uma combinação acima dos limiares de quarentena bloqueia o candidato. A faixa intermediária exige registro da decisão técnica por par. O manifesto verifica os conjuntos textual, de ferramentas e visual. O E5 serve à triagem de candidatos e exige os respectivos arquivos de configuração, tokenizer e safetensors em cache. [Ficha do encoder de triagem](https://huggingface.co/intfloat/multilingual-e5-small)

A divisão treino/validação é feita por grupo de origem, dentro de cada domínio, com ordem determinística. As questões, respostas e erros dos conjuntos reservados ficam excluídos das exportações.

## Arquivos da release

- `approved.jsonl` contém procedência, hipóteses, método de validação, evidência, grupo e hash por amostra.
- `train.jsonl` e `validation.jsonl` contêm mensagens e, quando cabível, esquemas nativos de ferramentas.
- `train.tokens.jsonl` e `validation.tokens.jsonl` contêm `input_ids` e `labels`. Apenas os turnos do assistente recebem perda, incluindo a chamada estruturada e a resposta final. Mensagens do usuário, schemas injetados e resultados de ferramentas ficam com `-100`.
- `quality.json`, `review_queue.jsonl` e `semantic.json` registram contagens, motivos e decisões de triagem.
- `schema.json`, `tokenizer.json` e `manifest.json` identificam schema, template, revisão do Qwen pós-treinado e hashes. O schema já aceita referências de mídia. A auditoria atual aplica-se ao piloto textual.

A exportação aplica o template oficial com raciocínio desativado e limite de 1.024 tokens. Auditoria acima do limite vai para revisão antes da exportação. As sequências aprovadas retêm a resposta completa.

## ElectroBench-Agent v0.1

```sh
.venv/bin/python -m electronics_ai.agent_benchmark validate
.venv/bin/python -m electronics_ai.agent_benchmark run base runs/agent-base
.venv/bin/python -m electronics_ai.agent_benchmark run post runs/agent-post
```

O benchmark usa 10 casos de desenvolvimento e 20 reservados. As chamadas seguem o formato nativo do Qwen e passam por um schema e uma autorização por caso. As ferramentas atuam sobre cálculos e uma bancada virtual em memória. Pontuação estrita exige sequência de chamadas, argumentos e resposta final corretos. A comparação mede o comportamento sem fine-tuning e mantém os resultados separados da avaliação textual sem assistência.

## VORTEX Forge

A produção autônoma em escala, os importadores e a geração procedural estão em [docs/FORGE.md](docs/FORGE.md).
