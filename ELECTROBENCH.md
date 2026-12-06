# VORTEX Bench · ElectroBench

> **Situação:** como o repositório é público, os conjuntos versionados aqui (v1, vision-v1 e agent-v0.1) são benchmarks públicos de regressão. Avaliações reservadas ficam fora do Git, conforme a decisão 011.

O piloto v1 tem 100 questões autorais em 10 domínios, com textos em português e inglês. O conjunto de desenvolvimento tem 20 questões e o de avaliação final tem 80. O schema, as questões, o catálogo de fontes e o manifesto ficam em `benchmarks/electrobench/v1`. Casos em quarentena ficam fora das execuções.

## Avaliação textual no WSL

```sh
.venv/bin/python -m electronics_ai.benchmark validate
.venv/bin/python -m electronics_ai.benchmark run base runs/bench-base
.venv/bin/python -m electronics_ai.benchmark run post runs/bench-post
.venv/bin/python -m electronics_ai.benchmark compare \
  runs/bench-base/report.json runs/bench-post/report.json runs/bench-compare
```

Use `--split development` para desenvolver a avaliação ou `--domain pcb --limit 4` para uma execução parcial. Repita o mesmo comando e a mesma pasta para retomar. O SQLite registra cada resposta em transação e recusa uma identidade de execução incompatível. Após uma execução parcial, amplie a seleção na mesma pasta. Os relatórios Markdown, JSON e CSV mostram o denominador e a cobertura. O JSONL preserva as respostas brutas.

A pontuação objetiva cobra unidade quando o enunciado pede uma unidade e uma letra nas questões de alternativas. O avaliador de código executa somente uma gramática restrita de expressões `min/max` com inteiros, sem interpretar código arbitrário. O avaliador de netlists valida a sintaxe e o valor de uma linha resistiva SPICE. O avaliador de referência compara o endereço HTTPS com a referência técnica predefinida. Simulações completas e ERC/DRC dependem de executores futuros para ngspice e KiCad CLI. Adaptadores podem usar o mesmo contrato de avaliação, com entrada formada pela questão e pela resposta bruta e saída com estado e motivo. Atividades assistidas devem usar uma identidade de execução distinta.

Para acrescentar uma revisão humana, forneça `--reviews arquivo.jsonl` ao subcomando `report`. Cada revisão exige `id`, `reviewer`, `rationale` e os booleanos `correct`, `critical`, `incomplete` e `unsupported`. O relatório inclui o denominador da taxa de afirmações sem suporte. Com zero revisões aplicáveis, a métrica fica indisponível.

O manifesto registra SHA-256 dos arquivos e auditoria de duplicatas por bigramas. Registre uma nova versão para alterar questões, referências, fontes ou limites de pontuação. A checagem de similaridade é lexical. Separe também cenários equivalentes e traduções manualmente em futuros splits. Preserve as questões e respostas da avaliação final fora dos corpora de fine-tuning.

## Avaliação visual

O schema em `benchmarks/electrobench/vision-v1` aceita amostras de treino, validação ou avaliação com imagens, dimensões, SHA-256, procedência e licença. O piloto visual é exclusivo de regressão. Contém oito imagens raster sintéticas organizadas em pares, com o mesmo enunciado e resultados distintos quando a imagem muda. As quatro categorias são esquemáticos, placas, componentes e gráficos em estilo de datasheet. A inferência confirma a produção de tensores visuais, conta tokens de imagem e observa a execução do encoder. Quatro controles repetem a pergunta sem imagem.

```sh
.venv/bin/python -m electronics_ai.vision run post runs/vision-post --encoder-device cuda
.venv/bin/python -m electronics_ai.vision run base runs/vision-base --encoder-device cpu
.venv/bin/python -m electronics_ai.vision run base runs/vision-adapter --encoder-device cpu \
  --adapter runs/qwen35-bf16-02/adapter
.venv/bin/python -m electronics_ai.vision regression \
  runs/vision-base/report.json runs/vision-adapter/report.json
```

`--encoder-device cpu` mantém o encoder visual e o projetor em RAM e a linguagem na GPU. `auto` escolhe o posicionamento pela VRAM livre e `cuda` carrega o modelo completo na GPU. Fixe o mesmo posicionamento, checkpoint e template ao comparar antes e depois do ajuste. A latência inclui pré-processamento e geração sincronizada, com carregamento do checkpoint excluído. Os números de acurácia descrevem apenas o piloto sintético.

O treino textual continua usando o backbone de linguagem e LoRA. Para oferecer imagens, mantenha o snapshot multimodal original e aplique o LoRA somente às projeções textuais do modelo completo. O carregador valida origem, revisão, alvos e dimensões, e a inferência compara o hash do estado do encoder e do projetor. O teste de regressão falha quando um caso anteriormente correto deixa de passar, mesmo se a contagem total permanecer igual. Preserve o `result.json` da execução junto ao adaptador, pois ele registra a revisão exata da base.

## Aceitação multimodal de um GGUF futuro

Empacote o GGUF de linguagem e o `mmproj` compatível, com os hashes e a revisão do checkpoint de origem. Faça a aceitação com um `llama-server` local que suporte `libmtmd`. A validação envia as imagens ao processo local, registra latências e rejeita perda de qualquer caso correto da linha de base nativa. [Documentação oficial do llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)

```sh
.venv/bin/python -m electronics_ai.vision_gguf \
  --server /caminho/llama-server --model-gguf /caminho/modelo.gguf \
  --mmproj /caminho/mmproj.gguf runs/vision-post/report.json runs/gguf-acceptance
```

Use a linha de base multimodal correspondente ao checkpoint e ao adaptador da futura exportação. A aceitação precisa ser executada para cada par de artefatos que será distribuído. A comparação textual exploratória de um GGUF quantizado usa `electronics_ai.benchmark_gguf`, com precisão e backend registrados em trilha própria.
