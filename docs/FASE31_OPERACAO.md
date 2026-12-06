# Dataset Factory industrial

A Factory industrial roda no Ubuntu WSL2 com a `.venv` do projeto. Ela reaproveita o manifesto de 100 exemplos e usa CPU para preparar novos casos, deixando a GPU para as medições de treinamento.

## Construção e retomada

```sh
.venv/bin/python -m electronics_ai.factory.industrial runs/industrial-replay --tier 2 --max-jobs 96
.venv/bin/python -m electronics_ai.factory.industrial runs/industrial-replay --tier 2 \
  --subset-domain diagnostico --subset-count 32
.venv/bin/python -m electronics_ai.factory.industrial_verify runs/industrial-replay/release-1000
```

Cada execução fixa o código dos geradores, o catálogo, os recibos de simulação, o piloto e os manifestos protegidos. A fila SQLite persiste candidatos e avaliações em transações de até 24 jobs. A classificação técnica usa processos CPU independentes. Se o serviço parar, a fila reavalia apenas o lote que ficou sem transação confirmada. O E5 roda localmente em CPU e compara lotes com o conjunto público fixado. A produção normal não abre o conteúdo do conjunto final restrito.

A deduplicação usa dois índices únicos, um sobre enunciados normalizados sem valores numéricos e outro sobre assinaturas técnicas quando disponíveis. Uma variação só de números pode ser recusada mesmo que produza uma resposta numérica diferente. As variantes da mesma origem preservam o split, inclusive os exemplos históricos. A revisão semântica entre candidatos permanece limitada por esses índices e pelo significado da assinatura declarada. A comparação E5 e estrutural com o conjunto restrito é uma auditoria independente. O teste de escala cobre um milhão de metadados da fila. A capacidade de avaliar um milhão de exemplos completos ainda precisa de medição.

Os arquivos `records.parquet`, `approved.jsonl` e `*.tokens.jsonl` são gravados por lotes, com hashes no manifesto. O exportador seleciona por domínio e família com ordenação determinística. O verificador compara Parquet, JSONL, origem, sequência de tokens e máscaras. Use `--replay outra-pasta --queue caminho/queue.sqlite3` para verificar a reprodução a partir da fila. `--expand N` exporta mais registros aprovados da mesma fila com um novo manifesto. A Factory tenta gerar A e B automaticamente quando a fila tem aprovações suficientes.

## Ferramentas e simulação

As trajetórias do piloto ampliado registram resultados de execuções determinísticas da bancada virtual. As operações de arquivo usam diretórios descartáveis. Os recibos ngspice ligam medições DC, AC e transientes a netlists originais, hashes e referências analíticas. Compare exemplos numéricos com os recibos da fixture correspondente. As verificações do KiCad são smoke tests isolados com positivos e negativos conhecidos.

```sh
.venv/bin/python -m electronics_ai.factory.industrial_spice \
  --ngspice .cache/ngspice36/portable/usr/bin/ngspice \
  --library-dir .cache/ngspice36/portable/usr/lib/x86_64-linux-gnu runs/spice-replay
.venv/bin/python -m electronics_ai.factory.industrial_kicad --run-name smoke-replay
```

O [catálogo de contratos](../datasets/factory/industrial/tool_contracts.json) distingue ferramentas locais verificadas, bancada simulada e integrações planejadas. Mudanças que precisam escrever em projetos reais têm contrato separado do benchmark com fixtures. ERC e DRC verificam regras da fixture. O comportamento elétrico requer outro método de validação.

## Ensaio descartável

```sh
.venv/bin/python -m electronics_ai.factory.industrial_probe runs/industrial-probe-replay \
  --train runs/factory31-industrial-expanded/release-1000/train.tokens.jsonl
.venv/bin/python -m electronics_ai.factory.industrial_probe runs/industrial-probe-replay \
  --train runs/factory31-industrial-expanded/release-1000/train.tokens.jsonl --resume
```

A primeira invocação limita o ensaio aos três passos iniciais. A retomada verifica a identidade do modelo e do dataset, restaura o adaptador, o otimizador e os estados aleatórios, e continua até o limite configurado. Os pesos, estados do otimizador e logs ficam em `runs/`. O adaptador é experimental. A regressão visual usa o checkpoint multimodal original com o adaptador apenas na linguagem.
