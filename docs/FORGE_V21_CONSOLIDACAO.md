# VORTEX Forge · consolidação `forge-v2.1`

Execução local no WSL2 em 6 de dezembro de 2026, em processo independente (`setsid`/`nohup`), só em CPU (8 workers, `CUDA_VISIBLE_DEVICES=""`). A pasta `runs/forge-v2` e suas releases foram preservadas intactas. A consolidação gravou uma execução nova, `runs/forge-v2.1`, com o mesmo plano (`configs/forge-50k.json`) e os mesmos candidatos procedurais e de expansão (copiados byte a byte). Só os candidatos de hardware aberto foram regenerados, a partir dos commits fixados em `oshw-pins.json`.

```sh
.venv/bin/python -m electronics_ai.factory.forge runs/forge-v2.1 --workers 8 \
  --plan configs/forge-50k.json --goal 50000 --releases 10000 25000 50000
.venv/bin/python -m electronics_ai.factory.forge_audit runs/forge-v2.1/release-50000
.venv/bin/python -m electronics_ai.factory.industrial_verify runs/forge-v2.1/release-50000
```

## 1. Trechos de netlist dimensionados pelo tokenizer real do E5

`forge_oshw.candidates_for` agora mede cada enunciado com o tokenizer fixado do `intfloat/multilingual-e5-small` (revisão `614241f6…`, prefixo `query: ` e tokens especiais incluídos). O orçamento é de 500 tokens, abaixo do limite de 512 do encoder. O trecho encolhe progressivamente (6, 4, 3, 2, 1 e 0 vizinhos por rede) até todos os enunciados do CI caberem. O CI só é descartado quando nem os pinos dele cabem. O limite usado e o orçamento ficam na evidência de cada exemplo, e a distribuição fica em `oshw-report.json` (`e5_sizing`).

| Vizinhos por rede | CIs |
| --- | ---: |
| 6 (trecho completo) | 49 |
| 4 | 34 |
| 3 | 38 |
| 2 | 18 |
| 1 | 20 |
| 0 (só os pinos do CI) | 21 |
| Não cabe nem sem vizinhos (descartado) | 20 |

## 2. Recuperação da quarentena

| Indicador | forge-v2 | forge-v2.1 |
| --- | ---: | ---: |
| Candidatos de hardware aberto | 467 | 379 |
| Quarentena `encoder-context-exceeded` | 335 | **0** |
| Revisão (sequência > 1.024 tokens) de hardware aberto | 3 | **0** |
| Duplicatas | 49 | 54 |
| Netlists reais aprovadas | 117 | **362** |
| Total aprovado | 51.890 | **52.135** |

Todos os 335 exemplos em quarentena foram recuperados ou substituídos por versões que cabem no encoder. Os trechos encolhidos perdem alguns vizinhos, por isso as perguntas "attached" e "decoupling" deixam de existir em alguns CIs. Isso explica 379 candidatos em vez de 467. Restam 7 trajetórias `spice_simulate` em revisão por excederem 1.024 tokens no tokenizer de treino (eram 7 também na v2). Elas exigem mudar o gerador, o que muda os candidatos procedurais, e por isso ficaram para a próxima versão.

## 3. Auditoria de diversidade e separação treino/validação

O novo `forge_audit.py` lê uma release e verifica se algum grupo aparece nos dois splits, por quatro chaves:

- **família**: `origin_group`, a unidade do divisor industrial;
- **projeto e repositório**: folha KiCad e repositório de origem, tirados do recibo;
- **topologia**: hash Weisfeiler-Lehman (3 rodadas) da netlist SPICE da evidência ou da chamada `spice_simulate`, por domínio. Ignora nomes de nós e valores e preserva tipos de elemento, pinos e terra;
- **template**: a última frase do enunciado com números, referências, nós e redes mascarados, por subdomínio.

### O que a auditoria encontrou na `forge-v2`

| Chave | Grupos | Cruzam os splits | Exposição da validação |
| --- | ---: | ---: | ---: |
| Família | 50.283 | 0 | 0 % |
| Projeto / repositório | 9 / 9 | 0 / 0 | 0 % |
| **Topologia** | 13.014 | **1.246** | **45,8 %** dos exemplos com netlist |
| Template | 3.621 | 113 | 92,7 % |

O divisor por família não bastava. Famílias procedurais diferentes (mudança de valores, posição da fonte, nó perguntado) geram circuitos isomorfos, que caíam em treino e validação. Quase metade da validação com netlist tinha uma topologia já vista no treino.

### Correção

`forge.regroup` atribui o mesmo `origin_group` (`forge-topo-<domínio>-<hash WL>`) a todos os candidatos com a mesma topologia antes da fila industrial, que segue sem modificação. A família geradora original fica na evidência (`generator_family`). Os exemplos de hardware aberto passaram a ser agrupados por repositório, não por folha. Assim, folhas do mesmo projeto não podem ficar em splits diferentes.

### Resultado na `forge-v2.1`

| Chave | Grupos | Cruzam os splits | Exposição da validação |
| --- | ---: | ---: | ---: |
| Família | 42.394 | 0 | 0 % |
| Projeto / repositório | 9 / 9 | 0 / 0 | 0 % |
| Topologia | 15.095 | **0** | **0 %** |
| Template | 3.826 | 115 | 91,7 % (esperado) |

O compartilhamento de templates é intencional: o modelo precisa generalizar entre instâncias da mesma tarefa. Ele é relatado, mas não reprova a auditoria. A validação mede a generalização para topologias, projetos e famílias **não vistos**, não para formatos de pergunta não vistos. Para medir isso, seria preciso reservar subdomínios inteiros.

### Diversidade (release completa)

| Subdomínio | Exemplos | Topologias distintas | Máx. por topologia |
| --- | ---: | ---: | ---: |
| forge-ac | 2.477 | 1.002 | 60 |
| forge-toolspice | 2.993 | 1.858 | 47 |
| forge-pdn | 7.500 | 5.507 | 7 |
| forge-dc | 3.600 | 3.317 | 5 |
| oshw-pinout / attached / decoupling | 172 / 152 / 38 | 9 repositórios | 51 / 45 / 12 |

Os filtros AC são a família menos diversa: 1.002 topologias para 2.477 exemplos. A deduplicação por assinatura já impedia circuitos idênticos, mas não isomorfos com outra pergunta. Nenhuma família ultrapassa 2,5 % do seu subdomínio.

## Releases

| Release | Exemplos | Treino / validação | Grupos | `industrial_verify` | Auditoria |
| --- | ---: | ---: | ---: | --- | --- |
| `release-50000` | 50.000 | 40.026 / 9.974 | 40.691 | ok | sem vazamento |
| `release-full-52135` | 52.135 | 41.678 / 10.457 | 42.394 | ok | sem vazamento |

Também foram gravadas `release-10000` e `release-25000`. Os manifestos (SHA-256 `6d1a06dd…` para 50.000 e `942630b6…` para 52.135) ficam em `runs/forge-v2.1`, fora do Git. As releases da `forge-v2` continuam válidas como estão, mas os splits delas têm o vazamento de topologia descrito acima. Para treino, use a `forge-v2.1`.

## Testes

`tests/test_forge.py` cobre o dimensionamento pelo E5 (tokenizer real, encolhimento e descarte). `tests/test_forge_audit.py` cobre a invariância do hash WL, a extração da netlist de chamadas de ferramenta, o reagrupamento e a detecção de vazamento por família, repositório e topologia. A suíte completa tem 79 testes e todos passam.
