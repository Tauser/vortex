# VORTEX — Engineering Intelligence

VORTEX (anteriormente Electronics AI) é a infraestrutura local para experimentar adaptação de modelos de linguagem à engenharia eletrônica. A primeira entrega verifica o caminho de inferência, treino textual e persistência LoRA no Ubuntu WSL2 com uma RTX 4070.

## Ecossistema

O VORTEX se organiza em Core, Forge, Bench, Vision, Agent, Bridge, Memory, Lab e Studio. O mapa entre componentes, código e fases está em [VORTEX.md](VORTEX.md). O pacote Python continua `electronics_ai` nesta etapa.

## Reproduzir no WSL

Execute a partir da raiz do projeto, com a `.venv` existente. O inventário de versões está em `requirements.lock.txt`. O download exige conexão com o Hugging Face e grava aproximadamente 9,3 GB no cache do Hub. O ensaio usa o cache local e uma nova pasta de resultados a cada tentativa.

```sh
.venv/bin/python -m electronics_ai diagnose
.venv/bin/python -m electronics_ai download
.venv/bin/python -m electronics_ai smoke runs/qwen35-bf16-novo
.venv/bin/python -m unittest discover -s tests -v
```

O experimento toma seus parâmetros de `configs/smoke.toml`. Use `--config caminho.toml` antes do subcomando para selecionar outro arquivo. Para amostrar RAM, VRAM e temperatura em separado, execute `.venv/bin/python -m electronics_ai monitor recursos.jsonl --duration 10`.

Confira `result.json` para ver loss, atualização e restauração dos adaptadores, picos de VRAM e estágio da execução. `resources.jsonl` registra amostras globais da GPU e da RAM. O adaptador e o tokenizer são gravados em `adapter/` no diretório da execução.

O dataset de quatro pares foi escrito para este projeto com cálculos de eletrônica básica. Ele serve ao ensaio de integração. `TRAINING_LOG.md` reúne os resultados e as condições de reprodução.

## VORTEX Bench (ElectroBench)

O piloto de avaliação textual e multimodal da Fase 2, os comandos de reprodução e o teste de aceitação de GGUF estão em [ELECTROBENCH.md](ELECTROBENCH.md). Os resultados medidos estão em [FASE2_RESULTADOS.md](FASE2_RESULTADOS.md).

## VORTEX Forge (Dataset Factory)

A fase de preparação de dados entrega um piloto versionado com 80 exemplos de treino e 20 de validação, além de um benchmark local de uso de ferramentas. Veja [DATASET_FACTORY.md](DATASET_FACTORY.md) para operar a CLI e [FASE3_RESULTADOS.md](FASE3_RESULTADOS.md) para os resultados medidos.

## VORTEX Forge industrial

A Fase 3.1 versiona a release de 1.000 exemplos e a exportação integral aprovada. Consulte [FASE31_RESULTADOS.md](FASE31_RESULTADOS.md) e [docs/FASE31_OPERACAO.md](docs/FASE31_OPERACAO.md) para as medições, os manifestos e a reprodução.

## VORTEX Forge · expansão autônoma

Os importadores de projetos reais, a geração procedural com ngspice, a validação KiCad e o executor autônomo estão em [docs/FORGE.md](docs/FORGE.md).
