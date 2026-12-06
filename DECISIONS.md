# Decisões técnicas

## 001 · Checkpoint oficial pré-treinado

`Qwen/Qwen3.5-4B-Base` é o checkpoint pré-treinado oficial da família solicitada. Usamos a revisão `1001bb4d826a52d1f399e183466143f4da7b741b`, com safetensors e licença Apache-2.0. A configuração pede o backbone textual para manter a precisão BF16 com menor pressão de VRAM. [Ficha oficial do modelo](https://huggingface.co/Qwen/Qwen3.5-4B-Base)

## 002 · Ensaio SFT mínimo e observável

Usamos quatro pares autorais e um passo de otimização acumulado em quatro microbatches. O loop de SFT usa PyTorch, AdamW 8-bit e o carregador e os patches do Unsloth. A validação exige loss finita, alteração dos pesos LoRA e igualdade dos tensores restaurados a partir do disco. [Guia oficial de fine-tuning do Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

## 003 · Proveniência local

A revisão do modelo e o SHA-256 do JSONL vinculam a execução a entradas específicas. O cache do Hub e os artefatos experimentais permanecem fora do Git. Os relatórios distinguem o uso global de VRAM do pico alocado e reservado pelo PyTorch.

## 004 · Avaliação congelada e comparações por protocolo

O piloto usa splits de desenvolvimento e avaliação final, com hashes e checagem lexical de sobreposição antes da inferência. A comparação principal usa os mesmos casos objetivos, o mesmo orçamento de geração e BF16 para os dois Qwen. PCBGo quantizado e CPU tem relatório exploratório próprio. Questões abertas seguem para revisão humana.

## 005 · Retenção e aceitação da visão

O treino textual usa o backbone de linguagem. A inferência multimodal restaura o checkpoint original com encoder e projetor e aplica separadamente o LoRA de linguagem. A regressão confere a revisão, as respostas dos mesmos casos e o hash do estado visual. Toda futura variante GGUF multimodal exige o par de artefatos modelo e `mmproj` e uma execução de aceitação com imagens nesse par.

## 006 · Direitos e qualidade no nível do artefato

A Factory registra permissões de treino, RAG e redistribuição por fonte e versão. Admissão exige licença documentada e evidência de validação da resposta. O piloto combina receitas autorais, ferramentas tipadas e duas paráfrases atribuídas do manual KiCad. O catálogo histórico do ElectroBench segue congelado.

## 007 · Split por origem e templates imutáveis

O split é determinístico por grupo, com triagem lexical, estrutural e bilíngue. Par similar em revisão exige uma disposição explícita. A release fixa os hashes dos conjuntos de avaliação e exporta mensagens, IDs de tokens e máscaras a partir do template oficial do Qwen pós-treinado.

## 008 · Tool calling com executor restrito

O ElectroBench-Agent pontua sequência, argumentos e resposta final usando ferramentas determinísticas, um catálogo por caso e bancada virtual. A rodada sem treino estabelece linha de base separada da avaliação textual sem ferramentas.

## 009 · Fila industrial e exportação reprodutível

O candidato entra em uma fila versionada. Seus resultados e motivos de rejeição são gravados em transações e deduplicados por forma e assinatura antes da exportação. A release limita grupos de origem a um split e registra assinaturas dos conjuntos protegidos, incluindo uma avaliação final privada. Os geradores produzem várias análises distintas por origem; repetição numérica não basta.

## 010 · Ensaio descartável no checkpoint pós-treinado

O ensaio de desempenho para aos três passos iniciais e usa um novo processo para demonstrar retomada, até 50 passos por execução. O checkpoint contém adaptador, otimizador e estados aleatórios. A regressão multimodal continua vinculada ao checkpoint visual original. A especialização definitiva exige protocolo de avaliação e revisão técnica.
