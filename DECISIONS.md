# Decisões técnicas

## 001 · Checkpoint oficial pré-treinado

`Qwen/Qwen3.5-4B-Base` é o checkpoint pré-treinado oficial da família solicitada. Usamos a revisão `1001bb4d826a52d1f399e183466143f4da7b741b`, com safetensors e licença Apache-2.0. A configuração pede o backbone textual para manter a precisão BF16 com menor pressão de VRAM. [Ficha oficial do modelo](https://huggingface.co/Qwen/Qwen3.5-4B-Base)

## 002 · Ensaio SFT mínimo e observável

Usamos quatro pares autorais e um passo de otimização acumulado em quatro microbatches. O loop de SFT usa PyTorch, AdamW 8-bit e o carregador e os patches do Unsloth. A validação exige loss finita, alteração dos pesos LoRA e igualdade dos tensores restaurados a partir do disco. [Guia oficial de fine-tuning do Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

## 003 · Proveniência local

A revisão do modelo e o SHA-256 do JSONL vinculam a execução a entradas específicas. O cache do Hub e os artefatos experimentais permanecem fora do Git. Os relatórios distinguem o uso global de VRAM do pico alocado e reservado pelo PyTorch.
