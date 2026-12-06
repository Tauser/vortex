# Instruções do VORTEX (antigo Electronics AI)

- Use o Ubuntu WSL2 no filesystem Linux e o Python da `.venv`. Preserve as dependências funcionais.
- Execute o processamento localmente e use fontes com procedência e licença verificadas.
- Mantenha pesos, checkpoints, caches, logs brutos e credenciais fora do Git. Publicações externas requerem autorização.
- Use revisões imutáveis para modelos e mantenha rastreáveis a configuração, a origem dos dados, a seed e o resultado de cada execução.
- Mantenha conjuntos de treino, validação e avaliação separados. Valide tecnicamente exemplos e respostas.
- Limite os experimentos iniciais a três passos e registre falhas, temperaturas e métricas de memória. Use a avaliação independente para medir qualidade.
- Execute `.venv/bin/python -m unittest discover -s tests -v` antes de consolidar mudanças.

## Avaliação e visão

- Preserve os manifestos congelados e exclua as questões, respostas e erros do split final de futuros conjuntos de treino.
- Para LoRA textual, preserve a revisão do checkpoint multimodal e aplique o adaptador apenas ao backbone de linguagem na inferência visual.
- Use o teste de regressão visual antes de aprovar um ajuste textual e execute a aceitação com o par GGUF e projetor correspondente antes de aprovar uma exportação multimodal.

## Dataset Factory

- Registre decisões de licença por fonte, versão e finalidade. Preserve recibos de aquisição e manifestos com hashes.
- Preserve o grupo de origem em variantes, traduções e reformulações. Confirme ausência de grupos compartilhados entre treino e validação e revise os pares sinalizados antes de exportar.
- Fixe revisão e template do tokenizer, verifique a máscara e rejeite truncamento silencioso.
