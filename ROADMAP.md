# Roadmap do VORTEX

Os componentes de cada fase estão em [VORTEX.md](VORTEX.md).

| Fase | Entrega e critério de conclusão |
| --- | --- |
| 0 · Auditoria | Confirmar WSL2, filesystem Linux, venv, CUDA, BF16 e capacidade da máquina. |
| 1 · Infraestrutura | Baixar o modelo fixado, inferir, completar um passo LoRA BF16, medir recursos e recuperar o adaptador. |
| 2 · Benchmark do modelo original | Congelar casos independentes, medir linhas de base textuais, validar visão nativa e preparar a regressão multimodal. |
| 3 · Dataset Factory | Ingerir fontes licenciadas, registrar procedência, validar dados, detectar duplicações, versionar splits por origem e medir uso de ferramentas em conjunto independente. |
| 3.1 · Dataset Factory industrial | Demonstrar escala da fila, publicar Checkpoint A e ampliar o pool validado em direção ao B. Medir LoRA sustentado sem promover adaptador. |
| 4 · Electronics Core | Treinar e avaliar conceitos analógicos, digitais, de potência, embarcados e leitura de datasheets. |
| 5 · Circuit Designer | Avaliar dimensionamento, revisão de esquemáticos, SPICE e diagnóstico. |
| 6 · PCB Engineer | Avaliar posicionamento, roteamento, integridade de sinais, fabricação e montagem. |
| 7 · Engineering Agent | Integrar ferramentas locais de engenharia, incluindo KiCad, Altium, skills e MCPs. |
| 8 · Multimodal Engineer | Avaliar entradas visuais e fluxos de revisão de esquemáticos e placas. |
| 9 · VORTEX 1.0 | Consolidar qualidade, reprodutibilidade, exportação GGUF e integração Ollama. |
