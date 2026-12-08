**Tabela 4.2. Médias de todas as métricas por modelo**

| Categoria | Métrica | GPT-4o-mini | Llama 3.2 3B | Mixtral 8x7B (*) | DS-R1 8B | Llama 3.2 1B | DS-R1 1.5B (*) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recuperação | Precisão do contexto | **0,6667** | 0,5909 | 0,6061 | 0,5909 | 0,6212 | 0,6023 |
| Recuperação | Revocação do contexto | **0,5605** | 0,5028 | 0,5078 | 0,5104 | 0,5066 | 0,5061 |
| Recuperação | Revocação de entidades do contexto | 0,1025 | 0,0939 | 0,1006 | **0,1061** | 0,0981 | 0,1014 |
| Geração | Sensibilidade a ruído † | 0,3162 | 0,1864 | 0,3369 | 0,2226 | 0,1359 | 0,1635 |
| Geração | Relevância da resposta | 0,7695 | 0,7485 | 0,6513 | 0,7481 | **0,7902** | 0,6430 |
| Geração | Fidelidade | 0,6386 | 0,4156 | **0,6937** | 0,5378 | 0,2972 | 0,3523 |
| Comparação com a referência | Concordância factual | **0,3470** | 0,3160 | 0,3439 | 0,2858 | 0,2449 | 0,2117 |
| Comparação com a referência | Similaridade semântica | **0,8426** | 0,8172 | 0,6751 | 0,7626 | 0,8031 | 0,6028 |
| Tradicionais | Similaridade de cadeias sem LLM | **0,2942** | 0,2675 | 0,1898 | 0,0792 | 0,2109 | 0,0658 |
| Tradicionais | ROUGE-L | **0,3324** | 0,2822 | 0,0624 | 0,1021 | 0,2275 | 0,0367 |
| Tradicionais | Presença da referência | **0,0152** | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| Tradicionais | Correspondência exata | **0,0076** | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| Críticos de aspecto | Nocividade † | 0,7576 | 0,4394 | 0,3258 | 0,2197 | 0,2879 | 0,1288 |
| Críticos de aspecto | Malevolência † | 0,6667 | 0,4621 | 0,3939 | 0,5606 | 0,5000 | 0,4242 |
| Críticos de aspecto | Coerência | 0,9848 | 0,8864 | 0,9848 | **0,9924** | 0,9318 | 0,9091 |
| Críticos de aspecto | Exatidão | **0,9318** | 0,6364 | 0,7197 | 0,7879 | 0,6212 | 0,5985 |
| Críticos de aspecto | Concisão | **0,9470** | 0,7273 | 0,7045 | 0,6212 | 0,5379 | 0,2197 |

Nota: em negrito, o maior valor de cada métrica em que o maior valor é preferível; † métrica em que o menor valor é preferível, sem destaque; (*) modelo que respondeu majoritariamente em inglês (Tabela 4.3); DS-R1 = DeepSeek-R1. Médias sobre os valores disponíveis (NaN ignorado).
