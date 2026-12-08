**Tabela 4.1. Ranking dos modelos pelas métricas em que o maior valor é preferível, com intervalos de confiança de 95%**

| # | Modelo | Média (14 métricas) | IC 95% | Diferença para o seguinte [IC 95%] |
| ---: | --- | ---: | ---: | ---: |
| 1 | GPT-4o-mini | 0,5315 | [0,5126; 0,5506] | 0,0825 [0,0640; 0,1013] |
| 2 | Llama 3.2 3B | 0,4489 | [0,4262; 0,4717] | 0,0032 [-0,0144; 0,0206] |
| 3 | Mixtral 8x7B | 0,4457 | [0,4248; 0,4660] | 0,0080 [-0,0074; 0,0240] |
| 4 | DeepSeek-R1 8B (a) | 0,4375 | [0,4168; 0,4578] | 0,0165 [-0,0009; 0,0340] |
| 5 | Llama 3.2 1B | 0,4208 | [0,3999; 0,4417] | 0,0746 [0,0572; 0,0920] |
| 6 | DeepSeek-R1 1.5B (a) | 0,3464 | [0,3276; 0,3660] | Não se aplica |

Nota: IC 95% por *bootstrap* pareado por pergunta, 10.000 reamostragens, semente 20261022; cada diferença é calculada nas amostras em que os dois modelos têm valor. (a) Versões destiladas do DeepSeek-R1.
