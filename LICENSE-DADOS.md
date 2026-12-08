# Licença dos dados

Os dados produzidos pelo autor neste repositório são licenciados sob a **Creative Commons Atribuição 4.0 Internacional (CC BY 4.0)**. O texto legal completo está em `licencas/CC-BY-4.0.txt` e em <https://creativecommons.org/licenses/by/4.0/legalcode.pt>.

Você pode copiar, redistribuir, adaptar e usar esses dados, inclusive para fins comerciais, desde que cite a autoria (ver `CITATION.cff`), indique se houve alterações e inclua o link da licença.

## O que a CC BY 4.0 cobre

Obra do autor (João Messias Lima Pereira, 2026):

- `dados/result_gpt4omini_*.csv`: respostas dos seis modelos e escores das 17 métricas (a compilação e os escores);
- `dados/classificacao_testset.csv` e `dados/anotacoes/`: classificação do conjunto de testes feita pelo autor;
- `resultados/`: saídas das análises, tabelas e figuras;
- `corpus/MANIFESTO.csv`: o manifesto do corpus (nomes, tamanhos, hashes e URLs).

As respostas geradas pelos modelos (GPT-4o-mini, Llama 3.2, Mixtral 8x7B e DeepSeek-R1) são saídas de terceiros e podem estar sujeitas aos termos de uso dos respectivos provedores e licenças de modelo; consulte-os antes de reutilizá-las.

## O que a CC BY 4.0 NÃO cobre

Os **trechos dos catálogos e manuais da CM Comandos** contidos em:

- `dados/testset_openai_4omini.jsonl` (contextos de referência),
- `dados/result_gpt4omini_*.csv` (contextos recuperados),
- `dados/persist/` (texto extraído das 58 páginas),
- cópias desses arquivos em `proveniencia/` (inclusive as saídas gravadas nos cadernos).

Esses trechos pertencem à CM Comandos (<https://www.cmcomandos.com.br>), não são licenciados por este repositório e estão aqui apenas para permitir a verificação do estudo. Os termos de uso do site do fabricante vedam a reprodução e a distribuição dos conteúdos sem autorização, e por isso os PDFs não são redistribuídos. **Remoção a pedido do titular:** abra uma *issue* neste repositório e os trechos serão retirados.

## Código

O código tem licença própria (Apache-2.0, arquivo `LICENSE`).
