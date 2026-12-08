# 03b · Processamento de documentos: PDF, OCR e extração estruturada

Na vida real, postmortem não chega em Markdown limpo: chega em **PDF** exportado do Confluence ou, pior,
**digitalizado** (foto ou scan, sem texto selecionável). Esta fase mede quanto cada etapa custa em qualidade.

## O pipeline

```
PDF ──> tem camada de texto? ──sim──> PyMuPDF (texto + tabelas)  ──> schema anulável ─────────────────┐
              │                                                                                         ├─> IncidentRecord ─> grafo
              └──────não───────> OCR (RapidOCR, local)            ──> schema anulável + citação conferida ┘      (+ campos para revisão humana)
```

- **Os PDFs de teste** (`investigator/ingest/render.py`, sem LLM, determinístico): 20 postmortems viram PDF, com a
  linha do tempo em **tabela**; 8 deles também viram "scan" (página rasterizada a 110 dpi, girada ~1°, com ruído e
  JPEG), **sem camada de texto**. O cabeçalho com o gabarito não é impresso.
- **Detecção:** página com menos de 40 caracteres de texto é tratada como imagem e vai para o OCR.
- **OCR:** RapidOCR (modelos do PaddleOCR em ONNX, CPU, instalação só com pip). As caixas de texto voltam fora de
  ordem; o código agrupa por linha (centro vertical) e ordena da esquerda para a direita.
- **Extração:** `with_structured_output(IncidentRecord)`, com validadores Pydantic (serviço precisa existir no
  catálogo, causa na taxonomia, ID no padrão `PM-AAAA-NNN`, data válida) e **uma tentativa de reparo**: se a saída
  falha na validação, o erro volta para o modelo uma vez; se falhar de novo, o documento vai para a fila humana.

## Dois problemas reais de parsing que apareceram

1. **Ligaduras:** a camada de texto do PDF trouxe "certi**ﬁ**cate" com um único caractere (U+FB01). Para o BM25 e
   para qualquer busca exata, essa palavra não é "certificate". Correção: normalização Unicode **NFKC**.
2. **Tabelas:** o texto simples devolve a tabela **uma célula por linha** ("Time\n(UTC-3)\nEvent\n04:45\n..."), e a
   ligação entre horário e evento se perde. Correção: o `find_tables()` do PyMuPDF relê a tabela e o código escreve
   `| 04:45 | evento |` por linha.

## O resultado

Notas por campo contra o gabarito (gpt-4o-mini, 144 extrações, US$ 0,06). "Inventado" = valor errado dito com
confiança; "revisão" = o campo ficou vazio e vai para um humano.

| fonte | schema | certo | **inventado** | revisão | parse |
|---|---|---|---|---|---|
| Markdown (teto) | obrigatório | 1,00 | 0,00 | 0,00 | - |
| PDF com texto | obrigatório | 1,00 | 0,00 | 0,00 | 0,4 s |
| PDF com texto | anulável | 0,99 | 0,01 | 0,00 | 0,4 s |
| PDF com texto | anulável + citação conferida | 0,94 | 0,01 | 0,06 | 0,4 s |
| scan (OCR) | obrigatório | 0,88 | **0,12** | 0,00 | 11 s |
| scan (OCR) | anulável | 0,88 | **0,11** | 0,02 | 11 s |
| scan (OCR) | anulável + citação conferida | 0,77 | **0,02** | 0,22 | 11 s |

## O que os números dizem

1. **PDF com camada de texto é praticamente igual ao Markdown** depois de NFKC e tabelas.
2. **O OCR perde linhas inteiras** (e cola palavras: "Ratelimitedbyaprovider"). No PM-2025-023, a linha com
   "SEV3" e "120 minutes" sumiu.
3. **Com campo obrigatório, o modelo inventa:** sem a linha da severidade, ele respondeu **SEV2** com toda a
   confiança. 12% dos campos do OCR vieram inventados.
4. **Só deixar o campo anulável não resolveu** (0,12 → 0,11): o gpt-4o-mini quase nunca devolve null, mesmo com
   "null se o documento não diz" na descrição.
5. **O que resolveu foi exigir a citação e conferir em código:** para cada campo incerto, o modelo devolve o
   trecho exato que sustenta o valor; o código confere se o trecho está no texto (sem espaços, porque o OCR cola
   palavras) e se contém o valor. Não conferiu → campo vazio para revisão. Inventado caiu de **12% para 2%**, ao
   custo de 22% dos campos irem para um humano.
6. **No texto limpo a conferência atrapalha** (6% de rejeição por paráfrase). Por isso o pipeline só confere
   citações quando a página passou por OCR: **o nível de verificação segue a confiança da fonte**.
7. A tentativa de reparo não foi acionada nenhuma vez: com structured output estrito, os validadores quase nunca
   falham. Ela fica como rede de segurança barata.

## Perguntas de entrevista

**Como você processa PDFs e documentos digitalizados?** Detecto por página se há camada de texto. Com texto: extraio
direto (PyMuPDF), normalizo Unicode e releio tabelas como tabelas. Sem texto: OCR local. Depois, extração
estruturada com Pydantic e validação. Medi: PDF com texto ficou igual ao original; scan perdeu linhas.

**Como evitar que a extração invente valores?** Campo obrigatório força o modelo a preencher, e ele inventa (medi 12%
no OCR). Anulável sozinho não bastou. O que funcionou foi pedir a citação de cada valor e conferir em código: caiu
para 2%, e o que não confere vai para revisão humana. Só aplico isso na fonte de baixa confiança.

**O que é um "repair retry"?** Quando a saída falha na validação, devolvo o erro ao modelo e peço a correção uma vez.
Se falhar de novo, vai para a fila humana, nunca entra calado no sistema.

## Para rodar

```bash
pip install ".[ocr]"                       # RapidOCR (só para PDFs digitalizados)
python -m investigator.ingest.render       # gera os 28 PDFs (sem custo)
python -m investigator.ingest.pipeline data/pdfs/scanned/PM-2025-023.pdf
python -m evals.run_extraction             # a tabela acima (~US$ 0,06)
```
