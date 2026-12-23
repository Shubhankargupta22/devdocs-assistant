# DevDocs Assistant

Ask a Git question and get an answer from the Pro Git book, with page numbers.

## How it works

```
PDF -> chunks -> embeddings
question -> keyword search (BM25) + embedding search -> top 5 chunks -> LLM -> answer + pages
```

- Two rankings are joined with Reciprocal Rank Fusion
- The LLM cites passage numbers, and the code turns them into page numbers
- Everything runs locally

## Run

Download the Pro Git PDF from https://git-scm.com/book and save it as `progit.pdf`.

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 ingest.py
python3 evaluate.py
streamlit run app.py
```

For written answers, install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b`.
Without it, the app shows only the passages.

## Results

| Method | Correct page in top 1 | Correct page in top 5 |
|---|---|---|
| Keyword (BM25) | 23% | 60% |
| Embedding | 20% | 60% |
| Hybrid | 40% | 77% |

Tested on 30 questions, so small differences may be chance.

## Limitations

- Each question has only one correct passage marked, so a good result on another page counts as a miss
- Chunks do not cross pages, so an answer split over two pages can be cut
- A small LLM can still give a wrong answer: check the cited page
