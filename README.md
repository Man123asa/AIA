# Compiler Design RAG Assistant

A question-answering assistant for the Compiler Design textbook by Aho et al. (the Dragon Book). It answers questions using only the textbook, and says so when the answer isn't in the book.

It runs on open-source models, so no paid APIs are needed.

**Colab Notebook:** [Open here]([https://colab.research.google.com/drive/1S-KYqkVezxyeXyZoqTuSxF2jdSrlVRNM?usp=sharing])

---

## How It Works

The assistant uses Retrieval-Augmented Generation (RAG): it finds the relevant parts of the textbook first, then writes an answer from them.

```
Textbook PDF ─► Text extraction ─► Chunking ─► Embeddings ─► FAISS index
                                                                  │
User question ─► Embed question ─► Retrieve top 4 chunks ◄────────┘
                                          │
                                          ▼
                              Check 1: similarity score ── too low ──► Refuse
                                          │
                                          ▼
                              Check 2: relevance check ──── NO ──────► Refuse
                                          │ YES
                                          ▼
                              Qwen2.5 LLM ─► Answer
```

1. The textbook PDF is read and split into overlapping chunks of text.
2. Each chunk is converted into an embedding and stored in a FAISS index. The index is saved after the first run.
3. For each question, the four most relevant chunks are retrieved.
4. The language model writes an answer using only those chunks.

### Staying on topic

Every question has to pass two checks before an answer is written:

- **Similarity check:** if no part of the textbook is close enough to the question, it is refused.
- **Relevance check:** the model confirms that the retrieved text actually answers a compiler design question. This filters out topics like operating systems that the book mentions only in passing.

If either check fails, the assistant replies: "I do not know the answer because it is not mentioned in the provided compiler textbook context."

---

## Tech Stack

- **PyMuPDF:** PDF text extraction
- **LangChain:** text splitting and pipeline
- **all-MiniLM-L6-v2:** embeddings
- **FAISS:** vector search
- **Qwen2.5-1.5B-Instruct:** language model

---

## Usage

### Google Colab

1. Open the notebook using the link above.
2. Select a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** and upload the textbook PDF when asked.
4. Type your questions in the input box.

### Local

```bash
pip install -r requirements.txt
python RAG_Compiler_TB.py
```

Place the textbook PDF in the project folder as `aho_compilers.pdf`. The PDF is not included in this repository.

| Option      | Description                                      |
|-------------|--------------------------------------------------|
| `--pdf`     | Use a PDF at a different location                |
| `--rebuild` | Rebuild the index from the PDF                   |
| `--debug`   | Show the similarity score and check results      |

The similarity threshold can be adjusted with `MIN_SIMILARITY` at the top of the script.

---

## Project Structure

```
├── notebook/
│   └── RAG_Compiler_TB.ipynb   # Colab notebook
├── RAG_Compiler_TB.py          # RAG pipeline and question loop
├── requirements.txt
└── README.md
```

---

## Future Improvements

- Show page numbers with each answer
- Add a web interface (Gradio or Streamlit)
- Measure answer quality
- Test larger models
