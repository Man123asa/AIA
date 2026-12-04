"""
Compiler Design RAG Assistant
-----------------------------
Answers questions using only the Compiler Design textbook by Aho et al.
Questions that the textbook does not cover are refused.

Pipeline:
    PDF -> text chunks -> embeddings -> FAISS index
    question -> retrieve chunks -> relevance gate -> grounded answer
"""

import argparse
import os

import fitz  # PyMuPDF
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
PDF_PATH = "aho_compilers.pdf"
INDEX_DIR = "faiss_index"          # saved index, so the book is indexed only once

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

# Minimum cosine similarity (0 to 1) between the question and the best textbook chunk.
# Raise it to refuse more readily; lower it if valid questions get refused.
# Run with --debug to see the score for each question.
MIN_SIMILARITY = 0.30

REFUSAL = ("I do not know the answer because it is not mentioned "
           "in the provided compiler textbook context.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
GATE_PROMPT = (
    "You are a classifier. Decide whether the question is about compiler design "
    "and whether the context below, taken from a Compiler Design textbook, "
    "contains information about it.\n"
    "Reply YES if the question is a compiler design topic and the context "
    "discusses it, even partly.\n"
    "Reply NO if the question is about a different subject, for example "
    "operating systems, networking, databases or general knowledge, even if "
    "a related word appears in the context.\n"
    "Reply with exactly one word: YES or NO."
)

ANSWER_PROMPT = (
    "You are a precise academic assistant for a Compiler Design course.\n"
    "Answer the question using ONLY the context blocks from the textbook.\n"
    "Rules:\n"
    "1. Write a complete, clear explanation using the definitions, steps or "
    "properties found in the context.\n"
    "2. Do not add information that is not in the context, and do not use "
    "outside knowledge.\n"
    f"3. If the context does not contain the answer, reply with exactly: {REFUSAL}"
)


# ----------------------------------------------------------------------------
# Building the knowledge base
# ----------------------------------------------------------------------------
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": DEVICE},
        # Normalised vectors give meaningful 0-1 relevance scores
        encode_kwargs={"normalize_embeddings": True},
    )


def extract_text(pdf_path):
    """Read the PDF page by page and return its text."""
    doc = fitz.open(pdf_path)
    pages = [page.get_text("text") for page in doc]
    return "\n\n".join(p for p in pages if p.strip())


def build_or_load_index(pdf_path, embeddings, rebuild=False):
    """Load the saved FAISS index, or build it from the PDF if needed."""
    if os.path.isdir(INDEX_DIR) and not rebuild:
        print("Loading saved vector index...")
        return FAISS.load_local(INDEX_DIR, embeddings,
                                allow_dangerous_deserialization=True)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"Textbook not found at '{pdf_path}'. Place the PDF there or use --pdf.")

    print("Extracting text from the textbook...")
    text = extract_text(pdf_path)
    print(f"Read {len(text):,} characters.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_text(text)
    print(f"Created {len(chunks):,} chunks. Building vector index...")

    index = FAISS.from_texts(chunks, embeddings)
    index.save_local(INDEX_DIR)
    print(f"Index saved to '{INDEX_DIR}/'.")
    return index


# ----------------------------------------------------------------------------
# Language model
# ----------------------------------------------------------------------------
def load_llm():
    print("Loading language model...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
    )
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return tokenizer, generator


def chat(tokenizer, generator, system, user, max_new_tokens):
    """Run one deterministic chat turn and return the model's reply."""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
    output = generator(prompt, max_new_tokens=max_new_tokens,
                       do_sample=False, return_full_text=False)
    return output[0]["generated_text"].strip()


# ----------------------------------------------------------------------------
# Question answering
# ----------------------------------------------------------------------------
def answer(question, index, tokenizer, generator, debug=False):
    # Check 1: is anything in the textbook close to this question?
    # FAISS returns squared distances; with normalised vectors, cosine = 1 - d / 2
    results = index.similarity_search_with_score(question, k=TOP_K)
    best = max((1 - dist / 2 for _, dist in results), default=0.0)
    if debug:
        print(f"[debug] best similarity: {best:.3f} (minimum {MIN_SIMILARITY})")
    if best < MIN_SIMILARITY:
        return REFUSAL

    context = "\n---\n".join(doc.page_content for doc, _ in results)
    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"

    # Check 2: does the retrieved context actually answer it?
    verdict = chat(tokenizer, generator, GATE_PROMPT, user_msg, max_new_tokens=3)
    if debug:
        print(f"[debug] relevance check: {verdict}")
    if not verdict.upper().startswith("YES"):
        return REFUSAL

    # Generate the grounded answer
    return chat(tokenizer, generator, ANSWER_PROMPT, user_msg, max_new_tokens=512)


def main():
    parser = argparse.ArgumentParser(description="Compiler Design RAG Assistant")
    parser.add_argument("--pdf", default=PDF_PATH, help="path to the textbook PDF")
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the vector index from the PDF")
    parser.add_argument("--debug", action="store_true",
                        help="show relevance scores and check results")
    args, _ = parser.parse_known_args()  # parse_known_args keeps it working in Colab

    embeddings = load_embeddings()
    index = build_or_load_index(args.pdf, embeddings, rebuild=args.rebuild)
    tokenizer, generator = load_llm()

    print("\nCompiler Design Assistant is ready.")
    print("Ask a question about the textbook, or type 'exit' to quit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break
        if not question:
            print("Please enter a question.")
            continue

        reply = answer(question, index, tokenizer, generator, debug=args.debug)
        print("\nAnswer:")
        print("-" * 50)
        print(reply)
        print("-" * 50 + "\n")


if __name__ == "__main__":
    main()
