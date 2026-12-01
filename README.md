# Semantic Search Project

I'm building a semantic search system during my internship, one week at a time, all in
this one repository. The idea is to clean a big pile of text, turn it into embeddings,
store them in a vector database, and search by meaning instead of by exact words.

## Weekly progress
- **Week 1 (Nov 16 – 22):** environment setup, downloading data, cleaning it. Done.
- **Week 2 (Nov 23 – 29):** chunking, embeddings, ChromaDB and a search benchmark. Done.

## Setup
You need Python 3.10 or newer. I used 3.11.9 on Windows.

```bash
python -m venv venv
venv\Scripts\activate
```
Install PyTorch first using the command for your computer from https://pytorch.org
(or `pip install torch` if you have no GPU). Then:
```bash
pip install -r requirements.txt
python scripts/verify_env.py
```
No GPU? Add `--allow-cpu` to the last command.

## Packages I use
- **torch**: deep learning library, runs on the GPU
- **pandas, pyarrow**: working with tables and saving Parquet files
- **datasets**: downloading data from Hugging Face
- **beautifulsoup4**: removing HTML
- **langdetect**: checking the language of a text
- **pytest**: running tests
- **spacy, sentence-transformers, chromadb**: installed and checked, but not used yet
- **numpy, python-dotenv**: supporting libraries

Exact versions are in `requirements.txt`.

---

## Week 1: Data download and cleaning

**What I did:** I downloaded 6,000 ArXiv abstracts and cleaned them. After cleaning I
had 5,993 documents.

**To run it:**
```bash
python scripts/download_data.py
python -m src.preprocessing --input data/raw/arxiv.jsonl
python -m pytest -v
```
The clean data ends up in `data/processed/clean_corpus.parquet`.

**Why ArXiv abstracts:** they're real text, they suit an ML project, and I could stream
them instead of downloading the whole dataset. I took 6,000 because some get removed
during cleaning and I needed at least 5,000 left.

**How the cleaning works:** each step is its own small function.
1. Remove HTML tags and turn codes like `&amp;` back into `&`.
2. Make characters consistent (for example curly quotes become normal quotes).
3. Remove extra spaces and blank lines.

Then I throw away texts that are too short, not in English, or duplicated. At the end
the script checks the result and refuses to save it if something is wrong.

**Tests:** 7 tests check the cleaning functions, the filters and the final check. They
all pass.

**What came out:**
```text
{'input': 6000, 'after_length_filter': 6000, 'after_language_filter': 5998, 'after_dedupe': 5993}
```
Nothing was too short, 2 weren't English, 5 were duplicates. Final dataset: 5,993
documents with the columns `id`, `title` and `text`.

My environment check:
```text
[ OK ] python: 3.11.9
[ OK ] torch / GPU: NVIDIA GeForce MX450 (CUDA 13.2)
[ OK ] pandas: 2.2.3
[ OK ] sentence-transformers: 3.3.1
[ OK ] chromadb: 0.5.23
[ OK ] spacy: 3.8.2
```

**What could be better:**
- Only exact duplicates are removed.
- Language detection is shaky on very short texts.
- The math in the abstracts (LaTeX) is left as it is.


## Week 2: Chunking, embeddings and ChromaDB

**What I did:** I split the 5,993 cleaned abstracts into 8,353 chunks, turned them into
embeddings, stored them in ChromaDB, and built a search script and a benchmark.

**To run it:**
```bash
python -m scripts.build_index
python -m scripts.search black hole entropy
python -m scripts.benchmark
python -m pytest -v
```
The database is saved in `chroma_db/` and the embedding log in `logs/build_index.log`.

**Chunking:** a recursive splitter that cuts at paragraphs, then lines, then sentences,
then spaces. Chunks are at most 200 tokens and overlap by 40 so nothing is lost at the
edges. Tokens are counted with the embedding model's own tokenizer, so every chunk fits
inside the model's 256-token limit. My first version counted characters (500 per chunk,
14,088 chunks), and I switched to tokens after the feedback on Week 2. 7 tests cover the
splitter.

**Embeddings:** `all-MiniLM-L6-v2` (384 numbers per chunk). It took about 8 ms per chunk
on my GPU, 86.4 s for the whole build, with a peak of 341 MB GPU memory and about 1.44 GB RAM.

**Distance metric:** cosine distance (`1 - cosine similarity`), so a value close to 0
means very similar meaning. It has to be set when the collection is created.

**Saving and re-running:** chunk IDs are fixed and stored chunks are skipped, so running
the build twice doesn't create duplicates. `--reset` rebuilds from scratch, which I need
after changing the chunking. The model name is saved with the collection, and the scripts
stop if it doesn't match. An empty or missing collection gives a clear message.

**Benchmark** (10 queries, 8,353 chunks):
```text
embed  ms: mean 13.6, p95 15.7
search ms: mean 6.1, p95 7.1
mean recall@5 vs exact search: 1.000
```
I compared ChromaDB's results with an exact search. With the first (character-based)
chunks, one query missed the true neighbours and recall was 0.900. Raising
`hnsw:search_ef` from 10 to 100 and rebuilding fixed it, and I kept that setting. All the
physics and math queries returned on-topic papers, for example the "high temperature
superconductivity" query returned a paper on the superconducting state of YBa2Cu3O7. The
prime numbers and neural network queries matched less strongly (similarity about 0.52),
but the hits were still reasonable.

**What could be better:**
- The data is mostly 2007 physics and math papers, so machine learning queries match weakly.
- I didn't test other chunk sizes.