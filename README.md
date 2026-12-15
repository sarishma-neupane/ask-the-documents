# Ask the Documents

This is a small FastAPI service that answers customer questions for Tavor Trail Gear, a made-up outdoor store.
You can ask in English or Hebrew. It only answers from the 12 help-centre documents, and it shows which passages it used.
If the answer isn't in the documents, it tells you instead of making something up.

The task brief is in [TASK.md](TASK.md).

## Setup and run

You need Python 3.10 or newer and a free API key from [Gemini](https://aistudio.google.com/apikey).

```bash
git clone <repo-url> ask-the-documents && cd ask-the-documents
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # put your key in .env
uvicorn app.main:app --port 8000
```

Put your `GEMINI_API_KEY` in `.env`.

The first start takes a while because it downloads the embedding model (about 2.2 GB). After that it starts in around 10 seconds.

Then try a question from another terminal.

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How much does standard delivery cost?"}'
```

For the stretch part I did option (a), the evaluation script. Keep the service running and run `python evaluate.py`.

## Design

The flow is simple. The question gets turned into a vector, I find the 8 closest chunks, and the LLM writes the answer using only those chunks.

For embeddings I use `BAAI/bge-m3`, and it runs on the CPU. Some questions are in English but the answer only exists in a Hebrew document, like q5. bge-m3 handles that much better than the other models I tried.

I didn't use a vector database. There are only 100 chunks, so I keep them in a numpy array and compare the question with all of them. It's instant and there's nothing extra to install.

For the LLM I use Gemini `gemini-2.5-flash`. It's free and it's fine with Hebrew.

For chunking, every section of a document becomes one chunk, and I put the section's headings on top of it. A line like "Costs 25 NIS." doesn't mean much alone, but with "Standard delivery" above it the search can find it.

A few things about how the answer is made.

- The LLM gets the 8 best passages and has to reply in JSON with the answer, whether it could answer, and which passages it used.
- If the question has Hebrew letters, the answer comes back in Hebrew. Otherwise it's English.
- If the LLM can't answer, the service sends a fixed "couldn't find it" message, so it never guesses.

Here's how the embedding models did when I tested search on 13 questions. The score is how often the right document came first.

| Model | Score |
|---|---|
| multilingual-e5-small | 7/13 |
| multilingual-e5-base | 7/13 |
| bge-m3 | **12/13** |

## Results

I ran `python evaluate.py` with Gemini and all 6 questions came out right.

| # | Question | System answer | Source | Correct? |
|---|---|---|---|---|
| q1 | Standard delivery price, and when is it free? | 25 NIS, free for orders above 349 NIS | en_02_shipping_policy.md | Yes |
| q2 | Summit Club, how many days to return? | 30 days | en_03_returns_and_refunds.md | Yes |
| q3 | Be'er Sheva branch hours on Tuesday? (asked in Hebrew) | 9:30 to 19:00 (answered in Hebrew) | he_01_branches_and_pickup.md | Yes |
| q4 | Two-person tent rental price and minimum days? (asked in Hebrew) | 60 NIS a day, at least 2 days (answered in Hebrew) | he_04_gear_rental.md | Yes |
| q5 | Zipper replacement price? (answer only in a Hebrew document) | 90 NIS | he_03_repair_lab.md | Yes |
| q6 | Price of the Ridgeline Aravah 2 tent? (not in the documents) | "Sorry, I could not find the answer…" | none | Yes |

## Decision log

1. **bge-m3 for search** ([retrieval.py](app/retrieval.py))
   - Questions are in English or Hebrew, and sometimes the answer is in the other language. In q5 the question is in English but the answer is in a Hebrew document.
   - In my test, e5 found the right document first 7 out of 13 times, and bge-m3 did it 12 out of 13 times.
   - The downside is that it's a big download, about 2.2 GB.

2. **No vector database, just a numpy array** ([retrieval.py](app/retrieval.py))
   - There are only 100 chunks. The code compares the question with every chunk, which is instant and always exact.
   - A database would be one more thing to install, for no gain at this size.

3. **Split by section, with the headings added** ([chunking.py](app/chunking.py))
   - Each section covers one topic, like prices, opening hours or a return rule.
   - A line like "Costs 25 NIS." alone doesn't say what costs 25 NIS. Adding "Shipping Policy > Standard delivery" in front fixes that.
   - The repeated "fictional company" line is removed because it doesn't help answer anything.

## Limitations

These are things I'd improve with more time.

- Right now the LLM decides if a question can be answered. Making it quote the exact sentence it used would be safer.
- There's no reranker. I'd like to try `bge-reranker-v2-m3` and compare.
- The embedding model is big, about 2.2 GB.
- The embeddings are rebuilt every time the server starts. That's fine for 12 documents, but for a real store I'd save them.
- There are no retries. If the free API hits its limit, you get a 502 error.
- The evaluation only checks the numbers in the answer. That works here but not for open questions.

## Time spent

I worked on it over two days, 14 and 15 December.

## Project layout

```
app/main.py         the API, POST /ask and GET /health
app/chunking.py     splits the documents into sections
app/retrieval.py    embeddings and search
app/generation.py   asks the LLM and builds the response
app/config.py       settings from .env
evaluate.py         runs the sample questions and prints a score
```
