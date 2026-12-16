# llm-code: from basic RAG to an AI agent

A question-answering assistant for the [DataTalks.Club](https://datatalks.club/faq) course FAQ.
It runs on a local LLM with [Ollama](https://ollama.com), so it's free and needs no API key.

I built it while learning from [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) (module 1, Agentic RAG).
Each notebook goes one step further than the one before.

## What is this project for?

An LLM knows a lot about the world, but it doesn't know the details of a specific course.
If you ask *"I just discovered the course. Can I join now?"*, it can't give a reliable answer.

This project solves that by searching the course FAQ and giving the results to the LLM.
It does this in three ways, from simple to smart:

| Version | Who chooses the search words? | Number of searches |
|---|---|---|
| **1. Basic RAG** | Python, using the user's exact words | Always 1 |
| **2. Function calling** | The LLM | 1, handled by hand |
| **3. Agent loop** | The LLM | As many as it asks for, up to 5 rounds |

## Which file shows what?

Read the notebooks in this order:

| # | Notebook | What it shows |
|---|---|---|
| 1 | [complete_notebook.ipynb](complete_notebook.ipynb) | RAG built from zero: load the FAQ, search it, build the prompt, ask the LLM |
| 2 | [notebook.ipynb](notebook.ipynb) | The same RAG in a few lines, using the helper files below |
| 3 | [sqlite-ingest.ipynb](sqlite-ingest.ipynb) | Saving the search index to disk (`faq.db`), so it isn't rebuilt every time |
| 4 | [agents.ipynb](agents.ipynb) | Where basic RAG fails, and function calling step by step |
| 5 | [agentic-loop.ipynb](agentic-loop.ipynb) | A small agent that can search several times before it answers |

| Helper file | What it does |
|---|---|
| [ingest.py](ingest.py) | Downloads the FAQ and builds the search index |
| [rag_helper.py](rag_helper.py) | `RAGBase` class: search → build prompt → ask the LLM |

## What can you learn from it?

- **RAG** (Retrieval-Augmented Generation): how to make an LLM answer from your own data.
- **Keyword search**, in memory (`minsearch`) and saved on disk (`sqlitesearch`).
- **Function calling**: how an LLM asks Python to run a function.
- **The agent loop**: how an LLM can keep using tools until it has an answer.
- **Local LLMs**: how to use Ollama with the `openai` Python package.

## How does function calling work?

**The LLM thinks, Python acts.** The LLM can only send text, so it asks Python to run the search.

1. **Python → LLM:** sends the question and a description of the `search` tool.
2. **LLM → Python:** asks for a search, with search words it wrote itself.
3. **Python:** runs the search in the FAQ.
4. **Python → LLM:** sends the whole conversation again, plus the results. The LLM has no memory between calls.
5. **LLM:** reads the results.
6. **LLM → Python:** sends the final answer.

```
   🐍 PYTHON (notebook)                    🤖 LLM (Ollama)
   ────────────────────                    ───────────────
1. question + tool  ───────────────────▶
2.                  ◀─────────────────── "please search for X"
3. runs search()
4. question + request + results ───────▶
5-6.                ◀─────────────────── final answer ✅
```

The agent loop repeats steps 2-4 until the LLM stops asking for searches.

<details>
<summary>Show the code</summary>

```python
# 1. First call: question + tool
response = openai_client.responses.create(model=MODEL, input=messages, tools=[search_tool])

# 2. Find the LLM's request (qwen3 puts a "reasoning" item first, so don't use output[0])
call = next(o for o in response.output if o.type == "function_call")
print(call.arguments)                      # {"query": "Can I join the course?"}

# 3. Python runs the search
results = search(**json.loads(call.arguments))

# 4. Add the LLM's request + the results to the history, then call again
messages.extend(response.output)
messages.append({
    "type": "function_call_output",
    "call_id": call.call_id,
    "output": json.dumps(results),
})
response = openai_client.responses.create(model=MODEL, input=messages, tools=[search_tool])

# 5-6. The final answer
print(response.output_text)
```

</details>

## What I found out

- **Bad search means a bad answer.** Keyword search doesn't understand typos or synonyms.
  "Olama" instead of "Ollama" was enough to break basic RAG.
- **An agent doesn't fix everything.** `llama3.2` and `qwen3:8b` both kept the "Olama" typo in their search.
- **With Ollama, use the `system` role for instructions.** The course uses `developer`, which works with OpenAI,
  but in my setup Ollama ignored it for both models.
- **Reset `messages` before each run.** Running an `append` cell twice adds duplicates,
  and the request can become too long for the model (4096 tokens in my setup).
- **An empty `output_text` isn't always an error.** It can mean the LLM asked for a search instead of answering.

## How to run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

1. Install the Python packages:

   ```bash
   uv sync
   ```

2. Download the two models (about 7 GB in total):

   ```bash
   ollama pull llama3.2
   ```

   ```bash
   ollama pull qwen3:8b
   ```

3. Start Ollama, then open the notebooks:

   ```bash
   uv run jupyter lab
   ```

`faq.db` is not in the repository. Run `sqlite-ingest.ipynb` to create it.

## Links

- [LLM Zoomcamp, module 1: Agentic RAG](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/01-agentic-rag)
- [Course video](https://www.youtube.com/watch?v=PQpQOR3Un3w&list=PL3MmuxUbc_hLZFNgSad56pDBKK8KO0XIv&index=17)
