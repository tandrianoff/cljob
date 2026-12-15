# cljobs

Find jobs on Craigslist near a location: entry-level by default, or any type you describe in plain words. It's built as a deterministic LangGraph pipeline, with an optional ReAct agent on top for conversation.

```
resolve ─► search ─► dedupe ─► prefilter ─► fetch_details ─► classify ─► rank
 ZIP +      jjj (+ggg)  id + title  title regex    capped,        LLM: right type    drop high-risk,
 nearby     per site    + radius    (no request    throttled,     + scam risk,       sort by risk,
 CL sites               check       for rejects)   body regex     with evidence      confidence, distance
```

With `--type`, an LLM `shortlist` step replaces `prefilter`: it reads the titles and picks which postings to open, since the entry-level title rules don't apply.

The LLM runs only in `classify` and, with `--type`, in `shortlist`. Everything else is plain code, so each run makes a bounded number of requests.

## Setup

```bash
pip install -e ".[dev]"
export OPENAI_API_KEY=...
```

The model is provider-agnostic: any `provider:model` string that LangChain's `init_chat_model` accepts. The default is `openai:gpt-6.1-terra`. To change it, set `CLJOBS_MODEL` or pass `--model`, install the provider's extra, and set its API key:

```bash
# Anthropic
pip install -e ".[anthropic]"; export ANTHROPIC_API_KEY=...
export CLJOBS_MODEL=anthropic:claude-haiku-5-5

# Google
pip install -e ".[google]"; export GOOGLE_API_KEY=...
export CLJOBS_MODEL=google_genai:gemini-2.5-flash

# Local, via Ollama (no key)
pip install -e ".[ollama]"
export CLJOBS_MODEL=ollama:llama3.1
```

## Use

```bash
cljobs 02139 --radius 10
cljobs "Cambridge, MA" --radius 15 --query warehouse --gigs
cljobs 02139 --type "outdoor work, no customer service"
cljobs 02139 --sites boston --max-details 10 --json
cljobs --chat        # ReAct agent
```

From Python:

```python
from cljobs import CraigslistSource, build_graph, run_search
from cljobs.classify import make_llm_classifier, make_title_picker

graph = build_graph(CraigslistSource(), make_llm_classifier(), title_picker=make_title_picker())
state = run_search(graph, "02139", radius_mi=10)  # or job_type="dog walking"
state["results"], state["stats"], state["notes"]
```

Agent:

```python
from cljobs.agent import build_agent
agent = build_agent()
agent.invoke({"messages": [{"role": "user", "content": "entry level jobs within 15 miles of 02139"}]},
             config={"recursion_limit": 12})
```

## Design notes

- **Source.** Search pages are read from the no-JS result list (titles, URLs) plus the schema.org JSON-LD block (coordinates). The two are paired by position, or by title if the counts differ. There's no headless browser.
- **Being polite.** Requests are 2.5–3.5 s apart, cached for 15 minutes and sent with an honest User-Agent. A 403 or 429 raises `CraigslistBlocked` and the run stops with what it has. Nothing tries to get around blocks. A default run makes roughly `sites × categories + max_details` requests, about 30.
- **Sites.** The ZIP is matched to every Craigslist site whose center is within `radius + 35 mi`, up to 3, using `reference.craigslist.org/Areas`. You can override this with `--sites`.
- **Heuristics before the LLM.** Senior titles and "3+ years" bodies are dropped without spending tokens. Ambiguous titles like "Assistant Manager Trainee" are left for the LLM.
- **Entry-level vs. `--type`.** Entry-level searches have tuned rules and criteria, so they're the more robust mode. `--type` relies on the model's judgment: it skips the experience and seniority rules, shortlists by title (200 per call), then judges each opened posting against your description.
- **Scam handling.** Regex hits go to the LLM as hints it can dismiss. Severe patterns (check deposits, gift cards, fees, reshipping, bank info, crypto/wire) raise the risk to at least `medium` whatever the LLM says. `high`-risk postings are dropped.
- **Swappable source.** Anything that implements `JobSource` (`sites_near`, `search`, `get_posting`) works, so an official jobs API can be dropped in.
- **Agent.** The main tool runs the whole graph and returns at most 15 compact results. Assessments are cached by job type and posting ID, so a refined search doesn't pay for the same postings twice.

## Tests

```bash
pytest            # offline: parsers, heuristics, prompts, graph, agent wiring (fixtures + fakes)
pytest -m live    # one real search + posting against craigslist.org
```

The fixtures in `tests/fixtures` are **synthetic**, modeled on Craigslist's markup. If `-m live` fails while the offline tests pass, the markup has changed. Save a real search page and posting over the fixtures, then fix the selectors in `source.py`.

## Caveats

Craigslist's terms of use prohibit automated collection, and Craigslist has sued commercial scrapers. Keep this personal and low-volume. Don't republish listings, and don't add proxy rotation or block evasion.
