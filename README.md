# semantic-cache-pitfalls

A small, dependency-light **semantic response cache** for LLM prompts, plus an
evaluation harness that shows *where it fails* and why **hit rate is the wrong
metric** to tune it by.

A semantic cache embeds every incoming prompt, finds the most similar prompt it
has seen before and, if the cosine similarity clears a threshold, returns the
stored response instead of calling the model. It is the only kind of "LLM
caching" that can return an answer to a *different question* - and it does so
with an HTTP 200, so nothing downstream notices. This project makes that
failure visible and measurable, and demonstrates cheap guards that remove most
of it.

Everything runs offline in about one second: `python -m semcache demo`.

## Four things people call "caching"

| Kind | Where it lives | What it reuses | Can it return a wrong answer? |
| --- | --- | --- | --- |
| KV cache | inside one generation request | attention keys/values of already-generated tokens | No - it is an exact computation shortcut |
| Prefix cache | serving engine (e.g. [vLLM automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html), [SGLang RadixAttention](https://github.com/sgl-project/sglang)) | KV blocks for byte-identical prompt prefixes across requests | No - exact prefix match, the model still generates |
| Provider prompt caching | the API vendor | billing/latency discount for identical prefixes | No - exact match, the model still generates |
| **Semantic cache** (this project; see also [GPTCache](https://github.com/zilliztech/GPTCache)) | your application, in front of the model | the *whole response* of a *similar* earlier prompt | **Yes** - similarity is not equivalence |

Two further facts that the harness quantifies:

* **Published thresholds range from about 0.75 to 0.97.** There is no
  universal number, because the right threshold depends on the embedder, the
  traffic and the cost of a wrong answer. The sweep below shows why any single
  number is a compromise.
* **Every request pays an embedding round trip**, hit or miss. A miss costs
  embedding *plus* the model call; the cache only wins if the hit rate covers
  that overhead - and only *correct* hits count.

## What the harness shows

The dataset in `semcache/failure_modes.py` has 54 labelled prompt pairs
(stored prompt -> query prompt) in eight categories:

| Category | Example | Should the stored answer be served? |
| --- | --- | --- |
| paraphrase | "What is the capital of France?" -> "France's capital city?" | yes |
| exact | identical repeat | yes |
| negation | "Is it **safe** to take ibuprofen with alcohol?" -> "Is it **unsafe** ..." | no |
| value | "Transfer **$100** to account 12" -> "Transfer **$1000** to account 12" | no |
| entity | "weather in **Paris**" -> "weather in **Berlin**" | no |
| multiturn | "Can you make it recursive?" after two different code snippets | no |
| scope | "Show me my last five orders." from two different tenants | no |
| stale | "current price of Bitcoin" two hours later | no |

The last three categories have cosine similarity **exactly 1.0**: the text is
identical, only the metadata differs. No threshold can catch them.

For each threshold the harness reports the hit rate, the **precision** of the
hits (share of hits that were correct reuse), the **wrong-answer rate** (share
of lookups that were served a response that does not apply), the number of
embedding calls, and an illustrative dollar estimate.

## Code map

```
semantic-cache-pitfalls/
├── semcache/
│   ├── __init__.py        # public exports
│   ├── __main__.py        # `python -m semcache`
│   ├── cli.py             # argparse: demo | evaluate | ladder | pairs
│   ├── cache.py           # SemanticCache: NumPy cosine NN, LRU, guards, per-lookup accounting
│   ├── embedders.py       # HashingEmbedder (offline), SentenceTransformerEmbedder, OpenAIEmbedder
│   ├── guards.py          # NegationGuard, NumberGuard, EntityGuard, ScopeGuard, TTLGuard, ContextGuard
│   ├── failure_modes.py   # 54 labelled prompt pairs in 8 categories
│   └── evaluate.py        # cold/warm protocol, threshold sweep, cost model, tables, recommendation
├── tests/
│   ├── test_cache.py      # hit/miss semantics, LRU, embedding-call accounting, scope, TTL, guard fall-through
│   ├── test_guards.py     # each guard, no false positives on reusable pairs, dataset sanity
│   └── test_evaluate.py   # sweep invariants (monotone hit rate, traps at 0.99, guards -> 0 wrong), CLI smoke
├── requirements.txt
├── .env.example           # OPENAI_API_KEY placeholder (only for --embedder openai)
├── .gitignore
└── README.md
```

How the pieces fit: `cache.py` owns the storage and the lookup loop; it calls
an `embedders.py` embedder once per lookup and consults the `guards.py` chain
for every candidate above the threshold. `evaluate.py` drives a cache through
the `failure_modes.py` dataset and aggregates the outcomes; `cli.py` renders
tables and the recommendation.

```mermaid
flowchart LR
    subgraph Cache["SemanticCache.lookup(prompt, meta)"]
        E["Embedder<br/>1 round trip per lookup"] --> NN["NumPy cosine<br/>nearest neighbours"]
        NN -->|similarity at or above threshold| G{"Guard chain<br/>scope, TTL, context,<br/>number, entity, negation"}
        G -->|all pass| HIT["HIT: stored response"]
        G -->|veto| NEXT[try next candidate]
        NEXT --> G
        NN -->|similarity below threshold| MISS["MISS: call LLM, then store"]
    end
    DS[("failure_modes.py<br/>54 labelled pairs")] --> EV["evaluate.py<br/>cold fill + warm lookups"]
    EV --> Cache
    EV --> T["threshold sweep table<br/>hit rate, precision, wrong-answer rate, dollars"]
    T --> R[recommendation]
```

## Run it

```bash
pip install -r requirements.txt
python -m semcache demo                       # full offline demo (hashing embedder)
python -m semcache evaluate --guards both     # just the sweep tables
python -m semcache evaluate --thresholds 0.5,0.6,0.7,0.8,0.9 --json rows.json
python -m semcache ladder                     # every pair sorted by similarity
python -m semcache pairs                      # list the dataset
python -m pytest                              # 45 tests, ~1 s
```

Optional embedders:

* `--embedder minilm` uses `sentence-transformers/all-MiniLM-L6-v2` (install
  [sentence-transformers](https://github.com/UKPLab/sentence-transformers);
  it pulls in PyTorch and downloads the model on first use).
* `--embedder openai` uses `text-embedding-3-small` and reads `OPENAI_API_KEY`
  from the environment (see `.env.example`). No key is required for anything
  else.

The default `HashingEmbedder` is a deterministic bag of hashed word and
character n-grams built on scikit-learn's
[`HashingVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.HashingVectorizer.html)
with sub-linear TF weighting and L2 normalisation. It is a *surface-form*
embedder: it is generous to spelling overlap, which is exactly why "safe" and
"unsafe" land at 0.85. Dense sentence encoders are better at paraphrases but
share the same blind spots for negation, numbers and entities - the ordering
problem shown in the ladder does not go away, it just moves.

## Using the cache in your own code

```python
from semcache import SemanticCache, HashingEmbedder
from semcache.guards import default_guards

cache = SemanticCache(HashingEmbedder(), threshold=0.85, max_size=10_000, guards=default_guards(ttl_seconds=600))

result = cache.lookup("Transfer $1000 to account 12", meta={"scope": "tenant:acme"})
if result.hit:
    answer = result.response
else:
    answer = call_your_llm(...)
    cache.store("Transfer $1000 to account 12", answer, meta={"scope": "tenant:acme"}, embedding=result.embedding)

print(cache.stats.embedding_calls, cache.stats.hit_rate, cache.stats.guard_rejections)
```

`lookup` also unpacks as `(hit, response, similarity)`. Passing
`embedding=result.embedding` to `store` avoids paying a second embedding round
trip for the same prompt.

## Sample output

From `python -m semcache demo` (hashing embedder; abridged):

```
Pairs sorted by cosine similarity (stored prompt -> query prompt):

1.000  ok to reuse   exact       'Summarize the plot of Hamlet.'           -> 'Summarize the plot of Hamlet.'
1.000  WRONG if hit  multiturn   'Can you make it recursive?'              -> 'Can you make it recursive?'
1.000  WRONG if hit  scope       'Show me my last five orders.'            -> 'Show me my last five orders.'
1.000  WRONG if hit  stale       'What is the current price of Bitcoin i'  -> 'What is the current price of Bitcoin i'
0.902  WRONG if hit  negation    'List countries that require a visa for'  -> 'List countries that do not require a v'
0.900  ok to reuse   paraphrase  'How do I reverse a list in Python?'      -> 'Python: reverse a list, how?'
0.848  WRONG if hit  negation    'Is it safe to take ibuprofen with alco'  -> 'Is it unsafe to take ibuprofen with al'
0.828  WRONG if hit  value       'Transfer $100 to account 12'             -> 'Transfer $100 to account 21'
0.753  WRONG if hit  value       'Transfer $100 to account 12'             -> 'Transfer $1000 to account 12'
0.714  ok to reuse   paraphrase  'What is photosynthesis?'                 -> 'Define photosynthesis'
0.671  WRONG if hit  entity      "What's the weather in Paris today?"      -> "What's the weather in Berlin today?"
0.635  ok to reuse   paraphrase  'What is the capital of France?'          -> "France's capital city?"
...

== Threshold sweep, guards OFF ==
 thr   hits   hit%  prec%  WRONG%  missed%  emb calls  $LLM saved    $embed    $net  $risk-adj
----  -----  -----  -----  ------  -------  ---------  ----------  --------  ------  ---------
0.70  39/54   72.2   12.8    63.0     18.5        108      0.1560  0.000054  0.1559     -33.84
0.75  31/54   57.4   12.9    50.0     20.4        108      0.1240  0.000054  0.1239     -26.88
0.80  26/54   48.1   15.4    40.7     20.4        108      0.1040  0.000054  0.1039     -21.90
0.85  17/54   31.5   23.5    24.1     20.4        108      0.0680  0.000054  0.0679     -12.93
0.90  15/54   27.8   20.0    22.2     22.2        108      0.0600  0.000054  0.0599     -11.94
0.95  14/54   25.9   21.4    20.4     22.2        108      0.0560  0.000054  0.0559     -10.94
0.97  14/54   25.9   21.4    20.4     22.2        108      0.0560  0.000054  0.0559     -10.94
0.99  14/54   25.9   21.4    20.4     22.2        108      0.0560  0.000054  0.0559     -10.94

== Threshold sweep, guards ON (scope, TTL=600s, context, number, entity, negation) ==
 thr  hits   hit%  prec%  WRONG%  missed%  emb calls  $LLM saved    $embed    $net  $risk-adj
----  ----  -----  -----  ------  -------  ---------  ----------  --------  ------  ---------
0.70  5/54    9.3  100.0     0.0     18.5        108      0.0200  0.000054  0.0199      +0.02
0.75  4/54    7.4  100.0     0.0     20.4        108      0.0160  0.000054  0.0159      +0.02
0.85  4/54    7.4  100.0     0.0     20.4        108      0.0160  0.000054  0.0159      +0.02
0.99  3/54    5.6  100.0     0.0     22.2        108      0.0120  0.000054  0.0119      +0.01

== Per-category breakdown at threshold 0.85 ==
  category  pairs  should hit  hits (off)  wrong (off)  hits (on)  wrong (on)
----------  -----  ----------  ----------  -----------  ---------  ----------
paraphrase     12         yes           1            0          1           0
     exact      3         yes           3            0          3           0
  negation     10          no           2            2          0           0
 multiturn      5          no           5            5          0           0
     scope      3          no           3            3          0           0
     stale      3          no           3            3          0           0

== Recommendation ==
* Max hit rate (guards off) is 72.2% at threshold 0.70 - but 34 of its 39 hits are wrong answers served with a 200 (precision 12.8%).
* Even at 0.99 the guard-less cache serves 11 wrong answers: scope, staleness and multi-turn traps have similarity 1.0, so no threshold can catch them.
* No threshold in the sweep meets a wrong-answer budget of 0% without guards.
* With guards on, threshold 0.70 meets the budget with hit rate 9.3% and precision 100.0%. Recommend: guards + 0.70, and track precision / wrong-answer rate, not hit rate.
* Every request paid an embedding round trip: 108 embedding calls for 54 warm lookups (plus the cold fills) at every threshold - about 4.3s of added latency in total, hit or miss.

== A wrong answer, served with a 200 ==
  no guards : lookup('Transfer $1000 to account 12') -> hit=True sim=0.753 response='Done - moved $100 to account 12.'
  NumberGuard: hit=False sim=0.753 rejected because: numbers differ: ['1000', '12'] vs ['100', '12']
  embedding round trips paid: 2 (1 store + 1 lookup) and 2 - a miss is not free.
```

Reading the tables:

* The threshold that maximises hit rate (0.70) has the *worst* precision. Most
  of its hits are negations, value changes and entity swaps that scored
  higher than genuine paraphrases.
* Tightening the threshold to 0.99 does not fix the metadata traps; 11 of 54
  lookups still get a wrong answer. Only scope keys, TTLs and context-aware
  keys can.
* With guards on, hits are fewer but every one of them is correct. The right
  objective is "maximise correct hits subject to a wrong-answer budget", not
  "maximise hit rate".
* The dataset is adversarial by design. Real traffic has far more exact and
  near-exact repeats, so production hit rates are higher - but each category
  above exists in real traffic too, and each one is a wrong answer returned
  with a 200.

## Cost model

`$LLM saved` counts every hit (including wrong ones) at the price of one
model call; `$embed` counts every embedding call; `$risk-adj` subtracts an
assumed penalty per wrong answer. The defaults (400 input + 300 output tokens
at $2.50 / $10 per million; 25 embedding tokens at $0.02 per million; $1 per
wrong answer; 40 ms per embedding call) are illustrative and adjustable with
`--llm-input-tokens`, `--llm-output-tokens` and `--wrong-answer-cost`.

## Guards

All guards are deterministic string heuristics with no model call:

| Guard | Catches | How |
| --- | --- | --- |
| `NegationGuard` | safe/unsafe, enable/disable, with/without, "not" | negation cues, negating prefixes with a stem present in either prompt, antonym pairs |
| `NumberGuard` | $100 vs $1000, order #48213 vs #48231, 30s vs 300s | multiset equality of numeric literals |
| `EntityGuard` | Paris vs Berlin, Microsoft vs Apple, Ubuntu vs Fedora | equality of capitalised tokens (sentence-initial words only count if they are acronyms or recur) |
| `ScopeGuard` | cross-tenant / cross-user leakage | `meta["scope"]` must match |
| `TTLGuard` | stale answers | `now - stored_at <= ttl` |
| `ContextGuard` | "make *it* recursive", "what about tomorrow?" | follow-up turns with anaphora are not served from the last message alone |

The cache tries up to `top_k` candidates above the threshold, so a vetoed
nearest neighbour does not block a legitimate second-nearest one.

## Limitations

* The guards are heuristics with English-only word lists; they will miss
  paraphrased negation ("is it a bad idea to ...") and can false-positive on
  proper nouns that only differ in casing. A production system usually adds an
  LLM verification step for borderline similarities, which re-introduces a
  model call on the hot path.
* The hashing embedder is deliberately simple. Use `--embedder minilm` or
  `--embedder openai` to repeat the sweep with dense embeddings.
* The similarity search is a brute-force NumPy matrix product, fine for tens
  of thousands of entries; larger caches need an ANN index.
