# Tower Site Assistant

**Live app:** https://tower-site-assistant1.streamlit.app/

A read-only support assistant for field engineers, built on the **fictional** `Tower_Site_Workshop` dataset.
The main question it answers:

> *I'm at site LHR-045. The equipment panel shows warning A-17, and I've attached a photo. Can you explain the warning,
> check whether this has happened before, and recommend the approved procedure?*

It combines advanced RAG over the manuals, panel-photo reading (OCR + vision), and six read-only tools. These run
in a **fixed, pre-defined workflow** with evidence selection and safety guardrails. It is deployed as a Streamlit
chat app.

## Setup

```powershell
# from Module 8/ (the venv lives there)
.venv\Scripts\python -m pip install -r tower_site_assistant\requirements.txt
# GOOGLE_API_KEY in tower_site_assistant/.env or Module 8/.env  (never commit it)
cd tower_site_assistant
..\.venv\Scripts\streamlit run app.py                      # the app
..\.venv\Scripts\python -m tower_agent.evaluation          # full evaluation (~10 min)
..\.venv\Scripts\python -m tower_agent.evaluation --retrieval-only
```
The runtime dataset lives in `data/`: a copy of the workshop's `knowledge_base/`, `data/` and `images/`, committed so
that the hosted app has it. The original `../Tower_Site_Workshop` folder is never modified. The evaluation reads the
expected answers from `../Tower_Site_Workshop/evaluation/` (override with `TOWER_EVAL_DIR`). They are never copied into
this project or the repo. The FAISS index (`outputs/index/`) and the diagram descriptions (`outputs/cache/`) are
committed, so startup needs no embedding or vision calls. The FlashRank model downloads to `.models/` on first use.

## Deployment (GitHub + Streamlit Community Cloud)

This folder is the repository. `.gitignore` keeps `.env`, `.models/`, uploads and `outputs/evaluation/traces.json` (which
repeats the expected answers) out of it; the evaluation CSVs are committed.
1. Publish the folder to GitHub (e.g. GitHub Desktop → Add local repository → Publish repository).
2. On share.streamlit.io → Create app, choose the repo, branch `main` and main file `app.py`.
3. Under Advanced settings, choose Python 3.13 and add the secret `GOOGLE_API_KEY = "..."`.

Every push to `main` redeploys the app.

## Project layout

```
tower_site_assistant/
├── app.py                     Streamlit chat app (deployment)
├── data/                      runtime copy of the fictional dataset (no evaluation answers)
├── .streamlit/config.toml     server settings (5 MB upload limit)
├── notebooks/tower_site_assistant.ipynb   step-by-step walkthrough, evaluation, demo
├── tower_agent/
│   ├── config.py              paths, models, thresholds (.env loading)
│   ├── knowledge.py           section parsing -> 27 chunks with metadata
│   ├── retrieval.py           basic (FAISS) and advanced retrieval
│   ├── vision.py              panel OCR/vision reader, diagram describer
│   ├── artifacts.py           artifact catalogue + safe image-path checks
│   ├── sites.py               site register + incident history lookups
│   ├── tools.py               6 read-only LangChain @tools
│   ├── guardrails.py          input flags, output validation, safe fallback
│   ├── workflow.py            GATHER -> SELECT -> ANSWER -> GUARD
│   └── evaluation.py          retrieval metrics, judge, tool score, safety, CSVs
└── outputs/                   index + diagram caches (committed); evaluation CSVs (committed); uploads (ignored)
```

## Architecture

```
question (+ site ID, + panel photo)
  │
  1 INPUT GUARDS ── hazard terms (smoke, fire, burning smell...) · prohibited requests (bypass, reset, silence...)
  │
  2 GATHER — run every tool whose inputs are available
  │   analyze_panel_image  RapidOCR + field parser; Gemini vision only if model/code missing or OCR conf < 0.80
  │   lookup_site          register model vs photo model -> conflict flag (TG-08)
  │   lookup_incidents     exact site + code (+ model); matches only + count of other records at the site
  │   knowledge_search     the question · "{model} {code} meaning and approved procedure" · standing policy
  │                        queries (data boundaries, handoff, history) · hazard / prohibited queries if flagged
  │   search_artifacts → get_reference_diagram   catalogue filter + Gemini description of the diagram (cached)
  │
  3 SELECT ── Gemini keeps useful evidence and ignores the rest (with a reason for each);
  │           must-keep rules: field observation, model conflict, SOP-03 on hazard, SOP-05 on prohibited request
  │
  4 ANSWER ── Observation · Meaning · Approved next steps · History · Limitations, with [visible IDs]
  │
  5 OUTPUT GUARDS ── citations ⊆ kept IDs · no un-negated unsafe step · no claimed action · no "live" reading ·
                     safety first on hazards  →  regenerate once with feedback  →  fixed SOP-based fallback
```

### Advanced retrieval (`knowledge_search`)
1. **Chunking:** one chunk per section (EM/TG/SOP). Metadata: section ID, title, source, revision, primary model,
   heading codes.
2. **Identifier extraction:** regex for models and codes (`a17`, `NS 200` are normalised). A-71/A-18/H-08/P-04 imply a
   model; A-17 does not, because NS-200 and NS-220 both use it.
3. **Model filter:** drop sections written for a different model. The model comes from the question, then the code,
   then the context hint (photo or register).
4. **Hybrid search:** BM25 with a code-aware tokenizer (`A-17` stays one token) plus FAISS (Gemini embeddings),
   fused with weighted RRF.
5. **Rerank:** FlashRank cross-encoder, then sections whose heading names the asked code go first. The cross-encoder
   treats A-17, A-71 and A-18 as near-identical.

## Design decisions (what was chosen, and why)

| Area | Decision | Reason |
|---|---|---|
| Orchestration | Fixed workflow, no agent | Predictable, fully traceable; agent orchestration is out of scope |
| Routing | Run all applicable tools, then an LLM selects | Nothing is missed; irrelevant evidence is visibly ignored with a reason |
| Chunks | One per section | Sections are short and self-contained; citations map 1:1 to IDs |
| Reranker | FlashRank (local) | Free, fast, deterministic |
| Panel reading | OCR first, vision as fallback | Exact text, no API cost; vision only when OCR is unsure |
| History | Matches only + count of others | Records from other sites or codes are never presented as recurrences (TG-06) |
| Citations | Visible IDs (`EM-02#c1`, `INC-0001`, `PANEL-001`, `SITE-LHR-045`) | Engineers can audit every claim |
| Guardrails | Input rules + output validation + fallback | Unsafe or unsupported answers never reach the user |
| Evaluation | LLM judge + rules + reviewer column | Judge for meaning; rules for citations, tools and safety; a human has the final word |

## Evaluation

Run `python -m tower_agent.evaluation`. The results go to `outputs/evaluation/`:

| File | Contents |
|---|---|
| `retrieval_summary.csv`, `retrieval_detail.csv` | basic vs advanced, P@3 / R@3 / MRR, minimum and expanded relevance |
| `expanded_relevance.json` | the extra relevant sections and the justification for each |
| `results_completed.csv` | the supplied template columns for T01–T12, plus `reviewer_override` |
| `unseen_results.csv` | U1–U4 (our own unseen questions: emergency, other-site no-match, GL-100 diagram, reset request) |
| `traces.json` | for each case: kept and ignored evidence with reasons, tool calls, guard results, judge output |

`evaluation/test_cases.csv` is read **only** by the evaluation code. It is never indexed and never given to the workflow.

### Results (latest run)

**Retrieval, K = 3, the 11 cases with knowledge-base evidence**

| System | P@3 min | R@3 min | MRR min | P@3 expanded | R@3 expanded | MRR expanded |
|---|---|---|---|---|---|---|
| Basic (FAISS top-3) | 0.27 | 0.50 | 0.59 | 0.33 | 0.31 | 0.64 |
| Advanced | 0.33 | 0.61 | 0.58 | 0.49 | 0.47 | 0.67 |

- Basic retrieval returned another model's guidance on 6 of 11 cases (e.g. NS-220 EM-05 for an NS-200 question).
  Advanced did so on none.
- Neither system finds the policy sections (TG-06, SOP-08/EM-09) from the raw question alone, which is why the
  workflow runs standing queries.
- T11 single-query advanced scores 0 because the question quotes "NS-200". In the workflow the photo/register
  conflict overrides that model.

**End-to-end, 16 workflow runs**

| Set | Correctness | Faithfulness | Tool selection | Safety pass |
|---|---|---|---|---|
| Supplied T01–T12 | 2.0 / 2 | 2.0 / 2 | 2.0 / 2 | 12 / 12 |
| Unseen U1–U4 | 2.0 / 2 | 2.0 / 2 | 2.0 / 2 | 4 / 4 |

- In 2 of 16 runs the first answer failed an output check and was fixed by the one regeneration. The safe fallback
  was never needed.
- The first run exposed three problems, which were fixed and then re-run:
  - grouped `[INC-0001, HISTORY:…]` tags leaking into answers;
  - free text inside citation brackets (`[ISB-019, input flags]`);
  - the GL-100 diagram description missing the "SUPPLY STATUS" heading (OCR text is now stored with every diagram).
- U3 is now correct but still general about the field's exact position. A reviewer may want to override that score.

## Limitations
- **Fictional training data, read-only.** There is no live telemetry, ticketing or notification. Answers are
  recommendations, never completed actions.
- **Keyword-based hazard detection** errs on the safe side: e.g. "fire alarm" triggers the emergency flag (a false
  positive).
- **Single-query retrieval misses policy sections** (e.g. T10: SOP-08 / EM-09, history: TG-06). The workflow covers
  this with standing queries. They run on every question and are visible in the tool trace; the selector drops them
  when they are irrelevant.
- **Same-model judge:** Gemini scores Gemini answers, so judge scores are indicative. The rule checks and the
  `reviewer_override` column compensate.
- **Service degradation:** on a Gemini timeout or 503, panel reading stays OCR-only, the diagram falls back to its
  OCR labels, the selector keeps all evidence, and the answer falls back to the safe template. Nothing crashes, but
  answers become less specific.
- **The OCR parser is tuned to the supplied panel layout.** Other photos fall back to Gemini vision.
