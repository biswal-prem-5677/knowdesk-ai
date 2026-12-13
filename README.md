# InsightFlow

**Upload a messy sales export. Get a verified answer to "what happened, why, and what's next", in a form a business owner can forward.**

InsightFlow is a small-business analytics app: a data-quality audit with approved cleaning, KPIs, driver analysis ("why did revenue fall?"), backtested forecasts with honest ranges, evidence-backed recommendations, plain-English Q&A, and a PDF brief plus Excel workbook. It runs on your machine; an AI model is optional.

> All demo data is **synthetic** (a fictional online store, ₹, 22 months, ~43,000 order lines) with *planted* problems and causes, so every feature can be checked against ground truth.

![Why it changed](docs/screenshots/3_why_it_changed.png)

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Click **Load demo: messy export**, then **Confirm columns**, then **Apply selected fixes**, then open **Why it changed** and **Ask your data**. To use your own file: upload a CSV/XLSX with at least a date column and an amount (or quantity × unit price). Order IDs, customers, products, regions and costs unlock more.

Tests and evaluation: `pytest` (66 tests, about a minute) and `python -m evaluation.run_eval` (writes `evaluation/results.md`).

## The owner's problem → what it does

| Owner's problem | What InsightFlow does | Where |
|---|---|---|
| "My export is a mess; I don't trust the numbers." | Profiles the file, shows a **transparent health score**, proposes each fix with examples, applies only what you approve, keeps an **audit trail** with before/after row counts, supports exact undo/reset, never changes the original. | Data workspace |
| "I have numbers but don't know where money goes." | KPI overview with plain-English definitions; products that sell a lot but earn little; margin lost to discounting. | Overview, Insights |
| "Why did sales fall?" | Contributions by product/region/category; **price vs volume vs mix** that add up exactly; orders vs order size; discount changes; sales gaps. | Why it changed |
| "I find problems too late." | Unusual days; products that stopped selling for longer than chance allows (stock-outs); loyal customers overdue to reorder. | Insights |
| "What happens next? What do I reorder?" | **Backtested** forecasts with 80/95% ranges; refuses when data is too thin; restock quantities from lead time and forecast error. | Forecast lab |
| "I can't query my data." | Ask in plain English. Every answer shows its evidence, SQL, columns used and definitions. | Ask your data |
| "Should I change prices?" | What-if with the break-even volume change, stated assumptions. | What-if |
| "I need to send this to my manager." | A 4-page PDF brief and an Excel workbook (`docs/samples/`). | Reports |

![Ask your data](docs/screenshots/4_ask_your_data.png)

## What makes the numbers trustworthy

1. **The original file is never modified.** Every change is a named, approved, logged action; undo is exact (the working data is rebuilt from the original plus approved actions).
2. **Amounts are never invented.** Missing amounts are not set to zero; suspicious values (e.g. slipped decimals) are *flagged*, and excluded only if you say so. Duplicate removal is on by default only when order IDs make duplicates unambiguous.
3. **One metric registry.** "Revenue" means the same thing on the dashboard, in a chat answer and in the PDF.
4. **A language model never computes a number.** It chooses from vetted tools and narrates their results. Every number in its reply is checked against the computed results; if anything cannot be verified, the computed summary is shown instead.
5. **Read-only SQL on three layers**: a parser allows exactly one `SELECT` over one table; the database is opened read-only with external file access disabled and configuration locked; results are capped and time-limited.
6. **Forecasts you can defend**: rolling-origin backtests against a naive baseline, the baseline is used if nothing beats it by a meaningful margin, intervals are calibrated on the model's own past errors (coverage is reported), and short or empty series are refused.
7. **Findings use association language and state confidence and why.** A sales gap does not prove a stock-out; the app says so.

## How it works

```mermaid
flowchart LR
  A[CSV / XLSX] --> B[Column mapping<br/>you confirm]
  B --> C[Profile + health score]
  C --> D[Approved cleaning<br/>audit trail, undo]
  D --> E[(DuckDB, read-only)]
  E --> F[Metric registry]
  F --> G[Drivers · anomalies · segments · forecast · what-if]
  G --> H[Vetted tools]
  H --> I[Router (offline)]
  H --> J[LLM (optional)<br/>numbers verified]
  G --> K[Recommendations]
  K --> L[PDF brief · Excel · app]
```

## Verified against ground truth

`pytest`: **66 passed**. `python -m evaluation.run_eval`: **50 / 50 questions correct, 0 answers containing an unverified number.** Expected answers come from plain pandas on the generator's perfectly clean frame; the system under test goes messy CSV → mapping → approved cleaning → DuckDB → tools (different code path, same numbers).

| Planted in the demo data | What InsightFlow found |
|---|---|
| 140 duplicate rows | all 140 removed (rows identical incl. invoice number) |
| 3 formats of date, text-formatted amounts (`₹1,299.00`, `Rs. 2,499`) | all parsed; totals match ground truth to the paisa after approved cleaning |
| 345 blank product names, 216 blank regions | kept in the totals as "Unknown" (never dropped or zero-filled) |
| 5 slipped-decimal amounts | flagged; excluded only on approval; counted against the health score until then |
| Stock-out of one product, 9–23 Oct 2026 | detected exactly (15 days) with no false alarms on the other 23 products; explains 67% of the October decline |
| Heavy discounting in one region from 1 Oct | discount rate 2.8% → 20.3% in that region; margin −3.5 points; price effect isolated |
| Site outage (17 Aug 2025), one bulk order (14 Mar 2026) | exactly those two days flagged as unusual |

The tests also caught two real bugs during development (a masking function that mapped customer IDs to themselves, and a what-if parser that applied "cut" to the wrong clause), which is why those paths have dedicated tests.

## Privacy and security

- **Built-in mode (default): nothing leaves your device.**
- **With an AI model:** only aggregated tool results are sent (at most 50 rows each, never raw rows). Customer identifiers are replaced with random tokens before sending and restored in the reply. The sidebar's answer panel shows exactly what was sent.
- Uploads are limited by size, type and row count; keys are held in session memory (or environment variables) and never written to disk; the demo needs no keys.
- Before putting **client data** in a hosted deployment, add authentication and tenant isolation (see Limitations).

## Optional AI model

Set the answer engine in the sidebar, or use environment variables (`.env.example`).

- **Claude** (`ANTHROPIC_API_KEY`, model via `INSIGHTFLOW_ANTHROPIC_MODEL`) using the Messages API with tool use.
- **OpenAI-compatible** endpoints, including local **Ollama** (`http://localhost:11434/v1`) for fully local use. Smaller local models are usually weaker at choosing tools.

## Forecasting: what it will and won't do

Models: repeat last value, repeat last cycle, typical weekly pattern, moving average, exponential smoothing, Holt-Winters, an intermittent-demand model for sparse series, and a blend. Series are daily (whole business) or weekly (single product). It needs at least 8 weeks of daily history; with under two years it cannot learn yearly patterns; promotions, price changes, holidays and stock-outs are not modelled. Out-of-sample shocks (like the planted October stock-out) correctly fall outside the range; that is what **Why it changed** is for.

## Limitations (please read)

- Developed and tested on **synthetic data only**. A first real client file will surface surprises (column names, formats, business rules); the mapping screen, synonym lists in `schema.py` and the cleaning actions are the extension points.
- The Claude and OpenAI-compatible providers follow the documented tool-use formats and are tested with a scripted stand-in, but were **not run against live endpoints** during development.
- Single-user app. For several clients you need authentication, tenant isolation, encryption at rest and a retention policy.
- No churn model: that needs labelled history. The win-back list uses each customer's own order rhythm instead.
- Performance was checked at ~43,000 rows, not millions. Profit and margin cover only lines that have a cost.

## Roadmap

Connectors for Tally, Shopify and marketplace seller reports; scheduled monthly brief by email/WhatsApp; supervised churn with SHAP when labels exist; multi-location inventory; Hindi/Hinglish questions; authentication and workspaces.

## Deploy

- **Docker:** `docker build -t insightflow . && docker run -p 8501:8501 insightflow`
- **Streamlit Community Cloud:** push the repo, point it at `app/streamlit_app.py`. Use the demo data only unless you add authentication.

## Project layout

```
app/                 Streamlit UI (streamlit_app.py + ui/ pages)
insightflow/         the engine (UI-independent, tested)
  parsing, schema, ingest, cleaning, profile   data intake and trust
  engine, metrics, sql_guard                   DuckDB engine, metric registry, SQL safety
  drivers, anomalies, segments, profitability  explanation and detection
  forecast, scenarios, inventory, recommend    prediction and decisions
  ask/  tools, router, grounding, privacy, llm, agent
  reports, viz, demo_data, context
evaluation/          50-question ground-truth evaluation
tests/               66 tests
docs/                screenshots, samples, PILOT_PLAYBOOK.md
```

## Tested with

Python 3.12.3, pandas 3.0.6, DuckDB 2.0.1, Streamlit 1.68, Plotly 7.2, statsmodels 0.15, sqlglot 30, ReportLab 5. Exact versions: `requirements.lock.txt`. No licence file is included; add one before publishing.
