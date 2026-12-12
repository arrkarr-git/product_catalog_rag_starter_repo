# Approach: Conversational SHL Assessment Recommender

## 1. System Architecture & Design Choices

The service is a stateless FastAPI application built around a verification-first principle: **the LLM proposes candidate IDs and dialogue; deterministic backend code verifies and hydrates every recommendation**.

Each `POST /chat` request executes a two-stage pipeline using `claude-haiku-5.5` over the provided OpenAI-compatible `OPENAI_BASE_URL`:

1. **Stage 1 — Planner & Shortlister (`app/agent.py`):** Reads the full conversation history alongside a compact in-memory directory of the entire SHL Individual Test Solutions catalog (`id|name|test_type|duration|job_levels`). Outputs strict JSON selecting an action (`clarify`, `recommend`, `compare`, or `refuse`), up to 22 direct catalog IDs, multi-facet search queries, and extracted constraints (preferred/excluded test types, max duration, refinement/confirmation flags).
2. **Deterministic Retrieval & Fusion (`app/retrieval.py`, `app/catalog.py`):** Merges Stage-1 direct picks, multi-query BM25Okapi lexical scores, and SHL acronym/alias lookups (e.g., `OPQ` → `OPQ32r`, `GSA` → `Global Skills Assessment`, `G+` → `SHL Verify Interactive G+`) via Reciprocal Rank Fusion (RRF), applying soft boosts for matching test types and duration limits.
3. **Stage 2 — Grounded Reranker & Responder (`app/agent.py`):** Receives full catalog descriptions, durations, job levels, and languages for only the top 35 retrieved candidates, then outputs a concise reply and an ordered `selected_ids` list prioritizing positions 1–5 for Recall@5.
4. **Deterministic Verifier:** Maps `selected_ids` directly to in-memory catalog entries to populate exact `name`, `url` (`link`), and comma-separated `test_type` codes derived from catalog `keys`. Because the LLM never generates URLs or structured assessment objects directly, out-of-catalog URL hallucinations are structurally impossible.

**Statelessness & Guardrails:** No per-conversation state is stored. To support mid-conversation refinements (`"drop OPQ"`, `"add personality"`), the backend deterministically extracts previously recommended catalog items from prior assistant turns and pins them into the Stage-2 candidate pool. Deterministic guards also enforce the 8-turn cap (blocking clarification loops past user turn 2), force `recommendations: []` on clarifications/refusals, and require zero network calls at startup so `GET /health` returns 200 offline in <1s.

## 2. Retrieval Stack Justification

Instead of adding an external embedding pipeline and Chroma vector index, we use a **compact full-catalog Stage-1 shortlister + zero-dependency BM25Okapi + alias lookup with RRF**.

- **Zero semantic blind spots:** The Individual Test Solutions catalog is compact enough to scan in Stage 1 without chunking loss, while custom tokenization preserves technical terms (`C++`, `C#`, `.NET`, `G+`, `OPQ32r`).
- **Operational reliability:** Eliminates startup embedding failures, reduces container size and cold-start latency (<1s), stays well inside the 2 CPU / 4 GB RAM container budget, and keeps end-to-end `/chat` latency between 4–14s (well under the 30s limit).

## 3. Prompt Design

Both stages enforce strict JSON contracts validated via Pydantic (`PlannerOutput`, `GeneratorOutput`) with automatic fallback parsing:

- **Scope & Safety:** The planner explicitly refuses general HR advice (interview questions, salary benchmarks, JD writing), legal/compliance queries (EEOC/GDPR), unrelated topics, and prompt-injection attempts (including requests to recommend non-SHL platforms).
- **Grounded Comparisons:** Comparison queries retrieve target records by exact/alias match and instruct Stage 2 to cite only catalog fields, explicitly stating when attributes (e.g., duration) are absent.
- **Recall@5 Ranking & Clean History:** Stage 2 is instructed to cover all conversation dimensions (technical, cognitive, situational judgment, personality) in positions 1–5, avoid near-duplicate variants in the top 5, return the complete updated shortlist during refinements, and name only recommended items in `reply`.

## 4. Evaluation, Iterations & What Didn't Work

We built a local evaluation harness (`scripts/eval_local.py`) combining 6 behavior probes (vague Turn 1 clarification, HR/legal refusal, prompt injection, OPQ vs. GSA comparison, and multi-turn refinement) with final-turn replay across `sample_cases/C1.md`–`C10.md`, checking schema compliance, URL grounding, latency, and Mean Recall@5.

- **Iteration 1 (Baseline):** Passed **6/6 behavior probes** with 0 schema/URL errors, but scored **0.574 Mean Recall@5**. Error analysis revealed three issues:
  1. *Partial refinement outputs:* On follow-up edits, Stage 2 sometimes returned only the newly requested item (`recs=1` on `C5`, `C7`, `C9`) instead of the full updated shortlist.
  2. *Near-duplicate slot crowding:* Overlapping tests (e.g., `Microsoft Excel 365 (New)` and `MS Excel (New)` in `C8`) consumed Top-5 slots and displaced `OPQ32r`.
  3. *History pollution:* Naming unrecommended "optional add-ons" in `reply` caused stateless history extraction to misidentify prior recommendations.
- **Iteration 2 (Tuned Prompts & Full-History Replay):** Enforcing full-shortlist refinement, Top-5 near-duplicate suppression, cumulative multi-turn requirement aggregation, and clean reply naming raised Mean Recall@5 from **0.574 to 0.841** (7/10 cases at `1.00`; `C9` at `5/7 = 0.71`, its theoretical Recall@5 ceiling), while keeping **6/6 probes passing** and **0 hallucinations**.

## 5. AI Tools Used

Google Gemini was used as an AI coding and debugging assistant to scaffold the FastAPI architecture, design the two-stage prompt contracts, write the local evaluation script, and analyze Recall@5 error patterns. All code, retrieval logic, and evaluation runs were reviewed, tested, and verified locally and inside Docker.