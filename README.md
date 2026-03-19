# Entertainment Scout

**Cross-platform AI streaming recommendation chatbot built with RAG architecture**

**[Live Demo](https://entertainment-scout-rag-chatbot.streamlit.app/)** | Built with Pinecone · Sentence Transformers · HuggingFace · Streamlit

---

## The Problem

The average American spends **110 hours per year** just deciding what to watch. Streaming platforms recommend within their own silos — forcing separate discovery journeys across Netflix, Disney+, Max, Amazon, and Peacock. The result: decision fatigue, comfort rewatches, and 10.5 minutes wasted per session (Nielsen).

Entertainment Scout solves cross-platform content discovery through conversational AI.

---

## What It Does

Ask Entertainment Scout what you're in the mood for — by title, genre, mood, or vibe — and it responds with personalized recommendations across all major streaming platforms, delivered with the personality of a Golden Age Hollywood critic.

**Example queries:**

- *"I want something like Game of Thrones"*
- *"Recommend a sci-fi show"*
- *"Something funny like Friends"*

---

## Technical Architecture

### Stack

| Component       | Technology                 | Decision                                                          |
|-----------------|----------------------------|-------------------------------------------------------------------|
| Vector Database | Pinecone                   | Robust API, free tier, two namespaces (movies/TV)                 |
| Embedding Model | all-MiniLM-L6-v2           | 384-dimensional, balances performance and storage cost            |
| Data Source     | TMDB API                   | Best cost/data quality/rate limit tradeoff vs. IMDb and Watchmode |
| LLM             | HuggingFace Zephyr-7b-beta | Speed and quality; Claude/GPT-4 for production                    |
| Frontend        | Streamlit                  | Rapid prototyping, zero frontend overhead                         |

### RAG Pipeline

1. TMDB API ingests movie and TV metadata into two Pinecone namespaces
1. User query is embedded using all-MiniLM-L6-v2
1. Hybrid semantic + metadata search retrieves top candidates
1. Two-tier fallback: strict threshold (0.45) → soft threshold (0.30)
1. Retrieved results passed to LLM with constrained system prompt
1. Response generated with Hollywood critic persona

### Query Enhancement

Each title is repeated 3x during indexing to improve embedding signal — this improved title-based query scores by ~30% (0.28 → 0.42 for "Game of Thrones" query).

---

## Evaluation & Results

### Test Results (RAGAS-inspired scoring)

| Query Type                           | Threshold | Pass Rate        | Notes                    |
|--------------------------------------|-----------|------------------|--------------------------|
| Title-based ("like Game of Thrones") | 0.45      | 0.54+ scores (pass)  | Reliable                 |
| Genre-based ("sci-fi show")          | 0.45      | 50% pass rate (fail) | Threshold too aggressive  |
| Genre-based ("sci-fi show")          | 0.30      | 75% pass rate (pass) | Improved recall           |

### Key Finding

Title queries and genre queries require different retrieval strategies. A single global threshold (0.45) filtered 95% of genre query results. Lowering to 0.30 improved recall but introduced occasional hallucinations — a deliberate trade-off documented in the system.

### Hallucination Prevention

- Temperature: 0.5 (down from default 1.0)
- Top_p: 0.8 (down from default 0.95)
- Explicit retrieval constraints in system prompt: LLM can only recommend titles from the retrieved set
- Result: Near-zero metadata hallucinations in testing

---

## Key Product Decisions

**Accuracy over serendipity (v1):** Users need to trust that cast members, streaming platforms, and release dates are correct before they'll tolerate creative suggestions. Conservative prompt constraints established baseline trust.

**Two-tier fallback:** Rather than returning zero results, the system degrades gracefully — strict threshold first, soft threshold as fallback. Silent fallback is a known limitation to address in v2.

**314 titles in v1:** Intentionally scoped to validate architecture before scaling. Production requires 1,000+ titles.

---

## Lessons Learned

1. **Embedding quality is the weakest link** — not architecture sophistication. all-mpnet-base-v2 would close the genre query gap.
1. **Adaptive thresholding beats global cutoffs** — query intent detection (title vs. genre vs. mood) should drive retrieval parameters independently.
1. **LLMs as code editors work for prototype velocity** — production requires a software engineer to review, refactor, and harden.
1. **Silent fallback breaks user trust** — users deserve to know when the system is operating below its confidence threshold.

---

## Production Roadmap

**Phase 1 — Quality (Weeks 1-2)**

- Switch to all-mpnet-base-v2 embedding model
- Expand dataset from 314 → 1,000+ titles
- Fix self-recommendation (exclude queried title from results)
- Target: Genre queries improve 50% → 80% accuracy

**Phase 2 — Diversity (Weeks 3-4)**

- Implement max-margin relevance reranking
- Ensure top-5 results span ≥3 genres
- A/B test with 20 users

**Phase 3 — UX & Personalization (Week 5+)**

- Rich media (posters, trailers, streaming badges)
- Thumbs up/down feedback loop
- Content-based + collaborative filtering hybrid

---

## Competitive Context

| Solution                               | Strength                       | Gap                          |
|----------------------------------------|--------------------------------|------------------------------|
| Platform algorithms (Netflix, Disney+) | Sophisticated, personalized    | Siloed to own catalog        |
| Aggregators (JustWatch, Reelgood)      | Cross-platform                 | No conversational discovery  |
| Social platforms (IMDb, Letterboxd)    | Community-driven               | Not recommendation-optimized |
| **Entertainment Scout**                | Conversational, cross-platform | Early-stage dataset          |

---

## About This Project

Built as an AI product management portfolio piece to demonstrate end-to-end RAG system design, evaluation methodology, and product decision-making under constraints. Total build time: ~3 weeks using Claude and ChatGPT as code editors — proving that AI PM prototypes can ship fast when velocity matters more than production-grade code.

**Author:** Matthew Caminiti, MBA | [LinkedIn](https://linkedin.com/in/matthewcaminiti)

*Related project: [Milano-Cortina 2026 Olympic AI Chatbot](https://linkedin.com/in/matthewcaminiti) — autonomous RAG system that ran for 17 days during the 2026 Winter Olympics with zero manual intervention.*
