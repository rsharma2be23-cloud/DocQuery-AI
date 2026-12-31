# Retrieval research matrix

The [BEIR study](https://arxiv.org/abs/2104.08663), [reference implementation](https://github.com/beir-cellar/beir), [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) and [Sentence Transformers](https://github.com/huggingface/sentence-transformers) informed the shortlist. Leaderboard mixes, truncation, fine-tuning and candidate pools vary. Selection here uses the same project queries, full corpora and graded metric. See the [protocol](PHASE_7_CHECKPOINT.md), [results](../evaluation/reports/phase7/) and [report](PHASE_7_RETRIEVAL_RESEARCH_REPORT.md) for measured comparisons. A paper alone does not grant redistribution rights. License entries describe the referenced weights or implementation. No weights or source corpora ship in this repository.

## Retrieval options

|Research and terms|Mechanism and hardware decision|Experiment and disposition|
|---|---|---|
|[DPR](https://arxiv.org/abs/2004.04906), [ANCE](https://arxiv.org/abs/2007.00808), [RocketQA](https://arxiv.org/abs/2010.08191) · methods|Use asymmetric query and passage encoders, mine confusing negatives, filter uncertain negatives. Exhaustive vectors fit in RAM here.|A measures ANN loss first. Exact overlap .9889 at 15 gives little motivation for an ANN rebuild. E tests supervision on harder negatives.|
|[E5 v2](https://huggingface.co/intfloat/e5-base-v2) · MIT|Masked mean with role prefixes and L2 normalization. CUDA FP16 with length buckets.|Small and base B, base reached .7288/.2799 development nDCG@10. Retain small as the cheaper adaptation and chunking control.|
|[Granite English R2](https://huggingface.co/ibm-granite/granite-embedding-english-r2) · Apache-2.0|149M ModernBERT, CLS, no prompt, normalized FP32 output. Truncate at 512 here to bound pair costs despite longer model context.|B reached .7871/.3010 and beat both E5 sizes. Advance to C. Public BEIR results appear on the model card. Upstream benchmark exposure remains possible.|
|[BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) and [base](https://huggingface.co/BAAI/bge-base-en-v1.5) · MIT|Use query instruction and cached FastEmbed ONNX. Larger CPU models incur substantial index cost.|Test small on full corpora. Earlier [encoder timing](../evaluation/reports/phase2/) and GPU alternatives reduce the case for repeating base and large CPU runs.|
|[BGE-M3](https://arxiv.org/abs/2402.03216), [weights](https://huggingface.co/BAAI/bge-m3) and [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) · MIT|Shared dense, lexical and multi-vector heads can amortize encoding. Multilingual long-context capacity costs memory and three indexes.|Screen only. Prioritize smaller separable English heads for attribution within 4 GiB. No M3 quality claim.|
|[Snowflake Arctic M](https://huggingface.co/Snowflake/snowflake-arctic-embed-m), [GTE ModernBERT](https://huggingface.co/Alibaba-NLP/gte-modernbert-base), [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · Apache-2.0|Contrastive BERT, longer-context encoder or instructed decoder. Extra downloads and full index passes at similar capacity or higher cost.|Screen only. Granite covers ModernBERT. No multilingual requirement or justification for a larger decoder after the encoder comparison. No remote model code.|
|[SPLADE v2](https://arxiv.org/abs/2109.10086), [SPLADE++](https://huggingface.co/prithivida/Splade_PP_en_v1) · Apache-2.0|Learned expansion with max log-ReLU over real tokens, FP32 ONNX, top 64 document and 32 query terms, CSC postings. Discard explicit zero entries.|Use the verified [4X FP artifact](../evaluation/phase4x/artifacts.json), never the zero-vector INT8 export. Measure density, unique hits and marginal ensemble benefit.|
|[BM25 variants](../evaluation/phase4x/branches.py) · local code|Tokenize punctuation and hyphens, vary length normalization, add term bonus, repeat title or use character TF-IDF. No model download.|B compares six lexical arms. Tuned technical BM25 improved both domains over whitespace. Title repetition approximates field boosting, without separately normalized fields.|
|[Hybrid fusion analysis](https://arxiv.org/abs/2210.11934) · method|Compare damped ranks, rank percentiles, convex min–max mixtures and branch agreement. Sparse scale and ties can change the winner.|B uses a fixed grid with independent raw branch arrays. Keep full negative results. E tests supervised combination.|

## Reranking, transformation and learning

|Research and terms|Mechanism and feasibility|Experiment or decision|
|---|---|---|
|[MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L4-v2) · Apache-2.0|CPU L2/L6 INT8 and CUDA L4 FP16, bounded 512 tokens.|C compares shared pools. L4 alone on top 50 lowers .7871/.3010 to .7044/.2941. Test mixing the prior and varying depth.|
|[Ettin](https://huggingface.co/blog/ettin-reranker), [150M head](https://huggingface.co/cross-encoder/ettin-reranker-150m-v1) · Apache-2.0, [BGE base](https://huggingface.co/BAAI/bge-reranker-base) · MIT|Compare CLS plus GELU, LayerNorm and scalar projection with XLM-R classification. CUDA batching bounds activations. Short CPU pilot for Ettin 32M.|C uses released heads. Do not treat a bare encoder as a trained classifier. Larger multilingual models are costly here.|
|[RankGPT](https://arxiv.org/abs/2304.09542), [Jina listwise](https://arxiv.org/abs/2607.18152) · papers|Joint candidate comparisons may reduce pointwise inconsistency. Window order and multi-document context increase cost.|Screen only. No paid inference or unreviewed custom kernels. Evaluate rank aggregation and local pairwise learning instead.|
|[ColBERTv2](https://arxiv.org/abs/2112.01488), [PLAID](https://arxiv.org/abs/2205.09707), [AnswerAI small](https://huggingface.co/answerdotai/answerai-colbert-small-v1) · Apache-2.0 weights|Precompute marker-aware token vectors for candidate union, compress to signed bytes and segmented MaxSim. No residual codec or full PLAID deployment.|C measures restricted index bytes, construction, latency and retrieval on the identical first-stage candidates.|
|[HyDE](https://arxiv.org/abs/2212.10496), [Query2doc](https://arxiv.org/abs/2303.07678), [feedback](https://arxiv.org/abs/2108.13454), [ADORE](https://arxiv.org/abs/2606.13905) · methods|Short local [Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) Apache-2.0 CPU generation, alternate query or pseudo-document. Compare a top-three centroid and decomposition to diagnose drift.|D retains original query. Generated text stays in private research cache. Only real corpus IDs count. No iterative generative loop without a first-pass gain.|
|[Late chunking](https://arxiv.org/abs/2409.04701), [semantic splitting](https://arxiv.org/abs/2410.13070), [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) · methods|Compare heading repetition and overlapping fixed or sentence windows with parent score aggregation. Avoid generative context per passage.|D tests local proxies. Document-level labels limit inference about PDF pages. No generative context or paid services.|
|[Cross-architecture distillation](https://arxiv.org/abs/2010.02666) · method|A frozen teacher supplies margins to reduce instability from incomplete labels. Contrastive supervision may overspecialize.|E requires actual parameter deltas and cross-domain scores. A lower training loss alone cannot pass the gate.|

## Decisions from local comparisons

The [Granite technical report](https://arxiv.org/abs/2508.21085) lists BEIR evaluations. That exposure prevents a claim of model-level blindness. The [reranking depth study](https://arxiv.org/abs/2411.11767) motivates checking a degradation when a strong first stage is replaced. Our [loss accounting](../evaluation/reports/phase7/rerank-loss.json) shows top-ten losses even on a domain with more first-position wins. Additional implementation details and the negative outcomes below appear in the [development ledger](../evaluation/reports/phase7/development.json). Scores are SciFact / NFCorpus nDCG@10. Compare within each pilot.

|Method|Observed result|Decision|
|---|---|---|
|Cached BGE small, 64 each|.7684 / .2762|Strong science control, weaker than Granite on both domains.|
|Sparse-only, 64 each|.6229 / .2709|Valid FP expansion. Retain as evidence, omit from finalist ensemble.|
|Four-way min–max, 64 each|.7583 / .3149|Extra indexes failed to justify their cost.|
|Agreement routing, 64 each|.7589 / .3174|Weaker than the cheaper feedback hybrid.|
|Granite L4 outright, 64 each|.7044 / .2941|Reject outright replacement. Test residual and calibration.|
|Ettin 150M with .65 prior, 64 each|.8004 / .3177|Advance weighted blend.|
|BGE reranker base, 24 each|.7384 / .2628|Stop after the shared-pool teacher pilot.|
|Small ColBERT MaxSim, 12 each|.6978 / .3132|Domain-sensitive, insufficient evidence for a second token index.|
|Generated document, 64 each|.7924 / .3050|Gain shrinks on extension. Omit generative latency.|
|Semantic window aggregation, 64 each|.7094 / .2783|Better than E5-small in isolation, still below Granite.|
|Mixed adapter, hard negatives, distillation|.7931 / .3118, .7944 / .3095, .7933 / .3076|Advance hard-negative combinations, retain curves.|
|Pairwise L4, 64 each|.7048 / .2938|Insufficient transfer for promotion.|
|Swap-weighted learned fusion|.7871 / .3166|No robust benefit over fixed blends trained on neither domain.|

No model was discarded solely because another leaderboard entry ranked higher. Nomic, newer Jina listwise models and instruction decoders were screening candidates only. They are outside the set of tested weights. The [Jina listwise paper](https://arxiv.org/abs/2607.18152) changes both candidate interaction and serving requirements. No paid teacher or remote model code was used.
