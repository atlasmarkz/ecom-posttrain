# Technical design and implementation boundaries

## Data

`ecom_posttrain.data.prepare_data` constructs synthetic products, behavior, multilingual tasks, and preference pairs. `ecom_posttrain.data.process_data` checks fields/prices, tags products, and writes JSONL splits.

The artifacts contain 360 products and 1,080 SFT examples. Products are split once; SFT, preference and multimodal examples are derived inside each split, so no held-out product reaches any training task (`tests/test_data_splits.py`). Recommendation prompts name only the category and therefore still repeat across splits.

## Training

Training is delegated to ms-swift 4.6.2 on Colab. The application owns three things:

- `training/config.py` merges `configs/` into one ms-swift argument file per stage.
- `training/runs.py` defines the run directory. A stage record is written only after success and stores its checkpoint relative to the run, so a run survives a move between Drive and another machine.
- `training/launch.py` starts ms-swift, passes the parent adapter as both the initial policy (`adapters`) and the frozen reference (`ref_adapters`), and resumes from the newest complete checkpoint. When resuming, only the reference is passed again.

ms-swift runs in a subprocess, so application code never depends on its Python API. The exception is `rewards/swift_plugin.py`, which registers the pure functions of `rewards/rules.py` as reward classes. Evaluation uses the same functions.

GRPO generates with Transformers rather than vLLM. Current vLLM releases pin a newer PyTorch than the Colab runtime provides, and the default model is small enough not to need it.

## Generation and filtering

`generation.generate_content` formats templates; `mode=tuned` does not load a model. It processes at most `batch_size * 5` products and does not implement real language-aware inference. Compare actual models under matched decoding settings and save product/model identities.

Filtering checks length, sensitive terms, and heuristic factuality. Source products are associated by position. Numeric rules can mistake sales counts for prices; missing brand mentions also trigger warnings. Join by ID, extract typed attributes, and measure false positives/missed errors. A 95% warning rate requires analysis.

## Evaluation

`ecom-train evaluate` generates greedy answers with `swift infer` and saves them. `evaluation.evaluate_model` then scores the saved file without loading a model, overall and per task. Predictions are joined to products by question and reference, not by position. Overlap metrics count Chinese per character and English per word.

`evaluation.ab_test` computes heuristic quality/coverage and deterministic simulated CTR. It does not collect clicks, assign traffic, or perform significance tests. Monitoring/performance helpers also contain illustrative values. See [experiment design](ab_test_design.md) for the proposed validation process.

## Multimodal, serving, and quantization

The alignment demo inserts an image placeholder and computes contrastive loss on random tensors; it does not train a vision encoder or establish visual grounding. Real images, features, alignment training, and image-disjoint evaluation remain future work.

Deployment helpers generate vLLM configuration and launch scaffolding. Caching, load balancing, rate limiting, and quantization need integration tests. Optional quantization backends can fall back to dynamic INT8; fallback does not establish export compatibility or preserved quality.

Measure real endpoint requests after warm-up, recording token counts, concurrency, latency distributions, errors, hardware, and peak GPU memory. Compare quantized/unquantized models on the same holdout.

## Orchestration

`run_pipeline` covers local work only: `data` and the simulated `demo`. It uses package-qualified modules and stops at the first failing step.
