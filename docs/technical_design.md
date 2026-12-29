# Technical design and implementation boundaries

## Data

`relevance/data.py` downloads the KuaiSearch relevance labels at a pinned revision, checks the checksum, and keeps the published test split. Training rows whose query also occurs in the test split are dropped, and validation queries are separate from training queries. A run refuses to continue when its data was prepared with other sizes.

`relevance/synthesis.py` makes the model-written data:

- `write_reasoning` asks the teacher to explain each human label. An answer is kept only if it has the four expected lines, ends with the given label and does not mention the annotation. The step fails if fewer than 80% are usable.
- `sample_answers` samples the SFT model on training rows. `build_preferences` turns mixed results into DPO pairs and label-balanced GRPO prompts, and uses the teacher's answer for rows that are never solved.

`ecom_posttrain.data` still builds the older synthetic products for the template demos. Relevance training does not use them.

## Models

`llm/serve.py` gives callers one client for two cases: a hosted OpenAI-compatible API (`base_url`), or a model it starts on this machine (`engine`) and stops afterwards so the GPU is free for training. `llm/client.py` appends each finished row to disk, so an interrupted job continues where it stopped.

vLLM runs from a separate environment because it pins a different PyTorch from the Colab runtime. `--max-num-seqs` follows the client's concurrency: with vLLM's default of 256, Qwen3.5-4B does not start on a T4.

## Training

Training is delegated to ms-swift 4.6.2 on Colab. The application owns three things:

- `training/config.py` merges `configs/` into one ms-swift argument file per stage.
- `training/runs.py` defines the run directory. A stage record is written only after success and stores its checkpoint relative to the run, so a run survives a move to another machine.
- `training/launch.py` starts ms-swift, passes the parent adapter as both the initial policy (`adapters`) and the frozen reference (`ref_adapters`), and resumes from the newest complete checkpoint. When resuming, only the reference is passed again.

ms-swift runs in a subprocess, so application code never depends on its Python API. The exception is `rewards/swift_plugin.py`, which registers the reward. Every command passes `--use_hf true`; otherwise ms-swift downloads the base model again from ModelScope.

`training/label_weight_plugin.py` is on for SFT and for no other stage. An SFT answer has about 68 trained tokens and only one is the label, so with equal weights the label is a small part of the loss. The plugin multiplies the weight of that token by 33, which gives it the same share as in the label-only baseline. The validation loss, which chooses the checkpoint, is weighted in the same way.

GRPO generates with Transformers inside the training process, not with vLLM.

## Evaluation

`ecom-train evaluate` generates one token per test row with its 20 most likely alternatives. `relevance/metrics.py` scores the saved file without loading a model: macro-F1, accuracy, F1 per label, invalid answers, and AUC from the probability of label 3. The teacher is scored on the same rows without training.

ms-swift puts an empty `<think>` block before answers of non-thinking Qwen3 models. `strip_thinking` removes it before a label is read.

## Generation and filtering

`generation.generate_content` formats templates; `mode=tuned` does not load a model. It processes at most `batch_size * 5` products and does not implement real language-aware inference. Compare actual models under matched decoding settings and save product/model identities.

Filtering checks length, sensitive terms, and heuristic factuality. Source products are associated by position. Numeric rules can mistake sales counts for prices; missing brand mentions also trigger warnings. Join by ID, extract typed attributes, and measure false positives/missed errors. A 95% warning rate requires analysis.

## Simulated A/B tests

`evaluation.ab_test` computes heuristic quality/coverage and deterministic simulated CTR. It does not collect clicks, assign traffic, or perform significance tests. Monitoring/performance helpers also contain illustrative values. See [experiment design](ab_test_design.md) for the proposed validation process.

## Multimodal, serving, and quantization

The alignment demo inserts an image placeholder and computes contrastive loss on random tensors; it does not train a vision encoder or establish visual grounding. Real images, features, alignment training, and image-disjoint evaluation remain future work.

Deployment helpers generate vLLM configuration and launch scaffolding. Caching, load balancing, rate limiting, and quantization need integration tests. Optional quantization backends can fall back to dynamic INT8; fallback does not establish export compatibility or preserved quality.

Measure real endpoint requests after warm-up, recording token counts, concurrency, latency distributions, errors, hardware, and peak GPU memory. Compare quantized/unquantized models on the same holdout.

## Orchestration

`run_pipeline` covers local work only: `data` and the simulated `demo`. It uses package-qualified modules and stops at the first failing step.
