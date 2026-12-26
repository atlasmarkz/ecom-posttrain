# ecom-posttrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/ecom-posttrain/blob/main/notebooks/train_on_colab.ipynb)

An e-commerce post-training demo: SFT → DPO → GRPO on bilingual synthetic product data, trained with [ms-swift](https://github.com/modelscope/ms-swift) on Google Colab and compared on held-out products.

| Runs on Colab | Runs locally |
| --- | --- |
| Training, model evaluation, adapter merging | Data preparation, tests, template demos |

**Status:** the full chain runs on a free-tier Colab GPU (T4) in about 10 minutes of training. The trained model is not useful yet: the current data teaches it to invent prices, and GRPO receives no learning signal. See [Results](#results).

## Train on Colab

1. Open the notebook with the badge above and select a GPU runtime. A free T4 is enough for the default 0.5B model.
2. Choose **Runtime → Run all**.
3. Download `/content/<RUN_NAME>.zip` from the Files panel when it finishes.

Results are stored on the temporary Colab machine and are lost when it is released. Google Drive is off by default; for long runs, set `USE_DRIVE` to keep results in `MyDrive/ecom-posttrain/<RUN_NAME>`.

Running all again with the same `RUN_NAME` skips finished stages and resumes an interrupted one from its last checkpoint, as long as the files still exist. To train another branch, set `REPO_REF`.

### From a terminal

Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) (Linux and macOS) runs the same notebook without a browser tab:

```bash
uv tool install google-colab-cli
colab new -s ecom --gpu T4
colab exec -s ecom -f notebooks/train_on_colab.ipynb --timeout 0
colab download -s ecom /content/demo.zip demo.zip
colab stop -s ecom
```

`--timeout 0` keeps the CLI waiting through quiet phases such as model loading. Add `--env ECOM_REPO_REF=<branch>` to train another branch.

To use Google Drive, run `colab drivemount -s ecom` before `colab exec`, approve access in the browser, and add `--env ECOM_USE_DRIVE=1`.

### Commands

The notebook calls these commands, which can also be used one at a time in a Colab cell or terminal:

```bash
ecom-train train sft dpo grpo --run demo
ecom-train evaluate base sft dpo grpo --run demo
ecom-train merge grpo --run demo
```

| Option | Effect |
| --- | --- |
| `--set learning_rate=5e-5` | Override any ms-swift argument; repeatable |
| `--parent base` | Start a single stage from another stage or from the base model |
| `--profile t4` | Choose the hardware settings instead of detecting them |

A finished stage is not rerun when its settings change. Use a new run name for a new experiment.

## How it works

```text
configs/                     what to train
  training/{common,sft,dpo,grpo}.yaml
  profiles/{t4,large,smoke}.yaml
ecom_posttrain/
  training/                  how a stage runs: config merging, run records, ms-swift launcher
  rewards/rules.py           scoring rules, shared by GRPO and evaluation
  rewards/swift_plugin.py    registers the rules with ms-swift
  evaluation/                metrics on saved predictions, no model loading
  data/                      synthetic products, cleaning, product-level splits
  generation/  deployment/   template demos, serving helpers, measured GPU benchmark
notebooks/train_on_colab.ipynb
```

**Configuration.** Settings are merged in the order common, stage, profile, `--set`. The result is written to `<run>/<stage>.yaml`, which ms-swift can also run directly with `swift sft` or `swift rlhf`.

| Profile | Hardware | Precision |
| --- | --- | --- |
| `t4` | 16 GB | float16 |
| `large` | L4, G4, A100, H100 | bfloat16 |
| `smoke` | CPU, two steps per stage | float32 |

**Stage chain.** Each stage writes `<run>/<stage>.json` with its parent, checkpoint, commit and ms-swift version, but only after it succeeds. DPO starts from the SFT adapter and GRPO from the DPO adapter; the same parent adapter is the frozen reference. SFT and DPO hand over the checkpoint with the best validation loss, GRPO the last one.

**Rewards.** GRPO combines three rules, each between 0 and 1:

| Reward | Weight | Rule |
| --- | ---: | --- |
| `ecom_factual` | 0.5 | 1.0 for the correct price, 0.7 if no price is stated, 0 for a wrong price |
| `ecom_coverage` | 0.3 | Share of brand, category and material mentioned |
| `ecom_fluency` | 0.2 | Penalizes repetition; 0 for very short text or bare keyword lists |

These are heuristics, not measured user preference.

**Splits.** Products are split first, 306 train / 36 validation / 18 test, and every task is derived from that split. No held-out product appears in SFT, preference or multimodal training data.

## Local development

```bash
pip install -e ".[dev]"
python -m pytest
```

| Task | Command |
| --- | --- |
| Rebuild the processed data | `python -m ecom_posttrain.run_pipeline data` |
| Run the template demos (needs `.[demo]`) | `python -m ecom_posttrain.run_pipeline demo` |
| Check the ms-swift wiring on CPU (needs `.[train]` and torch) | `ecom-train train sft dpo grpo --run smoke --profile smoke` |

Training with any profile other than `smoke` is refused outside Colab. The smoke command downloads the 0.5B model unless `--set model=<path>` points to a smaller one.

## Results

One run on 2026-12-26 with the default settings: Colab T4, Python 3.13, PyTorch 2.14.1, ms-swift 4.6.2, code at `487e2a9`. Scores are for greedy answers to 54 held-out questions ([full report](docs/verification/colab_t4_2026-12-26.json)).

| Model | ROUGE-L | Attribute coverage | Wrong price stated |
| --- | ---: | ---: | ---: |
| Base | 0.105 | 0.469 | 1.9% |
| SFT | 0.723 | 0.778 | 66.7% |
| DPO | 0.752 | 0.790 | 66.7% |
| GRPO | 0.750 | 0.778 | 66.7% |

- **SFT learns the answer format and invents the numbers.** After SFT, every customer-service and recommendation answer states a wrong price. No product description does.
- **DPO is too easy.** It separates the template negatives completely by the first validation (accuracy 1.0), and barely changes the answers.
- **GRPO does not learn.** All 100 steps have a mean reward of 0.85 and zero spread within each group, so there is nothing to prefer. Differences between DPO and GRPO are noise.

ROUGE-L mostly reflects matching the templates of the synthetic references. This is a single run without repeated seeds.

| Stage | Steps | Training time | Peak memory |
| --- | ---: | ---: | ---: |
| SFT | 345 | 2 min 23 s | 2.9 GB |
| DPO | 39 | 47 s | 2.2 GB |
| GRPO | 100 | 6 min 14 s | 2.1 GB |

## Verification

| Check | Where | Result |
| --- | --- | --- |
| Whole notebook through the Colab CLI | T4, float16 | Completed |
| Rerun with the same run name | T4 | All three finished stages skipped |
| Pack and download the results | T4 | 282 MB archive, intact |
| Resume an interrupted DPO stage | CPU, tiny random model | Continued from step 2 to step 4 |
| Unit tests | CPU | 35 passed |

Not checked: the `large` profile, saving to Google Drive, and running the notebook in the browser.

## Known limitations

- **Two of the three SFT tasks are not grounded.** Customer-service and recommendation prompts do not contain the price that the answer states. This is the cause of the invented prices above and the first thing to fix.
- **DPO negatives are templates.** All rejected answers reduce to one Chinese and one English sentence.
- **GRPO rewards are saturated.** GRPO trains only on product descriptions, where the model already covers every attribute and never states a price.
- **English fixtures contain Chinese material names.**
- **Images are placeholders.** Multimodal rows point to example URLs and `multi_modal_align` uses random features, so there is no multimodal training.
- **Template demos are simulations.** `generation.generate_content`, `evaluation.ab_test` and `deployment.benchmark` use templates or formulas, not a model, clicks or timings.

## Live workspace demo

![Real local RTX 3060 experiment: 7B GPTQ Int4, FlashAttention2, live throughput/memory curves and task accuracy.](docs/images/local-3060-deployment.gif)

Recorded on **2026-10-22 on the local RTX 3060 (8 GiB)** through a dedicated Linux container. The real `Qwen2.5-7B-Instruct-GPTQ-Int4` experiment uses FP16 computation, FlashAttention2, three measured repetitions after two warm-ups, and ARC-Challenge/HellaSwag/PIQA with 32 examples each. The 16-second looping GIF samples and shortens the actual run; it is a workflow recording, not a latency benchmark. [Earlier SFT training/generation recording](docs/images/live-workspace.gif).

## Live deployment evaluation

The companion local lab now calls `ecom_posttrain.deployment.live_evaluation` for real Prefill/Decode measurements and ARC-Challenge, HellaSwag and PIQA through EleutherAI LM Evaluation Harness. Its Deployment evaluation panel plots per-repetition throughput/peak VRAM, per-task `acc`/`acc_norm`, and completed configurations on a memory/throughput chart. Runs preserve their model revision, adapter, actual attention implementation, quantization metadata, environment and protocol. This measured path is separate from the legacy formula-based `deployment/benchmark.py` command.

Install the optional harness with `python -m pip install -e '.[evaluation]'` in a compatible environment. Supported configuration choices include Qwen2.5-0.5B/7B, official Instruct AWQ/GPTQ Int4/Int8 weights, FP16/BF16, eager/SDPA/FlashAttention2. The selected quantized backend or attention kernel must actually be installed and compatible; failures never silently fall back to another method. Existing custom adapters support unquantized evaluation, while their quantization requires a merged and calibrated export.

The benchmark uses batch one, warm-up, exact prompt-token counts and 50 greedy output tokens, with EOS ignored. Prefill produces token one; Decode measures the remaining 49 KV-cached forwards. The reported output throughput is 50 divided by that Decode interval, with this boundary retained explicitly. CUDA peak allocated/reserved memory and load peak are recorded. Task evaluation is zero-shot, no chat template, maximum length 2048, with matching seeds and effective sample counts. Limited runs are smoke tests; full splits must be selected for benchmark reporting. Performance deltas require matching protocols/hardware; no original AutoDL percentage claim is copied into these results.

The initial native Windows checks covered 0.5B SDPA/Eager, an existing SFT adapter, live charts/restoration and cancellation; those [earlier receipts](docs/verification/deployment_2026-10-22.json) are retained. The local 0.5B/7B quantization and FlashAttention2 experiment matrix below supersedes the earlier unverified status. AutoDL was not used.

### Local RTX 3060 8-GiB experiments

Measured locally with FP16 computation, batch 1, 128 prompt tokens, 50 greedy output tokens, two warm-ups and three measured repetitions. Task columns are **raw `acc`**, each on the first **32 examples**, zero-shot with no chat template. All models are the official **Instruct** variants. Decode uses the boundary documented above.

| Model | Weights / attention | Prefill tok/s | Decode output tok/s | Peak CUDA MiB | ARC acc | HellaSwag acc | PIQA acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | AWQ Int4 / SDPA | 639.13 | 15.08 | 5,379 | 50.00% | 62.50% | 81.25% |
| 7B | GPTQ Int4 / SDPA | 1414.05 | 27.36 | 5,395 | 50.00% | 62.50% | 87.50% |
| 7B | GPTQ Int4 / FA2 | 875.34 | 14.50 | 5,394 | 50.00% | 62.50% | 87.50% |
| 0.5B | FP16 / SDPA | 4184.95 | 42.20 | 961 | 25.00% | 43.75% | 71.88% |
| 0.5B | FP16 / FA2 | 2341.73 | 20.44 | 961 | 25.00% | 43.75% | 71.88% |
| 0.5B | AWQ Int4 / SDPA | 1894.58 | 18.60 | 706 | 34.38% | 43.75% | 71.88% |
| 0.5B | GPTQ Int4 / SDPA | 4209.81 | 37.46 | 454 | 21.88% | 43.75% | 75.00% |
| 0.5B | GPTQ Int8 / SDPA | 3082.29 | 37.79 | 627 | 25.00% | 43.75% | 71.88% |
| 7B | GPTQ Int8 (partial, oversubscribed) / SDPA | 53.41 | 2.86 | 8,504† | not completed | not completed | not completed |
| 7B | FP16 (preflight rejected) / SDPA | — | — | — | — | — | — |

The 0.5B GPTQ Int4 run reduced peak CUDA allocation by **52.81%** relative to the matched FP16/SDPA run. None of the tested optimized 0.5B configurations beat that baseline's Decode output throughput in this small workload. FlashAttention2 was slower for these short requests; it is not presented as an automatic speedup. Accuracy differences on 32 examples are smoke observations, not evidence that quantization improves or preserves general task quality.

† 7B Int8 allocated about 8,504 MiB on an 8,192-MiB GPU and slowed to about 2.86 output tokens/s. The run was stopped during task evaluation; its three measured repetitions are retained, with no completed accuracy claim. This allocation exceeds physical capacity and is consistent with [system-memory fallback](https://nvidia.custhelp.com/app/answers/detail/a_id/5490), whose transfer/residency behavior was not directly profiled. The platform now flags oversubscription and rejects it from resident-GPU evaluation. 7B FP16 was rejected before loading: checkpoint weights alone require **14.19 GiB**, exceeding 8 GiB. No explicit CPU offload or replacement quantization was applied.

[Complete configurations, raw observations, task counts, kernel classes, versions and failure reasons](docs/verification/local_3060_2026-10-22.json). Successful GPTQ runs used Marlin; AWQ used Triton. The local runtime pins Python 3.11, Torch 2.8.0+cu128, Transformers 4.56.2, GPTQModel 4.2.5, AutoAWQ 0.2.9 and FlashAttention2 2.8.3.post1. These results do not reuse the historical AutoDL improvement percentages.

## Earlier local training

Until version 0.3.0, SFT, DPO and GRPO used hand-written trainers based on [nano-posttrain](https://github.com/AMark-CS/nano-posttrain). They were removed in favor of ms-swift and remain available at commit [`7aba761`](https://github.com/atlasmarkz/ecom-posttrain/tree/7aba761). A companion lab that imports those trainers must stay on that commit.

The two- and three-step runs from October 2026 showed that the code executed, not that a model improved. Their [records](docs/verification/README.md) and [chart](README_charts.png) describe the old code and the old data splits, which leaked products between training and test.

| | nano-posttrain wrappers | ms-swift |
| --- | --- | --- |
| LoRA weights | bfloat16; small updates were rounded away | float32 |
| LoRA targets | included `lm_head` | attention and MLP layers |
| DPO start | base model | SFT adapter |
| Reference policy | second model on CPU | second adapter on the same model |
| Checkpoint | custom `lora.pt` | PEFT adapter |

## Documentation

[Technical design](docs/technical_design.md) · [experiment design](docs/ab_test_design.md) · [verification records](docs/verification/README.md) · [October 2026 design review](docs/software_engineering_review.md)

## Maintainer and acknowledgments

Maintained by [Mark Zhang (@atlasmarkz)](https://github.com/atlasmarkz).

OpenAI Codex assisted with repository documentation and metadata updates.
