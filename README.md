# ecom-posttrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/ecom-posttrain/blob/main/notebooks/train_on_colab.ipynb)

Post-training for e-commerce search relevance: given a query and a product, predict one of four relevance levels. The labels are real Kuaishou search data, and the stages follow Taobao's TaoSR1: SFT with reasoning → DPO → GRPO. Training uses [ms-swift](https://github.com/modelscope/ms-swift) on Google Colab.

**Status:** the whole chain has run on a Colab T4 with 20,000 training rows. **SFT with extra weight on the label reaches macro-F1 0.609**, against 0.593 for learning the labels alone and 0.507 for SFT without that weight. The weight is now the default. DPO and GRPO bring no measurable gain on top: 0.613 and 0.604. See [Results](#results). The trained adapters are on [Hugging Face](https://huggingface.co/atlasmarkz/ecom-posttrain).

## Task and data

| | |
| --- | --- |
| Data | [KuaiSearch](https://huggingface.co/datasets/benchen4395/KuaiSearch) relevance labels: 46,422 query-product pairs, MIT license, pinned revision and checksum |
| Labels | 3 fully relevant, 2 partially relevant, 1 weakly relevant, 0 irrelevant |
| Splits | Train 40,760, validation 1,003, test 4,643 (the published test split); no query is shared between splits |
| Student | `Qwen/Qwen3-1.7B` with LoRA |
| Teacher | `Qwen/Qwen3.5-9B` on 22 GB or more, `Qwen/Qwen3.5-4B` on a T4, or a hosted API |

The student answers with the label first, then four short lines of reasoning. A search system can therefore stop after one token.

| Stage | Learns from |
| --- | --- |
| `label` | The human label only. This is the baseline that the other stages have to beat |
| `sft` | The human label, followed by the teacher's explanation of it |
| `dpo` | Right against wrong answers of the SFT model to the same row. If all of its answers are wrong, the teacher's answer is the right one |
| `grpo` | Reward 1 for the correct label and 0 otherwise, on rows the SFT model solves only sometimes, with equal numbers of each label |

## Train on Colab

1. Open the notebook with the badge above and select a GPU runtime. An L4 or larger is recommended; a T4 works with the smaller teacher.
2. Choose **Runtime → Run all**.
3. Download `/content/<RUN_NAME>.zip` from the Files panel when it finishes.

The default uses all 40,760 training rows and has not been timed. With 20,000 rows, a T4 needs about 15 hours ([times](#results)); set `TRAIN_SIZE` to a few thousand for a first try. That checks the setup, not the method: with so few rows, DPO can collapse to one or two labels.

Results are stored on the temporary Colab machine and are lost when it is released. Google Drive is off by default; for long runs, set `USE_DRIVE` to keep results in `MyDrive/ecom-posttrain/<RUN_NAME>`. Running all again with the same `RUN_NAME` skips finished steps and resumes interrupted ones, as long as the files still exist.

### Commands

The notebook calls these commands, which can also be used one at a time in a Colab terminal:

```bash
ecom-train prepare --run demo --train-size 2000
ecom-train train label --run demo
ecom-train reason --run demo --teacher local
ecom-train train sft --run demo
ecom-train sample --run demo --rows 1500
ecom-train train dpo grpo --run demo
ecom-train evaluate base label sft dpo grpo teacher --run demo
ecom-train merge grpo --run demo
```

| Option | Effect |
| --- | --- |
| `--set learning_rate=5e-5` | Override any ms-swift argument; repeatable |
| `--parent sft` | Start a single stage from another stage, for example GRPO without DPO |
| `--profile t4` | Choose the hardware settings instead of detecting them |
| `--teacher deepseek` | Choose a file in `configs/teachers`, or give a path to your own |
| `--teacher-set model=Qwen/Qwen3.5-4B` | Override a teacher setting; repeatable |

A finished step is not rerun when its settings change. Use a new run name for a new experiment.

### Label weight in SFT

An SFT answer has about 68 trained tokens and only one is the label. SFT counts that token 33 times, which gives it the same share of the loss as in the label-only baseline and raised macro-F1 from 0.507 to 0.609. To train with equal weights instead:

```bash
ecom-train train sft --run demo --set loss_scale=default
```

### Use another teacher

A teacher is one YAML file in `configs/teachers`. A model served on the Colab GPU needs `engine: vllm` and `model`. Any OpenAI-compatible API needs three lines:

```yaml
base_url: https://api.deepseek.com
model: deepseek-flash
api_key_env: DEEPSEEK_API_KEY
```

The file names the environment variable that holds the key, never the key itself. Finished answers are saved one by one, so an interrupted job does not pay for them again. `minimax.yaml` uses DeepSeek-Flash through a MiniMax key.

### From a terminal

Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) (Linux and macOS) runs the same notebook without a browser tab:

```bash
uv tool install google-colab-cli
colab new -s ecom --gpu L4
colab exec -s ecom -f notebooks/train_on_colab.ipynb --timeout 0
colab download -s ecom /content/relevance.zip relevance.zip
colab stop -s ecom
```

Add `--env ECOM_REPO_REF=<branch>` to train another branch. **Keep the computer awake:** Colab reclaimed one machine, with its results, after the laptop running the CLI went to sleep.

To use Google Drive, run `colab drivemount -s ecom` before `colab exec`, approve access in the browser, and add `--env ECOM_USE_DRIVE=1`.

## How it works

```text
configs/
  training/{common,label,sft,dpo,grpo}.yaml   what each stage trains
  profiles/{t4,large,smoke}.yaml              hardware settings, teacher size
  teachers/{local,deepseek,minimax}.yaml      where explanations come from
ecom_posttrain/
  relevance/     data splits, prompts, teacher and preference data, metrics
  llm/           client for OpenAI-compatible APIs, local model server
  training/      command line, config merging, run records, ms-swift launcher
  rewards/       the GRPO reward, registered with ms-swift
  data/ generation/ evaluation/ deployment/   older synthetic demo, GPU benchmark
notebooks/train_on_colab.ipynb
docs/index.html, docs/lab/                    results page and its data
```

**Configuration.** Settings are merged in the order common, stage, profile, `--set`. The result is written to `<run>/<stage>.yaml`, which ms-swift can also run directly.

| Profile | Hardware | Precision |
| --- | --- | --- |
| `t4` | 16 GB | float16 |
| `large` | L4, G4, A100, H100 | bfloat16 |
| `smoke` | CPU, two steps per stage | float32 |

**Stage chain.** Each stage writes `<run>/<stage>.json` with its parent, checkpoint, commit and ms-swift version, but only after it succeeds. DPO starts from the SFT adapter and GRPO from the DPO adapter; the same parent adapter is the frozen reference. Stages with validation data hand over the checkpoint with the lowest validation loss, GRPO the last one.

**vLLM** serves the teacher and samples the student. It has its own Python environment because it needs a different PyTorch from the Colab runtime.

## Results

Trained on 2026-12-27 and 28 on a Colab T4: 20,000 training rows, all 4,643 test rows, a 4B teacher, 200 GRPO steps, one seed ([full record](docs/verification/colab_t4_relevance_2026-12-27.json)).

| Model | Macro-F1 | 95% interval | Accuracy | AUC |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B, untrained | 0.202 | 0.195–0.210 | 0.361 | 0.629 |
| Label-only baseline | 0.593 | 0.578–0.607 | 0.610 | 0.818 |
| SFT, equal weights | 0.507 | 0.491–0.523 | 0.556 | 0.783 |
| SFT, equal weights → DPO | 0.476 | 0.461–0.490 | 0.556 | 0.791 |
| SFT, equal weights → DPO → GRPO | 0.505 | 0.490–0.518 | 0.557 | 0.794 |
| SFT, equal weights → GRPO, without DPO | 0.489 | 0.474–0.503 | 0.540 | 0.781 |
| **SFT, label weight 33 (default)** | 0.609 | 0.593–0.623 | 0.631 | **0.831** |
| SFT, label weight 33 → DPO | **0.613** | 0.599–0.628 | **0.633** | 0.826 |
| SFT, label weight 33 → DPO → GRPO | 0.604 | 0.589–0.619 | 0.628 | 0.827 |
| Qwen3.5-4B teacher, untrained | 0.368 | 0.352–0.383 | 0.432 | 0.712 |

The adapters of all trained models in this table are in [atlasmarkz/ecom-posttrain](https://huggingface.co/atlasmarkz/ecom-posttrain) on Hugging Face, with an example of how to load them. Start with `20k/sft`.

Macro-F1 averages the four labels equally. AUC treats label 3 as positive. Intervals resample the test rows; they do not cover variation between training runs. Differences below are 95% intervals on the same rows.

- **The label was drowned out in SFT.** With the same data and steps, a higher label weight raises macro-F1 by 0.086–0.118.
- **Reasoning then helps a little.** The weighted SFT model beats the label-only baseline by 0.005–0.027 macro-F1 and 0.008–0.019 AUC. Only one weight was tried.
- **From the weighted SFT model, DPO and GRPO add nothing measurable.** Macro-F1 changes by −0.003 to +0.012 with DPO and by −0.014 to +0.003 after GRPO; AUC falls by 0.001–0.008 with both. Stopping after SFT saves about five hours on a T4.
- **From SFT with equal weights, DPO lowers macro-F1 by 0.020–0.043.** It answers "weakly relevant" for 178 rows; people chose it for 900. GRPO then returns to the SFT level, not beyond it.
- **A better SFT model matters more than the later stages.** The same DPO and GRPO settings score 0.122–0.152 and 0.084–0.115 higher when they start from the weighted one.

Times of the chain from SFT with equal weights; the label weight does not change the SFT time:

| Step on the T4 | Time | Peak memory |
| --- | ---: | ---: |
| `label` training, 1,250 steps | 2 h 49 min | 8.6 GB |
| Teacher explanations, 21,003 rows | 1 h 57 min | — |
| `sft` training, 1,250 steps | 3 h 38 min | 9.8 GB |
| Student sampling, 8,000 rows × 5 | 1 h 2 min | — |
| `dpo` training, 441 steps | 1 h 47 min | 6.9 GB |
| `grpo` training, 200 steps | about 2.5 h | 7.9 GB |
| Evaluation, per student | 7 min | — |

GRPO first ran out of memory at step 183 with micro-batches of 16. It resumed from step 150 with micro-batches of 8, which the `t4` profile now uses; the peak memory is for that setting. From the weighted SFT model, DPO had 363 steps (1 h 25 min) and GRPO ran through in 2 h 28 min with a peak of 8.8 GB.

### Smaller runs

- **2,000 training rows** ([record](docs/verification/colab_t4_relevance_2026-12-26.json)), SFT with equal weights: label-only 0.401, SFT 0.365, DPO 0.231, GRPO 0.377 macro-F1 on 1,000 test rows.
- **DeepSeek-Flash instead of Qwen3.5-4B as teacher**, 2,000 training rows, SFT with equal weights, all test rows: macro-F1 0.371 against 0.359 (difference 0.001–0.024), with the same AUC of 0.712. This is too small to justify a paid teacher at this size.

### Published numbers

| Source | Model | Result |
| --- | --- | --- |
| KuaiSearch paper | Qwen3-1.7B | ROC-AUC 0.822 |
| KuaiSearch paper | Qwen3-0.6B | ROC-AUC 0.799 |
| [TaoSR1](https://arxiv.org/abs/2508.12365), answer first, Taobao data | SFT → DPO → GRPO | Macro-F1 60.0 → 65.0 → 67.1 |

These are targets, not a direct comparison. The KuaiSearch paper does not say how it turns four levels into two for the AUC, and TaoSR1 uses private data and a much larger model.

## Results page

[`docs/index.html`](docs/index.html) shows the runs as an interactive page: scores with intervals, training curves, the judgement of every model on 300 test pairs, the teacher's and student's explanations, and the RTX 3060 deployment measurements. It is static; open the file in a browser after cloning.

[![Results page: macro-F1 of each model with intervals, findings, and the levels each model picks](docs/images/lab-results.png)](docs/index.html)

To add a finished run, describe it in `docs/lab/notes/<id>.json` (copy an existing file), then:

```bash
python docs/build_lab.py --add output/runs/demo --id demo
```

Add `--extra NAME=output/runs/<run>/<stage>` to include a stage from another run on the same test rows. The page knows the names `grpo_no_dpo`, `sft_weighted`, `dpo_weighted` and `grpo_weighted`.

## Verification

| Check | Where | Result |
| --- | --- | --- |
| Whole chain, 2,000 and 20,000 training rows | T4, float16 | Completed |
| Notebook, every cell from start to end, with 1,000 training rows, 300 test rows and 10 GRPO steps | T4, float16 | Completed in 94 minutes ([record](docs/verification/colab_t4_notebook_2026-12-29.json)) |
| Published `20k/sft` adapter, loaded as on its model page | T4, float16 | Macro-F1 0.608, AUC 0.831 on all test rows; 4 of 4,643 labels differ from the original run |
| Rerun after an interruption | T4 | Finished steps skipped, GRPO resumed from its checkpoint |
| Hosted teacher (`minimax.yaml`), 2,100 rows | API | 2,094 usable explanations |
| Whole chain with a tiny random model and a fake teacher API | CPU | Completed |
| Unit tests | CPU | 57 passed |

Not checked: the `large` profile with the 9B teacher, the `deepseek.yaml` API, Google Drive, and the notebook at its default size. The 2,000- and 20,000-row runs called the same commands from a script.

## Known limitations

- **The label weight is not tuned.** 33 is the only value tried, with one seed.
- **DPO and GRPO have not paid off.** The DPO validation loss, which chooses the checkpoint, improves even when macro-F1 does not. Only one setting of each was tried.
- **GRPO learns from few prompts.** In more than three quarters of the groups of eight sampled answers, all are right or all are wrong, and such a group gives no signal.
- **Some human labels are debatable.** For example, a photographic reflector counts as fully relevant for "鸽棚反光板批发" (reflectors for pigeon lofts, wholesale).
- **The teacher is not better than the baseline** at predicting labels. It explains given human labels, so its explanations can justify a wrong label.
- **Title and attributes only.** No images, clicks or sales data are used.

## Local development

```bash
pip install -e ".[dev]"
python -m pytest
```

Training with any profile other than `smoke` is refused outside Colab. The older template demos still run with `python -m ecom_posttrain.run_pipeline data` and `python -m ecom_posttrain.run_pipeline demo` (needs `.[demo]`). They simulate generation, A/B tests and benchmarks with templates and formulas, and are not connected to the relevance training.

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

## Earlier synthetic training

The first ms-swift version, up to commit [`c2b1373`](https://github.com/atlasmarkz/ecom-posttrain/tree/c2b1373), trained Qwen2.5-0.5B on 360 synthetic products. It ran end to end on a T4, but the data taught the model to invent prices and GRPO received no learning signal ([record](docs/verification/colab_t4_2026-12-26.json)). The relevance task replaced it.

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
