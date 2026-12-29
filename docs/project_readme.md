# E-commerce post-training project notes

The [main README](../README.md) is the authoritative summary of current capabilities, verified results, and known limitations. Training uses ms-swift on Google Colab.

## Scope and workflow

The demo covers product descriptions, customer-service responses, and recommendation explanations using synthetic Chinese/English product data. Documentation is in English; bilingual task data is retained.

The intended workflow is:

```text
products -> cleaning/tagging -> product-level split -> task expansion
         -> SFT -> preference optimization -> model inference
         -> filtering -> held-out evaluation -> serving validation
```

Current implementation gaps: two SFT tasks lack grounding facts; DPO negatives are templates; `generation` uses templates rather than the trained model; multimodal alignment uses random features; the legacy serving benchmark uses arithmetic formulas.

## Evidence

The 2026-10-20 verification completed two-step SFT and DPO checks on an RTX 3060 using the former nano-posttrain wrappers, since replaced by ms-swift. CPU-reference DPO completed. These checks establish execution, not model quality.

[Verification reports](verification/README.md) reproduce the offline demonstration and label simulated inputs. Historical claims without retained logs, including the six-step GRPO result, are excluded from measured results. The old chart is not used as evidence.

## Next work

Address the [known limitations](../README.md#known-limitations), starting with the data, then use the [experiment design](ab_test_design.md) to define acceptance checks.
