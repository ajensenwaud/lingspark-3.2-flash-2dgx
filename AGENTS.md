# Context
The purpose of this project is to port the Ling-3.2-flash model from inclusionAI's team to run on two DGX Spark (GB10) machines.
The model weights can be downloaded from https://huggingface.co/inclusionAI/Ling-3.2-flash 

Facts and progress: `docs/RECON.md` (the model, upstream, budget) and `docs/PLAN.md` (decisions, gates, levers).

## Requirements
- Use TFQ format (the new quant format for TensorFold); we need to figure out a target weight size
- Use TensorFold most recent version for inference (main)
- Apply a fit for purpose drafter, e.g. DFlash2
- Runs on 2x DGX Sparks comfortably 
- Creates recipe similar to https://github.com/ajensenwaud/inkspark-2dgx to start and stop the model
- Runs inside Docker
- Prepared to upstream into TensorFold

## Model requirements
- Solve for large context windows running comfortably for coding and agent workflows: 1M tokens (the model card's maximum, via YaRN over the native 262K window) for one stream by default, and 8 x 128K as the parallel-agent setting
- Favour raw decode speed: when bit allocation trades speed against quality, pick speed. It needs to be fast
- Make sure quality is retained as much as possible within that speed target
- Preserve multimodal (image and video input)

## Skills
Use ~/projects/inference-skills/ for optimisation levers. These are skills you need to know.

## Infrastructure
You can use gx10, gx11 to quantise the models and run inference engineering.

## Guardrails
- Keep it simple (don't over complicate it with too many defensive runs)
- When building for TensorFold, respect the CONTRIBUTING.md guidelines from their repo (e.g. <600 lines Zig)
- Write in a succcint, plain, non-technical tone of voice for commits, comments, and PRs. Use my tone of voice.
