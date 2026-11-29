# Learning Links: ai-engineering-from-scratch

Curated for on-device LLMs, LoRA/QLoRA, distillation/synthetic data, quantization (GGUF/llama.cpp), tool calling, constrained decoding, and evals.
Repo: https://github.com/rohitg00/ai-engineering-from-scratch (default branch `main`). Lessons live in `docs/en.md` with runnable code in `code/`. The lessons contain no external links, so everything below is in-repo.
Note: the repo has no dedicated distillation or synthetic-data lesson; the closest matches are listed under "Distillation / synthetic data".

## Suggested order

1. Prompting and structured output basics
2. Tool and function calling
3. Evals
4. SFT and LoRA/QLoRA
5. Quantization and edge inference
6. Constrained decoding
7. Distillation and synthetic data
8. Capstone and advanced inference

## 1. Foundations (beginner)

- [Prompt Engineering](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/01-prompt-engineering/docs/en.md): baseline prompting habits for small models.
- [Few-shot and CoT](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/02-few-shot-cot/docs/en.md): few-shot examples matter more as models shrink.
- [Structured Outputs: JSON, schema validation, constrained decoding](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/03-structured-outputs/docs/en.md): first pass at reliable JSON from LLMs.
- [The Agent Loop](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/01-the-agent-loop/docs/en.md): observe-think-act loop your Gemma agent will implement.

## 2. Tool / function calling

- [Function Calling and Tool Use](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/09-function-calling/docs/en.md): basics of tool schemas and the call/response cycle.
- [The Tool Interface](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/01-the-tool-interface/docs/en.md): why agents need structured I/O.
- [Function Calling Deep Dive](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/02-function-calling-deep-dive/docs/en.md): how OpenAI, Anthropic and Gemini formats differ.
- [Parallel and Streaming Tool Calls](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/03-parallel-and-streaming-tool-calls/docs/en.md): multi-call turns and streaming partial args.
- [Tool Schema Design](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/05-tool-schema-design/docs/en.md): naming and parameter constraints that help weak models.
- [Tool Use and Function Calling (agents)](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/06-tool-use-and-function-calling/docs/en.md): tool use inside the agent loop.

## 3. Evaluation

- [Evaluation and Testing LLM Applications](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/10-evaluation/docs/en.md): practical test suites for LLM apps.
- [Benchmarks, Evals, LM Harness](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/10-evaluation/docs/en.md): how benchmarks work and where they mislead.
- [LLM Evaluation: RAGAS, DeepEval, G-Eval](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks/docs/en.md): framework-level metrics and LLM-as-judge.
- [Eval-Driven Agent Development](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/30-eval-driven-agent-development/docs/en.md): write evals first for agent behaviour.
- [Capstone: Language Model Evaluation Harness](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/19-capstone-projects/49-lm-eval-harness/docs/en.md): build a small harness yourself.
- [Capstone: Full Evaluation Pipeline](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/19-capstone-projects/41-eval-pipeline/docs/en.md): end-to-end eval runner design.
- [Guardrails, Safety and Content Filtering](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/12-guardrails/docs/en.md): output validation around a weak model.

## 4. Fine-tuning: SFT, LoRA/QLoRA

- [Instruction Tuning (SFT)](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/06-instruction-tuning-sft/docs/en.md): data format and loss masking for SFT.
- [Fine-Tuning with LoRA and QLoRA](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/08-fine-tuning-lora/docs/en.md): core lesson; low-rank adapters from scratch (`code/lora.py`).
- [DPO](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/08-dpo/docs/en.md): preference tuning without a reward model.
- [RLHF: Reward Model + PPO](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/07-rlhf/docs/en.md): background for why DPO exists.

## 5. Quantization, GGUF/llama.cpp, edge

- [Quantization: Making Models Fit](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/11-quantization/docs/en.md): INT8/INT4 fundamentals.
- [Inference Optimization](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/12-inference-optimization/docs/en.md): KV cache, batching, memory/latency levers.
- [Production Quantization: AWQ, GPTQ, GGUF K-quants, FP8](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/17-infrastructure-and-production/09-production-quantization/docs/en.md): GGUF/llama.cpp formats and trade-offs.
- [Edge Inference: ANE, Hexagon, WebGPU, Jetson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/17-infrastructure-and-production/12-edge-inference/docs/en.md): on-device runtimes and hardware.
- [Self-Hosted Serving Selection](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/17-infrastructure-and-production/28-self-hosted-serving-selection/docs/en.md): llama.cpp vs other engines by hardware.
- [KV Cache, Flash Attention](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/07-transformers-deep-dive/12-kv-cache-flash-attention/docs/en.md): why memory dominates on phones.
- [Open Models: Architecture Walkthroughs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/14-open-models-architecture-walkthroughs/docs/en.md): what Gemma/Llama/Qwen-class models look like inside.

## 6. Structured / constrained decoding

- [Structured Outputs and Constrained Decoding](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding/docs/en.md): grammar/logit masking mechanics.
- [Structured Output: JSON Schema, Pydantic, Zod](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/04-structured-output/docs/en.md): schema-first output contracts.

## 7. Distillation / synthetic data (closest matches)

- [Constitutional AI and Self-Improvement](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/09-constitutional-ai-self-improvement/docs/en.md): model-generated critique/revision data.
- [Data Pipelines](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/03-data-pipelines/docs/en.md): filtering, dedup and quality gates for training data.
- [Building a Complete LLM Pipeline](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/13-building-complete-llm-pipeline/docs/en.md): ties data, tuning, eval, serving together.

## 8. Advanced / capstone

- [Speculative Decoding](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/07-transformers-deep-dive/16-speculative-decoding/docs/en.md): draft-and-verify speedups (intro).
- [Speculative Decoding and EAGLE-3](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/10-llms-from-scratch/15-speculative-decoding-eagle3/docs/en.md): modern variant, mentions llama.cpp.
- [Capstone 07: End-to-End Fine-Tuning Pipeline](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/19-capstone-projects/07-end-to-end-fine-tuning-pipeline/docs/en.md): data to SFT to DPO to serve; best final project.
