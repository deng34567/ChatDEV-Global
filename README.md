# ChatDEV-Global / Puppeteer

Multi-agent benchmark runner for tool-using LLM workflows, with support for:

- graph-based agent scheduling
- multi-path reasoning
- external tools such as web search, file reading, and Python execution
- benchmark evaluation for `GAIA`, `AIME2026`, `MMLU-Pro`, `gsm-hard`, `SRDD`, and `CW`
- world-model style workflow dataset export
- scheduler-only hierarchical credit logging for high-level agent selection

This repository is the runtime and experimentation layer under the `puppeteer/` directory of ChatDEV-Global.

## Repository Layout

- `main.py`: task entrypoint
- `config/`: runtime configuration
- `tasks/`: benchmark loaders and runners
- `agent/`: agent implementations and registry
- `tools/`: external tool wrappers
- `inference/reasoning/`: graph reasoning runtime
- `inference/policy/`: scheduler / policy implementations
- `prompts/`: tool and scheduler prompts
- `results/`: benchmark outputs
- `logs/`: execution logs and path traces

## What This Framework Does

At runtime, the framework treats a task as a graph reasoning problem:

1. The scheduler selects the next agent.
2. The selected agent performs one action.
3. The global workflow state is updated.
4. The system may branch into multiple paths.
5. Each path is finalized independently and then aggregated.

Typical agents include:

- `TavilyAgent`
- `PythonAgent_gpt4o`
- `ReasoningAgent_gpt4o`
- `ConcluderAgent_gpt4o`
- `CriticAgent_gpt4o`
- `FileAgent`
- `TerminatorAgent`

## Supported Benchmarks

Current CLI tasks are defined in [main.py](main.py):

- `GAIA`
- `AIME2026`
- `MMLU-Pro`
- `gsm-hard`
- `SRDD`
- `CW`

## Quick Start

### 1. Configure model routing

Runtime config lives in [global.yaml](config/global.yaml).

This repo supports separate models for:

- `agent`: the execution-side agents
- `selector`: the scheduler / next-agent chooser

Example:

```yaml
model_routing:
  agent:
    model_name: Qwen3.5-35B-A3B
    api_model_name: /path/to/Qwen3.5-35B-A3B
    openai_base_url: http://127.0.0.1:8000/v1/
    openai_api_key: YOUR_KEY
  selector:
    model_name: Qwen3.5-9B
    api_model_name: /path/to/Qwen3.5-9B
    openai_base_url: http://127.0.0.1:8001/v1/
    openai_api_key: YOUR_KEY
```

Environment-variable overrides are also supported in [runtime_config.py](utils/runtime_config.py):

- `CHATDEV_MODEL_PATH`
- `CHATDEV_OPENAI_BASE_URL`
- `CHATDEV_OPENAI_API_KEY`
- `CHATDEV_AGENT_MODEL_PATH`
- `CHATDEV_AGENT_OPENAI_BASE_URL`
- `CHATDEV_AGENT_OPENAI_API_KEY`
- `CHATDEV_SELECTOR_MODEL_PATH`
- `CHATDEV_SELECTOR_OPENAI_BASE_URL`
- `CHATDEV_SELECTOR_OPENAI_API_KEY`

### 2. Start OpenAI-compatible model servers

Example split deployment:

- agent model on port `8000`
- selector model on port `8001`

### 3. Run a benchmark

GAIA level 1:

```bash
python main.py GAIA validation --level 1 --data_limit 0
```

AIME2026:

```bash
python main.py AIME2026 validation --data_limit 30
```

MMLU-Pro:

```bash
python main.py MMLU-Pro validation --data_limit 0
```

Outputs are written under:

- `results/<TASK>_<MODE>/`
- `logs/<TASK>/<timestamp>/`

## Multi-Path Reasoning

The framework supports path splitting during reasoning. Path branching depends on scheduler decisions and the configured path budget.

Relevant runtime settings:

- [global.yaml](config/global.yaml)
  - `graph.max_parallel_paths`
  - `graph.max_step_num`
- [policy.json](config/policy.json)
  - `agent.max_path`
  - `llm_scheduler.top_k`
  - scheduler diversity controls

## Scheduler-Only Hierarchical Credit

This repo now includes a first pass at high-level hierarchical credit for scheduler decisions.

Relevant files:

- [REINFORCE_continuous.py](inference/policy/REINFORCE_continuous.py)
- [hierarchical_credit.py](inference/policy/hierarchical_credit.py)
- [path.py](inference/reasoning/path.py)
- [workflow_dataset_recorder.py](inference/policy/workflow_dataset_recorder.py)

### Current behavior

One high-level step is defined as:

1. scheduler selects an agent
2. selected agent executes one action

Each high-level step records:

- `scheduler_state`
- `selected_agent`
- `candidate_agents`
- `selected_confidence`
- `execution_outcome`
- `next_scheduler_state`

Each finalized path is annotated with:

- `step_reward`
- `return`
- `advantage`
- `progress_flag`
- `stagnation_flag`
- `failure_type`

Configuration lives in [policy.json](config/policy.json) under `hierarchical_credit`.

### What is trainable right now

The current implementation supports:

- high-level transition extraction
- path-local hierarchical credit computation
- export of step-level scheduler credit logs
- record-only update flow

The current implementation does **not** yet provide a truly trainable scheduler actor when the scheduler backend is `openai` or `vllm`.

Reason:

- scheduler decisions are still produced by text generation plus JSON parsing
- the stored `log_prob` is not backed by differentiable scheduler logits
- `self.optimizer` is still `None` for the current scheduler backend

So today this feature is best understood as:

- a high-level credit instrumentation layer
- a scheduler training scaffold
- not yet a full end-to-end trainable scheduler

## Minimal Trainable Scheduler Retrofit

The smallest coherent next step is to replace the current generation-based scheduler policy with a lightweight trainable high-level actor while keeping all low-level agents frozen.

### Goal

Train only the scheduler to decide:

- which agent to call next
- whether to continue exploration
- when to terminate

Do **not** train:

- Tavily query generation
- Python code generation
- Concluder answer generation
- tool observations

### Minimal design

#### 1. Keep the existing high-level transition boundary

Reuse the current high-level step definition:

- input: `scheduler_state`
- action: `selected_agent`
- environment response: `execution_outcome`, `next_scheduler_state`

This part is already implemented.

#### 2. Replace JSON scheduler choice with a trainable actor

Add a scheduler actor network:

- input: encoded `scheduler_state`
- output: logits over candidate agents

Minimal form:

- state encoder: bag-of-features or small MLP over structured state stats
- actor head: linear projection to `num_agents`

Good first features:

- executed step count
- recent answer count
- distinct recent answer count
- tool result count
- reasoning result count
- has_external_evidence
- has_conclusion
- has_conflict
- recent agent history

Do not start with full text encoding if the goal is to get a stable training baseline quickly.

#### 3. Use the existing hierarchical credit as the return target

For each high-level step:

- reward = terminal reward + progress bonus - stagnation penalty - cost penalty
- return = discounted sum of step rewards
- advantage = normalized return or return-minus-baseline

This is already close to what [hierarchical_credit.py](inference/policy/hierarchical_credit.py) computes.

#### 4. Train with simple REINFORCE first

The minimal training objective is:

```text
L = - E[ log pi(a_t | s_t) * A_t ]
```

Do not start with PPO unless the plain REINFORCE baseline is stable enough to justify the extra complexity.

#### 5. Keep low-level agents frozen

Treat the selected agent as an option executor:

- high-level policy picks the option
- low-level agent executes one step
- returned observation updates the next high-level state

This keeps the research question clean:

- high-level credit assignment
- frozen low-level executors

#### 6. Add a value baseline later if needed

If variance is too high:

- add a small value head on the same scheduler state encoder
- use `A_t = R_t - V(s_t)`

That is the natural second stage.

### Expected effect

The first expected gains are behavioral, not accuracy gains.

You should expect improvements in this order:

1. lower stagnation ratio
2. fewer duplicate or no-progress scheduler choices
3. fewer redundant tool calls
4. lower average steps and token cost
5. only then, possible accuracy improvement

This is the correct expectation for a scheduler-only training setup. The scheduler learns to avoid waste before it learns to solve harder tasks better.

### Suggested training protocol

Stage 1:

- freeze all low-level agents
- enable hierarchical credit
- collect trajectories and inspect credit quality

Stage 2:

- swap in a trainable scheduler actor
- train only the high-level scheduler
- compare against the current LLM scheduler on:
  - accuracy
  - average steps
  - token cost
  - stagnation ratio
  - failure type histogram

Stage 3:

- add value baseline or PPO-style clipping if REINFORCE variance is too high

## Current Research Direction

This repo is currently best suited for experiments on:

- graph-based multi-agent reasoning
- scheduler-level decision quality
- path diversity and branch control
- workflow dataset collection
- scheduler-only hierarchical credit assignment

It is **not** yet a full trainable hierarchical RL system for both scheduler and low-level agents.

## Notes for Public GitHub Use

Before pushing publicly, do not commit:

- API keys
- local service URLs that should stay private
- `logs/`
- `results/`
- local checkpoints

At minimum, review:

- [global.yaml](config/global.yaml)
- [policy.json](config/policy.json)

## Citation / Inspiration

This implementation direction is closest to:

- hierarchical scheduler credit assignment
- training-agent disaggregation
- workflow-as-transition design

It is conceptually aligned with recent agent RL systems such as Agent Lightning, but this repo currently implements a narrower, scheduler-only version focused on practical runtime integration first.
