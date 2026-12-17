# react-agent-harness

A ReAct agent harness with tool calling, skills, context compaction and sandboxed
execution on [Modal](https://modal.com/). The same harness drives two agents:

- **CodeAgent**: fixes real software issues in a sandboxed repository and submits a git patch
  (a chess-app bug and the SWE-bench task `django__django-15368`).
- **ChessAgent**: plays chess as White against a deterministic bot through an HTTP API,
  optionally searching ahead with programmatic tool calling.

> Based on the starter code from [cmu-agents/assignment-1](https://github.com/cmu-agents/assignment-1)
> (CMU 11-768, *AI Agents*; authors Weiwei Sun and Saujas Vaduguru). The scaffolding (sandbox
> environment, LLM client, chess server, graders, tasks and tests) comes from that starter.
> The agent logic listed below is my implementation. The original instructions are in
> [ASSIGNMENT.md](ASSIGNMENT.md).

## What I implemented

All in `src/assignment/agent/`:

| Area | Where | What |
|---|---|---|
| ReAct loop | `base.py` `run()` | prompt, act, observe, repeat; text-only recovery; step limit |
| Prompt building | `base.py` `build_prompt()` | system + task + working memory + history, tool calls linked to results by `tool_call_id` |
| Skills | `base.py` `load_skills()` | parses `SKILL.md` frontmatter; progressive disclosure via `invoke_skill` |
| Context compaction | `base.py` `compact_context()` | model-written working memory for an old prefix; keeps the instructions and the latest complete step |
| Coding tools | `code_agent.py` | `execute` (bash in the sandbox), `send_message`, `invoke_skill`; errors returned as observations |
| Chess tools | `tools.py`, `chess_tools.py`, `chess_agent.py` | `play_move`, stateless `simulate_move`, sandboxed `run_python`, `invoke_skill`; one live move per turn; `<chess_error>` recovery |
| Timing log | `base.py` | per-step LLM / tool / compaction seconds written to `<trajectory>.timings.json` |

## How it works

```
Agent (base.py): history -> build_prompt -> LLM -> tool calls -> execute_tool_calls -> observations
 |- CodeAgent:  execute / send_message / invoke_skill      -> Modal sandbox with the repo
 \- ChessAgent: play_move / simulate_move / run_python      -> chess server in a Modal sandbox
```

The loop is written once; each agent supplies only its prompts, its tools and its
"done" condition (`send_message` for coding, `game_over` for chess).

## Setup

```bash
make setup                 # uv environment + chess_app submodule
uv run modal setup         # Modal login
cp .env.example .env       # then set OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL
make doctor                # checks Modal + model endpoint, no tokens used
make test                  # offline tests (fake model and sandbox, free)
```

Any OpenAI-compatible endpoint works. The default model is DeepSeek V4 Flash.

## Running

```bash
# Coding agent on the chess-app bug, then grade the patch
time make run-code-agent && make check-part1

# SWE-bench task with context compaction (6,000-token threshold), then grade
time COMPACT_THRESHOLD=6000 make run-swebench-agent INSTANCE=django__django-15368
make check-swebench INSTANCE=django__django-15368

# Chess agent (basic, then with programmatic tools + the select-move skill)
time make run-chess-agent
uv run assignment-play-chess --patch artifacts/fix.patch --programmatic-tools \
  --skills-path tasks/chess-skills --trajectory artifacts/part3-python-skill-trajectory.json
```

Each run writes a trajectory (every prompt and response) and a `.timings.json` beside it.

## Experiments

Approach: measure a baseline (v0, this code), then change one thing per version and compare.
Single run per version, so only large differences are meaningful.

| Version | Change | Solved | Steps | Wall (s) | LLM (s) | Tool (s) | Tokens | vs v0 |
|---|---|---|---|---|---|---|---|---|
| v0 | baseline | – | – | – | – | – | – | – |

*Results to be filled in after the runs.*

## Repository layout

```
src/assignment/agent/   harness and agents (my implementation)
src/assignment/         sandbox, CLI, chess server, prompts (starter)
tasks/                  tasks and skills (starter)
tests/                  offline tests (starter)
scripts/                graders (starter)
```
