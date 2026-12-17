"""The domain-independent ReAct loop shared by both agents.

Part 1 completes the generic loop here; the two subclasses in this package
supply only their own tools and tool executors.
"""

from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
import os
import time
import yaml
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from assignment.env import Environment
from assignment.agent.tools import INVOKE_SKILL_TOOL

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_COMPACTION_KEEP_RECENT_STEPS = 1
DEFAULT_COMPACTION_MAX_TOKENS = 1_200
MAX_OBSERVATION_CHARS = 10_000

# TODO(Part 2): Write instructions that make the model produce concise working
# memory for a software agent. The prompt should preserve concrete progress,
# failures, test results, constraints, and next steps without copying raw output.
COMPACTION_SYSTEM_PROMPT = """You compress the history of an autonomous software agent into working memory.

You will receive the agent's task, any earlier working memory, and a transcript of
its actions (tool calls) and observations (tool results). Write concise, factual
working memory that lets the agent continue the task without the transcript.

Preserve, as short bullet points under these headings:
- Objective: what the task requires, in one or two lines.
- Constraints: rules, conventions, or limits the agent must respect.
- Files: paths inspected or modified, with the relevant functions or lines.
- Commands: commands that were useful (how to run code or tests), briefly.
- Edits: exactly what was changed so far, and where.
- Results: concrete findings, error messages, and test outcomes (pass/fail, names).
- Failed approaches: what was tried and did not work, and why.
- Blockers: open problems or uncertainties.
- Next action: the single most useful next step.

Rules:
- State facts only; do not invent results that are not in the transcript.
- Do not copy raw command output; quote at most a short error line or identifier.
- Keep file paths, function names, and test names exact.
- Write plain text, no preamble, under 400 words."""

class StepLimitError(Exception):
    """Raised when an agent exhausts its model-call budget."""


def format_tool_output(output: dict[str, Any]) -> str:
    """Format a terminal result as a compact, tagged model observation."""

    elements: list[str] = []
    for key in sorted(output):
        value = output[key]
        if isinstance(value, str) and len(value) > MAX_OBSERVATION_CHARS:
            # Leave room for the elision notice so the formatted value itself,
            # not just its retained source slices, stays below the limit.
            retained_at_each_end = 4_900
            omitted = len(value) - (2 * retained_at_each_end)
            value = (
                f"{value[:retained_at_each_end]}\n"
                f"[{omitted} characters elided; read a narrower range]\n"
                f"{value[-retained_at_each_end:]}"
            )
        elements.append(f"<{key}>{value}</{key}>")
    return "\n".join(elements)


def rough_message_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate prompt tokens without a provider-specific tokenizer."""

    serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return max(1, math.ceil(len(serialized) / 4))


class Agent:
    """Base class for a ReAct agent with pluggable tools."""

    def __init__(
        self,
        environment: Environment,
        model: str | None = None,
        logs_save_path: str | None = None,
        step_limit: int = 100,
        skills_path: str | None = None,
        auto_stop_environment: bool = True,
        compact_threshold_tokens: int | None = None,
        compaction_keep_recent_steps: int = DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
        compaction_max_tokens: int = DEFAULT_COMPACTION_MAX_TOKENS,
    ):
        self.env = environment
        self.model = model or os.environ.get("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError("OPENAI_MODEL is not set.")

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            raise RuntimeError("OPENAI_BASE_URL is not set.")
        try:
            max_retries = int(os.environ.get("OPENAI_MAX_RETRIES", "5"))
        except ValueError as exc:
            raise RuntimeError("OPENAI_MAX_RETRIES must be an integer.") from exc
        if max_retries < 0:
            raise RuntimeError("OPENAI_MAX_RETRIES must be non-negative.")

        # Modal Model APIs authenticate with proxy-token headers. When
        # MODAL_KEY/MODAL_SECRET are set, send them on every request.
        modal_headers = {
            "Modal-Key": os.environ.get("MODAL_KEY", ""),
            "Modal-Secret": os.environ.get("MODAL_SECRET", ""),
        }
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            default_headers=modal_headers if all(modal_headers.values()) else None,
        )

        self.logs_save_path = logs_save_path
        self.step_limit = step_limit
        self.auto_stop_environment = auto_stop_environment
        if compact_threshold_tokens is not None and compact_threshold_tokens <= 0:
            raise ValueError("compact_threshold_tokens must be positive or None")
        if (
            compaction_keep_recent_steps is not None
            and compaction_keep_recent_steps < 1
        ):
            raise ValueError("compaction_keep_recent_steps must be at least 1")
        if compaction_max_tokens is not None and compaction_max_tokens < 1:
            raise ValueError("compaction_max_tokens must be positive")
        # A None threshold turns compaction off. The other two settings then
        # describe a compaction that never happens, so fall back to the
        # defaults rather than leaving a None for later code to trip over.
        self.compact_threshold_tokens = compact_threshold_tokens
        self.compaction_keep_recent_steps = (
            DEFAULT_COMPACTION_KEEP_RECENT_STEPS
            if compaction_keep_recent_steps is None
            else compaction_keep_recent_steps
        )
        self.compaction_max_tokens = (
            DEFAULT_COMPACTION_MAX_TOKENS
            if compaction_max_tokens is None
            else compaction_max_tokens
        )

        # Each agent supplies its own opening messages: the standing
        # instructions, and the task statement that starts the run.
        self.system_prompt: str = ""
        self.task_prompt: str = ""

        self.api_prompts: list[list[dict[str, Any]]] = []
        self.api_responses: list[dict[str, Any]] = []
        self.compaction_events: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.finished = False
        self.steps_taken = 0

        self.skills_path = Path(skills_path) if skills_path is not None else None
        self.skills: dict[str, dict[str, str]] = (
            self.load_skills(self.skills_path) if self.skills_path is not None else {}
        )

        if self.skills:
            self.tools.append(INVOKE_SKILL_TOOL)

        # TODO(1.1.a): Add machinery to maintain agent state as it takes actions
        # and observes the results.
        self.history = []
        self.timings: list[dict[str, Any]] = []  # per-step seconds (experiments)
        self.memory = None 

    def load_skills(self, skills_path: Path) -> dict[str, dict[str, str]]:
        """Load the skill folders exposed to this agent."""

        # TODO(1.4): Validate ``skills_path``, discover one ``SKILL.md``
        # per child directory, parse its YAML frontmatter (what's between the
        # `---` tags at the head of the file), and return a mapping
        # keyed by the frontmatter ``name``. Each value must contain a concise
        # ``metadata`` string for the model's skill catalog and the complete
        # ``content`` of the skill file for ``invoke_skill``. Reject duplicate
        # names and malformed or missing frontmatter with a clear
        # ``ValueError``.

         # 1. Validate the path
        skills_path = Path(skills_path)
        if not skills_path.is_dir():
            raise ValueError(f"Skills path is not an existing directory: {skills_path}")

        skills: dict[str, dict[str, str]] = {}

        # 2. One SKILL.md per child folder (sorted so the order is stable)
        for folder in sorted(skills_path.iterdir()):
            if not folder.is_dir() or folder.name.startswith((".", "__")):
                continue                      # skip files, .git, __pycache__ ...
            skill_file = folder / "SKILL.md"
            if not skill_file.is_file():
                raise ValueError(f"{folder} has no SKILL.md")
            content = skill_file.read_text()

            # 3. Find the frontmatter: the lines between the first two '---'
            lines = content.splitlines()
            if not lines or lines[0].strip() != "---":
                raise ValueError(f"{skill_file}: missing frontmatter (must start with '---')")
            try:
                end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
            except StopIteration:
                raise ValueError(f"{skill_file}: frontmatter not closed with '---'") from None

            # 4. Parse it as YAML
            try:
                header = yaml.safe_load("\n".join(lines[1:end]))
            except yaml.YAMLError as exc:
                raise ValueError(f"{skill_file}: malformed YAML frontmatter: {exc}") from exc
            if not isinstance(header, dict):
                raise ValueError(f"{skill_file}: frontmatter must be key: value pairs")

            name, description = header.get("name"), header.get("description")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{skill_file}: frontmatter needs a non-empty 'name'")
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"{skill_file}: frontmatter needs a non-empty 'description'")
            name, description = name.strip(), description.strip()

            # 5. Reject duplicates
            if name in skills:
                raise ValueError(f"Duplicate skill name {name!r} (again in {skill_file})")

            # 6. Short metadata for the prompt, full text for invoke_skill
            skills[name] = {
                "metadata": f"name: {name}\ndescription: {description}",
                "content": content,
            }
        return skills

    def query_language_model(self) -> dict[str, Any]:
        """Send one tool-enabled Chat Completions request and normalize it."""

        messages = self.build_prompt()
        self.api_prompts.append(deepcopy(messages))
        step_number = self.steps_taken + 1
        print(
            f"[agent] step {step_number}/{self.step_limit}: requesting action",
            flush=True,
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                reasoning_effort="medium",
                max_completion_tokens=4096,
            )
        except Exception as exc:
            print(
                f"[agent] step {step_number}: model request failed after retries "
                f"({type(exc).__name__}: {exc})",
                flush=True,
            )
            raise
        self.api_responses.append(response.model_dump(mode="json"))
        self.steps_taken += 1
        message = self.process_response(response)
        tool_names = [
            call.get("function", {}).get("name", "unknown")
            for call in message.get("tool_calls", [])
            if isinstance(call, dict)
        ]
        if tool_names:
            print(
                f"[agent] step {step_number}: tool call(s): {', '.join(tool_names)}",
                flush=True,
            )
        else:
            print(
                f"[agent] step {step_number}: response contained no parsed tool call; "
                "the loop should preserve the response and continue",
                flush=True,
            )
        return message

    def process_response(self, response: Any) -> dict[str, Any]:
        """Return relevant parts of the language model's response."""

        return response.choices[0].message.model_dump(exclude_none=True)

    def build_prompt(self) -> list[dict[str, Any]]:
        # TODO(1.1.a): Construct a sequence of messages that form the language
        # model prompt. This should include standing instructions, task
        # specification, prior interaction including observations, reasoning,
        # and actions from previous turns. Note that this method should be
        # domain-agnostic and construct the prompt in a way that would apply
        # to any of the inheriting domain-specific agents.

        # You want to be careful about which attributes of the class you modify
        # here as they may also be handled by the subclasses.
        
        # raise NotImplementedError
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.task_prompt},
            *([{"role": "user", "content": "Summary of earlier steps (working memory):\n"
                f"<working_memory>\n{self.memory}\n</working_memory>"}]
              if self.memory else []),
            *self.history,
        ]

    def estimate_active_prompt_tokens(self) -> int:
        """Estimate the next prompt, calibrated by the provider's latest usage."""

        current_prompt = self.build_prompt()
        rough_current = rough_message_tokens(current_prompt)
        if not self.api_prompts or not self.api_responses:
            return rough_current

        usage = self.api_responses[-1].get("usage") or {}
        actual_previous = usage.get("prompt_tokens")
        if not isinstance(actual_previous, int):
            return rough_current

        rough_previous = rough_message_tokens(self.api_prompts[-1])
        added_since_previous_request = max(0, rough_current - rough_previous)
        return actual_previous + added_since_previous_request

    @property
    def compaction_enabled(self) -> bool:
        """Whether this agent compacts its context at all."""

        return self.compact_threshold_tokens is not None

    def compact_context(self):
        """Replace parts of prompt with model-generated working memory. Changes the
        content that `build_prompt` emits."""

        # TODO(2.1): Prompt the model to compact the context. The system
        # prompt should ask for concise factual working memory and preserve
        # the objective, constraints, files, commands, edits, concrete
        # results, failed approaches, tests, blockers, and next action.
        # Summarize only an old prefix; retain the original system/task
        # messages verbatim and at least the latest complete assistant action
        # with all linked tool observations. The resulting summary should change
        # what `build_prompt` emits, and reduce the length of the prompt.

        # raise NotImplementedError

        # 1. Split: keep the last N assistant steps (with their tool results).
        keep = self.compaction_keep_recent_steps
        assistant_positions = [
            i for i, m in enumerate(self.history) if m["role"] == "assistant"
        ]
        split = assistant_positions[-keep]          # start of the recent part
        old, recent = self.history[:split], self.history[split:]

        # 2. Turn the old part into plain text for the summarizer.
        lines = []
        for m in old:
            if m["role"] == "assistant":
                lines.append(f"[assistant] {m.get('content') or ''}")
                for call in m.get("tool_calls", []):
                    fn = call["function"]
                    lines.append(f"[action {call['id']}] {fn['name']}({fn['arguments']})")
            elif m["role"] == "tool":
                lines.append(f"[observation {m['tool_call_id']}]\n{m['content']}")
            else:
                lines.append(f"[{m['role']}] {m['content']}")
        transcript = "\n\n".join(lines)

        previous = (
            f"<previous_working_memory>\n{self.memory}\n</previous_working_memory>\n\n"
            if self.memory else ""
        )

        # 3. The request: instructions + task + old memory + old transcript.
        compaction_prompt = [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"<task>\n{self.task_prompt}\n</task>\n\n"
                f"{previous}"
                f"<transcript>\n{transcript}\n</transcript>\n\n"
                "Write the updated working memory now."
            )},
        ]

        ### Do not modify this section ###
        compaction_response = self.client.chat.completions.create(
            model=self.model,
            messages=compaction_prompt,
            reasoning_effort="medium",
            max_completion_tokens=self.compaction_max_tokens,
        )
        ##################################

        # Use `compaction_response` to update what `build_prompt` emits, but
        # DO NOT modify the object itself. Let the method return it unchanged.
        summary = (compaction_response.choices[0].message.content or "").strip()  
        if summary:                                                               
            self.memory = summary                                                
            self.history = recent       

        ### Do not modify this section ###
        return compaction_prompt, compaction_response.model_dump(mode="json")
        ##################################

    def maybe_compact_context(self) -> bool:
        """Compact before the next action request when the threshold is reached."""

        if not self.compaction_enabled:
            return False

        # Context too short to compact yet
        if self.estimate_active_prompt_tokens() < self.compact_threshold_tokens:
            return False

        prompt_before = deepcopy(self.build_prompt())

        # Not enough steps (each assistant turn corresponds to a step) to force
        # compaction yet
        if (
            len([m for m in prompt_before if m.get("role") == "assistant"])
            <= self.compaction_keep_recent_steps
        ):
            return False

        compaction_prompt, compaction_response = self.compact_context()
        prompt_after = deepcopy(self.build_prompt())
        self.compaction_events.append(
            {
                "step": self.steps_taken,
                "estimated_tokens_before": rough_message_tokens(prompt_before),
                "estimated_tokens_after": rough_message_tokens(prompt_after),
                "active_prompt_before": deepcopy(prompt_before),
                "compaction_prompt": compaction_prompt,
                "compaction_response": compaction_response,
            }
        )
        return True

    def run(self) -> None:
        """Run ReAct steps, always saving the trajectory and stopping Modal."""

        run_started = time.perf_counter()
        try:
            while not self.finished:
                # TODO(1.2) Run the ReAct loop. Orchestrate the sequence of
                # prompting the language model to produce reasoning and actions,
                # extracting the tool calls produced by the model, and executing
                # the tool calls to obtain the agent's observation for the next
                # step. Ensure you identify when the agent has completed the task
                # by setting `Agent.finished`. If the agent exceeds the
                # `step_limit`, raise `StepLimitError`.
                if self.steps_taken >= self.step_limit:
                    raise StepLimitError(
                        f"Step limit of {self.step_limit} reached before finishing."
                    )

                # TODO(2.2) Call `maybe_compact_context()` before each new action
                # request in your shared loop. It already estimates active tokens
                # and handles the threshold, and tracks compaction events for
                # logging.
                t0 = time.perf_counter()
                compacted = self.maybe_compact_context()
                t1 = time.perf_counter()
                message = self.query_language_model()
                t2 = time.perf_counter()
                timing = {
                    "step": self.steps_taken,
                    "compaction_s": round(t1 - t0, 3) if compacted else 0.0,
                    "llm_s": round(t2 - t1, 3),
                    "tool_s": 0.0,
                }
                self.timings.append(timing)

                assistant = {"role": "assistant", "content": message.get("content") or ""}
                if message.get("tool_calls"):
                    assistant["tool_calls"] = message["tool_calls"]
                self.history.append(assistant)

                tool_calls = message.get("tool_calls") or []

                if not tool_calls:
                    # no action this turn: nudge the model, then ask again
                    self.history.append({
                        "role": "user",
                        "content": "Your last reply contained no tool call. "
                                   "Continue the task by calling one of the available tools.",
                    })
                    continue

                observations = self.execute_tool_calls(tool_calls)
                timing["tool_s"] = round(time.perf_counter() - t2, 3)
                self.history.extend(observations)


            # raise NotImplementedError
        finally:
            # Experiment timing log, written beside the trajectory (added; the
            # provided block below is unchanged).
            if self.logs_save_path:
                totals = {
                    key: round(sum(t[key] for t in self.timings), 3)
                    for key in ("llm_s", "tool_s", "compaction_s")
                }
                Path(self.logs_save_path).parent.mkdir(parents=True, exist_ok=True)
                Path(self.logs_save_path).with_suffix(".timings.json").write_text(
                    json.dumps(
                        {
                            "run_s": round(time.perf_counter() - run_started, 3),
                            "steps": len(self.timings),
                            **totals,
                            "per_step": self.timings,
                        },
                        indent=2,
                    )
                )
            # This block is provided infrastructure. Do not modify it: a
            # trajectory is required even when a run fails.
            if self.logs_save_path:
                path = Path(self.logs_save_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "prompts": self.api_prompts,
                            "responses": self.api_responses,
                            "compactions": self.compaction_events,
                        },
                        indent=2,
                    )
                )
            if self.auto_stop_environment:
                stop = getattr(self.env, "stop", None)
                if callable(stop):
                    stop()

    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute domain-specific calls and return linked tool observations."""

        # You do not need to implement anything here. This method is
        # domain-specific and implemented by the relevant subclasses
        raise NotImplementedError
