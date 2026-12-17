"""The Part 1 coding agent: fix a software issue and submit a git patch."""

from __future__ import annotations

import json
from typing import Any
from assignment.agent.base import (
    DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
    DEFAULT_COMPACTION_MAX_TOKENS,
    Agent,
    format_tool_output,
)
from assignment.agent.tools import EXECUTE_TOOL, SEND_MESSAGE_TOOL
from assignment.env import Environment

class CodeAgent(Agent):
    """An agent that fixes a software issue and submits a git patch."""

    def __init__(
        self,
        task: str,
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
        super().__init__(
            environment=environment,
            model=model,
            logs_save_path=logs_save_path,
            step_limit=step_limit,
            skills_path=skills_path,
            auto_stop_environment=auto_stop_environment,
            compact_threshold_tokens=compact_threshold_tokens,
            compaction_keep_recent_steps=compaction_keep_recent_steps,
            compaction_max_tokens=compaction_max_tokens,
        )
        self.task = task
        self.submitted_patch = ""

        # TODO(Part 1.3): Make the `execute` and `send_message` tools available
        # to the agent.
        self.tools.extend([EXECUTE_TOOL, SEND_MESSAGE_TOOL])

        # TODO(1.1.b): Construct the system prompt and task_prompt. These
        # should be usable by the `Agent.build_prompt` method.
        system_information = json.dumps(
            {"machine": environment.machine, "release": environment.release,
             "system": environment.system, "version": environment.version},
            indent=2,
        )
        self.system_prompt = (
            "You are an autonomous software engineering agent working in a "
            "sandboxed Linux terminal. You act only through tool calls: use "
            "`execute` to run bash commands and read each result before "
            "deciding your next step.\n\n"
            f"<system_information>\n{system_information}\n</system_information>\n\n"
            "How to work:\n"
            "1. Explore the repository to find the code related to the issue.\n"
            "2. Reproduce the problem before changing anything.\n"
            "3. Make a minimal fix in the source code. Do not edit existing tests.\n"
            "4. Verify the fix by rerunning your reproduction and the test suite.\n"
            "5. When the task is complete, call `send_message` with a short "
            "summary. This ends the session.\n\n"
            "Every command runs in a new non-interactive shell, so `cd` does not "
            "persist; use the `cwd` argument. Keep outputs short (head, tail, "
            "grep, sed -n). Always include a tool call while you are working."
        )

        # TODO(1.4): If any skills are available to the agent, make their
        # descriptions/metadata available to the agent in the prompt.
        if self.skills:
            catalog = "\n\n".join(skill["metadata"] for skill in self.skills.values())
            self.system_prompt += (
                "\n\nReusable skills are available. Call `invoke_skill` with a "
                "skill's name to load its full instructions, and follow them in "
                f"place of your default approach.\n\n<skills>\n{catalog}\n</skills>"
            )

        workdir = getattr(environment, "cwd", None) or "/testbed"
        self.task_prompt = (
            f"Resolve the following issue in the repository at {workdir}.\n\n"
            f"<issue>\n{task}\n</issue>\n\n"
            "Reproduce the problem, fix it in the source code, and verify the fix."
        )


    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute ``execute`` and ``send_message`` calls in the code sandbox."""

        # TODO(Part 1.3): Parse each call, execute recognized tools, and return
        # one message per call (there may be multiple tool calls in one agent
        # response!). Malformed JSON and unknown tools must become recoverable
        # observations relayed to the agent instead of exceptions.
        # raise NotImplementedError
        observations = []
        for call in tool_calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                if name == "execute":
                    # Optional overrides (cwd, timeout, env, shell) the model set.
                    options = {
                        key: args[key]
                        for key in ("cwd", "timeout", "env", "shell")
                        if args.get(key) is not None
                    }
                    result = self.env.execute(args["command"], **options)
                    content = format_tool_output(
                        {"output": result["output"], "returncode": result["returncode"]}
                    )
                elif name == "send_message":
                    self.finished = True
                    content = "Message sent."
                elif name == "invoke_skill" and args.get("name") in self.skills:
                    content = self.skills[args["name"]]["content"]
                else:
                    content = f"Error: unknown tool or skill: {name}"
            except Exception as exc:  # bad JSON, missing argument, sandbox error...
                content = f"Error: {type(exc).__name__}: {exc}"
            observations.append(
                {"role": "tool", "tool_call_id": call["id"], "content": content}
            )
        return observations