"""Chess tool implementations, decoupled from the agent that registers them.

Every function here takes the HTTP client explicitly instead of reading it off
an agent, so the same code can run in the agent process or inside the sandbox
beside the server it talks to.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx

CHESS_PORT = 8000


def _request_state(
    client: httpx.Client, method: str, endpoint: str, **kwargs: Any
) -> dict[str, Any]:
    """Make one chess API request and validate its JSON response."""

    response = client.request(method, endpoint, **kwargs)
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"Chess server returned non-JSON ({response.status_code})."
        ) from exc
    if response.status_code >= 400:
        detail = (
            payload.get("detail", payload) if isinstance(payload, dict) else payload
        )
        raise ValueError(str(detail))
    if not isinstance(payload, dict):
        raise RuntimeError("Chess server response must be a JSON object.")
    return payload


def _simulate_move(client: httpx.Client, arguments: str) -> str:
    """New tool: inspect FEN or simulate one ply without changing the game.

    Takes the raw JSON arguments of one tool call and returns the observation
    to send back, so a bad argument or a server error reaches the model as a
    recoverable ``<chess_error>`` instead of ending the run.
    """
    # TODO(Part 3.3.b): Parse the arguments, call the provided
    # /api/simulate endpoint with fen and optional move, and return its JSON.
    # Catch any errors raised by the tool and return an error message between
    # `<chess_error></chess_error>` for the agent to address. Cover malformed
    # JSON arguments, arguments that are not an object, a missing or
    # non-string fen, a non-string move, a position or move the server rejects,
    # and a transport failure.
    # 1. Parse and validate
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError) as exc:
        return f"<chess_error>Arguments are not valid JSON: {exc}</chess_error>"
    if not isinstance(args, dict):
        return '<chess_error>Arguments must be a JSON object like {"fen": "...", "move": null}.</chess_error>'
    fen = args.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        return "<chess_error>`fen` is required and must be a non-empty string.</chess_error>"
    move = args.get("move")
    if move is not None and not isinstance(move, str):
        return "<chess_error>`move` must be a UCI string or null.</chess_error>"
    extra = set(args) - {"fen", "move"}
    if extra:
        return f"<chess_error>Unexpected arguments {sorted(extra)}; only `fen` and `move` are allowed.</chess_error>"

    # 2. Call the stateless simulate endpoint
    payload = {"fen": fen}
    if move is not None:            # omit the key entirely when only inspecting
        payload["move"] = move
    try:
        state = _request_state(client, "POST", "/api/simulate", json=payload)
    except ValueError as exc:       # 4xx: invalid FEN, illegal move, terminal position
        return f"<chess_error>Simulation rejected: {exc}</chess_error>"
    except httpx.HTTPError as exc:
        return f"<chess_error>Could not reach the chess server: {exc}</chess_error>"
    except RuntimeError as exc:
        return f"<chess_error>{exc}</chess_error>"

    # 3. Return the JSON so Python code can use fen, legal_moves, game_over...
    return json.dumps(state)

def _play_move(client: httpx.Client, arguments: str) -> str:
    """Existing tool: play one move as White and return the resulting state.

    Takes the raw JSON arguments of one tool call. Returns the new state, or a
    `<chess_error>` observation if the move could not be played.
    """
    # TODO(3.1.b): Parse the arguments and POST {"move": <uci move>} to
    # /api/move. Return its JSON object. Catch any errors raised by the
    # tool and return an error message between `<chess_error></chess_error>`
    # for the agent to address. Cover malformed JSON arguments, arguments
    # that are not an object, a missing or non-string fen, a non-string move,
    # a position or move the server rejects, and a transport failure.
    # 1. Parse and validate the arguments
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError) as exc:
        return f"<chess_error>Arguments are not valid JSON: {exc}</chess_error>"
    if not isinstance(args, dict):
        return '<chess_error>Arguments must be a JSON object like {"move": "e2e4"}.</chess_error>'
    move = args.get("move")
    if not isinstance(move, str):
        return "<chess_error>`move` must be a string in UCI notation, e.g. e2e4.</chess_error>"
    extra = set(args) - {"move"}
    if extra:
        return f"<chess_error>Unexpected arguments {sorted(extra)}; only `move` is allowed.</chess_error>"

    # 2. Send the move to the server
    try:
        state = _request_state(client, "POST", "/api/move", json={"move": move})
    except ValueError as exc:            # server answered 4xx, e.g. illegal move
        return f"<chess_error>Move {move!r} was rejected: {exc}</chess_error>"
    except httpx.HTTPError as exc:       # network failure, timeout, refused
        return f"<chess_error>Could not reach the chess server: {exc}</chess_error>"
    except RuntimeError as exc:          # server sent non-JSON or a non-object
        return f"<chess_error>{exc}</chess_error>"

    # 3. Success: return the new state as a JSON string
    return json.dumps(state)


def _run_python(env: Any, port: int, arguments: str) -> str:
    """New tool: run Python with access to the existing registered tools.

    The snippet runs inside the sandbox, which already has the tool
    implementations and the chess server, so code the model wrote never
    executes in the agent process.
    """
    # TODO(3.4): parse the arguments and run the code in the
    # sandbox with the registered tools available by name.
    #
    # `/opt/assignment/sandbox_python.py` is a script on the `env` sandbox
    # that has access to the same tool definitions in this file. Use it to run
    # the code that the model produced as an argument to the run_python tool.
    # The script accepts two positional arguments -- `port` and a base64-encoded
    # string of code (to prevent issues with quoting). Implement this tool
    # call.
    #
    # The script prints one JSON object with `stdout`, `stderr`, and `error`
    # from running the code -- return that string as it is.
    #
    # A non-zero returncode means the sandbox itself failed, not the model's
    # code. Report `exception_info` or `stderr` as a <chess_error>.
    #
    # Return <chess_error>{message}</chess_error> if there are issues like type
    # mismatches or parsing failures.
    # 1. Parse and validate
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError) as exc:
        return f"<chess_error>Arguments are not valid JSON: {exc}</chess_error>"
    if not isinstance(args, dict):
        return '<chess_error>Arguments must be a JSON object like {"code": "..."}.</chess_error>'
    code = args.get("code")
    if not isinstance(code, str):
        return "<chess_error>`code` must be a string of Python source.</chess_error>"
    extra = set(args) - {"code"}
    if extra:
        return f"<chess_error>Unexpected arguments {sorted(extra)}; only `code` is allowed.</chess_error>"
    if not isinstance(port, int) or isinstance(port, bool):
        return f"<chess_error>Invalid sandbox port {port!r}.</chess_error>"

    # 2. Base64-encode so quotes/newlines in the code can't break the shell
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    command = f"python /opt/assignment/sandbox_python.py {port} {encoded}"

    # 3. Run it in the sandbox (never in this process)
    try:
        result = env.execute(command)
    except Exception as exc:            # e.g. the sandbox is gone
        return f"<chess_error>Sandbox failed: {type(exc).__name__}: {exc}</chess_error>"

    # 4. Non-zero exit = the runner itself failed, not the model's code
    if result.get("returncode") != 0:
        detail = (
            result.get("exception_info")
            or result.get("stderr")
            or result.get("output")
            or f"exit code {result.get('returncode')}"
        )
        return f"<chess_error>Sandbox runner failed: {detail}</chess_error>"

    # 5. Success: the runner printed one JSON object {stdout, stderr, error}
    stdout = result.get("stdout")
    if stdout is None:
        stdout = result.get("output", "")
    return stdout.strip()

def _invoke_skill(skills: dict[str, dict[str, str]], arguments: str) -> str:
    """Existing tool: load one skill's instructions into the conversation."""
    # TODO(3.5): parse the arguments and return the named skill's content.
    # Return <chess_error>{message}</chess_error> if there are issues like type
    # mismatches or parsing failures.
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError) as exc:
        return f"<chess_error>Arguments are not valid JSON: {exc}</chess_error>"
    if not isinstance(args, dict):
        return '<chess_error>Arguments must be a JSON object like {"name": "select-move"}.</chess_error>'
    name = args.get("name")
    if not isinstance(name, str):
        return "<chess_error>`name` must be a string.</chess_error>"
    if name not in skills:
        available = ", ".join(sorted(skills)) or "(none)"
        return f"<chess_error>Unknown skill {name!r}. Available skills: {available}.</chess_error>"
    return skills[name]["content"]

def _game_state(client: httpx.Client, reset: bool = False) -> dict:
    """Read the live game, or start a new one and read the opening position."""

    method, endpoint = ("POST", "/api/reset") if reset else ("GET", "/api/state")
    return _request_state(client, method, endpoint)
