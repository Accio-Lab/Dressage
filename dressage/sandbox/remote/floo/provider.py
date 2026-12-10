"""Floo implementation of the Dressage sandbox provider interface.

Modeled on the E2B provider in ``dressage/sandbox/remote/e2b``: same
``SandboxProvider`` methods, same ``sandbox_factory`` injection point for
tests, and the same provider-prefixed environment-variable pattern
(``DRESSAGE_FLOO_*`` next to ``DRESSAGE_E2B_*``).

The backing SDK is ``floo-sandbox`` on PyPI (verified against 0.2.0). Its API
mirrors Modal's Python SDK: ``App.lookup`` + ``Sandbox.create``,
``Sandbox.exec``, ``Sandbox.filesystem`` and ``Sandbox.tunnels`` for public
URLs. The SDK is synchronous, so SDK calls run through the same
``_maybe_await`` helper the E2B provider uses for its async SDK; the calls
themselves are short request/response operations.

Two Floo-specific differences from E2B:

- No pre-built template is required. ``sandbox_image`` /
  ``DRESSAGE_SANDBOX_DEFAULT_IMAGE`` names a container registry image
  (``Image.from_registry``); when it is unset the provider uses the SDK's
  default Debian image (``Image.debian_slim``).
- Public URLs only exist for ports declared at create time, so the ports of
  ``spec.services`` are passed as ``encrypted_ports`` to ``Sandbox.create``
  and later resolved through ``Sandbox.tunnels``.

The SDK reads its API key from ``FLOO_API_KEY``. This provider accepts the
key as ``DRESSAGE_FLOO_API_KEY`` or ``FLOO_KEY`` (the generic Floo key
variable) and bridges it to ``FLOO_API_KEY`` for the SDK call.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from typing import Any, Callable

from dressage.sandbox.types import (
    CommandResult,
    SandboxEndpoint,
    SandboxLease,
    SandboxSpec,
)

_SANDBOX_CMD_STDIO_METADATA_LIMIT = 4096

logger = logging.getLogger(__name__)


class FlooSandboxProvider:
    """Remote sandbox provider backed by Floo Sandboxes.

    Like the E2B provider, this provider does not install blackbox runtime
    dependencies at create time. When blackbox mode is used, the image named
    by ``sandbox_image`` or ``DRESSAGE_SANDBOX_DEFAULT_IMAGE`` must already
    contain the blackbox server, or ``sandbox_cmd`` must start it.
    """

    name = "floo"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        app_name: str | None = None,
        timeout_sec: float | None = None,
        sandbox_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("DRESSAGE_FLOO_API_KEY")
            or os.environ.get("FLOO_KEY")
            or os.environ.get("FLOO_API_KEY")
        )
        self.app_name = (
            app_name or os.environ.get("DRESSAGE_FLOO_APP_NAME") or "dressage"
        )
        self.timeout_sec = _env_float("DRESSAGE_FLOO_TIMEOUT_SEC", timeout_sec or 3600.0)
        self._sandbox_factory = sandbox_factory
        self._sandboxes: dict[str, Any] = {}

    async def create(self, spec: SandboxSpec) -> SandboxLease:
        factory = self._sandbox_factory or _load_sandbox_create()
        extra_params = _sandbox_extra_params(spec.env_args)
        image = _image_for_spec(spec)
        sandbox_cmds = _normalize_sandbox_cmds(spec.env_args.get("sandbox_cmd"))
        has_blackbox_service = any(service.name == "blackbox" for service in spec.services)
        envs = (
            {
                # Match the local bwrap runner for direct Floo commands too.
                "HOME": "/home/blackbox",
                "XDG_CONFIG_HOME": "/home/blackbox/.config",
                "XDG_CACHE_HOME": "/home/blackbox/.cache",
                "TMPDIR": "/tmp",
                "BBS_HOST": "0.0.0.0",
                "BBS_PORT": "31000",
                "BBS_RUNTIME_ROOT": "/workspace_sandbox/blackbox_server_runtime",
                "DRESSAGE_BLACKBOX_RUNTIME_ROOT": "/workspace_sandbox/blackbox_server_runtime",
                "DRESSAGE_BLACKBOX_SLOT_ID": "floo",
                "DRESSAGE_BLACKBOX_SLOT_DIR": "/workspace_sandbox",
                "DRESSAGE_BLACKBOX_SLOT_GENERATION": "0",
                "DRESSAGE_BLACKBOX_SLOT_PORT": "31000",
                "DRESSAGE_BLACKBOX_SUPERVISOR_RUN_ID": "floo-provider",
                "OPENCLAW_BIN": "/usr/local/bin/openclaw",
                "CUDA_VISIBLE_DEVICES": "",
                "NVIDIA_VISIBLE_DEVICES": "void",
            }
            if has_blackbox_service
            else {}
        )
        envs.update(spec.env)
        envs.update(_dict_extra_param(extra_params, "floo_envs"))
        timeout = int(spec.timeout_sec or self.timeout_sec)
        encrypted_ports = [service.port for service in spec.services]
        create_task = asyncio.create_task(
            _maybe_await(
                _call_create(
                    factory,
                    app_name=self.app_name,
                    image=image,
                    timeout=timeout,
                    envs=envs,
                    encrypted_ports=encrypted_ports,
                    api_key=self.api_key,
                )
            ),
            name=f"floo-create:{spec.trajectory_id}",
        )
        try:
            sandbox = await asyncio.shield(create_task)
        except asyncio.CancelledError:
            # Match the provider-owned cleanup contract used by the E2B
            # provider: the Floo request may still finish after its caller is
            # cancelled, so wait for the SDK object and terminate it before
            # propagating cancellation.
            try:
                sandbox = await _await_task_ignoring_external_cancellation(create_task)
            except BaseException:
                pass
            else:
                kill_task = asyncio.create_task(
                    _best_effort_terminate(sandbox),
                    name=f"floo-cancel-terminate:{spec.trajectory_id}",
                )
                await _await_task_ignoring_external_cancellation(kill_task)
            raise
        sandbox_id = _sandbox_id(sandbox)
        lease = SandboxLease(
            trajectory_id=spec.trajectory_id,
            provider=self.name,
            sandbox_id=sandbox_id,
            capabilities=(
                {"command", "file", "public_url"}
                if spec.services
                else {"command", "file"}
            ),
            metadata={
                "app_name": self.app_name,
                "image": image,
                "timeout_sec": timeout,
            },
            raw=sandbox,
        )
        try:
            if sandbox_cmds:
                sandbox_cmd_results = await self._run_sandbox_cmds(
                    lease,
                    sandbox_cmds,
                    timeout=timeout,
                )
                lease.metadata["sandbox_cmd_results"] = sandbox_cmd_results
                lease.metadata["sandbox_cmd_result"] = sandbox_cmd_results[-1]
            for service in spec.services:
                try:
                    lease.endpoints[service.name] = await self.get_public_url(
                        lease,
                        port=service.port,
                        service_name=service.name,
                    )
                except Exception:
                    # Keep create usable for pure whitebox images even when no
                    # port exposure is available in a mock or older SDK.
                    if service.name == "blackbox":
                        raise
        except BaseException:
            await _best_effort_terminate(sandbox)
            raise
        self._sandboxes[spec.trajectory_id] = sandbox
        return lease

    async def terminate(self, lease: SandboxLease | str) -> dict[str, Any]:
        trajectory_id = lease if isinstance(lease, str) else lease.trajectory_id
        # Pop ownership before awaiting terminate so concurrent/repeated
        # terminate calls cannot invoke sandbox teardown more than once.
        sandbox = self._sandboxes.pop(trajectory_id, None)
        if sandbox is None:
            return {"terminated": False, "trajectory_id": trajectory_id, "missing": True}
        terminate = getattr(sandbox, "terminate", None)
        if terminate is None:
            return {"terminated": False, "trajectory_id": trajectory_id, "missing_terminate": True}
        await _maybe_await(terminate())
        return {"terminated": True, "trajectory_id": trajectory_id}

    async def get_public_url(
        self,
        lease: SandboxLease,
        *,
        port: int,
        service_name: str | None = None,
    ) -> SandboxEndpoint:
        del service_name
        sandbox = _require_sandbox(lease)
        tunnels = getattr(sandbox, "tunnels", None)
        if tunnels is None:
            raise RuntimeError("Floo sandbox object does not expose tunnels")
        found = await _maybe_await(tunnels())
        tunnel = found.get(port) if isinstance(found, dict) else None
        if tunnel is None:
            raise RuntimeError(
                f"Floo sandbox has no tunnel for port {port}; ports must be "
                "declared as services at create time"
            )
        url = getattr(tunnel, "url", None)
        if not url:
            host = getattr(tunnel, "host", None)
            if not host:
                raise RuntimeError("Floo tunnel object does not expose url/host")
            url = f"https://{host}"
        return SandboxEndpoint(url=str(url).rstrip("/"), headers={})

    async def run_command(
        self,
        lease: SandboxLease,
        command: str | list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
        stdin: str | bytes | None = None,
    ) -> CommandResult:
        sandbox = _require_sandbox(lease)
        if stdin not in (None, b"", ""):
            raise NotImplementedError("FlooSandboxProvider.run_command does not support stdin yet")
        exec_fn = getattr(sandbox, "exec", None)
        if exec_fn is None:
            raise RuntimeError("Floo sandbox object does not expose exec")
        args = ["sh", "-c", command] if isinstance(command, str) else [str(p) for p in command]
        kwargs: dict[str, Any] = {}
        if cwd is not None:
            kwargs["workdir"] = cwd
        if env:
            kwargs["env"] = env
        if timeout is not None:
            kwargs["timeout"] = int(timeout)
        process = await _maybe_await(exec_fn(*args, **kwargs))
        stdout = await _maybe_await(process.stdout.read())
        stderr = await _maybe_await(process.stderr.read())
        returncode = await _maybe_await(process.wait())
        return CommandResult(
            cmd=command,
            stdout="" if stdout is None else str(stdout),
            stderr="" if stderr is None else str(stderr),
            returncode=None if returncode is None else int(returncode),
            timed_out=False,
            metadata={"raw_type": type(process).__name__},
        )

    async def read_file(
        self,
        lease: SandboxLease,
        path: str,
        *,
        encoding: str | None = "utf-8",
        max_bytes: int | None = None,
    ) -> str | bytes:
        sandbox = _require_sandbox(lease)
        filesystem = getattr(sandbox, "filesystem", None)
        if filesystem is None:
            raise RuntimeError("Floo sandbox object does not expose filesystem")
        if encoding is None:
            data = await _maybe_await(filesystem.read_bytes(path))
            raw = bytes(data)
            return raw if max_bytes is None else raw[:max_bytes]
        text = await _maybe_await(filesystem.read_text(path))
        if not isinstance(text, str):
            text = bytes(text).decode(encoding)
        return text if max_bytes is None else text[:max_bytes]

    async def write_file(
        self,
        lease: SandboxLease,
        path: str,
        content: str | bytes,
        *,
        encoding: str | None = "utf-8",
        append: bool = False,
    ) -> dict[str, Any]:
        sandbox = _require_sandbox(lease)
        filesystem = getattr(sandbox, "filesystem", None)
        if filesystem is None:
            raise RuntimeError("Floo sandbox object does not expose filesystem")
        payload: str | bytes = content
        if append:
            try:
                existing = await self.read_file(
                    lease,
                    path,
                    encoding=None if isinstance(content, bytes) else encoding,
                )
            except Exception:
                existing = b"" if isinstance(content, bytes) else ""
            payload = existing + content  # type: ignore[operator]
        if isinstance(payload, bytes):
            result = await _maybe_await(filesystem.write_bytes(payload, path))
        else:
            result = await _maybe_await(filesystem.write_text(payload, path))
        return {"path": path, "written": True, "raw": result}

    async def write_files(
        self,
        lease: SandboxLease,
        *,
        files: list[dict[str, Any]],
        dist_path: str = "/data",
    ) -> dict[str, Any]:
        """Write multiple files into the sandbox from local paths."""
        sandbox = _require_sandbox(lease)
        filesystem = getattr(sandbox, "filesystem", None)
        write_bytes = getattr(filesystem, "write_bytes", None) if filesystem is not None else None
        if write_bytes is None:
            raise RuntimeError("Floo sandbox object does not expose filesystem.write_bytes")
        prepared: list[dict[str, Any]] = []
        for entry in files:
            rel_path = entry["path"]
            full_path = (
                rel_path if rel_path.startswith("/") else f"{dist_path}/{rel_path}"
            )
            with open(entry["local_path"], "rb") as fh:
                prepared.append({"path": full_path, "data": fh.read()})
        for item in prepared:
            await _maybe_await(write_bytes(item["data"], item["path"]))
        return {"files_written": len(prepared), "dist_path": dist_path, "raw": None}

    async def _run_sandbox_cmds(
        self,
        lease: SandboxLease,
        commands: tuple[str, ...],
        *,
        timeout: float,
    ) -> list[dict[str, Any]]:
        results = []
        for command in commands:
            result = await self.run_command(lease, command, timeout=timeout)
            summary = _sandbox_cmd_result_summary(result)
            results.append(summary)
            if result.returncode != 0 or result.timed_out:
                raise RuntimeError(
                    "sandbox_cmd failed: "
                    f"cmd={command!r} returncode={result.returncode} "
                    f"timed_out={result.timed_out}"
                )
        return results


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _sandbox_extra_params(env_args: dict[str, Any]) -> dict[str, Any]:
    extra_params = env_args.get("sandbox_extra_params")
    if extra_params is None:
        return {}
    if not isinstance(extra_params, dict):
        raise ValueError("sandbox_extra_params must be a dict for FlooSandboxProvider")
    allowed = {"floo_envs"}
    unknown = sorted(str(key) for key in extra_params if key not in allowed)
    if unknown:
        keys = ", ".join(unknown)
        raise ValueError(f"unsupported floo sandbox_extra_params key(s): {keys}")
    return dict(extra_params)


def _dict_extra_param(extra_params: dict[str, Any], key: str) -> dict[str, Any]:
    value = extra_params.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"sandbox_extra_params.{key} must be a dict")
    return dict(value)


def _normalize_sandbox_cmds(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        command = value.strip()
        return (command,) if command else ()
    if isinstance(value, list):
        commands: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("sandbox_cmd must be a string or list of strings")
            command = item.strip()
            if command:
                commands.append(command)
        return tuple(commands)
    raise ValueError("sandbox_cmd must be a string or list of strings")


def _image_for_spec(spec: SandboxSpec) -> str | None:
    image = spec.env_args.get("sandbox_image") or os.environ.get(
        "DRESSAGE_SANDBOX_DEFAULT_IMAGE"
    )
    if image is not None and str(image).strip():
        return str(image).strip()
    return None


def _load_sandbox_create() -> Callable[..., Any]:
    try:
        import floo_sandbox  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "FlooSandboxProvider requires the floo-sandbox Python SDK; "
            "install it with `pip install floo-sandbox` and set "
            "DRESSAGE_FLOO_API_KEY or FLOO_KEY"
        ) from exc

    def _create(
        *,
        app_name: str,
        image: str | None = None,
        timeout: int = 3600,
        envs: dict[str, str] | None = None,
        encrypted_ports: list[int] | None = None,
        api_key: str | None = None,
    ) -> Any:
        # The SDK reads FLOO_API_KEY itself; bridge the provider's key in.
        if api_key and not os.environ.get("FLOO_API_KEY"):
            os.environ["FLOO_API_KEY"] = api_key
        app = floo_sandbox.App.lookup(app_name, create_if_missing=True)
        sdk_image = (
            floo_sandbox.Image.from_registry(image)
            if image
            else floo_sandbox.Image.debian_slim()
        )
        return floo_sandbox.Sandbox.create(
            app=app,
            image=sdk_image,
            env=envs or None,
            timeout=timeout,
            encrypted_ports=encrypted_ports or [],
        )

    return _create


def _call_create(factory: Callable[..., Any], **kwargs: Any) -> Any:
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    return factory(**filtered)


def _sandbox_id(sandbox: Any) -> str | None:
    for attr in ("object_id", "sandbox_id", "sandboxId", "id"):
        value = getattr(sandbox, attr, None)
        if value:
            return str(value)
    return None


def _require_sandbox(lease: SandboxLease) -> Any:
    if lease.raw is None:
        raise ValueError(f"sandbox lease {lease.trajectory_id!r} has no live SDK object")
    return lease.raw


async def _best_effort_terminate(sandbox: Any) -> None:
    terminate = getattr(sandbox, "terminate", None)
    if terminate is None:
        return
    try:
        await _maybe_await(terminate())
    except Exception as exc:
        logger.warning(
            "failed to terminate Floo sandbox sandbox_id=%s: %s",
            _sandbox_id(sandbox),
            exc,
        )


async def _await_task_ignoring_external_cancellation(
    task: asyncio.Task[Any],
) -> Any:
    """Wait for an owned task even if the current task is cancelled again."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise


def _sandbox_cmd_result_summary(result: CommandResult) -> dict[str, Any]:
    stdout, stdout_truncated = _truncated_metadata_text(result.stdout)
    stderr, stderr_truncated = _truncated_metadata_text(result.stderr)
    return {
        "cmd": result.cmd,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
        "returncode": result.returncode,
        "timed_out": result.timed_out,
    }


def _truncated_metadata_text(value: Any) -> tuple[str, bool]:
    text = "" if value is None else str(value)
    if len(text) <= _SANDBOX_CMD_STDIO_METADATA_LIMIT:
        return text, False
    return text[:_SANDBOX_CMD_STDIO_METADATA_LIMIT], True
