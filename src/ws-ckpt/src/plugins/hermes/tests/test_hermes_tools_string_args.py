import json
import pytest
import hermes.tools as tools
from hermes.tools import (
    handle_ws_ckpt_checkpoint,
    handle_ws_ckpt_config,
    handle_ws_ckpt_delete,
    handle_ws_ckpt_diff,
    handle_ws_ckpt_rollback,
)

BAD_VALUES = (123, False, 0, None)


def _forbid_side_effects(monkeypatch):
    def _fail(name):
        def _inner(*_args, **_kwargs):
            raise AssertionError(f"unexpected side effect: {name}")
        return _inner
    for attr in ("_resolve_workspace", "_require_workspace", "_resolve_and_check_workspace_cwd", "_run_ws_ckpt_cmd"):
        monkeypatch.setattr(tools, attr, _fail(attr))


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize("handler,field,base_args", [
    (handle_ws_ckpt_config, "key", {"action": "update"}),
    (handle_ws_ckpt_checkpoint, "message", {"id": "s1"}),
    (handle_ws_ckpt_rollback, "target", {}),
    (handle_ws_ckpt_diff, "from", {}),
    (handle_ws_ckpt_diff, "to", {"from": "s1"}),
    (handle_ws_ckpt_delete, "snapshot", {}),
])
def test_non_string_args_rejected_without_side_effects(monkeypatch, handler, field, base_args, bad):
    _forbid_side_effects(monkeypatch)
    payload = json.loads(handler({**base_args, field: bad}))
    assert payload["success"] is False
    assert payload["error"] == f"'{field}' must be a string"


def test_valid_strings_trimmed_and_optional_omitted(monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "_resolve_workspace", lambda _a: ("/ws", None))
    monkeypatch.setattr(tools, "_require_workspace", lambda: ("/ws", None))
    monkeypatch.setattr(tools, "_resolve_and_check_workspace_cwd", lambda ws: (ws, None))
    monkeypatch.setattr(tools, "_run_ws_ckpt_cmd", lambda cmd: (calls.append(cmd), (True, "ok"))[1])

    assert json.loads(handle_ws_ckpt_checkpoint({"id": "s1"}))["success"] is True
    assert "manual checkpoint" in calls[-1]
    assert json.loads(handle_ws_ckpt_checkpoint({"id": "s1", "message": "  hi  "}))["success"] is True
    assert "hi" in calls[-1]
    assert json.loads(handle_ws_ckpt_diff({"from": "  a  "}))["success"] is True
    assert "--to" not in calls[-1] and "a" in calls[-1]
    assert json.loads(handle_ws_ckpt_diff({"from": "a", "to": "  b  "}))["success"] is True
    assert "--to" in calls[-1] and "b" in calls[-1]
    assert json.loads(handle_ws_ckpt_delete({"snapshot": "  s1  "}))["success"] is True
    assert "s1" in calls[-1]
    assert json.loads(handle_ws_ckpt_rollback({"num_ancestors": 1, "preview": True}))["success"] is True
