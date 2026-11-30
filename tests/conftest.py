"""Shared pytest fixtures anchored to the canonical living mini-datasets (`demo.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import fiftyone as fo
import pytest

from multi_annotator_toolkit.backup import export_project_coco, import_project_coco
from multi_annotator_toolkit.demo import (
    build_mini_dataset,
    build_mini_session_dataset,
)

PLUGINS_DIR = Path(__file__).resolve().parents[1] / "plugins"


@pytest.fixture()
def mini_dataset(tmp_path):
    """Canonical 10-image dataset (`train/` + `test/`) covering all v0.6.2 features:
    bbox/segm, 3 humans + model_yolo + pending dave, unregistered rtdetr_preds/sam_preds,
    per-entity quality screening (agree/disagree/single/unscreened), sessions, jobs, and reviews.
    """
    name = f"mat_mini_{uuid.uuid4().hex[:8]}"
    ds = build_mini_dataset(name, tmp_path / "mini_imgs", persistent=False, reset=True)
    try:
        yield ds
    finally:
        if fo.dataset_exists(name):
            fo.delete_dataset(name)


@pytest.fixture()
def mini_session_dataset(tmp_path):
    """Canonical 3-image multi-session dataset with alvin, simon, theodore across sessions 1 & 2."""
    name = f"mat_mini_sess_{uuid.uuid4().hex[:8]}"
    ds = build_mini_session_dataset(
        name, tmp_path / "mini_sess_imgs", persistent=False, reset=True
    )
    try:
        yield ds
    finally:
        if fo.dataset_exists(name):
            fo.delete_dataset(name)


@pytest.fixture()
def mini_export(mini_dataset, tmp_path):
    """Canonical `mat-export` backup JSON + images_dir derived directly from `mini_dataset`."""
    out_json = export_project_coco(
        mini_dataset, tmp_path / "mini_backup.json", verified_only=False
    )
    return {
        "dataset": mini_dataset,
        "json_path": out_json,
        "images_dir": tmp_path / "mini_imgs",
    }


@pytest.fixture()
def mini_fork_pair(mini_export, tmp_path):
    """Two datasets (`ds_a`, `ds_b`) cloned from the same `mini_dataset` ancestor for merge/conflict tests."""
    ds_a = mini_export["dataset"]
    name_b = f"mat_fork_b_{uuid.uuid4().hex[:8]}"
    import_project_coco(
        name_b,
        mini_export["json_path"],
        mini_export["images_dir"],
        persistent=False,
    )
    ds_b = fo.load_dataset(name_b)
    try:
        yield {
            "ds_a": ds_a,
            "ds_b": ds_b,
            "images_dir": mini_export["images_dir"],
            "ancestor_json": mini_export["json_path"],
        }
    finally:
        if fo.dataset_exists(name_b):
            fo.delete_dataset(name_b)


@pytest.fixture()
def run_cli(monkeypatch, capsys):
    """Invoke a CLI `*_main()` entrypoint with patched `sys.argv` and return captured stdout."""
    def _run(fn, argv: list[str]) -> str:
        monkeypatch.setattr(sys, "argv", argv)
        fn()
        return capsys.readouterr().out

    return _run


@pytest.fixture(scope="session")
def mat_plugin():
    """Loaded FiftyOne plugin module (`plugins/multi_annotator_toolkit/__init__.py`)."""
    plugin_path = PLUGINS_DIR / "multi_annotator_toolkit" / "__init__.py"
    spec = importlib.util.spec_from_file_location("mat_plugin_suite", plugin_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def make_operator_ctx():
    """Factory for lightweight fake FiftyOne ExecutionContext objects."""

    class _FakeState:
        def __getattr__(self, name):
            return None

    class _FakePanel:
        def __init__(self):
            self.state = _FakeState()
            self.set_state_calls = []

        def set_state(self, key, val):
            self.set_state_calls.append((key, val))

    class _FakeOps:
        def __init__(self):
            self.calls = []

        def _rec(self, op_name, **kw):
            self.calls.append((op_name, kw))
            return (op_name, kw)

        def set_progress(self, progress=None, label=None):
            return self._rec("set_progress", progress=progress, label=label)

        def reload_dataset(self):
            return self._rec("reload_dataset")

        def notify(self, msg, variant=None):
            return self._rec("notify", msg=msg, variant=variant)

        def split_panel(self, name, layout=None):
            return self._rec("split_panel", name=name, layout=layout)

        def open_panel(self, name, is_active=True, layout=None, state=None, **kw):
            return self._rec("open_panel", name=name, is_active=is_active, layout=layout, state=state, **kw)

        def set_view(self, view=None):
            return self._rec("set_view", view=view)

        def clear_view(self):
            return self._rec("clear_view")

    def _factory(dataset, params=None, panel=None):
        return SimpleNamespace(
            dataset=dataset,
            view=dataset.view(),
            params=params or {},
            ops=_FakeOps(),
            panel=panel or _FakePanel(),
        )

    return _factory
