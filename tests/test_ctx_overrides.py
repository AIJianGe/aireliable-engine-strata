"""LLM 引擎上下文（ctx）覆盖契约测试（任务 103 / project-rules §二.0.2）。

覆盖：
    - AIRELIABLE_VARIANT_CTX_OVERRIDES 解析（通用变量优先 / 回退旧变量 / 非法输入忽略）
    - resolve_variant_ctx 优先级：范围内 override > 默认值；越界/非法回退默认并告警
    - 实际配置写入：resolved ctx 落到 Config json 的 --max-context
    - 冷切换失败回滚保留有效 override
    - load 使用解析后的 ctx 并上报实际 ctx
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from engines.strata_llm_7c4f2b91.config import EngineConfig
from engines.strata_llm_7c4f2b91.schemas import get_mode
from engines.strata_llm_7c4f2b91.strata_process import StrataProcessManager


def _cfg(tmp_path, **kwargs) -> EngineConfig:
    return EngineConfig(
        project_root=tmp_path,
        models_root=tmp_path / "models",
        output_root=tmp_path / "output",
        bins_dir=tmp_path / "bins",
        strata_data_dir=tmp_path / "data",
        strata_src_dir=tmp_path / "strata-src",
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _clear_ctx_env(monkeypatch):
    """避免宿主环境污染单测：每个用例默认无 ctx 覆盖环境变量。"""
    monkeypatch.delenv("AIRELIABLE_VARIANT_CTX_OVERRIDES", raising=False)
    monkeypatch.delenv("LLAMA_VARIANT_CTX_OVERRIDES", raising=False)


# ===== 环境变量解析 =====

def test_parse_overrides_from_generic_env(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "AIRELIABLE_VARIANT_CTX_OVERRIDES",
        json.dumps({"strata/balanced": 65536, "strata/long": 524288}),
    )
    cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {
        "strata/balanced": 65536,
        "strata/long": 524288,
    }
    assert cfg.to_dict()["variant_ctx_overrides"] == {
        "strata/balanced": 65536,
        "strata/long": 524288,
    }


def test_parse_overrides_falls_back_to_legacy_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_VARIANT_CTX_OVERRIDES", json.dumps({"strata/compact": 49152}))
    cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {"strata/compact": 49152}


def test_generic_env_takes_precedence_over_legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRELIABLE_VARIANT_CTX_OVERRIDES", json.dumps({"strata/balanced": 65536}))
    monkeypatch.setenv("LLAMA_VARIANT_CTX_OVERRIDES", json.dumps({"strata/balanced": 49152}))
    cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {"strata/balanced": 65536}


def test_invalid_json_is_ignored_with_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("AIRELIABLE_VARIANT_CTX_OVERRIDES", "{not-json")
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {}
    assert "JSON 解析失败" in caplog.text


def test_non_dict_json_is_ignored_with_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("AIRELIABLE_VARIANT_CTX_OVERRIDES", "[1, 2, 3]")
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {}
    assert "不是 JSON 对象" in caplog.text


def test_invalid_items_are_ignored(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(
        "AIRELIABLE_VARIANT_CTX_OVERRIDES",
        json.dumps({
            "strata/balanced": 65536,
            "bad_str": "65536",
            "bad_bool": True,
            "bad_zero": 0,
            "bad_neg": -5,
        }),
    )
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(tmp_path)
    assert cfg.variant_ctx_overrides == {"strata/balanced": 65536}
    assert "非正整数" in caplog.text


# ===== 解析优先级与范围校验 =====

def test_resolve_variant_ctx_default_when_no_override(tmp_path):
    cfg = _cfg(tmp_path)
    for name in ("strata/fast", "strata/balanced", "strata/compact", "strata/long"):
        mode_def = get_mode(name)
        assert cfg.resolve_variant_ctx(name, mode_def) == mode_def["ctx"]


def test_resolve_variant_ctx_uses_in_range_override(tmp_path):
    cfg = _cfg(tmp_path)
    mode_def = get_mode("strata/balanced")  # 32768..131072, default 131072
    for val in (32768, 65536, 131072):
        cfg.variant_ctx_overrides = {"strata/balanced": val}
        assert cfg.resolve_variant_ctx("strata/balanced", mode_def) == val


def test_resolve_variant_ctx_out_of_range_falls_back_with_warning(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    mode_def = get_mode("strata/balanced")
    for bad in (32767, 131073, 0, -1, True, "65536"):
        cfg.variant_ctx_overrides = {"strata/balanced": bad}
        with caplog.at_level(logging.WARNING):
            assert cfg.resolve_variant_ctx("strata/balanced", mode_def) == 131072
        assert "回退默认" in caplog.text
        caplog.clear()


def test_resolve_variant_ctx_unknown_variant_uses_default(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.variant_ctx_overrides = {"strata/other": 65536}
    mode_def = get_mode("strata/balanced")
    assert cfg.resolve_variant_ctx("strata/balanced", mode_def) == 131072


# ===== 实际写入 --max-context =====

def test_resolved_override_writes_max_context(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.variant_ctx_overrides = {"strata/balanced": 65536}
    mode_def = get_mode("strata/balanced")
    ctx = cfg.resolve_variant_ctx("strata/balanced", mode_def)
    assert ctx == 65536

    pm = StrataProcessManager(cfg)
    cfg_json = tmp_path / "strata-qwen4-35b-a3b-compact.json"
    cfg_json.write_text(
        json.dumps({
            "port": 9999,
            "args": [
                "--max-context", "131072", "--spec", "2", "--vision",
            ],
            "vision": {"exe": "component:strata-q4-lite/strata-vision"},
            "qwen4_mtp": "mtp/rt",
            "qwen4_mtp_mode": "on",
        }),
        encoding="utf-8",
    )
    pm._patch_model_config(cfg_json, ctx=ctx, port=8123, spec=2, vision=True)
    data = json.loads(cfg_json.read_text(encoding="utf-8"))
    args = data["args"]
    assert args[args.index("--max-context") + 1] == "65536"


# ===== 冷切换 / 失败回滚保留 override =====

def test_rollback_mode_preserves_override(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.variant_ctx_overrides = {"strata/balanced": 65536}
    pm = StrataProcessManager(cfg)
    calls = []

    async def fake_start(mode_name, ctx, spec, vision, device):
        calls.append({"mode_name": mode_name, "ctx": ctx, "spec": spec, "vision": vision})

    monkeypatch.setattr(pm, "start", fake_start)
    asyncio.run(pm._rollback_mode("strata/balanced", "gpu"))
    assert calls == [{"mode_name": "strata/balanced", "ctx": 65536, "spec": cfg.spec, "vision": True}]


def test_switch_mode_failure_rollback_keeps_override(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.variant_ctx_overrides = {"strata/balanced": 49152}
    pm = StrataProcessManager(cfg)
    calls = []

    async def fake_start(mode_name, ctx, spec, vision, device):
        calls.append((mode_name, ctx))
        if mode_name == "strata/long":
            raise RuntimeError("boom")

    monkeypatch.setattr(pm, "start", fake_start)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(pm.switch_mode(
            old_mode="strata/balanced",
            new_mode="strata/long",
            ctx=262144,
            spec=0,
            vision=False,
            device="gpu",
        ))
    # 失败后回滚到旧模式 balanced，必须保留 49152 override（不得回滚成裸默认 131072）
    assert calls == [("strata/long", 262144), ("strata/balanced", 49152)]


# ===== engine._load_impl 接入统一解析与上报 =====

def test_load_impl_uses_override_and_reports_ctx(tmp_path, monkeypatch):
    from engines.strata_llm_7c4f2b91.engine import StrataEngine

    cfg = _cfg(tmp_path)
    cfg.variant_ctx_overrides = {"strata/balanced": 65536}
    engine = StrataEngine(cfg)

    monkeypatch.setattr(engine, "_check_bins_integrity", lambda: None)
    monkeypatch.setattr(engine, "_check_models_dir_integrity", lambda variant: None)
    recorded = {}

    async def fake_start(mode_name, ctx, spec, vision, device):
        recorded["start"] = {"mode_name": mode_name, "ctx": ctx, "spec": spec, "vision": vision}

    async def fake_report(variant, ctx):
        recorded["report"] = (variant, ctx)

    monkeypatch.setattr(engine.process, "start", fake_start)
    monkeypatch.setattr(engine, "_report_ctx_status", fake_report)

    resp = asyncio.run(engine._load_impl("strata/balanced"))
    assert resp.variant == "strata/balanced"
    assert recorded["start"]["ctx"] == 65536
    assert recorded["start"]["spec"] == cfg.spec
    assert recorded["start"]["vision"] is True
    assert recorded["report"] == ("strata/balanced", 65536)
