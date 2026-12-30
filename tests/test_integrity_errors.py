"""``_check_*_integrity`` 只校验不下载 + 抛错文案测试（阶段 4 / 阶段 7 / 任务 101）。

覆盖：
    - bins 缺失 → RuntimeError，信息含本地路径 + 官方 Release URL
    - Qwen4 模型文件缺失 → RuntimeError，信息含**缺失清单 + 本地路径 + HF 仓库 + 下载指引**
    - 4 个模式共用同一套 Qwen4 文件（Compact + PLE Q4 + MTP + Vision + tokenizer）
    - 全程**不触发任何网络下载**（load 只校验）
"""

from __future__ import annotations

import pytest

from engines.strata_llm_7c4f2b91.config import EngineConfig
from engines.strata_llm_7c4f2b91.engine import StrataEngine


@pytest.fixture
def cfg(tmp_path):
    # 预建模型目录（使校验走到「文件不完整」分支，而非「目录不存在」）
    base = tmp_path / "models" / "llm" / "checkpoints" / "strata"
    base.mkdir(parents=True, exist_ok=True)
    return EngineConfig(
        project_root=tmp_path,
        models_root=tmp_path / "models",
        output_root=tmp_path / "output",
        bins_dir=tmp_path / "bins",
        strata_data_dir=tmp_path / "data",
    )


@pytest.fixture
def engine(cfg):
    eng = StrataEngine(cfg)
    assert eng.config.model_dir.exists()
    return eng


def test_bins_missing_raises_with_path_and_release_url(engine):
    with pytest.raises(RuntimeError) as ei:
        engine._check_bins_integrity()
    msg = str(ei.value)
    assert "可执行文件缺失" in msg
    assert str(engine.config.bins_dir) in msg
    assert "v0.2.46" in msg                     # 官方 Release 版本
    assert "github.com/Niko1221/Strata" in msg


def test_models_missing_raises_with_manifest_and_repo(engine):
    with pytest.raises(RuntimeError) as ei:
        engine._check_models_dir_integrity("strata/balanced")
    msg = str(ei.value)
    assert "模型文件不完整" in msg
    assert str(engine.config.model_dir) in msg
    assert "strata-engine/Qwen4-35B-A3B-Strata" in msg
    assert "下载缺失文件" in msg
    # 缺失清单：主权重 + PLE Q4 + MTP + Vision + tokenizer 4 文件
    for fname in (
        "Qwen4-35B-A3B-Compact.strata",
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        "Qwen4-35B-A3B-MTP.strata",
        "Qwen4-35B-A3B-Vision.strata",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        assert fname in msg, f"缺失清单缺少 {fname}"
    # 8 个文件全部缺失（目录预建但为空）
    assert "缺失 8 个文件" in msg


def test_all_four_variants_require_same_qwen4_files(engine):
    """4 个模式共用同一套 Qwen4 模型文件（含 tokenizer 子目录）。"""
    for variant in ("strata/fast", "strata/balanced", "strata/compact", "strata/long"):
        with pytest.raises(RuntimeError) as ei:
            engine._check_models_dir_integrity(variant)
        assert "缺失 8 个文件" in str(ei.value)


def test_bins_present_passes_without_network(tmp_path):
    """bins 存在时校验通过（不发起任何网络请求）。"""
    bins = tmp_path / "bins"
    bins.mkdir()
    exe = bins / ("strata.exe" if __import__("sys").platform == "win32" else "strata")
    exe.write_bytes(b"stub")

    cfg = EngineConfig(
        project_root=tmp_path,
        models_root=tmp_path / "models",
        output_root=tmp_path / "output",
        bins_dir=bins,
        strata_data_dir=tmp_path / "data",
    )
    eng = StrataEngine(cfg)
    eng._check_bins_integrity()  # 不抛异常即通过


async def test_load_does_not_download(engine):
    """``load``（_load_impl）在缺文件时必须抛错、**不得下载**（红线 2）。"""
    with pytest.raises(RuntimeError) as ei:
        await engine._load_impl("strata/balanced")
    assert "可执行文件缺失" in str(ei.value) or "模型文件不完整" in str(ei.value)
    # 下载目录不应被创建出权重文件
    assert not any(engine.config.model_dir.glob("*.gguf"))
