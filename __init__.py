"""Strata LLM 推理引擎包。

基于 Strata（Niko1221/Strata，MIT）运行时，为 AIReliable 平台提供
``chat`` 能力，实现平台 8 端点契约 + 4 个命名模式 + 硬件自适应推荐。

引擎 ID : strata_llm_7c4f2b91
端口    : 7010（注册片段 config/engines/strata_llm_7c4f2b91.yaml）
模型    : Qwen4-35B-A3B（官方原生 .strata Compact 档 + PLE Q4），落 models/llm/checkpoints/strata/

说明：
    - Python 层只做 8 端点契约 + 模式编排（冷切换）+ 原生 WebUI
    - 真正的推理由 Strata 引擎（strata-q4-lite 组件）承担
    - 不依赖 torch / diffusers（与 llama_cpp_9cdb76f8 的薄包装层同构）
"""

__version__ = "0.1.0"
