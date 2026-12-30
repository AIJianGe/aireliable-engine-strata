"""Strata LLM 引擎 Pydantic 数据模型 + 4 模式矩阵（Qwen4-35B-A3B）。

扩展 SDK 的 ``VariantInfo`` / ``InferRequest.inputs``，定义 chat 引擎专属字段。

variant = 命名模式（4 个，共用官方原生 `.strata` Compact 档 + PLE Q4 权重，
每个模式固定「上下文长度 + 是否含 MTP/vision」）：

    | variant             | 模式 | 权重    | ctx     | MTP | vision | VRAM | RAM  | 磁盘  |
    |---------------------|------|---------|---------|-----|--------|------|------|-------|
    | strata/fast         | 极速 | Compact |  16384  |  ✗  |   ✗    | 12GB | 32GB | 33.0G |
    | strata/balanced   ★ | 均衡 | Compact | 131072  |  ✓  |   ✓    | 12GB | 32GB | 33.0G |
    | strata/compact      | 精简 | Compact |  32768  |  ✗  |   ✗    | 12GB | 32GB | 33.0G |
    | strata/long         | 长文 | Compact | 262144  |  ✗  |   ✗    | 12GB | 32GB | 33.0G |

    四个模式共用同一套模型文件（Compact .strata + PLE Q4 + MTP + Vision +
    tokenizer），差异只在 args / MTP / vision 配置（由 ``_patch_model_config``
    从全特性基线派生）。

任务类型（task_type）：
    - chat：多轮对话生成（OpenAI 兼容 /v1/chat/completions 语义）

infer 入参（放入 ``InferRequest.inputs``，由网关 / WebUI 透传）：
    - messages     ：``[{"role": "user", "content": "..."}]`` —— **主入口**
    - prompt       ：纯文本提示（单轮兜底，会被包装成一条 user 消息）
    - max_tokens / temperature / top_p / top_k / min_p / seed / stop
    - stream       ：是否流式（默认 True；SSE 契约要求）
    - reasoning_effort ：思考强度提示（low / medium / high，透传给后端）
    - context      ：覆盖该次请求的上下文长度（一般无需传，由模式决定）
    - vision       ：是否启用多模态（需模式自带 mmproj）
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from aireliable_engine import VariantInfo

# ===== 能力声明 =====
CAPABILITY = "chat"
ENGINE_TYPE = "llm"

# ===== 任务类型（必须与 gateway 的 task_type 逐字一致）=====
TASK_TYPE = "chat"

# ===== 思考强度取值范围 =====
REASONING_EFFORTS = ("low", "medium", "high")

# ===== 默认模式 =====
DEFAULT_MODE = "strata/balanced"

# ===== Qwen4-35B-A3B（官方原生 .strata Compact 档 + PLE Q4）=====
BASE_MODEL = "Qwen4-35B-A3B"
QWEN4_FAMILY = "qwen4-35b-a3b"                 # setup.py --family
QWEN4_MODEL = "Compact"                        # setup.py --model（原生 .strata 档位）
QWEN4_TAG = "qwen4-35b-a3b-Compact"            # setup.py run_tag → strata-qwen4-35b-a3b-compact.json
QWEN4_HF_REPO = "strata-engine/Qwen4-35B-A3B-Strata"

# 模型目录内文件名（与 setup.py --gguf-dir 要求的本地名严格一致）
QWEN4_COMPACT_FILENAME = "Qwen4-35B-A3B-Compact.strata"
QWEN4_PLE_Q4_FILENAME = "Qwen4-35B-A3B-PLE-Q4.gguf"
QWEN4_MTP_FILENAME = "Qwen4-35B-A3B-MTP.strata"
QWEN4_VISION_FILENAME = "Qwen4-35B-A3B-Vision.strata"
QWEN4_TOKENIZER_DIR = "tokenizer"
QWEN4_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)

# 所有模式共用同一套文件（4 模型文件 + 4 tokenizer）
QWEN4_MODEL_FILENAMES = (
    QWEN4_COMPACT_FILENAME,
    QWEN4_PLE_Q4_FILENAME,
    QWEN4_MTP_FILENAME,
    QWEN4_VISION_FILENAME,
)
QWEN4_TOKENIZER_RELPATHS = tuple(
    f"{QWEN4_TOKENIZER_DIR}/{name}" for name in QWEN4_TOKENIZER_FILES
)
QWEN4_ALL_RELPATHS = QWEN4_MODEL_FILENAMES + QWEN4_TOKENIZER_RELPATHS

# ===== 4 模式矩阵（单一真相源）=====
# ⚠️ "name" 必须与 manifest.yaml 的 models.variants[].name 逐字一致
#    （variant 扫描匹配契约，双处不一致 → UI 扫不到 → 无法触发下载）
# quant_key  : 对应 Strata setup.py MODELS 的档位键名（Compact）
# family     : setup.py --family（qwen4-35b-a3b）
# tag        : setup.py run_tag（配置 json = strata-<tag.lower()>.json）
MODES: list[dict[str, Any]] = [
    # ============================================================
    # 1. 极速（小上下文、无 MTP/vision）
    # ============================================================
    {
        "name": "strata/fast",
        "label": "极速",
        "alias": "strata-fast",
        "quant_key": QWEN4_MODEL,
        "family": QWEN4_FAMILY,
        "tag": QWEN4_TAG,
        "ctx": 16384,
        "ctx_min": 8192,
        "ctx_max": 32768,
        "mtp": False,
        "vision": False,
        "precision": "Compact",
        "loader": "strata",
        # vram_required = 真实「显存」需求（Qwen4 Compact 档官方定位 12–16GB 卡）
        "vram_required": "12GB",
        "ram_required_gb": 32,
        "disk_required_gb": 33.0,
        "expected_cold_start_s": 60,
        "description": "极速档：底层模型 Qwen4-35B-A3B（主权重 Qwen4-35B-A3B-Compact.strata），16K 上下文，关闭 MTP/vision；显存/内存占用最低，适合快速短对话",
    },
    # ============================================================
    # 2. 均衡（★ 默认：128K + MTP + vision）
    # ============================================================
    {
        "name": "strata/balanced",
        "label": "均衡",
        "alias": "strata-balanced",
        "quant_key": QWEN4_MODEL,
        "family": QWEN4_FAMILY,
        "tag": QWEN4_TAG,
        "ctx": 131072,
        "ctx_min": 32768,
        "ctx_max": 131072,
        "mtp": True,
        "vision": True,
        "precision": "Compact",
        "loader": "strata",
        "vram_required": "12GB",
        "ram_required_gb": 32,
        "disk_required_gb": 33.0,
        "expected_cold_start_s": 90,
        "description": "均衡档（★默认）：底层模型 Qwen4-35B-A3B（主权重 Qwen4-35B-A3B-Compact.strata），128K 上下文 + MTP 加速 + vision 多模态",
    },
    # ============================================================
    # 3. 精简（低内存环境）
    # ============================================================
    {
        "name": "strata/compact",
        "label": "精简",
        "alias": "strata-compact",
        "quant_key": QWEN4_MODEL,
        "family": QWEN4_FAMILY,
        "tag": QWEN4_TAG,
        "ctx": 32768,
        "ctx_min": 8192,
        "ctx_max": 65536,
        "mtp": False,
        "vision": False,
        "precision": "Compact",
        "loader": "strata",
        "vram_required": "12GB",
        "ram_required_gb": 32,
        "disk_required_gb": 33.0,
        "expected_cold_start_s": 60,
        "description": "精简档：底层模型 Qwen4-35B-A3B（主权重 Qwen4-35B-A3B-Compact.strata），32K 上下文，关闭 MTP/vision；为内存/显存紧张环境降低 KV 占用",
    },
    # ============================================================
    # 4. 长文（超大上下文）
    # ============================================================
    {
        "name": "strata/long",
        "label": "长文",
        "alias": "strata-long",
        "quant_key": QWEN4_MODEL,
        "family": QWEN4_FAMILY,
        "tag": QWEN4_TAG,
        "ctx": 262144,
        "ctx_min": 131072,
        "ctx_max": 1048576,
        "mtp": False,
        "vision": False,
        "precision": "Compact",
        "loader": "strata",
        "vram_required": "12GB",
        "ram_required_gb": 32,
        "disk_required_gb": 33.0,
        "expected_cold_start_s": 120,
        "description": "长文档档：底层模型 Qwen4-35B-A3B（主权重 Qwen4-35B-A3B-Compact.strata），256K 上下文，关闭 MTP/vision；长文本/整本资料处理，KV 显存占用高",
    },
]

# 模式名 → 模式定义 快查表
MODE_LOOKUP: dict[str, dict[str, Any]] = {m["name"]: m for m in MODES}


def get_mode(variant_name: str) -> Optional[dict[str, Any]]:
    """按 variant 名取模式定义（找不到返回 None）。"""
    return MODE_LOOKUP.get(variant_name)


class ChatInputs(BaseModel):
    """对话推理输入参数（放入 ``InferRequest.inputs``）。

    所有字段均有默认值，网关 / WebUI 按需覆盖。
    ``extra="allow"`` 保证网关透传的未知字段不会导致解析失败。
    """

    model_config = ConfigDict(extra="allow")

    # ===== 输入（messages 为主入口，prompt 为单轮兜底）=====
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="对话消息列表（OpenAI 语义：role/content）",
    )
    prompt: Optional[str] = Field(
        None, description="纯文本提示（无 messages 时包装成单条 user 消息）"
    )

    # ===== 生成参数 =====
    max_tokens: int = Field(512, ge=1, description="最大生成 token 数")
    temperature: float = Field(0.7, ge=0.0, description="采样温度")
    top_p: float = Field(0.95, gt=0.0, le=1.0, description="核采样阈值")
    top_k: int = Field(0, ge=0, description="top-k 采样（0 = 不启用）")
    min_p: float = Field(0.0, ge=0.0, le=1.0, description="min-p 采样（0 = 不启用）")
    seed: Optional[int] = Field(None, description="随机种子（None = 随机）")
    stop: Optional[list[str]] = Field(
        None,
        description="停止词列表（None / [] = 不启用；网关按 OpenAI 语义常透传 null）",
    )

    # ===== 流式 / 思考 =====
    stream: bool = Field(True, description="是否流式输出（SSE 契约要求默认 True）")
    reasoning_effort: Optional[str] = Field(
        None, description=f"思考强度：{' / '.join(REASONING_EFFORTS)}"
    )

    # ===== 上下文 / 多模态 =====
    context: Optional[int] = Field(
        None, ge=1024, description="覆盖本次请求的上下文长度（一般无需传，由模式决定）"
    )
    vision: bool = Field(False, description="是否启用多模态（需模式自带 mmproj）")

    # ===== 工具调用（agent 场景透传；Strata 原生支持 function calling）=====
    # 平台链路：gateway 传入 inputs.tools → 本引擎原样转发到原生
    # POST /v1/chat/completions（native chat_template 注入 <tools>，frontend 增量
    # 解析 XML 工具调用并回吐 OpenAI 流式 tool_calls）。不透传时模型收不到工具定义，
    # 只能输出文本格式调用，客户端解析 message.tool_calls 崩溃（同 llama 引擎 Hermes 根因）。
    tools: Optional[list[dict[str, Any]]] = Field(
        None,
        description="OpenAI 风格工具定义列表（非空时透传给原生端点，启用 function calling）",
    )
    tool_choice: Optional[Any] = Field(
        None,
        description="工具选择策略：'auto' / 'none' / 'required' 或 "
                    "{'type':'function','function':{'name':...}}（原生支持校验）",
    )

    def resolve_messages(self) -> list[dict[str, Any]]:
        """解析对话消息（messages 优先，其次 prompt 单轮兜底）。

        Returns:
            规范化的 OpenAI 风格消息列表
        """
        if self.messages:
            return self.messages
        if self.prompt:
            return [{"role": "user", "content": self.prompt}]
        return []


class StrataVariantInfo(VariantInfo):
    """Strata 模式能力声明（扩展 SDK VariantInfo）。

    在标准字段之外补充模式特有信息：
        - mode              ：模式键（如 "balanced"）
        - mode_label        ：模式中文名（如 "均衡"）
        - ctx_recommended   ：推荐上下文长度
        - ctx_min / ctx_max ：上下文可调范围
        - mtp               ：是否启用 MTP 投机解码
        - vision            ：是否含视觉多模态
        - ram_required_gb   ：内存需求（GB）
        - low_vram_note     ：低显存 ⚠️ 提示（无则 None）
        - disk_required_gb  ：磁盘体积（GB）
        - recommended       ：是否为本机推荐档（由 engine._recommend() 打标）
        - expected_cold_start_s：预期冷启动耗时（秒）
    """

    model_config = ConfigDict(extra="allow")

    mode: str = Field("", description="模式键（fast/balanced/compact/long）")
    mode_label: str = Field("", description="模式中文名（极速/均衡/精简/长文）")
    ctx_recommended: int = Field(131072, description="推荐上下文长度")
    ctx_min: int = Field(8192, description="上下文可调下限")
    ctx_max: int = Field(1048576, description="上下文可调上限")
    mtp: bool = Field(False, description="是否启用 MTP 投机解码")
    vision: bool = Field(False, description="是否含视觉多模态")
    ram_required_gb: int = Field(32, description="内存需求（GB）")
    low_vram_note: Optional[str] = Field(
        None, description="低显存 ⚠️ 提示（无则 None）"
    )
    disk_required_gb: float = Field(33.0, description="磁盘体积（GB）")
    recommended: bool = Field(False, description="是否为本机推荐档")
    expected_cold_start_s: int = Field(90, description="预期冷启动耗时（秒）")
