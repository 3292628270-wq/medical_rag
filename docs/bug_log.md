# Bug 记录

## Bug 1: DashScope 免费额度耗尽

**现象**: 运行 ragas 评测时，调用 qwen-plus 模型报错 `403 AllocationQuota.FreeTierOnly`

**原因**: DashScope 免费额度已用完，qwen-plus API 调用被拒绝

**解决方案**: 改用本地 Ollama 模型（qwen2.5:7b + bge-m3）进行 ragas 评测，避免依赖外部 API 额度

**影响文件**: `scripts/05_eval_rag_rerank.py`

---

## Bug 2: ragas EvaluationResult 无法直接转 dict

**现象**: `dict(result)` 报错 `KeyError: 0`

**原因**: ragas 的 `EvaluationResult` 对象不支持整数索引，不能直接用 `dict()` 转换

**解决方案**: 使用 `result.to_pandas()` 获取 DataFrame，再从 DataFrame 中提取各指标的均值

**影响文件**: `scripts/05_eval_rag_rerank.py`

---

## Bug 3: 本地小模型 ragas 输出解析失败

**现象**: ragas 评测过程中大量 `Prompt fix_output_format failed to parse output` 和 `RagasOutputParserException` 错误

**原因**: 本地 qwen2.5:7b 模型输出格式不够稳定，无法严格遵循 ragas 要求的 JSON 输出格式，导致部分评测样本解析失败

**解决方案**:
1. 减少采样数量（从 20 降到 5），降低失败累积
2. 使用 `dropna()` 跳过解析失败的样本，计算有效样本的均值
3. 后续可考虑使用更大的本地模型（如 qwen3:8b）或恢复 API 调用以提高评测质量

**影响文件**: `scripts/05_eval_rag_rerank.py`

---

## Bug 5: PyTorch CUDA 版本与驱动不兼容

**现象**: Rerank 模型加载时 CUDA 初始化失败，回退到 CPU 推理（每条约 27s）

**原因**: `sentence-transformers` 安装时拉取了 PyTorch 2.11.0+cu130，但服务器 NVIDIA 驱动 535.274.02 仅支持 CUDA 12.2

**解决方案**: 降级 PyTorch 到 2.5.1+cu121（兼容 CUDA 12.1），GPU 推理恢复（每条约 1.6s）

**命令**: `pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121`

---

## Bug 6: 公平对比时 Rerank 效果反而下降

**现象**: 在控制变量（两边都给 LLM 10 个文档）的公平对比中，Rerank 所有指标均低于 Baseline

**原因**:
1. bge-reranker-v2-m3 是通用 rerank 模型，对医疗领域专业术语理解有限
2. CrossEncoder 优化语义相似度，而非事实覆盖度（Faithfulness 下降最多）
3. 原始 Milvus 融合排序已经足够好，rerank 反而引入噪声

**解决方案**: 在当前数据集下不建议开启 rerank。如需优化，建议调整融合权重或使用医疗领域专用 rerank 模型

**现象**: 调用 mimo API 报错 `400 Not supported model mimo-V2.5`

**原因**: 模型名应为小写 `mimo-v2.5`，写成了 `mimo-V2.5`

**解决方案**: 修改为 `mimo-v2.5`（通过 `/v1/models` 接口确认）

**影响文件**: `scripts/05_eval_rag_rerank.py`

**现象**: ragas 评测过程中大量 `Prompt fix_output_format failed to parse output` 和 `RagasOutputParserException` 错误

**原因**: 本地 qwen2.5:7b 模型输出格式不够稳定，无法严格遵循 ragas 要求的 JSON 输出格式，导致部分评测样本解析失败

**解决方案**:
1. 减少采样数量（从 20 降到 5），降低失败累积
2. 使用 `dropna()` 跳过解析失败的样本，计算有效样本的均值
3. 后续可考虑使用更大的本地模型（如 qwen3:8b）或恢复 API 调用以提高评测质量

**影响文件**: `scripts/05_eval_rag_rerank.py`
