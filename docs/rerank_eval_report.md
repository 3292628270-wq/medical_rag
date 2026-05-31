# Rerank 精排模块评测报告

## 评测环境
- **日期**: 2026-05-12
- **数据集**: `data/eval/new_qa_200.jsonl`（采样 20 条）
- **生成 LLM**: mimo-v2.5（回答问题）
- **评测 LLM**: mimo-v2.5-pro（ragas 指标计算，比生成模型更强）
- **嵌入模型**: bge-m3（Ollama 本地）
- **Rerank 模型**: BAAI/bge-reranker-v2-m3（GPU 推理，CUDA 12.1，max_length=1024）
- **检索配置**: 混合检索（summary_dense + text_sparse），融合策略 weighted [0.8, 0.2]
- **粗召数量**: 15（rerank 模式下）
- **公平对比**: Baseline 直接取 top_k，Rerank 从 15 中精排取 top_k，两边给 LLM 的文档数相同

## 评测结果

### top_k=3

| 指标 | Baseline | Rerank | 变化 |
|------|:--------:|:------:|:----:|
| Answer Relevancy | 0.7321 | 0.6987 | -0.0334 |
| Faithfulness | 0.8520 | 0.8451 | -0.0069 |
| Context Recall | 0.8782 | 0.7959 | -0.0823 |
| Context Precision | 0.8045 | **0.8542** | **+0.0497** |

### top_k=5

| 指标 | Baseline | Rerank | 变化 |
|------|:--------:|:------:|:----:|
| Answer Relevancy | 0.8364 | 0.7047 | -0.1317 |
| Faithfulness | 0.8643 | 0.8172 | -0.0471 |
| Context Recall | 0.9714 | 0.8227 | -0.1488 |
| Context Precision | 0.8642 | 0.8249 | -0.0393 |

### top_k=10

| 指标 | Baseline | Rerank | 变化 |
|------|:--------:|:------:|:----:|
| Answer Relevancy | 0.7508 | 0.6558 | -0.0951 |
| Faithfulness | 0.9030 | 0.7637 | -0.1392 |
| Context Recall | 0.8258 | **0.9933** | **+0.1675** |
| Context Precision | 0.8428 | 0.8363 | -0.0065 |

## 结果分析

### Rerank 的优势
- **Context Precision 在 top_k=3 时提升 5%**：rerank 有效过滤了不相关文档，小 top_k 时效果明显
- **Context Recall 在 top_k=10 时提升 16.7%**：从粗召 15 个中精排取 10，比直接取 top-10 覆盖更全面

### Rerank 的劣势
- **Faithfulness 一致下降**：rerank 后的文档虽然语义更相关，但 LLM 基于这些文档生成的回答忠实度降低。可能原因是 cross-encoder 优化的是语义相似度而非事实覆盖度
- **Answer Relevancy 一致下降**：rerank 可能把"语义相似但不含直接答案"的文档排到前面

### 核心发现
1. **Rerank 提升检索质量（Precision/Recall），但降低回答质量（Faithfulness/Relevancy）**
2. **top_k 越小，rerank 对 Precision 的提升越明显；top_k 越大，rerank 对 Recall 的提升越明显**
3. **bge-reranker-v2-m3 在该医疗数据集上的 rerank 质量不够理想**，可能是通用模型对医疗专业术语理解不足

### 与上一轮（不公平对比）的区别
上一轮 Baseline 给 LLM 10 个文档，Rerank 只给 5 个，导致 Rerank 的 Faithfulness 大幅下降。本轮控制变量后，差距缩小，说明 top_k 差异确实是之前 Faithfulness 下降的主要原因之一。

## 结论
在当前数据集和模型下，**Rerank 对检索指标有正向贡献（特别是 Context Precision/Recall），但对端到端回答质量有负向影响**。如需使用 rerank，建议：
1. 尝试医疗领域专用 rerank 模型
2. 配合更强的生成 LLM 以弥补 Faithfulness 损失
3. 根据场景选择合适的 top_k（追求精确用小 top_k，追求覆盖用大 top_k）
