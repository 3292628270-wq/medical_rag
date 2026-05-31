"""
构建新的评测数据集（40题）

三个来源:
  1. 精选现有 (~15题): 从 new_qa_200.jsonl 清洗后选好题，用 new_answer 做 reference
  2. 教材反刍 (~15题): 随机抽取教材 chunk，LLM 据此生成临床问题 + 参考答案
  3. KG 组合 (~10题): 从 CMeIE KG 取实体关系三元组，生成跨源临床问题 + 参考答案

用法:
    python scripts/00b_build_eval_dataset.py --output data/eval/medical_eval_40.jsonl
"""

import json
import logging
import os
import random
import sqlite3
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datasets import load_dataset
from langchain_openai import ChatOpenAI

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")


def get_llm(model="mimo-v2.5", temperature=0.3):
    return ChatOpenAI(
        base_url=MIMO_BASE_URL, model=model,
        api_key=MIMO_API_KEY, temperature=temperature,
    )


# =========================================================================
# 来源 1: 精选现有题目
# =========================================================================

def select_existing_questions(raw_data, n=15):
    """从清洗后的现有评测集中精选好题，用 new_answer 做 reference。"""
    clean = []
    for item in raw_data:
        q = item.get("new_question", "")
        a = item.get("new_answer", "") or str(item.get("answer", ""))
        orig_a = str(item.get("answer", ""))

        # 过滤
        if len(q) < 10 or len(a) < 80:
            continue
        if len(orig_a) < 50:
            continue
        if any(kw in q for kw in ["种子", "菜地", "施肥", "浇水", "发芽"]):
            continue
        if "这种" in q or "上述" in q or "该" in q and len(q) < 20:
            continue

        clean.append({"question": q, "reference": a, "source_type": "existing"})

    random.seed(42)
    selected = random.sample(clean, min(n, len(clean)))
    logger.info(f"来源1 (精选现有): 从 {len(clean)} 条清洁样本中选 {len(selected)} 题")
    return selected


# =========================================================================
# 来源 2: 教材反刍生成
# =========================================================================

GEN_QUESTION_PROMPT = """你是一名医学考试命题专家。请根据下面的教材内容，生成一道临床医学问题。

# 要求
1. 问题是独立自洽的，不需要额外上下文就能理解
2. 问题应该考察对教材内容的理解和推理能力，而不是简单回忆
3. 问题类型可以是：诊断推理、治疗方案选择、病因分析、鉴别诊断、检查解读
4. 问题必须能够从教材内容中找到答案依据

# 教材内容
{context}

请只输出一个 JSON 对象，不要输出其他任何内容：
{{"question": "你的问题", "difficulty": "简单/中等/困难"}}"""


GEN_ANSWER_PROMPT = """你是一名资深临床医生。请根据下面的教材内容，回答用户的问题。

# 要求
1. 答案必须严格基于教材内容，不要编造
2. 答案要专业、完整、条理清晰
3. 如果教材内容不足以完整回答问题，请说明
4. 答案长度 200-500 字

# 教材内容
{context}

# 用户问题
{question}

请直接输出答案，不要加前缀或解释。"""


def generate_from_textbooks(n=15):
    """从教材 chunk 生成问题和参考答案。"""
    # 加载教材 chunks（从已有的 JSONL 中随机选取高质量 chunk）
    dataset = load_dataset("json", data_files="data/textbook_chunks.jsonl", split="train")

    # 筛选：疾病/症状不为"无"的 chunk
    samples = []
    for item in dataset:
        summary = item.get("summary", "")
        if "疾病/症状：无" in summary:
            continue
        doc_text = item.get("document", "")
        if len(doc_text) < 300:
            continue
        samples.append(item)

    random.seed(123)
    selected = random.sample(samples, min(n * 2, len(samples)))

    llm = get_llm()
    results = []
    skipped = 0
    for i, item in enumerate(selected):
        if len(results) >= n:
            break
        context = item["document"]  # chunk 原文
        book = item.get("source_name", "?")

        try:
            # 1. 生成问题
            q_resp = llm.invoke(GEN_QUESTION_PROMPT.format(context=context[:1500]))
            q_text = q_resp.content.strip()
            # 提取 JSON
            q_json = json.loads(q_text[q_text.find("{"):q_text.rfind("}") + 1])
            question = q_json["question"]
            difficulty = q_json.get("difficulty", "中等")

            # 2. 生成参考答案
            a_resp = llm.invoke(
                GEN_ANSWER_PROMPT.format(context=context, question=question)
            )
            answer = a_resp.content.strip()

            results.append({
                "question": question,
                "reference": answer,
                "source_type": "textbook",
                "source_book": book,
                "difficulty": difficulty,
            })
            logger.info(f"来源2 [{len(results)}/{n}]: {question[:60]}... (难度: {difficulty}, 来源: {book})")

        except Exception as e:
            skipped += 1
            logger.warning(f"生成失败: {e}")

    logger.info(f"来源2 (教材反刍): 生成 {len(results)} 题, 跳过 {skipped}")
    return results


# =========================================================================
# 来源 3: KG 实体组合生成
# =========================================================================

KG_QUESTION_PROMPT = """你是一名医学考试命题专家。根据以下医学知识图谱关系，生成一道临床问题。

# 知识图谱关系
疾病: {disease}
关系类型: {rel_type}
关联实体: {objects}

# 要求
1. 问题应该涉及上述的疾病和关联实体
2. 对于"临床表现"类关系，生成症状推理题
3. 对于"药物治疗"类关系，生成用药决策题
4. 对于"鉴别诊断"类关系，生成鉴别诊断题
5. 对于"并发症"类关系，生成并发症识别题
6. 对于"实验室检查"类关系，生成检查解读题
7. 问题是独立自洽的

只输出一个 JSON：
{{"question": "你的问题"}}"""

KG_ANSWER_PROMPT = """你是一名资深临床医生。请回答以下医学问题。答案要专业准确、条理清晰、200-400字。

问题: {question}

额外参考（如果可用）:
{context}

请直接输出答案。"""


def generate_from_kg(n=10):
    """从 CMeIE KG 生成跨源临床问题。"""
    kg_path = "data/cmeie_kg.db"
    if not os.path.exists(kg_path):
        logger.warning("KG 数据库不存在，跳过 KG 来源")
        return []

    conn = sqlite3.connect(kg_path)
    # 查询高质量三元组：关系类型为 symptom/drug/complication/causes/diff_diagnosis/lab_test
    query = """
    SELECT r.subject, r.relation_type, r.predicate, r.object, r.frequency,
           d.symptom_count, d.drug_count, d.lab_count
    FROM relations r
    JOIN diseases d ON r.subject = d.name
    WHERE r.relation_type IN ('symptom', 'drug', 'complication', 'causes', 'diff_diagnosis', 'lab_test')
    AND r.frequency >= 2
    AND d.symptom_count >= 3
    ORDER BY r.frequency DESC
    LIMIT 200
    """
    rows = conn.execute(query).fetchall()
    conn.close()
    logger.info(f"KG 候选三元组: {len(rows)}")

    # 按疾病分组，每个疾病最多用 1 次
    groups = {}
    for row in rows:
        disease = row[0]
        if disease not in groups:
            groups[disease] = []
        groups[disease].append(row)

    # 随机选疾病
    random.seed(456)
    diseases = list(groups.keys())
    random.shuffle(diseases)

    results = []
    for disease in diseases:
        if len(results) >= n:
            break
        rows = groups[disease]
        # 取该疾病频次最高的关系
        best = rows[0]
        disease_name = best[0]
        rel_type = best[1]
        # 收集同类型的关联实体
        objects = [r[3] for r in rows if r[1] == rel_type][:5]
        obj_str = ", ".join(objects)

        llm = get_llm()
        try:
            prompt = KG_QUESTION_PROMPT.format(
                disease=disease_name, rel_type=rel_type, objects=obj_str,
            )
            q_resp = llm.invoke(prompt)
            q_text = q_resp.content.strip()
            q_json = json.loads(q_text[q_text.find("{"):q_text.rfind("}") + 1])
            question = q_json["question"]

            # 答案：用 KG 信息 + LLM 知识
            context_info = f"疾病: {disease_name}\n关系类型: {rel_type}\n关联: {obj_str}"
            a_resp = llm.invoke(
                KG_ANSWER_PROMPT.format(question=question, context=context_info)
            )
            answer = a_resp.content.strip()

            results.append({
                "question": question,
                "reference": answer,
                "source_type": "kg",
                "kg_disease": disease_name,
                "kg_relation": rel_type,
            })
            logger.info(f"来源3 [{len(results)}/{n}]: {question[:60]}... ({disease_name}, {rel_type})")

        except Exception as e:
            logger.warning(f"KG生成失败 ({disease_name}): {e}")

    logger.info(f"来源3 (KG组合): 生成 {len(results)} 题")
    return results


# =========================================================================
# 主流程
# =========================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/eval/medical_eval_40.jsonl")
    parser.add_argument("--existing_n", type=int, default=15)
    parser.add_argument("--textbook_n", type=int, default=15)
    parser.add_argument("--kg_n", type=int, default=10)
    args = parser.parse_args()

    # 来源 1
    raw_data = load_dataset("json", data_files="data/eval/new_qa_200.jsonl", split="train")
    existing = select_existing_questions(raw_data, n=args.existing_n)

    # 来源 2
    textbook = generate_from_textbooks(n=args.textbook_n)

    # 来源 3
    kg = generate_from_kg(n=args.kg_n)

    all_items = existing + textbook + kg
    random.seed(789)
    random.shuffle(all_items)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(f"新评测集已生成: {args.output}")
    logger.info(f"总计: {len(all_items)} 题 (精选现有={len(existing)}, 教材反刍={len(textbook)}, KG组合={len(kg)})")


if __name__ == "__main__":
    main()
