"""
教材长文本切分 + 结构化摘要生成

将 MedQA 中文教材（34 本）切分为适合 RAG 的 chunk，并为每个 chunk
生成结构化医疗摘要，输出 JSONL 供 02_ingest_data.py 入库。

用法:
    python scripts/00_chunk_textbooks.py \
        --input_dir /tmp/medqa_extract/data_clean/textbooks/zh_paragraph \
        --output data/textbook_chunks.jsonl \
        --ollama_url http://localhost:11434/v1 \
        --ollama_model deepseek-r1:32b \
        --workers 8

特性:
    - 章节层级检测（篇/章/节）
    - token 感知合并（目标 800 字，滑动窗口 stride=160 字→20% overlap）
    - 结构化摘要：核心主题 / 疾病症状 / 核心逻辑 / 关键词
    - 断点续跑（检测已有记录，跳过已完成）
    - 多线程并行摘要生成
    - 质量过滤
"""

import argparse
import json
import logging
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 章节层级检测
# ---------------------------------------------------------------------------

# 标题模式（优先级从高到低，先匹配的先生效）
TITLE_PATTERNS = [
    # 第X篇 / 第X章 / 第X节
    (re.compile(r"^第([一二三四五六七八九十百]+)篇\s*(.*)"), "part"),
    (re.compile(r"^第([一二三四五六七八九十百]+)章\s*(.*)"), "chapter"),
    (re.compile(r"^第([一二三四五六七八九十百]+)节\s*(.*)"), "section"),
    # 一、二、三、...
    (re.compile(r"^([一二三四五六七八九十]+)、\s*(.*)"), "h1"),
    # （一）（二）...
    (re.compile(r"^（([一二三四五六七八九十]+)）\s*(.*)"), "h2"),
    # 1. / 1） 开头
    (re.compile(r"^(\d+)[\.、）)]\s*(.*)"), "h3"),
]

# 非正文行模式（纯标题、数字、空行）
NON_CONTENT_PATTERNS = [
    re.compile(r"^\s*$"),
    re.compile(r"^\d+$"),
    re.compile(r"^[IVX]+$"),
]

CJK_NUMS = "一二三四五六七八九十"


def _cjk_to_int(cjk: str) -> int:
    """将中文数字转为整数（支持到百）"""
    if not cjk:
        return 0
    result = 0
    for ch in cjk:
        idx = CJK_NUMS.find(ch)
        if idx >= 0:
            result = result * 10 + idx + 1
        elif ch == "百":
            result *= 100
    return result


def detect_title(line: str) -> Optional[Tuple[str, str, int]]:
    """检测一行是否为标题。返回 (类型, 标题文本, 层级深度) 或 None。"""
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return None
    for pattern, ttype in TITLE_PATTERNS:
        m = pattern.match(stripped)
        if m:
            title = stripped
            depth = {"part": 0, "chapter": 1, "section": 2, "h1": 3, "h2": 4, "h3": 5}[ttype]
            return (ttype, title, depth)
    return None


def is_content_line(line: str) -> bool:
    """判断是否为实际内容行（非标题、非空行）。"""
    s = line.strip()
    if not s:
        return False
    for pat in NON_CONTENT_PATTERNS:
        if pat.match(s):
            return False
    if detect_title(s):
        return False
    return len(s) > 10


# ---------------------------------------------------------------------------
# 教材解析
# ---------------------------------------------------------------------------

def parse_textbook(filepath: Path) -> List[Dict]:
    """
    解析一本教材，返回段落列表，每个段落带有章节上下文。

    Returns:
        [{text, source_path, book_name, para_idx}, ...]
    """
    book_name = filepath.stem
    lines = filepath.read_text(encoding="utf-8").splitlines()

    # 当前章节路径
    path_stack: List[str] = [book_name]  # 深度 → 标题文本
    path_depths: List[int] = [0]

    paragraphs = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        title_info = detect_title(stripped)
        if title_info:
            ttype, title_text, depth = title_info
            # 弹出比当前更深的层级
            while path_depths and path_depths[-1] >= depth:
                path_stack.pop()
                path_depths.pop()
            path_stack.append(title_text)
            path_depths.append(depth)
            continue

        # 内容行
        if is_content_line(stripped):
            paragraphs.append({
                "text": stripped,
                "source_path": " > ".join(path_stack),
                "book_name": book_name,
                "para_idx": len(paragraphs),
            })

    return paragraphs


# ---------------------------------------------------------------------------
# Token 感知合并 + 滑动窗口
# ---------------------------------------------------------------------------

def merge_paragraphs(
    paragraphs: List[Dict],
    target_chars: int = 800,
    stride_chars: int = 160,
) -> List[Dict]:
    """
    合并段落为 chunk，累计到 target_chars 附近。
    滑动窗口 stride=stride_chars (20%)。

    Returns:
        [{text, source_path, book_name, chunk_id, chunk_ids, ...}, ...]
    """
    chunks = []
    chunk_id = 0
    i = 0

    while i < len(paragraphs):
        current_texts = []
        current_len = 0
        j = i

        # 向前累积直到超过 target_chars
        while j < len(paragraphs) and current_len < target_chars:
            para = paragraphs[j]
            current_texts.append(para)
            current_len += len(para["text"])
            j += 1

        if not current_texts:
            i += 1
            continue

        # 合并文本
        merged_text = "\n".join(p["text"] for p in current_texts)

        # 取主要来源路径（出现最多的 source_path，或取首尾）
        source_paths = [p["source_path"] for p in current_texts]
        main_path = source_paths[0]  # 以开头段落所在章节为准

        chunks.append({
            "text": merged_text,
            "source_path": main_path,
            "book_name": current_texts[0]["book_name"],
            "chunk_id": chunk_id,
            "para_range": (current_texts[0]["para_idx"], current_texts[-1]["para_idx"]),
            "char_count": current_len,
        })
        chunk_id += 1

        # 滑动窗口：找到下一个起始位置（+stride_chars 后的段落）
        if j >= len(paragraphs):
            break

        accumulated = 0
        next_i = i
        for k in range(i, j):
            accumulated += len(paragraphs[k]["text"])
            if accumulated >= stride_chars:
                next_i = k + 1
                break
        else:
            next_i = j

        if next_i <= i:
            next_i = i + 1
        i = next_i

    return chunks


# ---------------------------------------------------------------------------
# 结构化摘要生成
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = """你是一个医学教材内容的结构化摘要生成器。请阅读下面的教材段落，生成结构化摘要。

# 要求
1. 只输出下方的 JSON 格式，不要输出任何其他内容
2. "核心主题"：用一句话概括本段主要讨论什么医学问题（如"糖尿病肾病的诊断与治疗"）
3. "疾病/症状"：本段明确提到的疾病名和症状，用逗号隔开。未提及则填"无"
4. "核心逻辑"：简明扼要的一句话总结本段的核心医学逻辑或知识点
5. "关键词"：适合用于检索的医学专有名词，5-10个，用逗号隔开
6. 所有字段均用中文

# 教材段落
{text}

# 输出格式
{{"核心主题": "...", "疾病/症状": "...", "核心逻辑": "...", "关键词": "..."}}"""


def build_summary_prompt(chunk_text: str) -> str:
    return SUMMARY_PROMPT.format(text=chunk_text)


def parse_summary(raw: str) -> Optional[Dict[str, str]]:
    """解析 LLM 输出的结构化摘要，失败返回 None。"""
    # 去除 think 标签
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # 尝试提取 JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # 尝试从文本中找 JSON 块
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def count_keywords(kw_str: str) -> int:
    """统计关键词数量（逗号分隔）。"""
    return len([k.strip() for k in kw_str.split(",") if k.strip()])


def validate_summary(s: Dict[str, str]) -> bool:
    """质量过滤：必须有医学实体。疾病/症状 优先，关键词数≥5 兜底（药理类教材常见）。"""
    topic = s.get("核心主题", "").strip()
    diseases = s.get("疾病/症状", "").strip()
    logic = s.get("核心逻辑", "").strip()
    keywords = s.get("关键词", "").strip()

    if len(topic) < 4:
        return False
    if len(logic) < 8:
        return False
    if len(keywords) < 2:
        return False

    has_disease = diseases != "无" and len(diseases) >= 2
    has_rich_kw = count_keywords(keywords) >= 5
    # 必须满足：有疾病/症状，或者关键词≥5个（药理/概念类兜底）
    if not has_disease and not has_rich_kw:
        return False
    return True


def format_summary_fields(s: Dict[str, str]) -> str:
    """将结构化摘要格式化为存储用的文本。"""
    return (
        f"核心主题：{s.get('核心主题', '').strip()}\n"
        f"疾病/症状：{s.get('疾病/症状', '').strip()}\n"
        f"核心逻辑：{s.get('核心逻辑', '').strip()}\n"
        f"关键词：{s.get('关键词', '').strip()}"
    )


# ---------------------------------------------------------------------------
# Ollama 客户端（多线程安全）
# ---------------------------------------------------------------------------

class OllamaClient:
    """简单的 Ollama HTTP 客户端，线程安全"""

    def __init__(self, base_url: str, model: str, timeout: int = 60):
        import urllib.request
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        import urllib.request
        import urllib.error

        url = f"{self.base_url}/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 500,
        }).encode("utf-8")

        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama 请求失败: {e}")
        except (KeyError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Ollama 响应解析失败: {e}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def load_checkpoint(output_path: str) -> int:
    """读取已有 JSONL 的行数，返回已处理的 chunk 数。"""
    if not os.path.exists(output_path):
        return 0
    count = 0
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def process_chunk(
    chunk: Dict,
    ollama_client: OllamaClient,
    max_retries: int = 2,
) -> Optional[Dict]:
    """处理单个 chunk：生成摘要 → 校验 → 构建输出记录。"""
    prompt = build_summary_prompt(chunk["text"])

    for attempt in range(max_retries + 1):
        try:
            raw = ollama_client.generate(prompt)
            summary = parse_summary(raw)
            if summary and validate_summary(summary):
                return {
                    "summary": format_summary_fields(summary),
                    "document": chunk["text"],
                    "source": "literature",
                    "source_name": chunk["book_name"],
                    "lt_doc_id": chunk["book_name"],
                    "chunk_id": chunk["chunk_id"],
                    "source_path": chunk["source_path"],
                    "char_count": chunk["char_count"],
                }
            # 模型正确识别了"无疾病"→ 不重试
            if summary and summary.get("疾病/症状", "").strip() == "无":
                return None
            logger.warning(
                f"[{chunk['book_name']}#{chunk['chunk_id']}] "
                f"摘要校验失败 (attempt {attempt+1}): {raw[:100]}..."
            )
        except Exception as e:
            logger.error(
                f"[{chunk['book_name']}#{chunk['chunk_id']}] "
                f"摘要生成失败 (attempt {attempt+1}): {e}"
            )
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    return None


def main():
    parser = argparse.ArgumentParser(description="教材切分 + 结构化摘要")
    parser.add_argument("--input_dir", required=True, help="教材 txt 目录")
    parser.add_argument("--output", default="data/textbook_chunks.jsonl", help="输出 JSONL")
    parser.add_argument("--ollama_url", default="http://localhost:11434/v1")
    parser.add_argument("--ollama_model", default="deepseek-r1:32b")
    parser.add_argument("--workers", type=int, default=8, help="并行摘要生成线程数")
    parser.add_argument("--target_chars", type=int, default=800, help="目标 chunk 字数")
    parser.add_argument("--stride_ratio", type=float, default=0.20, help="滑动窗口比例")
    parser.add_argument("--max_chunks", type=int, default=0, help="限制处理数量（0=全部）")
    parser.add_argument("--only_books", nargs="*", help="只处理指定教材（文件名不含扩展名）")
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # 1. 解析教材 → 段落
    # -----------------------------------------------------------------------
    input_dir = Path(args.input_dir)
    txt_files = sorted(input_dir.glob("*.txt"))

    # 跳过 all_books.txt（合并版）
    txt_files = [f for f in txt_files if f.stem != "all_books"]

    if args.only_books:
        txt_files = [f for f in txt_files if f.stem in args.only_books]
        logger.info(f"只处理: {[f.stem for f in txt_files]}")

    all_paragraphs: List[Dict] = []
    for fp in txt_files:
        paras = parse_textbook(fp)
        all_paragraphs.extend(paras)
        logger.info(f"解析完成: {fp.stem} ({len(paras)} 段)")

    logger.info(f"总计 {len(txt_files)} 本教材, {len(all_paragraphs)} 段")

    # -----------------------------------------------------------------------
    # 2. Token 感知合并 + 滑动窗口
    # -----------------------------------------------------------------------
    # 按教材分组处理，避免跨书合并
    stride = int(args.target_chars * args.stride_ratio)

    all_chunks = []
    book_groups: Dict[str, List] = {}
    for p in all_paragraphs:
        book_groups.setdefault(p["book_name"], []).append(p)

    for book, paras in book_groups.items():
        chunks = merge_paragraphs(paras, target_chars=args.target_chars, stride_chars=stride)
        all_chunks.extend(chunks)
        logger.info(f"合并完成: {book} {len(paras)}段 → {len(chunks)} chunks")

    if args.max_chunks > 0:
        all_chunks = all_chunks[:args.max_chunks]

    logger.info(f"总计 {len(all_chunks)} chunks (stride={stride}字, overlap={args.stride_ratio*100:.0f}%)")

    # -----------------------------------------------------------------------
    # 3. 断点续跑
    # -----------------------------------------------------------------------
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    done_count = load_checkpoint(args.output)
    if done_count > 0:
        logger.info(f"检测到已有 {done_count} 条记录，跳过前 {done_count} 个 chunk")
        all_chunks = all_chunks[done_count:]
        if not all_chunks:
            logger.info("所有 chunk 已处理完毕，无需继续")
            return

    logger.info(f"待处理: {len(all_chunks)} chunks, {args.workers} workers")

    # -----------------------------------------------------------------------
    # 4. 并行生成摘要
    # -----------------------------------------------------------------------
    ollama = OllamaClient(args.ollama_url, args.ollama_model)
    output_file = open(args.output, "a", encoding="utf-8")

    write_lock = threading.Lock()
    success_count = [0]
    fail_count = [0]
    progress_count = [0]
    start_time = time.time()

    def process_and_write(chunk):
        result = process_chunk(chunk, ollama)
        with write_lock:
            progress_count[0] += 1
            if result:
                output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_file.flush()
                success_count[0] += 1
            else:
                fail_count[0] += 1

            if progress_count[0] % 50 == 0 or progress_count[0] <= 5:
                elapsed = time.time() - start_time
                rate = progress_count[0] / max(elapsed, 0.1)
                eta = (len(all_chunks) - progress_count[0]) / max(rate, 0.01)
                logger.info(
                    f"进度: {progress_count[0]}/{len(all_chunks)} "
                    f"({success_count[0]} ok, {fail_count[0]} fail) "
                    f"速率: {rate:.1f}/s ETA: {eta/60:.0f}min"
                )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_and_write, c) for c in all_chunks]
        for f in as_completed(futures):
            f.result()  # raise on error

    output_file.close()

    # -----------------------------------------------------------------------
    # 5. 汇总
    # -----------------------------------------------------------------------
    total_time = time.time() - start_time
    logger.info(f"处理完成: {success_count[0]} 成功, {fail_count[0]} 失败")
    logger.info(f"总耗时: {total_time/60:.1f}min")
    logger.info(f"输出文件: {args.output}")
    logger.info(f"下一步: python scripts/02_ingest_data.py (使用 {args.output})")


if __name__ == "__main__":
    main()
