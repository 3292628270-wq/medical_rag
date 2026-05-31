"""
医学知识图谱客户端（CMeIE KG）

查询扩展：从用户 query 中提取实体 → 查 KG → 扩展检索词
"""

import logging
import os
import sqlite3
import threading

logger = logging.getLogger(__name__)

KG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "cmeie_kg.db")


class KGClient:
    """CMeIE 知识图谱查询客户端"""

    def __init__(self, db_path: str = KG_PATH, max_results: int = 5):
        self.db_path = db_path
        self.max_results = max_results
        self._local = threading.local()
        # 实体名缓存（跨线程共享，只读安全）
        self._disease_names = None
        self._symptom_names = None

    @property
    def conn(self):
        """线程本地连接"""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path)
        return self._local.conn

    # ------------------------------------------------------------------
    # 实体加载（用于 query 中的关键词匹配）
    # ------------------------------------------------------------------

    def _load_disease_names(self):
        if self._disease_names is not None:
            return self._disease_names
        rows = self.conn.execute("SELECT name FROM diseases").fetchall()
        self._disease_names = [(r[0], len(r[0])) for r in rows]
        # 按长度降序 → 优先匹配长词（如"过敏性紫癜"优于"紫癜"）
        self._disease_names.sort(key=lambda x: x[1], reverse=True)
        return self._disease_names

    def _load_symptom_names(self):
        if self._symptom_names is not None:
            return self._symptom_names
        rows = self.conn.execute("SELECT DISTINCT symptom FROM symptom_disease").fetchall()
        self._symptom_names = [(r[0], len(r[0])) for r in rows]
        self._symptom_names.sort(key=lambda x: x[1], reverse=True)
        return self._symptom_names

    # ------------------------------------------------------------------
    # 实体匹配
    # ------------------------------------------------------------------

    def extract_entities(self, query: str) -> dict:
        """从 query 中提取疾病和症状实体。"""
        diseases = []
        for name, _ in self._load_disease_names():
            if name in query and len(name) >= 2:
                diseases.append(name)

        symptoms = []
        for name, _ in self._load_symptom_names():
            if name in query and len(name) >= 2 and name not in diseases:
                symptoms.append(name)

        return {"diseases": diseases[:5], "symptoms": symptoms[:5]}

    # ------------------------------------------------------------------
    # KG 查询
    # ------------------------------------------------------------------

    def lookup_disease(self, disease: str) -> dict:
        """查询某个疾病的 KG 信息。"""
        k = self.max_results

        symptoms = self.conn.execute(
            "SELECT symptom, frequency FROM symptom_disease WHERE disease=? ORDER BY frequency DESC LIMIT ?",
            (disease, k),
        ).fetchall()

        drugs = self.conn.execute(
            "SELECT object, frequency FROM relations WHERE subject=? AND relation_type='drug' ORDER BY frequency DESC LIMIT ?",
            (disease, k),
        ).fetchall()

        complications = self.conn.execute(
            "SELECT object FROM relations WHERE subject=? AND relation_type='complication' LIMIT ?",
            (disease, k),
        ).fetchall()

        lab_tests = self.conn.execute(
            "SELECT object FROM relations WHERE subject=? AND relation_type='lab_test' LIMIT ?",
            (disease, k),
        ).fetchall()

        causes = self.conn.execute(
            "SELECT object FROM relations WHERE subject=? AND relation_type='causes' LIMIT ?",
            (disease, k),
        ).fetchall()

        diff_diagnosis = self.conn.execute(
            "SELECT object FROM relations WHERE subject=? AND relation_type='diff_diagnosis' LIMIT ?",
            (disease, k),
        ).fetchall()

        return {
            "disease": disease,
            "symptoms": [(r[0], r[1]) for r in symptoms],
            "drugs": [(r[0], r[1]) for r in drugs],
            "complications": [r[0] for r in complications],
            "lab_tests": [r[0] for r in lab_tests],
            "causes": [r[0] for r in causes],
            "diff_diagnosis": [r[0] for r in diff_diagnosis],
        }

    def lookup_symptom(self, symptom: str) -> list:
        """查症状关联的疾病。"""
        rows = self.conn.execute(
            "SELECT disease, frequency FROM symptom_disease WHERE symptom=? ORDER BY frequency DESC LIMIT ?",
            (symptom, self.max_results),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    # ------------------------------------------------------------------
    # 查询扩展（核心方法）
    # ------------------------------------------------------------------

    def expand_query(self, query: str) -> str:
        """
        从 query 提取实体 → 查 KG → 返回扩展后的检索词。

        返回: 原始 query + KG 关联实体关键词
        """
        entities = self.extract_entities(query)
        diseases = entities["diseases"]
        symptoms = entities["symptoms"]

        if not diseases and not symptoms:
            return query

        expansion_terms = []

        # 查疾病关联实体
        for disease in diseases[:3]:
            info = self.lookup_disease(disease)
            expansion_terms.append(disease)

            # 症状
            for s, _ in info["symptoms"][:3]:
                if s not in expansion_terms:
                    expansion_terms.append(s)
            # 药物
            for d, _ in info["drugs"][:2]:
                if d not in expansion_terms:
                    expansion_terms.append(d)
            # 并发症
            for c in info["complications"][:2]:
                if c not in expansion_terms:
                    expansion_terms.append(c)

        # 查症状关联疾病
        for symptom in symptoms[:3]:
            related = self.lookup_symptom(symptom)
            for disease, _ in related[:3]:
                if disease not in expansion_terms:
                    expansion_terms.append(disease)

        if not expansion_terms:
            return query

        expanded = f"{query} {' '.join(expansion_terms[:10])}"
        logger.info(f"KG 扩展: {len(expansion_terms)} 个术语 → {expanded[:120]}...")
        return expanded

    def get_kg_context(self, query: str) -> str:
        """
        获取 KG 的结构化上下文，直接注入 LLM prompt。

        返回: 格式化的 KG 知识文本
        """
        entities = self.extract_entities(query)
        diseases = entities["diseases"]

        if not diseases:
            return ""

        parts = []
        for disease in diseases[:2]:
            info = self.lookup_disease(disease)
            lines = [f"## {disease}"]

            if info["symptoms"]:
                s_list = ", ".join(f"{s}({f})" for s, f in info["symptoms"][:5])
                lines.append(f"常见症状: {s_list}")
            if info["drugs"]:
                d_list = ", ".join(f"{s}({f})" for s, f in info["drugs"][:5])
                lines.append(f"常用药物: {d_list}")
            if info["complications"]:
                lines.append(f"并发症: {', '.join(info['complications'][:5])}")
            if info["lab_tests"]:
                lines.append(f"检查: {', '.join(info['lab_tests'][:5])}")

            parts.append("\n".join(lines))

        return "\n\n".join(parts)
