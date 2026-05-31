import os
import json
import logging
from typing import List
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def tavily_search(query: str, cnt: int) -> List[Document]:
    """使用 Tavily API 进行联网搜索，返回清洗后的文档列表。

    需要设置环境变量 TAVILY_API_KEY。
    Tavily 自带内容提取和 HTML 清洗，返回纯文本摘要。
    """
    try:
        from tavily import TavilyClient
    except ImportError:
        logger.error("tavily-python 未安装，请运行: pip install tavily-python")
        return []

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        logger.error("未设置 TAVILY_API_KEY 环境变量")
        return []

    client = TavilyClient(api_key=api_key)
    docs = []
    try:
        result = client.search(
            query=query,
            max_results=cnt,
            search_depth="advanced",
            include_domains=["dxy.cn", "medsci.cn", "mayoclinic.org", "pubmed.ncbi.nlm.nih.gov"]
        )
        for item in result.get("results", []):
            content = item.get("content", "").strip()
            if content:
                doc = Document(
                    page_content=content,
                    metadata={
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "score": item.get("score", 0),
                        "source": "web_search"
                    }
                )
                docs.append(doc)
        return docs
    except Exception as e:
        logger.error(f"Tavily 搜索失败: {e}")
        return docs
