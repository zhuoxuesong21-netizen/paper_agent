import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

if not os.environ.get("DEEPSEEK_API_KEY"):
    print("未检测到 DEEPSEEK_API_KEY，请先在终端执行：export DEEPSEEK_API_KEY=\"你的Key\"")
    exit(1)

# 1. 读取论文并切分
md_text = Path("parsed_paper.md").read_text(encoding="utf-8")
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
chunks = splitter.split_text(md_text)
print(f"论文加载完成，共切分为 {len(chunks)} 个知识块。")

# 2. 定义文献阅读工具
@tool
def read_paper_beginning() -> str:
    """读取论文开头部分（包含标题、摘要、目录或引言），用于快速了解全文主旨。"""
    return md_text[:4000]

@tool
def search_paper(keyword: str) -> str:
    """按英文或中文关键词在全文中检索最相关的原文段落。每次建议输入 1~2 个核心专业词汇。"""
    terms = keyword.lower().split()
    scored = []
    for idx, chunk in enumerate(chunks):
        text_lower = chunk.lower()
        score = sum(text_lower.count(t) for t in terms)
        if score > 0:
            scored.append((score, idx, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_hits = scored[:4]
    if not top_hits:
        return f"未找到包含 '{keyword}' 的段落，请换一个更简短的英文/中文核心词重试。"
    return "\n\n---\n\n".join([f"[片段 #{idx+1}]\n{c}" for _, idx, c in top_hits])

# 3. 接入 DeepSeek 并组装 Agent
SYSTEM_PROMPT = """你是一个严谨的科研文献阅读 Agent。
规则：
1. 回答宏观问题（如“这篇论文讲什么”）时，先调用 `read_paper_beginning` 查看开头和摘要。
2. 回答具体方法、实验参数、数据或结论时，必须调用 `search_paper`（使用准确的英文或中文专业词）查证原文。
3. 所有结论必须严格基于查到的原文，并标注来源 `[片段 #编号]`，严禁编造文中没有的数据。
"""

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0.1,
)
agent = create_react_agent(llm, tools=[read_paper_beginning, search_paper], prompt=SYSTEM_PROMPT)

# 4. 启动带记忆的多轮对话
print("\nDeepSeek 文献阅读 Agent 已启动！输入问题按回车（输入 quit 退出）：")
chat_history = []
while True:
    query = input("\n你: ").strip()
    if query.lower() in ("quit", "exit", "q"):
        break
    if not query:
        continue
    print("Agent 正在翻阅文献思考中...")
    chat_history.append(("user", query))
    res = agent.invoke({"messages": chat_history})
    chat_history = res["messages"]
    print(f"\nAgent:\n{chat_history[-1].content}")
