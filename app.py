import os
import re
import tempfile
from pathlib import Path
import numpy as np
import streamlit as st
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

st.set_page_config(page_title="科研文献阅读 Agent", page_icon="📚", layout="wide")
st.title("📚 科研文献阅读 Agent")

ENV_FILE = Path(".env")
CACHE_DIR = Path("paper_cache")
CACHE_DIR.mkdir(exist_ok=True)
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def load_api_key() -> str:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("DEEPSEEK_API_KEY", "")

def save_api_key(key: str):
    ENV_FILE.write_text(f"DEEPSEEK_API_KEY={key.strip()}\n", encoding="utf-8")

@st.cache_resource(show_spinner="首次启动正在加载多语言语义检索模型（约 120MB，仅需下载一次）...")
def get_embed_model():
    try:
        from fastembed import TextEmbedding
        return TextEmbedding(model_name=EMBED_MODEL_NAME)
    except Exception as e:
        st.warning(f"语义模型加载失败，已自动降级为关键词检索：{e}")
        return None

def parse_pdf_with_pages(pdf_path: str) -> str:
    pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    parts = []
    for idx, p in enumerate(pages, start=1):
        text = p["text"] if isinstance(p, dict) else str(p)
        parts.append(f"\n<!-- PAGE {idx} -->\n{text}")
    return "\n".join(parts)

def split_paper_with_meta(md_text: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    page_blocks = re.split(r"<!-- PAGE (\d+) -->", md_text)
    pages_data = []
    if len(page_blocks) > 1:
        for i in range(1, len(page_blocks), 2):
            pages_data.append((int(page_blocks[i]), page_blocks[i + 1]))
    else:
        pages_data.append((None, md_text))

    chunks = []
    current_section = "开头/摘要"
    chunk_id = 1
    heading_re = re.compile(r"^\s*#{1,3}\s+(.+)$", re.MULTILINE)
    for page_num, page_text in pages_data:
        for text in splitter.split_text(page_text.strip()):
            if not text.strip():
                continue
            headings = heading_re.findall(text)
            if headings:
                current_section = headings[-1].strip().strip("*# ")[:60]
            chunks.append({"id": chunk_id, "page": page_num, "section": current_section, "text": text})
            chunk_id += 1
    return chunks

def get_or_build_embeddings(paper_name: str, chunks: list[dict], embed_model):
    if embed_model is None or not chunks:
        return None
    emb_path = CACHE_DIR / f"{paper_name}.npy"
    if emb_path.exists():
        arr = np.load(emb_path)
        if len(arr) == len(chunks):
            return arr
    vecs = np.array(list(embed_model.embed([c["text"] for c in chunks])), dtype=np.float32)
    vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10)
    np.save(emb_path, vecs)
    return vecs

def load_paper_into_state(paper_name: str, md_text: str, embed_model):
    chunks = split_paper_with_meta(md_text)
    with st.spinner(f"正在为 {paper_name} 构建语义索引（共 {len(chunks)} 块）..."):
        embeddings = get_or_build_embeddings(paper_name, chunks, embed_model)
    st.session_state.paper_name = paper_name
    st.session_state.md_text = md_text
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings
    st.session_state.messages = []
    st.session_state.lc_messages = []

SYSTEM_PROMPT = """你是一个严谨的科研文献阅读 Agent。
规则：
1. 回答宏观问题（如“这篇论文讲什么”）时，先调用 `read_paper_beginning` 查看开头和摘要。
2. 回答具体方法、实验参数、数据或结论时，必须调用 `search_paper`（支持直接用中文或英文自然语言短语进行语义+关键词混合检索），必要时可换不同角度多次检索。
3. 所有结论必须严格基于查到的原文，并按检索结果里的标签标注来源（例如 `[片段 #12 | 第 5 页 | Methods]`），严禁编造文中没有的数据。
"""

def format_chunk_label(c: dict) -> str:
    page_str = f"第 {c['page']} 页" if c["page"] else "页码未标记"
    return f"[片段 #{c['id']} | {page_str} | {c['section']}]"

def build_agent(api_key: str, md_text: str, chunks: list[dict], embeddings, embed_model):
    @tool
    def read_paper_beginning() -> str:
        """读取论文开头部分（包含标题、摘要、目录或引言），用于快速了解全文主旨。"""
        return re.sub(r"<!-- PAGE \d+ -->", "", md_text[:4500])

    @tool
    def search_paper(query: str) -> str:
        """使用语义向量 + 关键词混合检索全文最相关的原文段落。支持中文或英文专业词/短语。"""
        rrf_scores = np.zeros(len(chunks), dtype=np.float32)
        if embed_model is not None and embeddings is not None:
            q_vec = np.array(list(embed_model.embed([query]))[0], dtype=np.float32)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-10)
            for rank, idx in enumerate(np.argsort(-(embeddings @ q_vec))[:20], start=1):
                rrf_scores[idx] += 1.0 / (60 + rank)
        terms = [t for t in query.lower().split() if len(t) > 1]
        if terms:
            kw_hits = [(sum(c["text"].lower().count(t) for t in terms), i) for i, c in enumerate(chunks)]
            kw_hits = sorted([x for x in kw_hits if x[0] > 0], reverse=True)
            for rank, (_, idx) in enumerate(kw_hits[:20], start=1):
                rrf_scores[idx] += 1.0 / (60 + rank)
        top_chunks = [chunks[i] for i in np.argsort(-rrf_scores)[:4] if rrf_scores[i] > 0]
        if not top_chunks:
            return f"未找到与 '{query}' 高度相关的段落，请换一个表述重试。"
        return "\n\n---\n\n".join([f"{format_chunk_label(c)}\n{c['text']}" for c in top_chunks])

    llm = ChatOpenAI(model="deepseek-chat", api_key=api_key, base_url="https://api.deepseek.com", temperature=0.1, streaming=True)
    return create_react_agent(llm, tools=[read_paper_beginning, search_paper], prompt=SYSTEM_PROMPT)

def render_traces(traces: list[dict]):
    if not traces:
        return
    with st.expander("🔍 查看 Agent 检索过程与原文片段", expanded=False):
        for item in traces:
            if item["type"] == "call":
                args_str = ", ".join(f"{k}={v!r}" for k, v in item["args"].items())
                st.markdown(f"**🛠️ 调用工具：** `{item['name']}({args_str})`")
            elif item["type"] == "result":
                st.text(item["content"])
                st.divider()
embed_model = get_embed_model()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "lc_messages" not in st.session_state:
    st.session_state.lc_messages = []
if "paper_name" not in st.session_state:
    st.session_state.paper_name = None
    st.session_state.md_text = ""
    st.session_state.chunks = []
    st.session_state.embeddings = None

quick_prompt = None

with st.sidebar:
    st.header("⚙️ 设置与文献库")
    api_key = st.text_input("DeepSeek API Key", value=load_api_key(), type="password")
    if st.button("💾 本地记住 Key", use_container_width=True):
        if api_key.strip():
            save_api_key(api_key)
            st.success("已保存到本地 .env。")
        else:
            st.warning("请先输入 Key。")

    st.divider()
    uploaded_file = st.file_uploader("上传新 PDF 论文（自动带页码解析）", type=["pdf"])
    if uploaded_file is not None:
        cache_path = CACHE_DIR / f"{uploaded_file.name}.md"
        if st.session_state.paper_name != uploaded_file.name:
            if cache_path.exists() and "<!-- PAGE " in cache_path.read_text(encoding="utf-8")[:500]:
                load_paper_into_state(uploaded_file.name, cache_path.read_text(encoding="utf-8"), embed_model)
                st.success(f"命中本地缓存，已秒开 {uploaded_file.name}！")
            else:
                with st.spinner(f"正在按页解析 {uploaded_file.name}（长文献需 10~30 秒）..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    md_text = parse_pdf_with_pages(tmp_path)
                    os.unlink(tmp_path)
                    cache_path.write_text(md_text, encoding="utf-8")
                    old_npy = CACHE_DIR / f"{uploaded_file.name}.npy"
                    if old_npy.exists():
                        old_npy.unlink()
                    load_paper_into_state(uploaded_file.name, md_text, embed_model)
                st.success("解析并建立语义索引完成！")

    cached_files = sorted([p.name[:-3] for p in CACHE_DIR.glob("*.md")])
    if cached_files:
        default_idx = cached_files.index(st.session_state.paper_name) if st.session_state.paper_name in cached_files else 0
        selected_paper = st.selectbox("📂 已缓存文献（随时切换）", cached_files, index=default_idx)
        if selected_paper != st.session_state.paper_name:
            load_paper_into_state(selected_paper, (CACHE_DIR / f"{selected_paper}.md").read_text(encoding="utf-8"), embed_model)

    if st.session_state.paper_name:
        has_pages = any(c["page"] is not None for c in st.session_state.chunks)
        mode_tag = "语义+关键词混合" if st.session_state.embeddings is not None else "关键词"
        page_tip = "已含页码" if has_pages else "旧缓存无页码（重新上传即可补全）"
        st.info(f"当前文献：**{st.session_state.paper_name}**\n\n知识块：{len(st.session_state.chunks)} ｜ 检索：{mode_tag}\n\n页码状态：{page_tip}")

    st.divider()
    st.subheader("⚡ 一键科研精读")
    if st.button("📋 速览核心框架", use_container_width=True):
        quick_prompt = "请系统梳理这篇论文的：1) 核心研究问题与动机；2) 关键方法与创新点；3) 主要实验结果与量化指标；4) 研究意义。每条结论请标注原文出处（含页码和章节）。"
    if st.button("🧪 提取实验参数表", use_container_width=True):
        quick_prompt = "请检索论文的 Methods / 实验部分，将核心材料、数据集/模型、关键实验参数、对照组设置和评价指标整理成一份清晰的 Markdown 表格，严格依据原文并标注页码和章节。"
    if st.button("🧐 审稿人视角挑刺", use_container_width=True):
        quick_prompt = "请以严格审稿人的视角，结合原文分析这篇论文的方法假设、对照组设计、统计或实验验证上的局限性，以及作者自己提到的不足之处，并标注页码和出处。"

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ 清空对话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.lc_messages = []
            st.rerun()
    with col2:
        if st.session_state.messages:
            note_md = f"# 文献精读笔记：{st.session_state.paper_name}\n\n"
            for m in st.session_state.messages:
                role = "提问" if m["role"] == "user" else "Agent 回答"
                note_md += f"### {role}\n{m['content']}\n\n---\n\n"
            st.download_button("💾 导出笔记", data=note_md, file_name=f"{st.session_state.paper_name}_notes.md", mime="text/markdown", use_container_width=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("traces"):
            render_traces(msg["traces"])

user_input = st.chat_input("针对这篇论文提问，或直接点击左侧快捷精读按钮...")
prompt = quick_prompt or user_input

if prompt:
    if not api_key:
        st.error("请先在左侧边栏填入 DeepSeek API Key。")
    elif not st.session_state.md_text:
        st.warning("请先在左侧上传或选择一篇 PDF 论文。")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            status_box = st.status("Agent 正在思考并检索文献...", expanded=True)
            reply_placeholder = st.empty()
            full_reply = ""
            traces = []
            try:
                agent = build_agent(api_key, st.session_state.md_text, st.session_state.chunks, st.session_state.embeddings, embed_model)
                prev_len = len(st.session_state.lc_messages)
                processed_count = prev_len + 1
                st.session_state.lc_messages.append(("user", prompt))
                final_messages = None
                for mode, data in agent.stream({"messages": st.session_state.lc_messages}, stream_mode=["messages", "values"]):
                    if mode == "messages":
                        msg_chunk, _ = data
                        if getattr(msg_chunk, "type", "") in ("AIMessageChunk", "ai") and msg_chunk.content:
                            if not getattr(msg_chunk, "tool_call_chunks", None):
                                full_reply += msg_chunk.content
                                reply_placeholder.markdown(full_reply + "▌")
                    elif mode == "values":
                        final_messages = data["messages"]
                        new_items = final_messages[processed_count:]
                        processed_count = len(final_messages)
                        for m in new_items:
                            tool_calls = getattr(m, "tool_calls", None)
                            if tool_calls:
                                for tc in tool_calls:
                                    args_str = ", ".join(f"{k}={v!r}" for k, v in tc.get("args", {}).items())
                                    status_box.write(f"🛠️ 调用 `{tc.get('name', '')}({args_str})`")
                                    traces.append({"type": "call", "name": tc.get("name", ""), "args": tc.get("args", {})})
                            elif getattr(m, "type", "") == "tool":
                                status_box.write(f"📄 已获取 `{getattr(m, 'name', '')}` 查证片段")
                                traces.append({"type": "result", "name": getattr(m, "name", ""), "content": m.content})
                status_box.update(label="✅ 检索与查证完成", state="complete", expanded=False)
                if final_messages:
                    st.session_state.lc_messages = final_messages
                    if not full_reply:
                        full_reply = final_messages[-1].content
                reply_placeholder.markdown(full_reply)
                render_traces(traces)
                st.session_state.messages.append({"role": "assistant", "content": full_reply, "traces": traces})
            except Exception as e:
                status_box.update(label="❌ 调用出错", state="error", expanded=False)
                st.session_state.lc_messages.pop()
                st.error(f"调用出错：{e}")
