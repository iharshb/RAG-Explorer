import streamlit as st
import tempfile
import json
from typing import List, Dict, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
)
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent
import networkx as nx
import ollama


# ─── CONSTANTS ────────────────────────────────────────────────────────────────

RAG_TYPES = ["Naive RAG", "Advanced RAG", "GraphRAG", "Agentic RAG"]

RAG_INFO = {
    "Naive RAG": {
        "icon": "🔍",
        "color": "#3B82F6",
        "description": "Simple retrieve-then-generate pipeline. Embeds the query, finds top-K most similar chunks by cosine similarity, and passes them directly to the LLM.",
        "pros": ["Fast", "Simple", "Predictable", "Easy to debug"],
        "cons": ["No query optimization", "May retrieve redundant chunks", "No multi-hop reasoning"],
    },
    "Advanced RAG": {
        "icon": "⚡",
        "color": "#F59E0B",
        "description": "Enhances naive RAG with **query rewriting** to clarify intent, **MMR diversity ranking** to avoid redundant chunks, and **contextual compression** to strip irrelevant noise.",
        "pros": ["Better query understanding", "Diverse results via MMR", "Reduced noise in context"],
        "cons": ["Slower — extra LLM calls for rewriting & compression", "More token usage"],
    },
    "GraphRAG": {
        "icon": "🕸️",
        "color": "#8B5CF6",
        "description": "During indexing, builds a **knowledge graph** of entities and relationships extracted by the LLM. Queries traverse the graph to find multi-hop connections between facts.",
        "pros": ["Multi-hop reasoning", "Captures entity relationships", "Better for complex queries"],
        "cons": ["Slow indexing (LLM call per chunk)", "Quality depends on extraction accuracy"],
    },
    "Agentic RAG": {
        "icon": "🤖",
        "color": "#10B981",
        "description": "An LLM **agent** autonomously decides when and how many times to retrieve. It issues multiple targeted searches, evaluates retrieved content, and refines queries iteratively.",
        "pros": ["Adaptive multi-step retrieval", "Handles complex multi-part questions", "Self-correcting"],
        "cons": ["Slowest", "Non-deterministic", "Highest token usage"],
    },
}

LLM_MODELS = [
    "qwen2.5-coder:7b",
    "llama3.2",
    "llama3.1",
    "mistral",
    "gemma2",
    "phi3",
    "deepseek-r1:7b",
    "codellama",
]

EMBEDDING_MODELS = [
    "nomic-embed-text",
    "mxbai-embed-large",
    "all-minilm",
    "nomic-embed-text:v1.5",
]

TEXT_SPLITTER_OPTIONS = {
    "Recursive Character": "recursive",
    "Character": "character",
    "Token (tiktoken)": "token",
}

CHUNKING_STRATEGY_OPTIONS = {
    "Fixed Size (no overlap)": "fixed",
    "Sliding Window (≥50% overlap)": "sliding",
    "Sentence-aware": "sentence",
    "Paragraph-aware": "paragraph",
}

MAX_GRAPH_CHUNKS = 40


# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Explorer",
    page_icon="📚",
    layout="wide",
    menu_items={
        "Get Help": "https://github.com/harshb/rag-learning",
        "Report a bug": "https://github.com/harshb/rag-learning/issues",
        "About": "RAG Explorer — Compare Naive, Advanced, Graph & Agentic RAG strategies using local Ollama models.",
    },
)




# ─── SESSION STATE ────────────────────────────────────────────────────────────

for _k, _v in {
    "vectorstore": None,
    "messages": [],
    "processed_files": [],
    "all_chunks": [],
    "knowledge_graph": None,
    "entity_to_chunks": {},
    "graph_built": False,
    "_prev_rag_type": None,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ─── TEXT SPLITTING ───────────────────────────────────────────────────────────

def build_splitter(splitter_key: str, strategy_key: str, chunk_size: int, chunk_overlap: int):
    if strategy_key == "fixed":
        overlap, seps = 0, ["\n\n", "\n", " ", ""]
    elif strategy_key == "sliding":
        overlap = max(chunk_overlap, chunk_size // 2)
        seps = ["\n\n", "\n", " ", ""]
    elif strategy_key == "sentence":
        overlap, seps = chunk_overlap, [". ", "! ", "? ", "\n", " ", ""]
    else:
        overlap, seps = chunk_overlap, ["\n\n", "\n", ". ", " ", ""]

    if splitter_key == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=overlap, separators=seps
        )
    elif splitter_key == "character":
        sep = "\n\n" if strategy_key == "paragraph" else ". " if strategy_key == "sentence" else "\n"
        return CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap, separator=sep)
    elif splitter_key == "token":
        try:
            return TokenTextSplitter(
                chunk_size=max(10, chunk_size // 4),
                chunk_overlap=max(0, overlap // 4),
            )
        except Exception:
            pass
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)


# ─── OLLAMA MODEL HELPERS ─────────────────────────────────────────────────────

@st.cache_data(ttl=8)
def _get_installed_models() -> set:
    """Return a set of installed Ollama model names (both full and base names)."""
    try:
        names = set()
        for m in ollama.list().models:
            names.add(m.model)               # e.g. "llama3.2:latest"
            names.add(m.model.split(":")[0]) # e.g. "llama3.2"
        return names
    except Exception:
        return set()


def _is_installed(model: str, installed: set) -> bool:
    return model in installed or model.split(":")[0] in installed


def _pull_model(model: str):
    """Pull an Ollama model with a live progress bar."""
    prog = st.progress(0, text=f"Starting pull for **{model}**…")
    try:
        for chunk in ollama.pull(model, stream=True):
            status    = getattr(chunk, "status",    "") or ""
            total     = getattr(chunk, "total",     0)  or 0
            completed = getattr(chunk, "completed", 0)  or 0
            if total > 0:
                pct = min(completed / total, 1.0)
                done_mb  = completed / 1_048_576
                total_mb = total     / 1_048_576
                prog.progress(pct, text=f"⬇️  {model}  {done_mb:.0f} / {total_mb:.0f} MB — {status}")
            else:
                prog.progress(0, text=f"⬇️  {model} — {status}")
        prog.progress(1.0, text=f"✅ **{model}** is ready!")
        _get_installed_models.clear()   # bust cache so status refreshes
        st.rerun()
    except Exception as exc:
        prog.empty()
        st.error(f"Pull failed: {exc}")


def _model_status(model: str, installed: set, key: str):
    """Render an availability badge and optional Pull button below a selectbox."""
    if _is_installed(model, installed):
        st.markdown(
            '<p style="color:#22c55e;font-size:11px;margin:1px 0 0 0;line-height:1">✅ Available</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p style="color:#f59e0b;font-size:11px;margin:1px 0 2px 0;line-height:1">⚠ Not pulled</p>',
            unsafe_allow_html=True,
        )
        safe = model.replace(":", "_").replace(".", "_")
        if st.button("⬇ Pull", key=f"pull_{key}_{safe}", use_container_width=True):
            _pull_model(model)


# ─── DOCUMENT LOADING ─────────────────────────────────────────────────────────

def load_pdfs(files) -> List[Document]:
    docs = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
        loaded = PyPDFLoader(tmp.name).load()
        for d in loaded:
            d.metadata["source_file"] = f.name
        docs.extend(loaded)
    return docs


def create_vectorstore(chunks: List[Document], embed_model: str) -> FAISS:
    return FAISS.from_documents(
        documents=chunks, embedding=OllamaEmbeddings(model=embed_model)
    )


# ─── NAIVE RAG ────────────────────────────────────────────────────────────────

def naive_retrieve(q: str, vs: FAISS, k: int) -> List[Document]:
    return vs.as_retriever(search_type="similarity", search_kwargs={"k": k}).invoke(q)


# ─── ADVANCED RAG ─────────────────────────────────────────────────────────────

def _rewrite_query(q: str, llm) -> str:
    chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Rewrite the query to improve document retrieval. Return ONLY the rewritten query, nothing else."),
            ("human", "{q}"),
        ])
        | llm | StrOutputParser()
    )
    return chain.invoke({"q": q}).strip()


def _compress_docs(docs: List[Document], q: str, llm) -> List[Document]:
    chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Extract only the parts of the text relevant to the question. Reply 'IRRELEVANT' if nothing applies."),
            ("human", "Question: {q}\n\nText:\n{text}"),
        ])
        | llm | StrOutputParser()
    )
    result = []
    for doc in docs:
        out = chain.invoke({"q": q, "text": doc.page_content[:2000]})
        if "IRRELEVANT" not in out.upper():
            result.append(Document(page_content=out, metadata=doc.metadata))
    return result or docs[:2]


def advanced_retrieve(q: str, vs: FAISS, llm, k: int) -> Tuple[List[Document], str]:
    rewritten = _rewrite_query(q, llm)
    docs = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 3, "lambda_mult": 0.6},
    ).invoke(rewritten)
    return _compress_docs(docs, q, llm), rewritten


# ─── GRAPH RAG ────────────────────────────────────────────────────────────────

def _extract_graph_data(text: str, llm) -> Dict:
    prompt = (
        'Extract named entities and their relationships from the text.\n'
        'Return ONLY valid JSON:\n'
        '{"entities": ["entity1", "entity2"], '
        '"relationships": [{"from": "e1", "to": "e2", "relation": "..."}]}\n\n'
        f"Text:\n{text[:700]}"
    )
    try:
        raw = llm.invoke(prompt).content.strip()
        if "```" in raw:
            raw = raw.split("```")[1].lstrip("json").strip()
        i, j = raw.find("{"), raw.rfind("}") + 1
        if i >= 0 and j > i:
            return json.loads(raw[i:j])
    except Exception:
        pass
    return {"entities": [], "relationships": []}


def build_graph(chunks: List[Document], llm, progress_bar=None):
    G = nx.Graph()
    e2c: Dict[str, List[int]] = {}
    process = chunks[:MAX_GRAPH_CHUNKS]

    for idx, chunk in enumerate(process):
        data = _extract_graph_data(chunk.page_content, llm)
        for ent in data.get("entities", []):
            ent = ent.strip().lower()
            if ent:
                G.add_node(ent)
                e2c.setdefault(ent, []).append(idx)
        for rel in data.get("relationships", []):
            src = rel.get("from", "").strip().lower()
            tgt = rel.get("to", "").strip().lower()
            if src and tgt:
                G.add_node(src)
                G.add_node(tgt)
                G.add_edge(src, tgt, relation=rel.get("relation", "related"))
                e2c.setdefault(src, []).append(idx)
                e2c.setdefault(tgt, []).append(idx)
        if progress_bar:
            progress_bar.progress((idx + 1) / len(process))

    return G, e2c


def graph_retrieve(q: str, G, chunks: List[Document], e2c: Dict, llm, k: int) -> List[Document]:
    qdata = _extract_graph_data(q, llm)
    q_ents = [e.strip().lower() for e in qdata.get("entities", [])]

    indices = set()
    nodes = list(G.nodes())
    for qe in q_ents:
        matches = [n for n in nodes if qe in n or n in qe]
        for node in matches:
            indices.update(e2c.get(node, []))
            for nb in G.neighbors(node):
                indices.update(e2c.get(nb, []))

    if not indices:
        return chunks[:k]
    valid = sorted(i for i in indices if i < len(chunks))
    return [chunks[i] for i in valid[: k * 2]][:k]


# ─── AGENTIC RAG ──────────────────────────────────────────────────────────────

def agentic_run(q: str, vs: FAISS, llm, k: int) -> Tuple[str, List[str]]:
    retriever_tool = create_retriever_tool(
        vs.as_retriever(search_kwargs={"k": k}),
        "search_documents",
        "Search uploaded PDF documents for information. Use a clear, specific query.",
    )
    agent = create_agent(
        llm,
        [retriever_tool],
        system_prompt=(
            "You are a helpful PDF assistant. Use search_documents to find information "
            "before answering. Cite source file and page number when available. "
            "If the information is not in the documents, say so clearly."
        ),
    )

    steps, final = [], ""
    for event in agent.stream({"messages": [HumanMessage(content=q)]}):
        if "agent" in event:
            for msg in event["agent"]["messages"]:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        query = tc.get("args", {}).get("query", tc.get("args", {}).get("input", ""))
                        steps.append(f"🔍 **Search:** `{query}`")
                if hasattr(msg, "content") and msg.content:
                    final = msg.content
        elif "tools" in event:
            for msg in event["tools"]["messages"]:
                steps.append(f"📄 **Retrieved:** {len(str(msg.content))} chars")
    return final, steps


# ─── ANSWER GENERATION ────────────────────────────────────────────────────────

_QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful PDF assistant.\n"
        "Answer ONLY from the provided context. Mention source file and page when available.\n"
        "If the answer is not in the context, say: 'I could not find this in the uploaded PDFs.'\n"
        "Do not make up facts.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def _fmt_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[{i}] {d.metadata.get('source_file', '?')} p.{d.metadata.get('page', '?')}\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def _fmt_sources(docs: List[Document]) -> str:
    seen, lines = set(), ["\n\n---\n**Sources**"]
    for d in docs:
        key = f"{d.metadata.get('source_file', '?')}::{d.metadata.get('page', '?')}"
        if key not in seen:
            seen.add(key)
            lines.append(
                f"- **{d.metadata.get('source_file', '?')}**, Page {d.metadata.get('page', '?')}"
            )
    return "\n".join(lines) if len(lines) > 1 else ""


def run_rag(q: str, rag_type: str, llm_model: str, k: int) -> str:
    llm = ChatOllama(model=llm_model, temperature=0.2)
    vs = st.session_state.vectorstore
    qa_chain = _QA_PROMPT | llm | StrOutputParser()

    try:
        if rag_type == "Naive RAG":
            docs = naive_retrieve(q, vs, k)
            return qa_chain.invoke({"context": _fmt_context(docs), "question": q}) + _fmt_sources(docs)

        elif rag_type == "Advanced RAG":
            docs, rewritten = advanced_retrieve(q, vs, llm, k)
            answer = qa_chain.invoke({"context": _fmt_context(docs), "question": q})
            return answer + f"\n\n> 🔄 **Rewritten query:** _{rewritten}_" + _fmt_sources(docs)

        elif rag_type == "GraphRAG":
            if not st.session_state.graph_built:
                return "❌ Knowledge graph not built. Re-process PDFs with **GraphRAG** selected."
            docs = graph_retrieve(
                q,
                st.session_state.knowledge_graph,
                st.session_state.all_chunks,
                st.session_state.entity_to_chunks,
                llm, k,
            )
            return qa_chain.invoke({"context": _fmt_context(docs), "question": q}) + _fmt_sources(docs)

        elif rag_type == "Agentic RAG":
            answer, steps = agentic_run(q, vs, llm, k)
            steps_md = ("\n\n---\n**Agent Trace**\n" + "\n".join(steps)) if steps else ""
            return answer + steps_md

    except Exception as e:
        return (
            f"❌ **Error:** {e}\n\n"
            "Make sure Ollama is running and the selected model is available."
        )

    return "Unknown RAG type."


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

# ─── TITLE ROW ────────────────────────────────────────────────────────────────

st.markdown(
    '<div style="display:flex;align-items:baseline;gap:10px;margin-bottom:2px">'
    '<span style="font-size:20px;font-weight:700;line-height:1.2">📚 RAG Explorer</span>'
    '<span style="font-size:12px;color:#888">Compare RAG strategies · local Ollama models</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ─── RAG TYPE SEGMENTED CONTROL ───────────────────────────────────────────────

_rag_labels = [f"{RAG_INFO[t]['icon']}  {t}" for t in RAG_TYPES]
_label_to_type = {f"{RAG_INFO[t]['icon']}  {t}": t for t in RAG_TYPES}

_prev_rag = st.session_state["_prev_rag_type"]

selected_label = st.segmented_control(
    "RAG Strategy",
    options=_rag_labels,
    default=_rag_labels[0],
    key="rag_sel",
    label_visibility="collapsed",
)
rag_type = _label_to_type.get(selected_label or _rag_labels[0], RAG_TYPES[0])

if _prev_rag is not None and _prev_rag != rag_type:
    st.toast(f"Switched to {rag_type} {RAG_INFO[rag_type]['icon']}", icon="🔄")
    if st.session_state.messages:
        st.session_state.messages.append({
            "role": "divider",
            "content": f"── {RAG_INFO[rag_type]['icon']} Switched to {rag_type} ──",
        })
st.session_state["_prev_rag_type"] = rag_type

# ─── CONFIG ROW ───────────────────────────────────────────────────────────────

_installed = _get_installed_models()

c1, c2, c3, c4 = st.columns(4)
with c1:
    llm_model = st.selectbox("🤖 LLM Model", LLM_MODELS, key="llm_sel")
    _model_status(llm_model, _installed, "llm")
with c2:
    embed_model = st.selectbox("🔢 Embedding", EMBEDDING_MODELS, key="embed_sel")
    _model_status(embed_model, _installed, "embed")
with c3:
    splitter_name = st.selectbox("✂️ Splitter", list(TEXT_SPLITTER_OPTIONS.keys()), key="splitter_sel")
with c4:
    strategy_name = st.selectbox("📐 Strategy", list(CHUNKING_STRATEGY_OPTIONS.keys()), key="strategy_sel")

s1, s2, s3 = st.columns(3)
chunk_size    = s1.number_input("Chunk Size",   min_value=200, max_value=2000, value=800, step=50,  key="csize")
chunk_overlap = s2.number_input("Overlap",      min_value=0,   max_value=500,  value=150, step=25,  key="coverlap")
top_k         = s3.number_input("Top K",        min_value=1,   max_value=10,   value=4,   step=1,   key="topk")

# ─── SIDEBAR: UPLOAD ONLY ─────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="margin-bottom:10px">'
        '<div style="font-size:16px;font-weight:700">📚 RAG Explorer</div>'
        '<div style="font-size:11px;color:#888;margin-top:2px">'
        'Compare RAG strategies with local Ollama models</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**📄 Upload PDFs**")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    process_clicked = st.button("⚙️ Process PDFs", type="primary", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Upload at least one PDF first.")
        elif not _is_installed(embed_model, _get_installed_models()):
            st.error(
                f"Embedding model **{embed_model}** is not pulled. "
                "Select it from the Embedding dropdown and click ⬇ Pull first."
            )
        else:
            splitter = build_splitter(
                TEXT_SPLITTER_OPTIONS[splitter_name],
                CHUNKING_STRATEGY_OPTIONS[strategy_name],
                chunk_size,
                chunk_overlap,
            )
            with st.spinner("Loading PDFs..."):
                docs = load_pdfs(uploaded_files)
            with st.spinner("Splitting into chunks..."):
                chunks = splitter.split_documents(docs)
                st.session_state.all_chunks = chunks
            with st.spinner("Building vector store..."):
                st.session_state.vectorstore = create_vectorstore(chunks, embed_model)

            st.session_state.processed_files = [f.name for f in uploaded_files]
            st.session_state.graph_built = False
            st.session_state.knowledge_graph = None
            st.session_state.entity_to_chunks = {}

            if rag_type == "GraphRAG":
                if len(chunks) > MAX_GRAPH_CHUNKS:
                    st.info(f"Building graph from first {MAX_GRAPH_CHUNKS} of {len(chunks)} chunks.")
                bar = st.progress(0)
                build_llm = ChatOllama(model=llm_model, temperature=0.0)
                G, e2c = build_graph(chunks, build_llm, bar)
                st.session_state.knowledge_graph = G
                st.session_state.entity_to_chunks = e2c
                st.session_state.graph_built = True
                st.success(f"Graph: {G.number_of_nodes()} nodes · {G.number_of_edges()} edges")

            st.success(f"✅ {len(docs)} pages → {len(chunks)} chunks")

    if st.session_state.vectorstore is not None:
        if rag_type == "GraphRAG" and not st.session_state.graph_built:
            st.warning("⚠️ Re-process to build knowledge graph.")
        else:
            st.success("✅ Ready to chat")

    if st.session_state.processed_files:
        st.divider()
        st.markdown("**📁 Processed Files**")
        for name in st.session_state.processed_files:
            st.caption(f"✅ {name}")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ─── RAG INFO CARD (compact, all in one div) ──────────────────────────────────

info  = RAG_INFO[rag_type]
color = info["color"]

pros_html = "".join(
    f'<span style="background:{color}20;color:{color};padding:2px 9px;'
    f'border-radius:20px;font-size:11px;white-space:nowrap">✓ {p}</span> '
    for p in info["pros"]
)
cons_html = "".join(
    f'<span style="background:#f59e0b18;color:#f59e0b;padding:2px 9px;'
    f'border-radius:20px;font-size:11px;white-space:nowrap">⚠ {c}</span> '
    for c in info["cons"]
)

st.markdown(
    f'<div style="border-left:4px solid {color};background:{color}0d;border-radius:0 8px 8px 0;'
    f'padding:9px 14px;margin:2px 0">'
    f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:5px">'
    f'<span style="font-size:16px">{info["icon"]}</span>'
    f'<span style="font-weight:700;color:{color};font-size:14px">{rag_type}</span>'
    f'<span style="color:#aaa;font-size:12px;flex:1;min-width:200px">{info["description"]}</span>'
    f'</div>'
    f'<div style="display:flex;gap:5px;flex-wrap:wrap">{pros_html}{cons_html}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

if rag_type == "GraphRAG" and st.session_state.vectorstore and not st.session_state.graph_built:
    st.warning("Re-process PDFs with **GraphRAG** selected to build the knowledge graph.", icon="⚠️")

# ─── CHAT ─────────────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-size:14px;font-weight:600;color:#ccc;margin:4px 0 2px 0">💬 Chat</div>',
    unsafe_allow_html=True,
)

with st.container(height=330):
    if not st.session_state.messages:
        st.markdown(
            "<div style='text-align:center;color:#444;margin-top:30px;font-size:13px;line-height:2'>"
            "<div style='font-size:28px;margin-bottom:6px'>💬</div>"
            "<strong style='color:#ccc'>No messages yet</strong><br>"
            "<span>① Upload one or more PDFs in the sidebar</span><br>"
            "<span>② Choose your RAG strategy &amp; models above</span><br>"
            "<span>③ Click <strong>⚙ Process PDFs</strong> to index</span><br>"
            "<span>④ Ask any question below</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "divider":
                st.markdown(
                    f"<div style='text-align:center;color:#555;font-size:11px;"
                    f"padding:6px 0;letter-spacing:0.3px'>{msg['content']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    if st.session_state.vectorstore is None:
        answer = "⚠️ Please upload and process PDFs first using the sidebar."
    else:
        with st.spinner(f"{RAG_INFO[rag_type]['icon']} Running {rag_type}..."):
            answer = run_rag(prompt, rag_type, llm_model, top_k)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
