import os
import json
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv('.env')

# ─────────────────────────────
# MCP servers: local math via uv + fastmcp
# ─────────────────────────────

SERVERS = { 
    "My MCP Server": {
        "transport": "stdio",
        "command": "/Library/Frameworks/Python.framework/Versions/3.13/bin/uv",
        "args": [
            "--directory",
            "/Users/atulyadav/Library/CloudStorage/OneDrive-Personal/01.Learning Repos/10.AGENTICAI",
            "run",
            "fastmcp",
            "run",
            "main.py"
        ]
    },
    "Remote Calculator Server": {
        "transport": "streamable_http",
        "url": "https://penguin-corp.fastmcp.app/mcp"
    }
}

SYSTEM_PROMPT = (
    "You have access to tools. When you choose to call a tool, do not narrate status updates. "
    "After tools run, return only a concise final answer."
)

st.set_page_config(page_title="MCP Chat", page_icon="🧰", layout="centered")
st.title("🧰 MCP Chat")


# Create a single persistent event loop for Streamlit and store it in session_state
if "async_loop" not in st.session_state:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    # allow nested use of the same loop in Streamlit
    import nest_asyncio
    nest_asyncio.apply()
    st.session_state.async_loop = loop

# One-time init
if "initialized" not in st.session_state:
    # Use the persistent loop from session_state
    loop = st.session_state.async_loop

    # 1) LLM
    st.session_state.llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite",
        google_api_key=os.getenv('gemini_api_key'),
        temperature=0.0
    )

    # 2) MCP tools
    st.session_state.client = MultiServerMCPClient(SERVERS)
    tools = loop.run_until_complete(st.session_state.client.get_tools())
    st.session_state.tools = tools
    st.session_state.tool_by_name = {t.name: t for t in tools}

    # 3) Bind tools
    st.session_state.llm_with_tools = st.session_state.llm.bind_tools(tools)

    # 4) Conversation state
    st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]
    st.session_state.initialized = True


# Render chat history (skip system + tool messages; hide intermediate AI with tool_calls)
for msg in st.session_state.history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        # Skip assistant messages that contain tool_calls (intermediate "fetching…")
        if getattr(msg, "tool_calls", None):
            continue
        with st.chat_message("assistant"):
            st.markdown(msg.content)
    # ToolMessage and SystemMessage are not rendered as bubbles

# Chat input
user_text = st.chat_input("Type a message…")
if user_text:
    with st.chat_message("user"):
        st.markdown(user_text)
    st.session_state.history.append(HumanMessage(content=user_text))

    # Get the (persistent) event loop
    loop = st.session_state.async_loop

    # First pass: let the model decide whether to call tools
    first = loop.run_until_complete(
        st.session_state.llm_with_tools.ainvoke(st.session_state.history)
    )
    tool_calls = getattr(first, "tool_calls", None)

    if not tool_calls:
        # No tools → show & store assistant reply
        with st.chat_message("assistant"):
            st.markdown(first.content or "")
        st.session_state.history.append(first)
    else:
        # ── IMPORTANT ORDER ──
        # 1) Append assistant message WITH tool_calls (do NOT render)
        st.session_state.history.append(first)

        # 2) Execute requested tools and append ToolMessages (do NOT render)
        tool_msgs = []
        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    pass
            tool = st.session_state.tool_by_name[name]
            res = loop.run_until_complete(tool.ainvoke(args))
            tool_msgs.append(ToolMessage(tool_call_id=tc["id"], content=json.dumps(res)))

        st.session_state.history.extend(tool_msgs)

        # 3) Final assistant reply using tool outputs → render & store
        final = loop.run_until_complete(
            st.session_state.llm.ainvoke(st.session_state.history)
        )
        with st.chat_message("assistant"):
            st.markdown(final.content or "")
        st.session_state.history.append(AIMessage(content=final.content or ""))