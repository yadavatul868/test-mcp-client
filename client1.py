import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage
import json
import os
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv('.env')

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
        "transport": "streamable_http",  # if this fails, try "sse"
        "url": "https://penguin-corp.fastmcp.app/mcp"
    }
}

async def main():
    
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()


    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    print("Available tools:", named_tools.keys())

    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite",
                                 google_api_key=os.getenv('gemini_api_key'),
                                 temperature=0.0)

    llm_with_tools = llm.bind_tools(tools)

    prompt = "generate a random number between 30 and 50."
    response = await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print("\nLLM Reply:", response.content)
        return

    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        tool_messages.append(ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(result)))
        

    final_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(f"Final response: {final_response.content}")


if __name__ == '__main__':
    asyncio.run(main())