from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pathlib import Path
from typing import List, Dict, TypedDict 
from contextlib import AsyncExitStack
import json
import asyncio 
#import nest_asyncio 

#nest_asyncio.apply()

load_dotenv()

from pathlib import Path

server_script = (
    Path(__file__).resolve().parent.parent/ "create_mcp_server"/ "research_server.py" 
)

class ToolDefinition(TypedDict):
    name: str 
    description: str 
    input_schema: dict

class MCP_ChatBot:
    def __init__(self):
        self.sessions : List[ClientSession] = [] # list of all sessions
        self.exit_stack = AsyncExitStack()
        self.client = genai.Client()
        self.available_tools: List[ToolDefinition] = [] # list of all tools
        self.tool_to_session: Dict[str, ClientSession] = {} # particlular session a tool is realted to

    async def connect_to_server(self, server_name: str, server_config: dict) -> None:
        """Connect to a single MCP server."""
        try:
            # Use AsyncExitStack to manage connections to read and write as well as managing the entire connection  to the session
            if server_name == "research":
                server_config["args"] = ["run", str(server_script)]
            
            server_params =  StdioServerParameters(**server_config)
            stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            read, write = stdio_transport
            session = await self.exit_stack.enter_async_context(ClientSession(read, write))
            
            # initialize session
            await session.initialize()
            self.sessions.append(session)

            # List available tools for this session
            response = await session.list_tools()
            tools = response.tools
            print(f"\nConnected to the server {server_name} with tools:", [tool.name for tool in tools])

            for tool in tools:

                self.tool_to_session[tool.name] = session

                input_schema = dict(tool.input_schema)
                input_schema.pop("$schema", None)
                val = input_schema.get("properties", {}).get("depth", {}).get("exclusiveMinimum", None)
                if isinstance(val, int):
                    input_schema["properties"]["depth"].pop("exclusiveMinimum")

                self.available_tools.append(
                    genai_types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters=input_schema
                    )
                )

        except Exception as e:
            print(f"Failed to connect to server {server_name}: {e}")
    
    async def connect_to_servers(self):
        """Connect to all configured MCP servers."""
        try:
            with open("server_config.json", "r") as file:
                data = json.load(file)

            servers = data.get("mcpServers", {})

            for server_name, server_config in servers.items():
                await self.connect_to_server(server_name, server_config)
        except Exception as e:
            print(f"Error loading server configuration: {e}") 
            raise

    
    async def process_query(self, query:str):

        contents = [
            genai_types.Content(
                role="user",
                parts= [genai_types.Part.from_text(text=query)]
                )]

        tools = [genai_types.Tool(function_declarations=self.available_tools)]
        config = genai_types.GenerateContentConfig(tools=tools)

        while True:
            response = await self.client.aio.models.generate_content(
                    model="gemini-4-hydrogen",
                    config=config,
                    contents=contents
                )

            if not response.candidates:
                raise RuntimeError("Gemini returned no response candidates.")

            model_content = response.candidates[0].content
            if model_content is None:
                raise RuntimeError("Gemini returned a candidate without content.")

            parts = model_content.parts or [] 
            for part in parts:
                if part.text:
                    print(part.text)

            function_calls = [
                part.function_call for part in parts if part.function_call is not None
            ]

            if not function_calls:
                return


            contents.append(model_content)
            function_responses = []

            for func_call in function_calls:
                tool_name = func_call.name 
                if not tool_name:
                    raise RuntimeError("Gemini returned a function call without a name.")

                session = self.tool_to_session.get(tool_name)
                if session is None:
                    raise RuntimeError(f"No MCP session is registered for tool {tool_name}.")


                result = await session.call_tool(
                    tool_name,
                    arguments = dict(func_call.args or {})
                )

                function_responses.append(
                    genai_types.Part.from_function_response(
                        name=tool_name,
                        response=result.model_dump(
                            mode="json",
                            by_alias=True,
                            exclude_none=True
                        )
                    )
                )

                contents.append(
                    genai_types.Content(
                    role="user",
                    parts=function_responses,
                    )
                )
        

    async def chat_loop(self):
        """Run an inetractive chat loop"""
        print("\nMCP Chatbot server started!")
        print("Type your queries or quit to exit.")
        
        while True:
            try:
                query = input("\nQuery: ").strip()
                if query.lower() == "quit":
                    break
    
                await self.process_query(query)
                print("\n")
            
            except Exception as e:
                print(f"\nError: {str(e)}") 

    async def cleanup(self):
        """Cleanly close all resources using AsyncExitStack."""
        await self.exit_stack.aclose()

    
                

async def main():
    chatbot = MCP_ChatBot()
    
    # for model in chatbot.client.models.list():
    #     print(model.name, model.supported_actions)
    
    try:
        await chatbot.connect_to_servers()
        await chatbot.chat_loop()
    finally:
        pass
    await chatbot.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
