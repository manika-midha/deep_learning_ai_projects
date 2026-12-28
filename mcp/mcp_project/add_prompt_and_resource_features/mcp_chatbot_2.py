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

# server_script = (
#     Path(__file__).resolve().parent/ "research_server_prompt_resource.py" 
# )


class MCP_ChatBot:
    def __init__(self):
        
        self.exit_stack = AsyncExitStack()
        self.client = genai.Client()
        self.available_tools = [] # list of all tools
        self.available_prompts = [] # prompts list for quick display
        self.sessions = {} # sessions dict maps tool/ prompt names or resource URIs to MCP client sessions
        

    async def connect_to_server(self, server_name: str, server_config: dict) -> None:
        """Connect to a single MCP server."""
        try:
            # Use AsyncExitStack to manage connections to read and write as well as managing the entire connection  to the session
            # if server_name == "research":
            #     server_config["args"] = ["run", str(server_script)]
            
            server_params =  StdioServerParameters(**server_config)
            stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            read, write = stdio_transport
            session = await self.exit_stack.enter_async_context(ClientSession(read, write))
            
            # initialize session
            await session.initialize()

            try:
                # list available tools
                response = await session.list_tools()
                tools = response.tools
                print(f"\nConnected to the server {server_name} with tools:", [tool.name for tool in tools])
    
                for tool in tools:
    
                    self.sessions[tool.name] = session
    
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
    
                
                # list available prompts 
                # list_prompts() is optional in MCP.
                prompts_response = await session.list_prompts()
                if prompts_response and prompts_response.prompts:
                    for prompt in prompts_response.prompts:
                        self.sessions[prompt.name] = session
                        self.available_prompts.append(prompt)
                        
                
                # list available resources
                resources_response = await session.list_resources()
                if resources_response and resources_response.resources:
                    for resource in resources_response.resources:
                        resource_uri = str(resource.uri)
                        self.sessions[resource_uri] = session
                
            except Exception as e:
                print(f"Error {e}")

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

                session = self.sessions.get(tool_name)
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

    async def get_resource(self, resource_uri):
        session = self.sessions.get(resource_uri)

        # Fallback for papers URIs - try any papers resource session
        if not session and resource_uri.startswith("papers://"):
            for uri, sess in self.sessions.items():
                if uri.startswith("papers://"):
                    session = sess
                    break 

        if not session:
            print(f"Resource {resource_uri} not found.")
            return

        try:
            result = await session.read_resource(uri=resource_uri) 
            if result and result.contents:
                print(f"\n Resource: {resource_uri}")
                print("Content:")
                print(result.contents[0].text)
            else:
                print("No content available")
        except Exception as e:
            print(f"Error: {e}")


    async def list_prompts(self):
        """List all available prompts"""

        if not self.available_prompts:
            print("No prompts available")
            return

        print("\nAvailable prompts:")
        for prompt in self.available_prompts:
            print(f"- {prompt.name} : {prompt.description}")
            prompt_args = prompt.arguments
            if prompt_args:
                print("Arguments: ")
                for arg in prompt_args:
                    arg_name = arg.name if hasattr(arg, "name") else arg.get("name", "")
                    print(f" - {arg_name}")

    async def execute_prompt(self, prompt_name, args):
        """Execute a prompt with the given args"""
        session = self.sessions.get(prompt_name)
        if not session:
            print(f"Prompt {prompt_name} not found.")
            return

        try:
            result = await session.get_prompt(prompt_name, arguments=args)
            if result and result.messages:
                prompt_content = result.messages[0].content

                # extract text from content
                if isinstance(prompt_content, str):
                    text = prompt_content.text
                elif hasattr(prompt_content, "text"):
                    text = prompt_content.text
                else:
                    # handle list of content items
                    for item in prompt_content:
                        if hasattr(item, "text"):
                            text += item.text
                        else:
                            text += str(item)

                print(f"\nExecuting prompt - {prompt_name}...")
                await self.process_query(text)
        except Exception as e:
            print(f"Error: {e}")
        

    async def chat_loop(self):
        """Run an inetractive chat loop"""
        print("\nMCP Chatbot server started!")
        print("Type your queries or quit to exit.")
        print("Use @folders to see available topics")
        print("Use @<topic> to search for papers in that topic")
        print("Use /prompts to list available prompts")
        print("Use /prompt <name> <args1=value1> to execute a prompt")
        
        while True:
            try:
                query = input("\nQuery: ").strip()
                if query.lower() == "quit":
                    break

                # Check for @resource syntax first
                # interact with the resources using the @ character
                if query.startswith("@"):
                    # remove @ sign
                    topic = query[1:]
                    
                    # Users can use the command @folders to see available topics
                    if topic == "folders":
                        resource_uri = "papers://folders"
                    else:
                        # Users can use the command @topic to get papers info under that topic
                        resource_uri = f"papers://{topic}"

                    await self.get_resource(resource_uri)
                    continue

                # Check for /command syntax
                elif query.startswith("/"):
                    parts = query.split()
                    print(f"parts are {parts}")
                    command = parts[0].lower()

                    # Users can use the command /prompts to list the available prompts
                    if command == "/prompts":
                        await self.list_prompts()

                    # Users can use the command /prompt <name> <arg1=value1> to invoke a particular prompt
                    elif command == "/prompt":
                        if len(parts) < 2:
                            print(f"Usage: /prompt <name> <arg1=value1> <arg2=value2>")
                            continue

                        prompt_name = parts[1]
                        args = {}

                        for arg in parts[2:]:
                            if "=" in arg:
                                key, val = arg.split("=", 1)
                                args[key] = val

                        await self.execute_prompt(prompt_name, args)

                    else:
                        print(f"Unknown command - {command}")
                    continue

                await self.process_query(query)
            
            except Exception as e:
                print(f"\nError: {str(e)}") 

    async def cleanup(self):
        """Cleanly close all resources using AsyncExitStack."""
        await self.exit_stack.aclose()

    
async def main():
    chatbot = MCP_ChatBot()
    
    try:
        await chatbot.connect_to_servers()
        await chatbot.chat_loop()
    finally:
        await chatbot.cleanup()
    

if __name__ == "__main__":
    asyncio.run(main())
