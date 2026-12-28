from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pathlib import Path
from typing import List 
import asyncio 
#import nest_asyncio 

#nest_asyncio.apply()

load_dotenv()

from pathlib import Path

server_script = (
    Path(__file__).resolve().parent.parent/ "create_mcp_server"/ "research_server.py" 
)

class MCP_ChatBot:
    def __init__(self):
        self.session : ClientSession = None 
        self.client = genai.Client()
        self.available_tools: List[dict] = []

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

            if self.session is None:
                raise RuntimeError("The MCP session is not connected.")

            contents.append(model_content)
            function_responses = []

            for func_call in function_calls:
                result = await self.session.call_tool(
                    func_call.name,
                    arguments = dict(func_call.args or {})
                )

                function_responses.append(
                    genai_types.Part.from_function_response(
                        name=func_call.name,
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

    async def connect_to_server_and_run(self):
        server_params = StdioServerParameters(
            command="uv",
            args=["run" , str(server_script)], # Optional command line args
            env=None, # Optional env vars
        ) 

        async with stdio_client(server_params) as (read, write):
            # the client session is used to initiate the connection and send requests to the server
            async with ClientSession(read, write) as session:
                # initialize the connection (1:1 connection with the server)
                self.session = session
                await session.initialize()
    
                # list available tools
                response = await session.list_tools()
                tools = response.tools
                print(f"\nConnected to the server with tools:", [tool.name for tool in tools])

                self.available_tools = [
                    genai_types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters=tool.input_schema
                     ) for tool in tools
                ]
                # call chat_loop() here....
                await self.chat_loop()
                

async def main():
    chatbot = MCP_ChatBot()
    await chatbot.connect_to_server_and_run()

if __name__ == "__main__":
    asyncio.run(main())
