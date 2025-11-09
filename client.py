"""
Integrated Vector Retrieval Client with Groq Summarization

Flow:
1. User asks a question
2. Ollama LLM selects appropriate MCP tool
3. MCP server retrieves relevant documents
4. Groq LLM generates final answer from retrieved docs
"""

import asyncio
import json
import sys
import logging
import re
from typing import Optional, Dict, Any, List

from mcp import ClientSession
from mcp.client.sse import sse_client
import ollama
from dotenv import load_dotenv

# Import Groq summarization service
from groq_summarization_service import DocumentSummarizer

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VectorQueryGenerator:
    """Generates vector retrieval queries from natural language using Ollama."""
    
    def __init__(self, ollama_base_url=None):
        """Initialize Ollama client"""
        self.ollama_client = ollama.Client()
        print("Ollama Query Generator initialized")
        if ollama_base_url:
            print(f"Ollama URL: {ollama_base_url}")
    
    def get_system_prompt(self):
        """System prompt for vector retrieval query generation."""
        return """You are an intelligent assistant that helps users query company knowledge bases (TCS and Infosys).

You have access to THREE MCP tools for retrieving company information:

1. **query_tcs_knowledge** - Search TCS company knowledge base
   Parameters:
   - query (string, required): The search question about TCS
   - k (integer, optional, default=5): Number of documents to retrieve

2. **query_infosys_knowledge** - Search Infosys company knowledge base
   Parameters:
   - query (string, required): The search question about Infosys
   - k (integer, optional, default=5): Number of documents to retrieve

3. **compare_companies** - Compare both TCS and Infosys on the same topic
   Parameters:
   - query (string, required): The comparison question
   - k (integer, optional, default=3): Number of documents per company

ABSOLUTE RULES:

1. **RESPONSE FORMAT**: Return ONLY a valid JSON object. No markdown, no explanations, no extra text.

2. **TOOL SELECTION**:
   - If user asks about TCS specifically → use query_tcs_knowledge
   - If user asks about Infosys specifically → use query_infosys_knowledge
   - If user asks for comparison or mentions both → use compare_companies
   - If company is not specified, ask for clarification OR choose compare_companies

3. **REQUIRED RESPONSE STRUCTURE**:
{
  "tool_call": {
    "name": "query_tcs_knowledge" | "query_infosys_knowledge" | "compare_companies",
    "parameters": {
      "query": "the actual search query",
      "k": 5
    }
  },
  "reasoning": "brief explanation of why you chose this tool"
}

4. **QUERY FORMULATION**:
   - Keep queries clear and focused
   - Extract the core question from user's input
   - Preserve important context (e.g., "core values", "services", "culture")
   - Don't add unnecessary words

5. **ERROR HANDLING**:
   If you cannot determine which tool to use, return:
{
  "error": "Could not determine appropriate tool",
  "suggestion": "Please specify which company (TCS or Infosys) or ask for comparison",
  "tool_call": null
}

REMEMBER: 
- ALWAYS return valid JSON
- ALWAYS include tool_call (or error with null tool_call)
- Keep queries natural and searchable
- Extract the essence of what user is asking"""

    def call_ollama(self, user_message: str) -> str:
        """Call Ollama API to get response"""
        system_prompt = self.get_system_prompt()
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        try:
            response = self.ollama_client.chat(
                model="gpt-oss:20b-cloud",
                messages=messages,
                stream=False,
                options={"temperature": 0}
            )
            return response['message']['content'].strip()
        except Exception as e:
            raise Exception(f"Ollama API error: {e}")

    def parse_llm_response(self, text: str) -> Dict[str, Any]:
        """Parse LLM response that contains tool call."""
        # Remove markdown code blocks if present
        text = re.sub(r'```json|```', '', text).strip()
        
        try:
            # Find the main JSON object boundaries
            start_idx = text.find('{')
            if start_idx == -1:
                raise ValueError("No JSON object found in response")
            
            # Find the matching closing brace
            brace_count = 0
            end_idx = -1
            in_string = False
            escape_next = False
            
            for i in range(start_idx, len(text)):
                char = text[i]
                
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"':
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
            
            if end_idx == -1:
                raise ValueError("Unbalanced JSON object in response")
            
            json_str = text[start_idx:end_idx]
            response = json.loads(json_str)
            
            # Validate structure
            if "error" in response:
                return response
            
            if "tool_call" not in response:
                raise ValueError("Response missing 'tool_call' field")
            
            tool_call = response.get("tool_call")
            if not tool_call:
                return response  # Error case with null tool_call
            
            if not isinstance(tool_call, dict):
                raise ValueError("tool_call must be a dict object")
            
            valid_tools = ["query_tcs_knowledge", "query_infosys_knowledge", "compare_companies"]
            if tool_call.get("name") not in valid_tools:
                raise ValueError(f"Invalid tool name: {tool_call.get('name')}")
            
            if "parameters" not in tool_call:
                raise ValueError("tool_call missing 'parameters' field")
            
            params = tool_call["parameters"]
            if "query" not in params:
                raise ValueError("tool_call parameters missing 'query' field")
            
            return response
                
        except json.JSONDecodeError as e:
            error_msg = f"JSON decode error: {e}\nResponse: {text[:500]}..."
            logger.error(error_msg)
            raise ValueError(f"LLM response is not valid JSON. {error_msg}")
        
        except ValueError as ve:
            logger.error(str(ve))
            raise ve
        
        except Exception as e:
            logger.error(f"Unexpected error parsing LLM response: {e}")
            raise ValueError(f"Failed to parse LLM response: {e}")

    def generate_tool_call(self, question: str) -> Optional[Dict[str, Any]]:
        """Generate tool call from natural language question."""
        print(f"\n{'='*70}")
        print("STEP 1: ANALYZING USER QUERY")
        print(f"{'='*70}")
        print(f"User Question: {question}\n")
        
        llm_response = ""
        try:
            print("⏳ Analyzing question and selecting appropriate tool...")
            llm_response = self.call_ollama(question)
            
            # Parse the response
            parsed_response = self.parse_llm_response(llm_response)
            
            if "error" in parsed_response:
                print(f"⚠️  {parsed_response['error']}")
                if "suggestion" in parsed_response:
                    print(f"💡 Suggestion: {parsed_response['suggestion']}")
                return None
            
            tool_call = parsed_response.get("tool_call")
            reasoning = parsed_response.get("reasoning", "No reasoning provided")
            
            if tool_call:
                print(f"✅ Tool Selected: {tool_call['name']}")
                print(f"📝 Reasoning: {reasoning}")
                print(f"🔍 Search Query: {tool_call['parameters']['query']}")
                print(f"📊 Results to retrieve: {tool_call['parameters'].get('k', 5)}")
            
            return parsed_response
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Parsing/Extraction Error: {e}")
            print(f"❌ ERROR: {e}")
        except Exception as e:
            logger.error(f"General Error: {e}")
            print(f"❌ ERROR: {e}")
        return None


class IntegratedRAGClient:
    """
    Integrated RAG Client with Groq Summarization
    
    Complete flow:
    1. Ollama analyzes query and selects MCP tool
    2. MCP server retrieves relevant documents
    3. Groq LLM generates comprehensive answer
    """
    
    def __init__(self):
        # Initialize LLM query generator (Ollama)
        self.query_generator = VectorQueryGenerator()
        
        # Initialize Groq summarizer
        self.summarizer = DocumentSummarizer()
        
        # Initialize MCP session
        self.session: Optional[ClientSession] = None
        
        logger.info("Integrated RAG Client initialized")

    async def connect_to_sse_server(self, server_url: str):
        """Connect to an MCP server running with SSE transport"""
        logger.info(f"Connecting to MCP server at {server_url}")
        
        # Create SSE client with 10-minute timeout
        self._streams_context = sse_client(url=server_url, timeout=600.0)
        streams = await self._streams_context.__aenter__()

        self._session_context = ClientSession(*streams)
        self.session: ClientSession = await self._session_context.__aenter__()

        await self.session.initialize()

        print("\n" + "="*70)
        print("✅ INTEGRATED RAG CLIENT INITIALIZED")
        print("="*70)
        response = await self.session.list_tools()
        tools = response.tools
        print(f"🔧 MCP Tools: {[tool.name for tool in tools]}")
        print(f"🤖 Summarization: Groq ({self.summarizer.model})")
        print("="*70 + "\n")

    async def cleanup(self):
        """Properly clean up the session and streams"""
        if hasattr(self, '_session_context') and self._session_context:
            await self._session_context.__aexit__(None, None, None)
        if hasattr(self, '_streams_context') and self._streams_context:
            await self._streams_context.__aexit__(None, None, None)

    async def disconnect(self):
        """Disconnect from MCP server"""
        await self.cleanup()

    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a natural language query end-to-end with Groq summarization.
        
        Flow:
        1. Ollama LLM analyzes question and selects appropriate tool
        2. Execute the selected tool via MCP to retrieve documents
        3. Groq LLM generates final comprehensive answer
        4. Return formatted results
        """
        try:
            # STEP 1: Generate tool call using Ollama
            result = self.query_generator.generate_tool_call(query)
            
            if not result or not result.get("tool_call"):
                return {
                    "error": "Could not determine appropriate tool for query",
                    "query": query,
                    "status": "failed"
                }
            
            tool_call = result["tool_call"]
            
            # STEP 2: Execute the tool via MCP to retrieve documents
            print(f"\n{'='*70}")
            print("STEP 2: RETRIEVING DOCUMENTS FROM VECTOR DB")
            print(f"{'='*70}")
            print(f"🔧 Calling MCP Tool: {tool_call['name']}")
            print(f"📝 Parameters: {json.dumps(tool_call['parameters'], indent=2)}\n")
            
            tool_name = tool_call["name"]
            tool_params = tool_call["parameters"]
            
            # Call the MCP tool
            print("⏳ Querying vector database...")
            mcp_result = await self.session.call_tool(
                tool_name,
                tool_params
            )
            
            # Parse retrieval result
            if not mcp_result or not mcp_result.content or len(mcp_result.content) == 0:
                return {
                    "error": "No content in response from tool",
                    "status": "failed"
                }
            
            result_text = mcp_result.content[0].text
            tool_result = json.loads(result_text)
            
            print(f"✅ Documents retrieved successfully")
            
            # STEP 3: Summarize with Groq LLM
            print(f"\n{'='*70}")
            print("STEP 3: GENERATING ANSWER WITH GROQ LLM")
            print(f"{'='*70}\n")
            
            # STEP 3: Summarize with Groq LLM
            print(f"\n{'='*70}")
            print("STEP 3: GENERATING ANSWER WITH GROQ LLM")
            print(f"{'='*70}\n")
            
            # Determine which summarization function to use
            if tool_name == "compare_companies":
                # Extract TCS and Infosys data
                tcs_data = tool_result.get("tcs", {})
                infosys_data = tool_result.get("infosys", {})
                
                print(f"📘 TCS documents: {len(tcs_data.get('documents', []))}")
                print(f"📗 Infosys documents: {len(infosys_data.get('documents', []))}\n")
                
                # Generate comparative summary - returns just the answer string
                final_answer = self.summarizer.compare_companies_summary(
                    query=query,
                    tcs_data=tcs_data,
                    infosys_data=infosys_data
                )
                
                # Display the answer
                self._display_final_answer(query, final_answer, "comparison")
                
            else:
                # Single company query
                company = tool_result.get("company", "Unknown")
                documents = tool_result.get("documents", [])
                
                print(f"📄 Processing {len(documents)} documents from {company}\n")
                
                # Generate summary - returns just the answer string
                final_answer = self.summarizer.summarize_single_company(
                    query=query,
                    documents=documents,
                    company_name=company
                )
                
                # Display the answer
                self._display_final_answer(query, final_answer, company)
            
            return {
                "status": "success",
                "query": query,
                "tool_used": tool_name,
                "final_answer": final_answer
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            import traceback
            traceback.print_exc()
            return {
                "error": str(e),
                "query": query,
                "status": "failed"
            }

    def _display_final_answer(self, query: str, answer: str, context: str):
        """Display the final answer in a nice format."""
        print(f"\n{'='*70}")
        print("📝 FINAL ANSWER")
        print(f"{'='*70}")
        print(f"Question: {query}")
        if context != "comparison":
            print(f"Company: {context}")
        print(f"{'='*70}\n")
        print(answer)
        print(f"\n{'='*70}\n")


async def main():
    """Main function to run the integrated RAG client."""
    
    # Server URL
    SERVER_URL = "http://localhost:8082/sse"
    
    # Initialize client
    client = IntegratedRAGClient()
    
    try:
        # Connect to MCP server
        await client.connect_to_sse_server(SERVER_URL)
        
        print("\n" + "="*70)
        print("🚀 INTEGRATED RAG CLIENT - READY")
        print("="*70)
        print("Ask questions about TCS or Infosys!")
        print("\nExamples:")
        print("  💼 'What are TCS's core values?'")
        print("  🏢 'Tell me about Infosys services'")
        print("  📊 'Compare the culture of both companies'")
        print("  🌟 'What does TCS specialize in?'")
        print("\nType 'quit' or 'exit' to stop")
        print("="*70 + "\n")
        
        # Interactive query loop
        while True:
            try:
                query = input("💬 Your question: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if not query:
                    continue
                
                # Process the query through the complete pipeline
                await client.process_query(query)
                
                print("\n" + "-"*70 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except EOFError:
                break
    
    finally:
        # Cleanup
        await client.disconnect()
        print("✅ Disconnected from server")


if __name__ == "__main__":
    asyncio.run(main())