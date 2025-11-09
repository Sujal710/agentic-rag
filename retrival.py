import os
import sys
import json
import logging
from typing import Dict, Any, List
from fastmcp import FastMCP, Context
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Qdrant
from mcp.server.sse import SseServerTransport
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from mcp.server import Server
import uvicorn
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize FastMCP server
mcp = FastMCP(name="company-vector-retrieval-agent")

# Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "nomic-embed-text:latest")

# Global variables for vector stores (initialized once)
embeddings = None
db_tcs = None
db_infosys = None
retriever_tcs = None
retriever_infosys = None


def initialize_vector_stores():
    """Initialize embeddings and vector stores once at startup."""
    global embeddings, db_tcs, db_infosys, retriever_tcs, retriever_infosys
    
    try:
        print("\n" + "="*70)
        print("INITIALIZING VECTOR STORES")
        print("="*70)
        
        # Initialize embeddings
        embeddings = OllamaEmbeddings(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL
        )
        print(f"✅ Embeddings initialized: {OLLAMA_MODEL}")
        
        # Load TCS vector database
        db_tcs = Qdrant.from_existing_collection(
            embedding=embeddings,
            path="tcs_db",
            collection_name="tcs_collection"
        )
        print("✅ TCS vector DB loaded from: tcs_db/")
        
        # Load Infosys vector database
        db_infosys = Qdrant.from_existing_collection(
            embedding=embeddings,
            path="infosys_db",
            collection_name="infosys_collection"
        )
        print("✅ Infosys vector DB loaded from: infosys_db/")
        
        # Create retrievers
        retriever_tcs = db_tcs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        retriever_infosys = db_infosys.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        print("✅ Retrievers created for both TCS and Infosys")
        print("="*70 + "\n")
        
    except Exception as e:
        logger.error(f"Failed to initialize vector stores: {e}")
        import traceback
        traceback.print_exc()
        raise


def serialize_document(doc) -> Dict[str, Any]:
    """Convert LangChain Document to JSON-serializable dictionary."""
    return {
        "content": doc.page_content,
        "metadata": doc.metadata
    }


@mcp.tool
async def query_tcs_knowledge(
    ctx: Context,
    query: str,
    k: int = 5
) -> Dict[str, Any]:
    """
    Query TCS company knowledge base using vector similarity search.
    
    Args:
        query: The question or search query about TCS
        k: Number of most relevant documents to return (default: 5)
    
    Returns:
        Dictionary containing relevant documents and metadata
    """
    print(f"\n{'='*70}")
    print(f"Querying TCS Knowledge Base")
    print(f"{'='*70}")
    print(f"Query: {query}")
    print(f"Top K results: {k}\n")
    
    try:
        # Update retriever k value if specified
        if k != 5:
            global retriever_tcs
            retriever_tcs = db_tcs.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
        
        # Retrieve relevant documents (using invoke instead of deprecated method)
        results = retriever_tcs.invoke(query)
        
        # Serialize results
        serialized_results = [serialize_document(doc) for doc in results]
        
        print(f"[SUCCESS] Found {len(results)} relevant documents\n")
        
        return {
            "message": "TCS query executed successfully",
            "query": query,
            "count": len(serialized_results),
            "documents": serialized_results,
            "company": "TCS",
            "status_code": 200
        }
        
    except Exception as e:
        import traceback
        error_msg = f"Error querying TCS knowledge base: {str(e)}"
        print(f"[ERROR] {error_msg}")
        print(traceback.format_exc())
        return {
            "error": error_msg,
            "traceback": traceback.format_exc(),
            "status_code": 500
        }


@mcp.tool
async def query_infosys_knowledge(
    ctx: Context,
    query: str,
    k: int = 5
) -> Dict[str, Any]:
    """
    Query Infosys company knowledge base using vector similarity search.
    
    Args:
        query: The question or search query about Infosys
        k: Number of most relevant documents to return (default: 5)
    
    Returns:
        Dictionary containing relevant documents and metadata
    """
    print(f"\n{'='*70}")
    print(f"Querying Infosys Knowledge Base")
    print(f"{'='*70}")
    print(f"Query: {query}")
    print(f"Top K results: {k}\n")
    
    try:
        # Update retriever k value if specified
        if k != 5:
            global retriever_infosys
            retriever_infosys = db_infosys.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
        
        # Retrieve relevant documents (using invoke instead of deprecated method)
        results = retriever_infosys.invoke(query)
        
        # Serialize results
        serialized_results = [serialize_document(doc) for doc in results]
        
        print(f"[SUCCESS] Found {len(results)} relevant documents\n")
        
        return {
            "message": "Infosys query executed successfully",
            "query": query,
            "count": len(serialized_results),
            "documents": serialized_results,
            "company": "Infosys",
            "status_code": 200
        }
        
    except Exception as e:
        import traceback
        error_msg = f"Error querying Infosys knowledge base: {str(e)}"
        print(f"[ERROR] {error_msg}")
        print(traceback.format_exc())
        return {
            "error": error_msg,
            "traceback": traceback.format_exc(),
            "status_code": 500
        }


@mcp.tool
async def compare_companies(
    ctx: Context,
    query: str,
    k: int = 3
) -> Dict[str, Any]:
    """
    Query both TCS and Infosys knowledge bases for comparison.
    
    Args:
        query: The question or search query to compare across both companies
        k: Number of most relevant documents to return per company (default: 3)
    
    Returns:
        Dictionary containing results from both companies for comparison
    """
    print(f"\n{'='*70}")
    print(f"Comparing TCS and Infosys Knowledge Bases")
    print(f"{'='*70}")
    print(f"Query: {query}")
    print(f"Top K results per company: {k}\n")
    
    try:
        # We need to query both retrievers directly, not call the tool functions
        # Update retriever k values if needed
        if k != 3:
            global retriever_tcs, retriever_infosys
            retriever_tcs = db_tcs.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
            retriever_infosys = db_infosys.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
        
        # Retrieve from both databases
        tcs_results = retriever_tcs.invoke(query)
        infosys_results = retriever_infosys.invoke(query)
        
        # Serialize results
        tcs_serialized = [serialize_document(doc) for doc in tcs_results]
        infosys_serialized = [serialize_document(doc) for doc in infosys_results]
        
        print(f"[SUCCESS] Found {len(tcs_results)} TCS documents and {len(infosys_results)} Infosys documents\n")
        
        return {
            "message": "Comparison query executed successfully",
            "query": query,
            "tcs": {
                "message": "TCS query executed successfully",
                "query": query,
                "count": len(tcs_serialized),
                "documents": tcs_serialized,
                "company": "TCS",
                "status_code": 200
            },
            "infosys": {
                "message": "Infosys query executed successfully",
                "query": query,
                "count": len(infosys_serialized),
                "documents": infosys_serialized,
                "company": "Infosys",
                "status_code": 200
            },
            "status_code": 200
        }
        
    except Exception as e:
        import traceback
        error_msg = f"Error in comparison query: {str(e)}"
        print(f"[ERROR] {error_msg}")
        return {
            "error": error_msg,
            "traceback": traceback.format_exc(),
            "status_code": 500
        }


# ---------------------- SSE / Starlette Integration ---------------------- #

def create_starlette_app(mcp_server: Server, *, debug: bool = False) -> Starlette:
    """Create Starlette app to serve MCP via SSE."""
    sse = SseServerTransport("/messages/")

    async def handle_sse(request: Request) -> Response:
        """Handle SSE connection - MUST return a Response object"""
        try:
            async with sse.connect_sse(
                request.scope,
                request.receive,
                request._send,  # noqa: SLF001
            ) as (read_stream, write_stream):
                await mcp_server.run(
                    read_stream,
                    write_stream,
                    mcp_server.create_initialization_options(),
                )
            return Response(content="", status_code=200)
        except Exception as e:
            logger.error(f"Error in SSE handler: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(
                {"error": str(e)},
                status_code=500
            )

    async def health_check(request: Request) -> JSONResponse:
        """Health check endpoint."""
        return JSONResponse({
            "status": "healthy",
            "service": "company-vector-retrieval-mcp",
            "protocol": "MCP over SSE",
            "ollama_url": OLLAMA_BASE_URL,
            "ollama_model": OLLAMA_MODEL,
            "companies": ["TCS", "Infosys"]
        })

    return Starlette(
        debug=debug,
        routes=[
            Route("/health", endpoint=health_check, methods=["GET"]),
            Route("/sse", endpoint=handle_sse, methods=["GET"]),
            Mount("/messages/", app=sse.handle_post_message),
        ],
    )


def cleanup_connections():
    """Clean up vector store connections."""
    global db_tcs, db_infosys
    try:
        if db_tcs:
            db_tcs.client.close()
        if db_infosys:
            db_infosys.client.close()
        print("✅ Vector store connections closed properly")
    except Exception as e:
        logger.warning(f"Error during cleanup: {e}")


if __name__ == "__main__":
    import argparse
    import atexit
    
    parser = argparse.ArgumentParser(description='Run MCP Vector Retrieval Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8082, help='Port to listen on')
    args = parser.parse_args()

    # Initialize vector stores at startup
    initialize_vector_stores()
    
    # Register cleanup function
    atexit.register(cleanup_connections)

    print("\n" + "="*70)
    print("STARTING MCP VECTOR RETRIEVAL SERVER")
    print("="*70)
    print(f"Ollama URL: {OLLAMA_BASE_URL}")
    print(f"Ollama Model: {OLLAMA_MODEL}")
    print("\n🔌 MCP Protocol Endpoints:")
    print("  - GET  /sse        - SSE connection endpoint (MCP protocol)")
    print("  - POST /messages/  - MCP message handler")
    print("  - GET  /health     - Health check endpoint")
    print("\n🛠️  Available MCP Tools:")
    print("  1. query_tcs_knowledge")
    print("      • Query TCS company knowledge base")
    print("      • Parameters: query (str), k (int, default=5)")
    print("  2. query_infosys_knowledge")
    print("      • Query Infosys company knowledge base")
    print("      • Parameters: query (str), k (int, default=5)")
    print("  3. compare_companies")
    print("      • Compare both TCS and Infosys on the same query")
    print("      • Parameters: query (str), k (int, default=3)")
    print("\n📚 Example Usage:")
    print("  Query: 'What are the core values of the company?'")
    print("  Query: 'What does the company specialize in?'")
    print("  Query: 'Tell me about company culture'")
    print("="*70 + "\n")

    # Create and run server
    mcp_server = mcp._mcp_server  # noqa: WPS437
    starlette_app = create_starlette_app(mcp_server, debug=True)
    
    try:
        uvicorn.run(starlette_app, host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down server...")
        cleanup_connections()