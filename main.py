"""
FastAPI Backend for Integrated RAG Client
Provides REST API endpoints for querying TCS/Infosys knowledge bases
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import asyncio
import json
import logging
from contextlib import asynccontextmanager
import uuid
# Import your RAG client
from client import IntegratedRAGClient
from contextualization import ConversationContextualizer
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global RAG client instance
rag_client: Optional[IntegratedRAGClient] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for FastAPI app"""
    global rag_client
    
    # Startup: Initialize and connect RAG client
    logger.info("🚀 Starting up RAG service...")
    rag_client = IntegratedRAGClient()
    
    try:
        SERVER_URL = "http://localhost:8082/sse"
        await rag_client.connect_to_sse_server(SERVER_URL)
        logger.info("✅ RAG client connected successfully")
    except Exception as e:
        logger.error(f"❌ Failed to connect RAG client: {e}")
        raise
    
    yield
    
    # Shutdown: Cleanup
    logger.info("🛑 Shutting down RAG service...")
    if rag_client:
        await rag_client.disconnect()
    logger.info("✅ RAG client disconnected")

# Initialize FastAPI app
app = FastAPI(
    title="Integrated RAG API",
    description="Query TCS and Infosys knowledge bases with AI-powered retrieval",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class QueryRequest(BaseModel):
    question: str
    stream: Optional[bool] = False

class QueryResponse(BaseModel):
    status: str
    query: str
    tool_used: Optional[str] = None
    final_answer: Optional[str] = None
    error: Optional[str] = None

# API Endpoints
@app.get("/")
async def root():
    """Root endpoint - serves the frontend"""
    return {
        "message": "Integrated RAG API",
        "status": "running",
        "endpoints": {
            "query": "/api/query",
            "health": "/health",
            "frontend": "/app"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_client_connected": rag_client is not None
    }

@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """
    Query the knowledge base with a natural language question
    
    Examples:
    - "What are TCS's core values?"
    - "Tell me about Infosys services"
    - "Compare the culture of both companies"
    """
    if not rag_client:
        raise HTTPException(
            status_code=503,
            detail="RAG client not initialized"
        )
    
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        logger.info(f"Processing query: {request.question}")
        session_id = f"test_{uuid.uuid4().hex[:8]}"
        contextualizer = ConversationContextualizer()
        # Process the query through RAG pipeline
        result1 = contextualizer.contextualize_query(request.question, session_id)
        
        print(f"  Contextual query: {result1['contextual_query']}")
        
        # Save original user query and contextual query as assistant response
        contextualizer.save_message(session_id, "user", result1['contextual_query'])

        result = await rag_client.process_query(result1['contextual_query'])
        
        if result.get("status") == "failed":
            return QueryResponse(
                status="failed",
                query=request.question,
                error=result.get("error", "Unknown error occurred")
            )
        contextualizer.save_message(
            session_id,
            "assistant",
            result.get("final_answer", "")
        )
        return QueryResponse(
            status="success",
            query=request.question,
            tool_used=result.get("tool_used"),
            final_answer=result.get("final_answer")
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )

@app.post("/api/query/stream")
async def query_knowledge_base_stream(request: QueryRequest):
    """
    Stream the query response (for real-time updates in UI)
    """
    if not rag_client:
        raise HTTPException(
            status_code=503,
            detail="RAG client not initialized"
        )
    
    async def event_generator():
        try:
            # Send initial event
            yield f"data: {json.dumps({'type': 'start', 'query': request.question})}\n\n"
            
            # Process query
            result = await rag_client.process_query(request.question)
            
            # Send result
            yield f"data: {json.dumps({'type': 'result', 'data': result})}\n\n"
            
            # Send completion
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )

@app.get("/app", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML page"""
    try:
        # Read with UTF-8 encoding to handle special characters
        with open("frontend.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Frontend not found</h1><p>Please create frontend.html in the same directory</p>",
            status_code=404
        )
    except Exception as e:
        logger.error(f"Error reading frontend.html: {e}")
        return HTMLResponse(
            content=f"<h1>Error loading frontend</h1><p>{str(e)}</p>",
            status_code=500
        )

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors"""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Endpoint not found",
            "path": str(request.url.path),
            "available_endpoints": [
                "/",
                "/api/query",
                "/health",
                "/app",
                "/docs"
            ]
        }
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors"""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc)
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print("🚀 STARTING INTEGRATED RAG API SERVER")
    print("="*70)
    print("📍 API Server: http://localhost:8000")
    print("🌐 Frontend: http://localhost:8000/app")
    print("📚 API Docs: http://localhost:8000/docs")
    print("="*70 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )