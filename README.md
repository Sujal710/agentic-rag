# 🤖 Agentic RAG System - TCS & Infosys Knowledge Base

An intelligent Retrieval-Augmented Generation (RAG) system that uses multiple AI models to query and compare knowledge bases for TCS and Infosys companies. Built with FastAPI, featuring a modern web interface and powered by Ollama, MCP, and Groq.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🌟 Features

- **🎯 Intelligent Query Routing**: Automatically selects the appropriate knowledge base (TCS, Infosys, or both)
- **🔍 Vector-Based Retrieval**: Efficient document retrieval using MCP (Model Context Protocol)
- **🤝 Company Comparison**: Compare TCS and Infosys side-by-side on any topic
- **💬 Modern Chat Interface**: Beautiful, responsive web UI with real-time responses
- **🔄 Multi-Model Pipeline**: 
  - **Ollama** for query analysis and tool selection
  - **MCP Server** for vector-based document retrieval
  - **Groq** for final answer generation

## 🏗️ Architecture

```
User Question
     ↓
Frontend (HTML/JS)
     ↓
FastAPI Backend
     ↓
┌─────────────────────────────────────────┐
│  Integrated RAG Pipeline                │
│                                         │
│  1. Ollama LLM                         │
│     └─→ Analyzes query                 │
│     └─→ Selects MCP tool               │
│                                         │
│  2. MCP Server                         │
│     └─→ Retrieves relevant documents   │
│     └─→ From vector database           │
│                                         │
│  3. Groq LLM                           │
│     └─→ Generates comprehensive answer │
│     └─→ Based on retrieved docs        │
└─────────────────────────────────────────┘
     ↓
Final Answer to User
```

## 📋 Prerequisites

- **Python 3.8+**
- **Ollama** (with `gpt-oss:20b-cloud` model)
- **Groq API Key**
- **MCP Server** running on port 8082

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Sujal710/agentic-rag.git
cd agentic-rag
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Start the Services

#### Step 1: Start MCP Server (Port 8082)
```bash
# Start your MCP server
python your_mcp_server.py
```

#### Step 2: Start FastAPI Backend (Port 8000)
```bash
python fastapi_server.py
```

#### Step 3: Access the Application
Open your browser and navigate to:
```
http://localhost:8000/app
```

## 📁 Project Structure

```
agentic-rag/
├── integrated_rag_client.py      # Main RAG client with pipeline logic
├── groq_summarization_service.py # Groq LLM integration for answers
├── fastapi_server.py              # FastAPI backend server
├── frontend.html                  # Web interface
├── .env                           # Environment variables (not in git)
├── .env.example                   # Environment template
├── .gitignore                     # Git ignore rules
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🔧 Configuration

### MCP Server URL
Edit `fastapi_server.py` to change the MCP server URL:
```python
SERVER_URL = "http://localhost:8082/sse"
```

### Port Configuration
- **FastAPI**: Port 8000 (configurable in `fastapi_server.py`)
- **MCP Server**: Port 8082 (must match the server configuration)

## 💡 Usage Examples

### Via Web Interface

1. Open `http://localhost:8000/app`
2. Click on example queries or type your own:
   - "What are TCS's core values?"
   - "Tell me about Infosys services"
   - "Compare the culture of both companies"

### Via API (cURL)

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are TCS core values?"}'
```

### Via Python

```python
import requests

response = requests.post(
    "http://localhost:8000/api/query",
    json={"question": "Compare TCS and Infosys innovation approaches"}
)

print(response.json())
```

## 📡 API Endpoints

### `POST /api/query`
Query the knowledge base

**Request:**
```json
{
  "question": "What are TCS's core values?"
}
```

**Response:**
```json
{
  "status": "success",
  "query": "What are TCS's core values?",
  "tool_used": "query_tcs_knowledge",
  "final_answer": "TCS's core values include..."
}
```

### `GET /health`
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "rag_client_connected": true
}
```

### `GET /docs`
Interactive API documentation (Swagger UI)

Access at: `http://localhost:8000/docs`

## 🛠️ Technologies Used

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Backend** | FastAPI | REST API server |
| **Query Analysis** | Ollama (gpt-oss:20b-cloud) | Natural language understanding & tool selection |
| **Document Retrieval** | MCP Server | Vector-based document search |
| **Answer Generation** | Groq LLM | Final response synthesis |
| **Frontend** | HTML/CSS/JavaScript | User interface |
| **Environment** | Python 3.8+ | Runtime |

## 🎨 Features Breakdown

### 1. Intelligent Tool Selection
The system automatically determines which knowledge base to query:
- Single company queries → Uses specific tool
- Comparison queries → Uses comparison tool
- Ambiguous queries → Asks for clarification

### 2. Vector Retrieval
Efficient document retrieval using semantic search:
- Configurable number of results (k parameter)
- Relevance-based ranking
- Fast retrieval from vector database

### 3. Comprehensive Answers
Groq LLM generates:
- Contextual responses based on retrieved documents
- Side-by-side comparisons for comparison queries
- Properly cited information

### 4. Modern UI
- Responsive design (mobile-friendly)
- Real-time loading indicators
- Chat-style interface
- Example queries for quick testing
- Tool usage badges showing which MCP tool was used

## 🐛 Troubleshooting

### Issue: "RAG client not initialized"
**Solution:** Ensure MCP server is running on port 8082 before starting FastAPI

```bash
# Check if MCP server is running
curl http://localhost:8082/sse
```

### Issue: CORS Errors
**Solution:** CORS is configured to allow all origins in development. For production, update `fastapi_server.py`:

```python
allow_origins=["https://yourdomain.com"]
```

### Issue: Slow Responses
**Possible causes:**
- Ollama model not loaded
- Groq API rate limiting
- Network latency to MCP server

**Solutions:**
- Pre-load Ollama model: `ollama run gpt-oss:20b-cloud`
- Check Groq API status
- Verify MCP server response time

### Issue: Frontend Not Loading
**Solution:** 
- Ensure `frontend.html` exists in the same directory as `fastapi_server.py`
- Access via: `http://localhost:8000/app` (not just `localhost:8000`)

## 📊 Performance

- **Query Analysis**: ~1-2 seconds (Ollama)
- **Document Retrieval**: ~0.5-1 second (MCP)
- **Answer Generation**: ~2-3 seconds (Groq)
- **Total Response Time**: ~4-6 seconds per query

## 🔒 Security Notes

### ⚠️ Important
- **Never commit `.env` file** to version control
- **Rotate API keys** if accidentally exposed
- **Use environment variables** for all secrets
- **Enable HTTPS** in production
- **Restrict CORS origins** in production

### Production Checklist
- [ ] Use HTTPS (SSL/TLS)
- [ ] Restrict CORS to specific domains
- [ ] Add rate limiting
- [ ] Implement authentication
- [ ] Use secure API key storage
- [ ] Enable logging and monitoring

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Requirements

Create `requirements.txt`:

```txt
fastapi==0.104.1
uvicorn[standard]==0.24.0
python-dotenv==1.0.0
mcp>=0.1.0
ollama>=0.1.0
groq>=0.1.0
pydantic==2.5.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Sujal**
- GitHub: [@Sujal710](https://github.com/Sujal710)

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai/) for local LLM inference
- [Groq](https://groq.com/) for fast LLM inference
- [FastAPI](https://fastapi.tiangolo.com/) for the excellent web framework
- [MCP](https://modelcontextprotocol.io/) for the Model Context Protocol

## 🗺️ Roadmap

- [ ] Add conversation history
- [ ] Implement chat export functionality
- [ ] Add more company knowledge bases
- [ ] Support for file uploads (PDF, DOCX)
- [ ] Multi-language support
- [ ] User authentication system
- [ ] Response caching for common queries
- [ ] Advanced analytics dashboard

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Troubleshooting](#-troubleshooting) section
2. Review [closed issues](https://github.com/Sujal710/agentic-rag/issues?q=is%3Aissue+is%3Aclosed)
3. Open a [new issue](https://github.com/Sujal710/agentic-rag/issues/new)

---

⭐ **Star this repository** if you find it helpful!

Made with ❤️ by [Sujal710](https://github.com/Sujal710)
