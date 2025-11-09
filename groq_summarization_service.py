"""
Groq Summarization Service
Takes retrieved documents from MCP and generates comprehensive answers using Groq LLM.
Returns ONLY the final answer text.
"""

import os
import json
import logging
from typing import Dict, Any, List
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Configuration
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class DocumentSummarizer:
    """Service for summarizing retrieved documents using Groq LLM."""
    
    def __init__(self, model: str = GROQ_MODEL):
        self.model = model
        self.client = groq_client
        logger.info(f"DocumentSummarizer initialized with model: {model}")
        
    def format_documents(self, documents: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into a readable context string."""
        formatted_docs = []
        for idx, doc in enumerate(documents, 1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            
            doc_text = f"Document {idx}:\n"
            doc_text += f"{content}\n"
            if metadata:
                source = metadata.get("source", "Unknown")
                doc_text += f"[Source: {source}]\n"
            doc_text += "-" * 50
            formatted_docs.append(doc_text)
        
        return "\n\n".join(formatted_docs)
    
    def summarize_single_company(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        company_name: str
    ) -> str:
        """
        Summarize documents from a single company using Groq LLM.
        
        Args:
            query: Original user query
            documents: List of retrieved documents
            company_name: Name of the company (TCS or Infosys)
        
        Returns:
            String containing ONLY the final answer
        """
        print(f"\n{'='*70}")
        print(f"🤖 GROQ SUMMARIZATION - {company_name.upper()}")
        print(f"{'='*70}")
        print(f"Query: {query}")
        print(f"Documents to process: {len(documents)}")
        print(f"Model: {self.model}\n")
        
        try:
            # Format documents
            formatted_docs = self.format_documents(documents)
            
            # Create system prompt
            system_prompt = f"""You are an expert analyst specializing in {company_name}. 
Your task is to provide accurate, comprehensive answers based on the provided documents.

Guidelines:
- Answer the user's question directly and concisely
- Use ONLY information from the provided documents
- If information is insufficient, acknowledge this clearly
- Provide specific details, numbers, or facts when available
- Structure your response clearly with relevant sections if needed
- Be professional and informative
- Do not make up information not present in the documents"""

            # Create user prompt with context
            user_prompt = f"""Based on the following documents about {company_name}, please answer this question:

Question: {query}

Retrieved Documents:
{formatted_docs}

Please provide a comprehensive answer based on these documents."""

            # Call Groq API
            print("⏳ Generating summary with Groq LLM...")
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model,
                temperature=0.3,  # Lower temperature for more focused responses
                max_tokens=2048
            )
            
            summary = chat_completion.choices[0].message.content
            
            print(f"✅ Summary generated successfully!")
            print(f"📊 Tokens used: {chat_completion.usage.total_tokens}\n")
            
            # Return ONLY the summary text
            return summary
            
        except Exception as e:
            import traceback
            error_msg = f"Error summarizing {company_name} documents: {str(e)}"
            logger.error(error_msg)
            print(f"❌ {error_msg}")
            print(traceback.format_exc())
            
            # Return error message as string
            return f"Error generating summary: {error_msg}"
    
    def compare_companies_summary(
        self,
        query: str,
        tcs_data: Dict[str, Any],
        infosys_data: Dict[str, Any]
    ) -> str:
        """
        Create a comparative summary for both TCS and Infosys.
        
        Args:
            query: Original user query
            tcs_data: Retrieved data from TCS knowledge base
            infosys_data: Retrieved data from Infosys knowledge base
        
        Returns:
            String containing ONLY the final comparative answer
        """
        print(f"\n{'='*70}")
        print(f"🤖 GROQ COMPARATIVE ANALYSIS")
        print(f"{'='*70}")
        print(f"Query: {query}")
        print(f"Model: {self.model}\n")
        
        try:
            # Extract documents from the data structure
            tcs_docs = tcs_data.get("documents", [])
            infosys_docs = infosys_data.get("documents", [])
            
            print(f"TCS documents: {len(tcs_docs)}")
            print(f"Infosys documents: {len(infosys_docs)}\n")
            
            # Format documents from both companies
            tcs_formatted = self.format_documents(tcs_docs)
            infosys_formatted = self.format_documents(infosys_docs)
            
            # Create system prompt for comparison
            system_prompt = """You are an expert analyst specializing in comparative analysis of technology companies.
Your task is to provide a balanced, objective comparison based on the provided documents.

Guidelines:
- Compare and contrast the two companies fairly
- Highlight similarities and differences
- Use specific information from the documents
- Structure your comparison clearly (use sections if helpful)
- Be objective and fact-based
- Note when information is missing for one company
- Provide actionable insights from the comparison"""

            # Create user prompt with context
            user_prompt = f"""Please provide a comparative analysis answering this question:

Question: {query}

TCS Documents:
{tcs_formatted}

Infosys Documents:
{infosys_formatted}

Provide a comprehensive comparison addressing the question."""

            # Call Groq API
            print("⏳ Generating comparative analysis with Groq LLM...")
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model,
                temperature=0.3,
                max_tokens=3072
            )
            
            summary = chat_completion.choices[0].message.content
            
            print(f"✅ Comparative analysis generated successfully!")
            print(f"📊 Tokens used: {chat_completion.usage.total_tokens}\n")
            
            # Return ONLY the summary text
            return summary
            
        except Exception as e:
            import traceback
            error_msg = f"Error creating comparison summary: {str(e)}"
            logger.error(error_msg)
            print(f"❌ {error_msg}")
            print(traceback.format_exc())
            
            # Return error message as string
            return f"Error generating comparison: {error_msg}"


# Convenience functions that return only the answer string
def summarize_tcs(query: str, documents: List[Dict[str, Any]]) -> str:
    """Summarize TCS documents and return only the answer."""
    summarizer = DocumentSummarizer()
    return summarizer.summarize_single_company(query, documents, "TCS")


def summarize_infosys(query: str, documents: List[Dict[str, Any]]) -> str:
    """Summarize Infosys documents and return only the answer."""
    summarizer = DocumentSummarizer()
    return summarizer.summarize_single_company(query, documents, "Infosys")


def compare_companies(
    query: str,
    tcs_data: Dict[str, Any],
    infosys_data: Dict[str, Any]
) -> str:
    """Create comparative summary and return only the answer."""
    summarizer = DocumentSummarizer()
    return summarizer.compare_companies_summary(query, tcs_data, infosys_data)

