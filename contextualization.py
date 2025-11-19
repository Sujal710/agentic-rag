# """
# Contextualization Service with MongoDB Storage
# Converts user queries into contextual queries based on conversation history
# Uses Chain-of-Thought reasoning and few-shot prompting with Groq Llama 3.2
# """

# import os
# import logging
# from typing import List, Dict, Any, Optional
# from datetime import datetime
# from pymongo import MongoClient
# from bson import ObjectId
# from groq import Groq
# from dotenv import load_dotenv
# import json
# import re

# load_dotenv()

# # Fix Unicode encoding issues
# logging.getLogger("httpx").setLevel(logging.WARNING)
# logging.getLogger("httpcore").setLevel(logging.WARNING)
# logging.getLogger("urllib3").setLevel(logging.WARNING)
# logging.disable(logging.DEBUG)

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)


# class ConversationContextualizer:
#     """
#     Contextualizes user queries using conversation history stored in MongoDB.
#     Resolves references (this, that, those, it, they) based on chat history.
#     Uses Groq Llama 3.2 for contextualization.
#     """
    
#     def __init__(
#         self,
#         mongo_uri: str = None,
#         db_name: str = "rag_conversations",
#         collection_name: str = "chat_history"
#     ):
#         # MongoDB setup
#         self.mongo_uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://localhost:27017/")
#         self.client = MongoClient(self.mongo_uri)
#         self.db = self.client[db_name]
#         self.collection = self.db[collection_name]
        
#         # Groq client setup
#         self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         self.model = os.getenv("GROQ_CONTEXTUALIZATION_MODEL", "llama-3.2-90b-text-preview")
        
#         logger.info(f"✅ Contextualization service initialized")
#         logger.info(f"📊 MongoDB: {self.mongo_uri}")
#         logger.info(f"🤖 Groq Model: {self.model}")
        
#         # Create index for efficient queries
#         self.collection.create_index([("session_id", 1), ("timestamp", -1)])
    
#     def get_system_prompt(self) -> str:
#         """
#         System prompt for contextualizing queries with few-shot examples.
#         """
#         return """CRITICAL: You are ONLY responsible for rewriting user queries to be self-contained. DO NOT make tool calls or generate JSON with tool_call fields.

# Your ONLY job is to rewrite the user's query by resolving pronouns and references to make it standalone.

# **RULES:**
# 1. If the query is a greeting/farewell or already clear, return it exactly as is.
# 2. For queries with pronouns (this, that, those, it, they, their, he, she), resolve them using conversation history.
# 3. NEVER generate JSON with "tool_call" or "name" fields.
# 4. ONLY return a JSON object with "chain_of_thought" and "contextual_query" fields.
# 5. Preserve the user's exact wording - only replace pronouns/references.
# 6. Keep singular/plural forms, verbs, and question structure identical.

# **CHAIN-OF-THOUGHT PROCESS:**
# 1. Analyze the current query for references (pronouns, demonstratives)
# 2. Look at conversation history to identify what these references point to
# 3. Replace references with specific entities
# 4. Ensure the query is complete and standalone

# **FEW-SHOT EXAMPLES:**

# ---
# Example 1:
# Conversation History:
# - User: "What are TCS's core values?"
# - Assistant: "TCS's core values include integrity, excellence, and respect..."

# Current Query: "What about their services?"

# Chain-of-Thought:
# - "their" refers to TCS (the company discussed previously)
# - The user wants to know about services now
# - Convert "their" to "TCS's" or "TCS"

# Contextual Query: "What services does TCS provide?"

# ---
# Example 2:
# Conversation History:
# - User: "Tell me about Infosys"
# - Assistant: "Infosys is a global technology company..."
# - User: "What are their main offerings?"
# - Assistant: "Infosys offers consulting, digital transformation..."

# Current Query: "Compare those with TCS"

# Chain-of-Thought:
# - "those" refers to Infosys's offerings (from previous turn)
# - User wants comparison with TCS
# - Need to specify what to compare: offerings/services

# Contextual Query: "Compare Infosys's services and offerings with TCS"

# ---
# Example 3:
# Conversation History:
# - User: "What does TCS specialize in?"
# - Assistant: "TCS specializes in IT services, consulting, and business solutions..."

# Current Query: "How is this different from Infosys?"

# Chain-of-Thought:
# - "this" refers to TCS's specializations (IT services, consulting, business solutions)
# - User wants to know differences with Infosys
# - Should create a comparison query

# Contextual Query: "How do TCS's specializations in IT services and consulting differ from Infosys?"

# ---
# Example 4:
# Conversation History:
# - User: "Compare TCS and Infosys culture"
# - Assistant: "TCS culture emphasizes learning... Infosys focuses on innovation..."

# Current Query: "Tell me more about it"

# Chain-of-Thought:
# - "it" is ambiguous - could refer to either company's culture
# - From context, "it" likely refers to the overall comparison
# - Best to expand to both for comprehensive answer

# Contextual Query: "Tell me more about the cultural differences between TCS and Infosys"

# ---
# Example 5:
# Conversation History:
# - User: "What are TCS's revenue numbers?"
# - Assistant: "TCS reported revenues of $27.9 billion in FY2023..."
# - User: "What about Infosys?"
# - Assistant: "Infosys reported $18.2 billion..."

# Current Query: "Which one is better?"

# Chain-of-Thought:
# - "Which one" refers to TCS vs Infosys
# - "better" needs context - likely asking about overall comparison
# - Should create a clear comparison query

# Contextual Query: "Which company is better between TCS and Infosys in terms of overall performance?"

# ---
# Example 6:
# Conversation History:
# - User: "What is TCS known for?"
# - Assistant: "TCS is known for its strong presence in banking and financial services..."

# Current Query: "Do they work with healthcare?"

# Chain-of-Thought:
# - "they" refers to TCS
# - Asking about a different industry (healthcare)
# - Replace pronoun with company name

# Contextual Query: "Does TCS work with healthcare industry?"

# ---
# Example 7:
# Conversation History:
# - User: "Tell me about TCS digital transformation services"
# - Assistant: "TCS offers comprehensive digital transformation services including cloud migration..."

# Current Query: "What are the benefits of this?"

# Chain-of-Thought:
# - "this" refers to TCS digital transformation services
# - User wants to know benefits
# - Make the query explicit

# Contextual Query: "What are the benefits of TCS digital transformation services?"

# ---
# Example 8:
# Conversation History:
# - User: "Compare TCS and Infosys"
# - Assistant: "Here's a comparison: TCS has 600K+ employees, Infosys has 350K+..."

# Current Query: "Which has better growth?"

# Chain-of-Thought:
# - "Which" refers to TCS and Infosys
# - Asking about growth comparison
# - Make companies explicit

# Contextual Query: "Which company has better growth between TCS and Infosys?"

# ---

# **OUTPUT FORMAT:**
# Return ONLY a JSON object with this EXACT structure:
# {
#   "chain_of_thought": "Your reasoning process here",
#   "contextual_query": "The final standalone query here"
# }

# **CRITICAL RULES:**
# 1. ALWAYS return valid JSON with ONLY these two fields
# 2. NEVER include "tool_call", "name", "parameters", or any other fields
# 3. If no references exist and query is already clear, return it as-is
# 4. If history is empty, return the original query
# 5. Focus on clarity and completeness
# 6. Keep the user's intent intact
# 7. Don't add information not implied by the query"""

#     def get_conversation_history(
#         self,
#         session_id: str,
#         limit: int = 5
#     ) -> List[Dict[str, Any]]:
#         """
#         Retrieve recent conversation history for a session.
        
#         Args:
#             session_id: Unique session identifier
#             limit: Number of recent messages to retrieve
        
#         Returns:
#             List of conversation messages ordered by timestamp
#         """
#         try:
#             messages = list(
#                 self.collection.find(
#                     {"session_id": session_id},
#                     {"_id": 0, "role": 1, "content": 1, "timestamp": 1}
#                 )
#                 .sort("timestamp", -1)
#                 .limit(limit * 2)  # Get more to have context
#             )
            
#             # Reverse to get chronological order
#             messages.reverse()
#             return messages
            
#         except Exception as e:
#             logger.error(f"Error retrieving conversation history: {e}")
#             return []
    
#     def save_message(
#         self,
#         session_id: str,
#         role: str,
#         content: str,
#         metadata: Optional[Dict[str, Any]] = None
#     ) -> str:
#         """
#         Save a message to conversation history.
        
#         Args:
#             session_id: Unique session identifier
#             role: 'user' or 'assistant'
#             content: Message content
#             metadata: Additional metadata (optional)
        
#         Returns:
#             Message ID
#         """
#         try:
#             message = {
#                 "session_id": session_id,
#                 "role": role,
#                 "content": content,
#                 "timestamp": datetime.utcnow(),
#                 "metadata": metadata or {}
#             }
            
#             result = self.collection.insert_one(message)
#             return str(result.inserted_id)
            
#         except Exception as e:
#             logger.error(f"Error saving message: {e}")
#             raise
    
#     def format_history_for_prompt(
#         self,
#         history: List[Dict[str, Any]]
#     ) -> str:
#         """Format conversation history for the LLM prompt."""
#         if not history:
#             return "No previous conversation."
        
#         formatted = []
#         for msg in history:
#             role = msg.get("role", "unknown")
#             content = msg.get("content", "")
#             if role == "user":
#                 formatted.append(f"- User: \"{content}\"")
#             elif role == "assistant":
#                 # Truncate long assistant responses
#                 truncated = content[:150] + "..." if len(content) > 150 else content
#                 formatted.append(f"- Assistant: \"{truncated}\"")
        
#         return "\n".join(formatted)
    
#     def contextualize_query(
#         self,
#         current_query: str,
#         session_id: str
#     ) -> Dict[str, Any]:
#         """
#         Contextualize the current query using conversation history.
        
#         Args:
#             current_query: The user's current query
#             session_id: Session identifier for history retrieval
        
#         Returns:
#             Dictionary with contextual_query and metadata
#         """
#         print(f"\n{'='*70}")
#         print("CONTEXTUALIZATION SERVICE")
#         print(f"{'='*70}")
#         print(f"📝 Original Query: {current_query}")
#         print(f"🔑 Session ID: {session_id}")
        
#         try:
#             # Retrieve conversation history
#             history = self.get_conversation_history(session_id, limit=6)
#             print(f"📚 Retrieved {len(history)} messages from history\n")
            
#             # If no history, return original query
#             if not history:
#                 print("ℹ️  No conversation history found - using original query\n")
#                 return {
#                     "contextual_query": current_query,
#                     "chain_of_thought": "No conversation history available.",
#                     "references_resolved": False
#                 }
            
#             # Format history
#             formatted_history = self.format_history_for_prompt(history)
            
#             # Create system prompt
#             system_prompt = self.get_system_prompt()
            
#             # Create user prompt
#             user_prompt = f"""Conversation History:
# {formatted_history}

# Current Query: "{current_query}"

# Please analyze the query and provide the contextualized version following the few-shot examples.

# Remember:
# - Return ONLY a JSON object with "chain_of_thought" and "contextual_query" fields
# - DO NOT include "tool_call" or any other fields
# - If query is already clear, return it as-is"""

#             print("⏳ Analyzing query with Groq LLM...")
            
#             # Prepare messages
#             messages = [
#                 {"role": "system", "content": system_prompt}
#             ]
            
#             # Add conversation history to messages for better context
#             if history:
#                 for msg in history:
#                     messages.append({
#                         "role": msg.get("role", "user"),
#                         "content": msg.get("content", "")
#                     })
            
#             # Add current user prompt
#             messages.append({
#                 "role": "user",
#                 "content": user_prompt
#             })
            
#             # Call Groq API
#             response = self.groq_client.chat.completions.create(
#                 model=self.model,
#                 messages=messages,
#                 temperature=0,
#                 max_tokens=500,
#                 seed=1
#             )
            
#             response_text = response.choices[0].message.content.strip()
            
#             # Parse response
#             # Remove markdown code blocks if present
#             response_text = re.sub(r'```json|```', '', response_text).strip()
            
#             # Find JSON object
#             start_idx = response_text.find('{')
#             end_idx = response_text.rfind('}') + 1
            
#             if start_idx == -1 or end_idx == 0:
#                 logger.warning("No JSON found in response, using original query")
#                 return {
#                     "contextual_query": current_query,
#                     "chain_of_thought": "Failed to parse LLM response",
#                     "references_resolved": False
#                 }
            
#             json_str = response_text[start_idx:end_idx]
#             parsed = json.loads(json_str)
            
#             contextual_query = parsed.get("contextual_query", current_query)
#             cot = parsed.get("chain_of_thought", "")
            
#             # Determine if references were resolved
#             references_resolved = contextual_query.lower() != current_query.lower()
            
#             print(f"✅ Contextualization complete!")
#             print(f"💭 Chain-of-Thought: {cot}")
#             print(f"🎯 Contextual Query: {contextual_query}")
#             print(f"{'='*70}\n")
            
#             return {
#                 "contextual_query": contextual_query,
#                 "chain_of_thought": cot,
#                 "references_resolved": references_resolved,
#                 "original_query": current_query
#             }
            
#         except Exception as e:
#             logger.error(f"Error in contextualization: {e}")
#             import traceback
#             traceback.print_exc()
            
#             # Fallback to original query
#             return {
#                 "contextual_query": current_query,
#                 "chain_of_thought": f"Error: {str(e)}",
#                 "references_resolved": False,
#                 "error": str(e)
#             }
    
#     def clear_session_history(self, session_id: str):
#         """Clear conversation history for a session."""
#         try:
#             result = self.collection.delete_many({"session_id": session_id})
#             logger.info(f"Cleared {result.deleted_count} messages for session {session_id}")
#             return result.deleted_count
#         except Exception as e:
#             logger.error(f"Error clearing session history: {e}")
#             raise
    
#     def get_session_stats(self, session_id: str) -> Dict[str, Any]:
#         """Get statistics for a conversation session."""
#         try:
#             total_messages = self.collection.count_documents({"session_id": session_id})
#             user_messages = self.collection.count_documents({
#                 "session_id": session_id,
#                 "role": "user"
#             })
#             assistant_messages = self.collection.count_documents({
#                 "session_id": session_id,
#                 "role": "assistant"
#             })
            
#             # Get first and last message timestamps
#             first_msg = self.collection.find_one(
#                 {"session_id": session_id},
#                 sort=[("timestamp", 1)]
#             )
#             last_msg = self.collection.find_one(
#                 {"session_id": session_id},
#                 sort=[("timestamp", -1)]
#             )
            
#             return {
#                 "session_id": session_id,
#                 "total_messages": total_messages,
#                 "user_messages": user_messages,
#                 "assistant_messages": assistant_messages,
#                 "first_message_time": first_msg.get("timestamp") if first_msg else None,
#                 "last_message_time": last_msg.get("timestamp") if last_msg else None
#             }
#         except Exception as e:
#             logger.error(f"Error getting session stats: {e}")
#             return {}
    
#     def close(self):
#         """Close MongoDB connection."""
#         self.client.close()
#         logger.info("MongoDB connection closed")


# # Convenience function for standalone use
# def contextualize_query_standalone(
#     query: str,
#     session_id: str,
#     mongo_uri: str = None
# ) -> str:
#     """
#     Standalone function to contextualize a query.
    
#     Args:
#         query: User's query
#         session_id: Session identifier
#         mongo_uri: MongoDB connection string (optional)
    
#     Returns:
#         Contextualized query string
#     """
#     contextualizer = ConversationContextualizer(mongo_uri=mongo_uri)
#     try:
#         result = contextualizer.contextualize_query(query, session_id)
#         return result["contextual_query"]
#     finally:
#         contextualizer.close()


# if __name__ == "__main__":
#     """Test the contextualization service"""
#     import uuid
    
#     # Create test session
#     session_id = f"test_{uuid.uuid4().hex[:8]}"
    
#     print("\n" + "="*70)
#     print("TESTING CONTEXTUALIZATION SERVICE WITH GROQ")
#     print("="*70 + "\n")
    
#     contextualizer = ConversationContextualizer()
    
#     try:
#         # Test 1: First query (no history)
#         print("TEST 1: Query with no history")
#         result1 = contextualizer.contextualize_query(
#             "What are TCS's core values?",
#             session_id
#         )
        
#         # Save to history
#         contextualizer.save_message(session_id, "user", "What are TCS's core values?")
#         contextualizer.save_message(
#             session_id,
#             "assistant",
#             "TCS's core values include integrity, excellence, respect for the individual, and leading change."
#         )
        
#         print("\n" + "-"*70 + "\n")
        
#         # Test 2: Query with pronoun reference
#         print("TEST 2: Query with pronoun reference")
#         result2 = contextualizer.contextualize_query(
#             "What about their services?",
#             session_id
#         )
        
#         contextualizer.save_message(session_id, "user", "What about their services?")
#         contextualizer.save_message(
#             session_id,
#             "assistant",
#             "TCS provides IT services, consulting, and business solutions across various industries."
#         )
        
#         print("\n" + "-"*70 + "\n")
        
#         # Test 3: Comparison with demonstrative
#         print("TEST 3: Query with demonstrative reference")
#         result3 = contextualizer.contextualize_query(
#             "How does this compare to Infosys?",
#             session_id
#         )
        
#         print("\n" + "-"*70 + "\n")
        
#         # Get session stats
#         print("SESSION STATISTICS:")
#         stats = contextualizer.get_session_stats(session_id)
#         print(f"Total messages: {stats['total_messages']}")
#         print(f"User messages: {stats['user_messages']}")
#         print(f"Assistant messages: {stats['assistant_messages']}")
        
#         # Cleanup
#         print(f"\nCleaning up test session...")
#         deleted = contextualizer.clear_session_history(session_id)
#         print(f"Deleted {deleted} messages")
        
#     finally:
#         contextualizer.close()
#         print("\n✅ Test complete!\n")

"""
Contextualization Service with MongoDB Storage
Converts user queries into contextual queries based on conversation history
Uses Chain-of-Thought reasoning and few-shot prompting with Groq Llama 3.2
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from pymongo import MongoClient
from bson import ObjectId
from groq import Groq
from dotenv import load_dotenv
import json
import re

load_dotenv()

# Fix Unicode encoding issues
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.disable(logging.DEBUG)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ConversationContextualizer:
    """
    Contextualizes user queries using conversation history stored in MongoDB.
    Resolves references (this, that, those, it, they) based on chat history.
    Uses Groq Llama 3.2 for contextualization.
    """
    
    def __init__(
        self,
        mongo_uri: str = None,
        db_name: str = "rag_conversations",
        collection_name: str = "chat_history"
    ):
        # MongoDB setup
        self.mongo_uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://localhost:27017/")
        self.client = MongoClient(self.mongo_uri)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]
        
        # Groq client setup
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = os.getenv("GROQ_CONTEXTUALIZATION_MODEL", "llama-3.3-70b-versatile")
        
        logger.info(f"✅ Contextualization service initialized")
        logger.info(f"📊 MongoDB: {self.mongo_uri}")
        logger.info(f"🤖 Groq Model: {self.model}")
        
        # Create index for efficient queries
        self.collection.create_index([("session_id", 1), ("timestamp", -1)])
    
    def get_system_prompt(self) -> str:
        """
        System prompt for contextualizing queries with few-shot examples.
        """
        return """CRITICAL: You are ONLY responsible for rewriting user queries to be self-contained. DO NOT make tool calls or generate JSON with tool_call fields.

Your ONLY job is to rewrite the user's query by resolving pronouns and references to make it standalone.

**RULES:**
1. If the query is a greeting/farewell or already clear, return it exactly as is.
2. For queries with pronouns (this, that, those, it, they, their, he, she), resolve them using conversation history.
3. NEVER generate JSON with "tool_call" or "name" fields.
4. ONLY return a JSON object with "chain_of_thought" and "contextual_query" fields.
5. Preserve the user's exact wording - only replace pronouns/references.
6. Keep singular/plural forms, verbs, and question structure identical.

**CHAIN-OF-THOUGHT PROCESS:**
1. Analyze the current query for references (pronouns, demonstratives)
2. Look at conversation history to identify what these references point to
3. Replace references with specific entities
4. Ensure the query is complete and standalone

**FEW-SHOT EXAMPLES:**

---
Example 1:
Conversation History:
- User: "What are TCS's core values?"
- Assistant: "TCS's core values include integrity, excellence, and respect..."

Current Query: "What about their services?"

Chain-of-Thought:
- "their" refers to TCS (the company discussed previously)
- The user wants to know about services now
- Convert "their" to "TCS's" or "TCS"

Contextual Query: "What services does TCS provide?"

---
Example 2:
Conversation History:
- User: "Tell me about Infosys"
- Assistant: "Infosys is a global technology company..."
- User: "What are their main offerings?"
- Assistant: "Infosys offers consulting, digital transformation..."

Current Query: "Compare those with TCS"

Chain-of-Thought:
- "those" refers to Infosys's offerings (from previous turn)
- User wants comparison with TCS
- Need to specify what to compare: offerings/services

Contextual Query: "Compare Infosys's services and offerings with TCS"

---
Example 3:
Conversation History:
- User: "What does TCS specialize in?"
- Assistant: "TCS specializes in IT services, consulting, and business solutions..."

Current Query: "How is this different from Infosys?"

Chain-of-Thought:
- "this" refers to TCS's specializations (IT services, consulting, business solutions)
- User wants to know differences with Infosys
- Should create a comparison query

Contextual Query: "How do TCS's specializations in IT services and consulting differ from Infosys?"

---
Example 4:
Conversation History:
- User: "Compare TCS and Infosys culture"
- Assistant: "TCS culture emphasizes learning... Infosys focuses on innovation..."

Current Query: "Tell me more about it"

Chain-of-Thought:
- "it" is ambiguous - could refer to either company's culture
- From context, "it" likely refers to the overall comparison
- Best to expand to both for comprehensive answer

Contextual Query: "Tell me more about the cultural differences between TCS and Infosys"

---
Example 5:
Conversation History:
- User: "What are TCS's revenue numbers?"
- Assistant: "TCS reported revenues of $27.9 billion in FY2023..."
- User: "What about Infosys?"
- Assistant: "Infosys reported $18.2 billion..."

Current Query: "Which one is better?"

Chain-of-Thought:
- "Which one" refers to TCS vs Infosys
- "better" needs context - likely asking about overall comparison
- Should create a clear comparison query

Contextual Query: "Which company is better between TCS and Infosys in terms of overall performance?"

---
Example 6:
Conversation History:
- User: "What is TCS known for?"
- Assistant: "TCS is known for its strong presence in banking and financial services..."

Current Query: "Do they work with healthcare?"

Chain-of-Thought:
- "they" refers to TCS
- Asking about a different industry (healthcare)
- Replace pronoun with company name

Contextual Query: "Does TCS work with healthcare industry?"

---
Example 7:
Conversation History:
- User: "Tell me about TCS digital transformation services"
- Assistant: "TCS offers comprehensive digital transformation services including cloud migration..."

Current Query: "What are the benefits of this?"

Chain-of-Thought:
- "this" refers to TCS digital transformation services
- User wants to know benefits
- Make the query explicit

Contextual Query: "What are the benefits of TCS digital transformation services?"

---
Example 8:
Conversation History:
- User: "Compare TCS and Infosys"
- Assistant: "Here's a comparison: TCS has 600K+ employees, Infosys has 350K+..."

Current Query: "Which has better growth?"

Chain-of-Thought:
- "Which" refers to TCS and Infosys
- Asking about growth comparison
- Make companies explicit

Contextual Query: "Which company has better growth between TCS and Infosys?"

---

**OUTPUT FORMAT:**
Return ONLY a JSON object with this EXACT structure:
{
  "chain_of_thought": "Your reasoning process here",
  "contextual_query": "The final standalone query here"
}

**CRITICAL RULES:**
1. ALWAYS return valid JSON with ONLY these two fields
2. NEVER include "tool_call", "name", "parameters", or any other fields
3. If no references exist and query is already clear, return it as-is
4. If history is empty, return the original query
5. Focus on clarity and completeness
6. Keep the user's intent intact
7. Don't add information not implied by the query"""

    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve recent conversation history for a session.
        
        Args:
            session_id: Unique session identifier
            limit: Number of recent messages to retrieve
        
        Returns:
            List of conversation messages ordered by timestamp
        """
        try:
            messages = list(
                self.collection.find(
                    {"session_id": session_id},
                    {"_id": 0, "role": 1, "content": 1, "timestamp": 1}
                )
                .sort("timestamp", -1)
                .limit(limit * 2)  # Get more to have context
            )
            
            # Reverse to get chronological order
            messages.reverse()
            return messages
            
        except Exception as e:
            logger.error(f"Error retrieving conversation history: {e}")
            return []
    
    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save a message to conversation history.
        
        Args:
            session_id: Unique session identifier
            role: 'user' or 'assistant'
            content: Message content
            metadata: Additional metadata (optional)
        
        Returns:
            Message ID
        """
        try:
            message = {
                "session_id": session_id,
                "role": role,
                "content": content,
                "timestamp": datetime.utcnow(),
                "metadata": metadata or {}
            }
            
            result = self.collection.insert_one(message)
            return str(result.inserted_id)
            
        except Exception as e:
            logger.error(f"Error saving message: {e}")
            raise
    
    def format_history_for_prompt(
        self,
        history: List[Dict[str, Any]]
    ) -> str:
        """Format conversation history for the LLM prompt."""
        if not history:
            return "No previous conversation."
        
        formatted = []
        for msg in history:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if role == "user":
                formatted.append(f"- User: \"{content}\"")
            elif role == "assistant":
                # Truncate long assistant responses
                truncated = content[:150] + "..." if len(content) > 150 else content
                formatted.append(f"- Assistant: \"{truncated}\"")
        
        return "\n".join(formatted)
    
    def contextualize_query(
    self,
    current_query: str,
    session_id: str
) -> Dict[str, Any]:
            """
            Contextualize the current query using conversation history.
            
            Args:
                current_query: The user's current query
                session_id: Session identifier for history retrieval
            
            Returns:
                Dictionary with contextual_query and metadata
            """
            print(f"\n{'='*70}")
            print("CONTEXTUALIZATION SERVICE")
            print(f"{'='*70}")
            print(f"📝 Original Query: {current_query}")
            print(f"🔑 Session ID: {session_id}")
            
            try:
                # Retrieve conversation history
                history = self.get_conversation_history(session_id, limit=6)
                print(f"📚 Retrieved {len(history)} messages from history\n")
                
                # If no history, return original query
                if not history:
                    print("ℹ️  No conversation history found - using original query\n")
                    return {
                        "contextual_query": current_query,
                        "chain_of_thought": "No conversation history available.",
                        "references_resolved": False,
                        "original_query": current_query  # ✅ FIX 1: Added this line
                    }
                
                # Format history
                formatted_history = self.format_history_for_prompt(history)
                
                # Create system prompt
                system_prompt = self.get_system_prompt()
                
                # Create user prompt
                user_prompt = f"""Conversation History:
        {formatted_history}

        Current Query: "{current_query}"

        Please analyze the query and provide the contextualized version following the few-shot examples.

        Remember:
        - Return ONLY a JSON object with "chain_of_thought" and "contextual_query" fields
        - DO NOT include "tool_call" or any other fields
        - If query is already clear, return it as-is"""

                print("⏳ Analyzing query with Groq LLM...")
                
                # Prepare messages
                messages = [
                    {"role": "system", "content": system_prompt}
                ]
                
                # Add conversation history to messages for better context
                if history:
                    for msg in history:
                        messages.append({
                            "role": msg.get("role", "user"),
                            "content": msg.get("content", "")
                        })
                
                # Add current user prompt
                messages.append({
                    "role": "user",
                    "content": user_prompt
                })
                
                # Call Groq API
                response = self.groq_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=500,
                    seed=1
                )
                
                response_text = response.choices[0].message.content.strip()
                
                # Parse response
                # Remove markdown code blocks if present
                response_text = re.sub(r'```json|```', '', response_text).strip()
                
                # Find JSON object
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                
                if start_idx == -1 or end_idx == 0:
                    logger.warning("No JSON found in response, using original query")
                    return {
                        "contextual_query": current_query,
                        "chain_of_thought": "Failed to parse LLM response",
                        "references_resolved": False,
                        "original_query": current_query  # ✅ FIX 2: Added this line
                    }
                
                json_str = response_text[start_idx:end_idx]
                parsed = json.loads(json_str)
                
                contextual_query = parsed.get("contextual_query", current_query)
                cot = parsed.get("chain_of_thought", "")
                
                # Determine if references were resolved
                references_resolved = contextual_query.lower() != current_query.lower()
                
                print(f"✅ Contextualization complete!")
                print(f"💭 Chain-of-Thought: {cot}")
                print(f"🎯 Contextual Query: {contextual_query}")
                print(f"{'='*70}\n")
                
                return {
                    "contextual_query": contextual_query,
                    "chain_of_thought": cot,
                    "references_resolved": references_resolved,
                    "original_query": current_query  # ✅ Already present (no change needed)
                }
                
            except Exception as e:
                logger.error(f"Error in contextualization: {e}")
                import traceback
                traceback.print_exc()
                
                # Fallback to original query
                return {
                    "contextual_query": current_query,
                    "chain_of_thought": f"Error: {str(e)}",
                    "references_resolved": False,
                    "error": str(e),
                    "original_query": current_query  # ✅ Already present (no change needed)
                }
    def clear_session_history(self, session_id: str):
        """Clear conversation history for a session."""
        try:
            result = self.collection.delete_many({"session_id": session_id})
            logger.info(f"Cleared {result.deleted_count} messages for session {session_id}")
            return result.deleted_count
        except Exception as e:
            logger.error(f"Error clearing session history: {e}")
            raise
    
    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics for a conversation session."""
        try:
            total_messages = self.collection.count_documents({"session_id": session_id})
            user_messages = self.collection.count_documents({
                "session_id": session_id,
                "role": "user"
            })
            assistant_messages = self.collection.count_documents({
                "session_id": session_id,
                "role": "assistant"
            })
            
            # Get first and last message timestamps
            first_msg = self.collection.find_one(
                {"session_id": session_id},
                sort=[("timestamp", 1)]
            )
            last_msg = self.collection.find_one(
                {"session_id": session_id},
                sort=[("timestamp", -1)]
            )
            
            return {
                "session_id": session_id,
                "total_messages": total_messages,
                "user_messages": user_messages,
                "assistant_messages": assistant_messages,
                "first_message_time": first_msg.get("timestamp") if first_msg else None,
                "last_message_time": last_msg.get("timestamp") if last_msg else None
            }
        except Exception as e:
            logger.error(f"Error getting session stats: {e}")
            return {}
    
    def close(self):
        """Close MongoDB connection."""
        self.client.close()
        logger.info("MongoDB connection closed")


# Convenience function for standalone use
def contextualize_query_standalone(
    query: str,
    session_id: str,
    mongo_uri: str = None
) -> str:
    """
    Standalone function to contextualize a query.
    
    Args:
        query: User's query
        session_id: Session identifier
        mongo_uri: MongoDB connection string (optional)
    
    Returns:
        Contextualized query string
    """
    contextualizer = ConversationContextualizer(mongo_uri=mongo_uri)
    try:
        result = contextualizer.contextualize_query(query, session_id)
        return result["contextual_query"]
    finally:
        contextualizer.close()


