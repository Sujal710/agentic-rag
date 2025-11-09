import json
from langchain.schema import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Qdrant


def load_jsons(file_path):
    """Load JSON and convert to LangChain Document objects."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    docs = [
        Document(
            page_content=item["content"],              # text we embed
            metadata={                                 # store full details
                "company": item.get("company"),
                "source": item.get("source"),
                "scraped_at": item.get("scraped_at"),
                "char_count": item.get("char_count"),
            }
        )
        for item in data
    ]

    print(f"✅ Loaded {len(docs)} documents from {file_path}")
    return docs


# -------- LOAD JSON FILES ----------
tcs_docs = load_jsons(r"C:\Users\Sujal\Downloads\tcs.json")
infosys_docs = load_jsons(r"C:\Users\Sujal\Downloads\infosys.json")


# -------- EMBEDDING MODEL ----------
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest",
    base_url="https://e3dd3eb9bf73.ngrok-free.app"
)

print("✅ Embeddings initialized.")


# -------- CREATE & SAVE TCS VECTOR DB ----------
db_tcs = Qdrant.from_documents(
    documents=tcs_docs,
    embedding=embeddings,
    path="tcs_db",                         # ✅ Use path instead of client
    collection_name="tcs_collection"
)

print("✅ TCS vector DB saved to folder: tcs_db/")


# -------- CREATE & SAVE INFOSYS VECTOR DB ----------
db_infosys = Qdrant.from_documents(
    documents=infosys_docs,
    embedding=embeddings,
    path="infosys_db",                     # ✅ Use path instead of client
    collection_name="infosys_collection"
)

print("✅ Infosys vector DB saved to folder: infosys_db/")