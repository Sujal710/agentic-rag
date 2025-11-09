from qdrant_client import QdrantClient
import json

def view_collection(db_path, collection_name):
    """View documents in a Qdrant collection."""
    
    print(f"\n{'='*70}")
    print(f"📊 VIEWING: {collection_name.upper()}")
    print(f"{'='*70}")
    
    # Connect to database
    client = QdrantClient(path=db_path)
    
    # Get collection stats
    try:
        info = client.get_collection(collection_name)
        print(f"\n✅ Total Documents: {info.points_count}")
        print(f"📏 Vector Dimensions: {info.config.params.vectors.size}")
        print(f"📐 Distance Metric: {info.config.params.vectors.distance}")
    except Exception as e:
        print(f"❌ Error getting collection info: {e}")
        return
    
    # Retrieve documents
    try:
        points = client.scroll(
            collection_name=collection_name,
            limit=5,  # Get first 5 documents
            with_payload=True,
            with_vectors=True  # Show vectors
        )
        
        print(f"\n📄 SAMPLE DOCUMENTS (showing 5 of {info.points_count}):")
        print("-" * 70)
        
        for i, point in enumerate(points[0], 1):
            content = point.payload.get('page_content', 'No content')
            metadata = point.payload.get('metadata', {})
            
            print(f"\n🔹 Document {i}:")
            print(f"   ID: {point.id}")
            print(f"   Content Preview: {content[:200]}...")
            print(f"   Full Length: {len(content)} characters")
            print(f"   Company: {metadata.get('company', 'N/A')}")
            print(f"   Source: {metadata.get('source', 'N/A')}")
            print(f"   Scraped: {metadata.get('scraped_at', 'N/A')}")
            print(f"   Char Count: {metadata.get('char_count', 'N/A')}")
        
    except Exception as e:
        print(f"❌ Error retrieving documents: {e}")

# -------- VIEW BOTH COLLECTIONS ----------

# View TCS documents
view_collection("tcs_db", "tcs_collection")

# View Infosys documents
view_collection("infosys_db", "infosys_collection")

print("\n" + "="*70)
print("✅ INSPECTION COMPLETE")
print("="*70)