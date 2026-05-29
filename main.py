from fastapi import FastAPI, HTTPException
from qdrant_client import QdrantClient
import numpy as np
import os

app = FastAPI(
    title="E-Commerce ML Recommendation Service",
    description="Production API delivering real-time vector-based product recommendations.",
    version="1.0.0"
)

# Read credentials from environment variables (Production Best Practice)
QDRANT_URL = os.getenv("QDRANT_CLUSTER_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "ecommerce_products"

# Initialize Qdrant Client lazily on startup
client = None
if QDRANT_URL and QDRANT_API_KEY:
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

@app.get("/")
def read_root():
    return {"status": "online", "message": "E-commerce Recommendation Engine API is running."}

@app.get("/api/v1/recommendations/{user_id}")
def get_recommendations(user_id: int, top_n: int = 5):
    if not client:
        raise HTTPException(status_code=500, detail="Database connection not configured.")
    
    try:
        # Simulate generating a 64-dim embedding vector based on the user's historical profile
        # In full production, this would load a PyTorch weights file to compute the user vector
        np.random.seed(user_id) 
        user_vector = np.random.randn(64).tolist()
        
        # Query your live Qdrant Cloud Cluster
        search_result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=user_vector,
            limit=top_n
        )
        
        # Format the response payload cleanly
        recommendations = []
        for hit in search_result.points:
            recommendations.append({
                "product_id": hit.id,
                "score": round(hit.score, 4),
                "metadata": hit.payload
            })
            
        return {
            "requested_user_id": user_id,
            "total_returned": len(recommendations),
            "recommendations": recommendations
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))