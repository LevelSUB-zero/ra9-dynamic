"""
Development server for RA9 integrated runtime
"""

import uvicorn
from ra9.api.gateway import app

if __name__ == "__main__":
    print("Starting RA9 Development Server")
    print("API Gateway: http://localhost:8000")
    print("Metrics: http://localhost:8000/metrics")
    print("Docs: http://localhost:8000/docs")
    print("Replay: POST http://localhost:8000/reflective/replay/{event_id}")
    print("Trust: GET http://localhost:8000/trust/{agent_id}")
    print("")
    print("Example query:")
    print('curl -X POST "http://localhost:8000/api/v1/query" \\')
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"text": "What is the capital of France?", "mode": "concise"}\'')
    print("")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
