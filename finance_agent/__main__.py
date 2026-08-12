"""Entry point: python -m finance_agent"""
from __future__ import annotations

import logging
import os

import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(
        "finance_agent.app:app",
        host="0.0.0.0",
        port=port,
        log_level="info",
    )
