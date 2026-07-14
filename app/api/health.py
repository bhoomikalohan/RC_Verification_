"""
Health check endpoints — used by Docker healthcheck and load balancers.
Returns DB connectivity status alongside app version.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import time

from app.db.session import get_db

router = APIRouter()

START_TIME = time.time()


@router.get("/health", summary="Liveness probe")
async def health():
    """Basic liveness — returns 200 if the process is alive."""
    return {"status": "ok", "uptime_seconds": round(time.time() - START_TIME)}


@router.get("/health/ready", summary="Readiness probe — checks DB connectivity")
async def readiness(db: AsyncSession = Depends(get_db)):
    """
    Readiness probe — checks PostgreSQL is reachable.
    Returns 503 if DB is down so the load balancer stops routing traffic.
    """
    try:
        await db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:
        return {"status": "degraded", "db": str(e)}, 503

    return {
        "status": "ready",
        "db": db_status,
        "uptime_seconds": round(time.time() - START_TIME),
    }