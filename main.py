import sys
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Make project root visible (so ml/ imports work)
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

# Database
from app.db.session import init_db

# Routers
from app.api.verify import router as verify_router
from app.api.extract import router as extract_router
from app.api.health import router as health_router


# ─────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    print("✅ DB initialized")

    yield

    print("🛑 Shutting down...")


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(
    title="UP NGO Certificate Verification API",
    lifespan=lifespan
)


# ─────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Routers
# ─────────────────────────────────────────────
app.include_router(health_router)
app.include_router(verify_router)
app.include_router(extract_router)


# ─────────────────────────────────────────────
# Debug route listing
# ─────────────────────────────────────────────
print("\n========== REGISTERED ROUTES ==========")

for route in app.routes:
    try:
        print(route.path, route.methods)
    except Exception:
        pass

print("=======================================\n")


# ─────────────────────────────────────────────
# Global exception handler
# ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def debug_exception_handler(
    request: Request,
    exc: Exception,
):
    import traceback

    traceback.print_exc()

    return JSONResponse(
        status_code=500,
        content={
            "detail": str(exc)
        }
    )