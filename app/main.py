import time
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.lifespan import lifespan
from app.core.logger import logger
from app.api.router import api_router
from app.schemas.common import ErrorResponse

def create_application() -> FastAPI:
    """
    Application factory for NeuroAI FastAPI Inference Microservices.
    Configured for high concurrency, low latency, and graceful error handling.
    """
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="High-performance asynchronous AI inference microservice for text, vision, audio, OCR, and embeddings.",
        lifespan=lifespan,
        docs_url="/docs" if settings.ENVIRONMENT != "production" else None,
        redoc_url="/redoc" if settings.ENVIRONMENT != "production" else None
    )

    # 1. CORS Configuration (Allows MERN Gateway and Dashboard)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. GZip Compression (Reduces payload size for base64 images & vector arrays)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # 3. High-Performance Timing Middleware
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        try:
            response = await call_next(request)
            process_time = round((time.time() - start_time) * 1000, 2)
            response.headers["X-Response-Time-Ms"] = str(process_time)
            response.headers["X-Service"] = "neuroai-fastapi-backend"
            return response
        except Exception as exc:
            logger.error(f"[Middleware] Unhandled exception during request {request.method} {request.url.path}: {str(exc)}", exc_info=True)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error="INTERNAL_SERVER_ERROR",
                    message="An unexpected error occurred during AI model inference.",
                    detail=str(exc) if settings.DEBUG else None
                ).model_dump()
            )

    # 4. Standardized Exception Handlers
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        detail_msg = exc.detail if isinstance(exc.detail, str) else exc.detail.get("message", "Request error")
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error=f"HTTP_{exc.status_code}",
                message=detail_msg,
                detail=exc.detail if isinstance(exc.detail, dict) else None
            ).model_dump()
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning(f"[Validation] Request validation failed: {exc.errors()}")
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="VALIDATION_ERROR",
                message="Input validation failed for AI model parameters.",
                detail=exc.errors()
            ).model_dump()
        )

    # 5. Mount API Routers
    app.include_router(api_router, prefix=settings.API_V1_STR)

    # Root Quick Health Route
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "service": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "api_v1": settings.API_V1_STR,
            "docs": "/docs" if settings.ENVIRONMENT != "production" else "disabled"
        }

    return app

app = create_application()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=settings.WORKERS if settings.ENVIRONMENT == "production" else 1,
        reload=settings.ENVIRONMENT == "development",
        access_log=False  # Disable verbose default access log for raw speed
    )
