from datetime import datetime, timezone

from fastapi import APIRouter


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("")
def health_check() -> dict:
    return {
        "status": "healthy",
        "service": "research-paper-analyzer",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }