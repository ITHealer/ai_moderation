from typing import Optional, Any
from pydantic import BaseModel


class BasicResponse(BaseModel):
    """Basic API response"""
    status: str
    message: str
    data: Optional[Any] = None