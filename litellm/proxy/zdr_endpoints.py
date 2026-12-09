from collections.abc import Mapping, Sequence
from typing import Final

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import litellm
from litellm.zero_data_retention.receipt import receipt_signer

router: Final = APIRouter(tags=["Zero Data Retention"])


class VerifyReceiptRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    receipt: str = Field(min_length=1, max_length=8192)


@router.get("/zdr/status")
async def zdr_status() -> Mapping[str, bool]:
    return {"enabled": litellm.zdr is True}


@router.get("/zdr/public_key")
async def zdr_public_key() -> Mapping[str, Sequence[Mapping[str, str]]]:
    return {"keys": (receipt_signer().public_key(),)}


@router.post("/zdr/verify", response_model=Mapping[str, object])
async def zdr_verify(body: VerifyReceiptRequest) -> Mapping[str, object]:
    """Verify a signed outbound-request receipt against the gateway's current key."""
    verified: Final = receipt_signer().verify(body.receipt)
    if verified is None:
        raise HTTPException(status_code=400, detail="Invalid Zero Data Retention receipt")
    return {"valid": True, "receipt": verified}
