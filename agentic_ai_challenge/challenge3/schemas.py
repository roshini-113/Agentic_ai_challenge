from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

IntentType = Literal["order", "status", "complaint", "return", "other"]
UrgencyType = Literal["low", "normal", "high", "critical"]


class LineItem(BaseModel):
    sku: Optional[str] = Field(
        default=None,
        description="Exact alphanumeric SKU if written in the email; otherwise null."
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Product name or physical description from the email."
    )
    quantity: float = Field(
        ...,
        gt=0,
        description="Numeric quantity requested (convert words like 'two' or 'a dozen' to numbers)."
    )
    unit: str = Field(
        default="each",
        min_length=1,
        description="Unit of measure (e.g., each, box, ft, roll, pack, pallet)."
    )


class OrderRequest(BaseModel):
    customer: str = Field(
        ...,
        min_length=1,
        description="Customer name, contact person, or company name."
    )
    intent: IntentType = Field(
        ...,
        description="Primary intent of the email."
    )
    secondary_intents: list[IntentType] = Field(
        default_factory=list,
        description="Additional intents present in multi-intent emails (empty list if single-intent)."
    )
    line_items: list[LineItem] = Field(
        default_factory=list,
        description="Items being ordered, returned, or referenced. Empty if none apply."
    )
    requested_date: Optional[str] = Field(
        default=None,
        description="Requested delivery or action date (YYYY-MM-DD if stated, raw text if relative, or null)."
    )
    urgency: UrgencyType = Field(
        default="normal",
        description="Urgency inferred from deadlines or tone."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Extraction confidence score between 0.0 and 1.0."
    )
    notes: Optional[str] = Field(
        default=None,
        description="Summary of secondary intents, order numbers, or complaint details."
    )

    @model_validator(mode="after")
    def validate_business_rules(self) -> "OrderRequest":
        if self.intent == "order" and len(self.line_items) == 0:
            raise ValueError("Primary intent is 'order' but 'line_items' is empty.")
        # Deduplicate secondary_intents and ensure primary intent is not repeated
        self.secondary_intents = [
            item for item in dict.fromkeys(self.secondary_intents) if item != self.intent
        ]
        return self