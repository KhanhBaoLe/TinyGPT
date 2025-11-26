from typing import Optional
import warnings
import logging
import pandas as pd
from transformers import AutoTokenizer
from datasets import Dataset

# ==========================
# Default tokenizer model (use a public tokenizer to avoid gated-model errors)
# ==========================
BASE_MODEL = "gpt2"

MIN_TOKENS = 60
MAX_TOKENS = 160
MIN_CHARS = 60
CEILING_CHARS = MAX_TOKENS * 7


def _get_tokenizer(model_name: str):
    """
    Luôn tải tokenizer từ model mở.
    Nếu không tải được model chính, thử các fallback an toàn.
    """
    try:
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e_primary:
        warnings.warn(f"Cannot load tokenizer for {model_name}: {e_primary}")

    # Try safe public fallbacks
    fallbacks = ["gpt2", "facebook/opt-125m"]
    last_exc = None
    for fb in fallbacks:
        try:
            tok = AutoTokenizer.from_pretrained(fb)
            warnings.warn(f"Falling back to '{fb}' tokenizer.")
            return tok
        except Exception as e_fb:
            warnings.warn(f"Failed to load fallback tokenizer '{fb}': {e_fb}")
            last_exc = e_fb

    # If none succeeded, raise informative error
    raise RuntimeError(
        f"Failed to load tokenizer for '{model_name}' and fallbacks. See warnings for details."
    ) from last_exc


# Load tokenizer một lần
tokenizer = _get_tokenizer(BASE_MODEL)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HouseItem:
    """
    HouseItem chuẩn hoá dữ liệu cho dự án dự đoán giá nhà.
    """
    tokenizer = tokenizer
    PREFIX = "Sale price $"
    QUESTION = "How much does this house sell for to the nearest dollar?"

    # Fields
    address: Optional[str]
    price: float
    bedrooms: Optional[int]
    bathrooms: Optional[float]
    sqft: Optional[int]
    neighborhood: Optional[str]
    details: Optional[str]
    token_count: int = 0
    prompt: Optional[str] = None
    include: bool = False

    def __init__(self, data: dict, price: float):
        self.address = data.get("address", "")
        self.price = price
        self.bedrooms = data.get("bedrooms")
        self.bathrooms = data.get("bathrooms")
        self.sqft = data.get("sqft")
        self.neighborhood = data.get("neighborhood", "")
        self.details = data.get("details", "")
        self.parse(data)

    def _stringify(self, v) -> str:
        if v is None: return ""
        if isinstance(v, (list, dict)): return str(v)
        return str(v)

    def parse(self, data: dict):
        """Gộp dữ liệu & kiểm tra độ dài."""
        parts = []

        # Basic info
        # Prefer explicit fields when present
        if self.address:
            parts.append(f"Address: {self.address}")
        if self.neighborhood:
            parts.append(f"Neighborhood: {self.neighborhood}")
        if self.bedrooms is not None:
            parts.append(f"Bedrooms: {self.bedrooms}")
        if self.bathrooms is not None:
            parts.append(f"Bathrooms: {self.bathrooms}")
        if self.sqft is not None:
            parts.append(f"Square feet: {self.sqft}")

        # If those explicit fields aren't populated (e.g., Kaggle CSV), build a
        # description from whatever columns are available in the row dict.
        # This keeps the class flexible across different data sources.
        if not parts:
            cols_used = []
            # useful columns from the Kaggle House Prices dataset
            prefer_cols = [
                "Neighborhood",
                "LotArea",
                "OverallQual",
                "YearBuilt",
                "YearRemodAdd",
                "GrLivArea",
                "TotalBsmtSF",
                "FullBath",
                "HalfBath",
                "BedroomAbvGr",
                "KitchenQual",
                "GarageCars",
                "GarageArea",
                "Exterior1st",
                "Exterior2nd",
                "SaleCondition",
            ]
            for c in prefer_cols:
                if c in data and pd.notna(data.get(c)):
                    val = data.get(c)
                    parts.append(f"{c}: {val}")
                    cols_used.append(c)
            if cols_used:
                logger.info(f"Built text from columns: {', '.join(cols_used)}")

        # Description / Features
        if data.get("description"):
            desc = data["description"]
            parts.append("\n".join(map(self._stringify, desc)) if isinstance(desc, list) else str(desc))

        if data.get("features"):
            feat = data["features"]
            parts.append("Features: " + ", ".join(map(self._stringify, feat)) if isinstance(feat, list) else f"Features: {feat}")

        if self.details:
            parts.append(str(self.details))

        text = "\n".join(parts).strip()

        # Minimum length
        if len(text) < MIN_CHARS:
            logger.info(f"Excluded: text too short ({len(text)} < {MIN_CHARS})")
            return

        text = text[:CEILING_CHARS]

        combined = f"{self.address}\n{text}"

        # Tokenize
        tokens = self.tokenizer.encode(combined, add_special_tokens=False)
        if len(tokens) <= MIN_TOKENS:
            logger.info(f"Excluded: token length too small ({len(tokens)} <= {MIN_TOKENS})")
            return

        # Final truncation
        tokens = tokens[:MAX_TOKENS]
        decoded = self.tokenizer.decode(tokens)

        self.make_prompt(decoded)
        self.include = True

    def make_prompt(self, text: str):
        """Tạo prompt train"""
        self.prompt = f"{self.QUESTION}\n\n{text}\n\n{self.PREFIX}{round(self.price)}.00"
        self.token_count = len(self.tokenizer.encode(self.prompt, add_special_tokens=False))

    def test_prompt(self) -> Optional[str]:
        """Prompt test (bỏ giá trị thật)"""
        if not self.prompt:
            return None
        return self.prompt.split(self.PREFIX)[0] + self.PREFIX

    def __repr__(self):
        return f"<House {self.address} = ${self.price}>"


# Alias
HouseItems = HouseItem
