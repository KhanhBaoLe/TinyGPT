import traceback
from HouseItems import HouseItems, tokenizer

print("Running test_houseitems.py")
try:
    print("Tokenizer type:", type(tokenizer))
    print("Tokenizer name_or_path:", getattr(tokenizer, "name_or_path", None))
    print("Tokenizer model_max_length:", getattr(tokenizer, "model_max_length", None))

    sample = {
        "address": "123 Example St",
        "neighborhood": "TestVille",
        "bedrooms": 3,
        "bathrooms": 1.5,
        "sqft": 1200,
        "details": "A lovely sample home with standard features.",
        "description": "Sample description."
    }
    long_text = "A lovely sample home. " * 40  # ~800 chars
    sample["details"] = long_text
    h = HouseItems(sample, 250000)
    print("Included:", h.include)
    print("Token count:", h.token_count)
    print("Prompt preview:\n", (h.prompt or "")[:500])
except Exception as e:
    print("Exception during test:")
    traceback.print_exc()
