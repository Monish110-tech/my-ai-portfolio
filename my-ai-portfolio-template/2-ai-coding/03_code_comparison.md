# 03 – Original Code vs Improved Code

## Comparison

### Original code (buggy)
```python
text = "unknowingly"
tokenizer.encode(new_text)
```

### Improved code (fixed)
```python
text = "unknowingly"
token_ids = tokenizer.encode(text)
print(token_ids)
```

## Analysis

| Area | Original code | Improved code |
|---|---|---|
| Variable definition | Defines `text` | Defines `text` |
| Variable used for encoding | Uses undefined `new_text` | Uses the defined variable `text` |
| Expected behavior | Raises `NameError` | Encodes the text into token IDs |
| Result visibility | No result because execution fails | Stores the IDs in `token_ids` and prints them |

## What was improved?
1. **Correct variable reference:** `new_text` was replaced with `text`, matching the variable defined immediately above.
2. **Store the result:** The encoded token IDs are assigned to `token_ids`, making the result reusable.
3. **Display the result:** `print(token_ids)` makes the output visible when the cell runs.

## Conclusion
The original final cell contains a simple variable-name mismatch. The improved version uses the correct variable and explicitly displays the encoded token IDs. The change fixes the identified `NameError` and makes the result easier to inspect.
