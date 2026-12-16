# 02 – Bug Identification and Fix

## Bug found: undefined variable (`NameError`)

### Original code
```python
text = "unknowingly"
tokenizer.encode(new_text)
```

### What happened
The notebook assigns the string `"unknowingly"` to a variable named `text`. The next line calls `tokenizer.encode(new_text)`, but no variable named `new_text` has been defined in the notebook.

When that cell is executed, Python raises a `NameError` because it cannot find the name `new_text`.

### Why it occurred
The variable name used in the tokenizer call does not match the variable name created in the preceding line. This is a variable-name mismatch, not a problem with the GPT-2 tokenizer itself.

### Fix
Use the variable that was actually defined:

```python
text = "unknowingly"
tokenizer.encode(text)
```

### Result
The tokenizer receives the string stored in `text` and can convert it into token IDs, provided the tokenizer was loaded successfully in the earlier cells.

### Bug status
**Identified and corrected in the code example.** Run the corrected notebook cell to verify it in your environment.
