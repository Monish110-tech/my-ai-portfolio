# 01 – AI-Generated Code Explanation

## Project overview
This notebook demonstrates basic text generation and tokenization with the GPT-2 model using the Hugging Face Transformers library.

## 1. Load the text-generation pipeline
```python
from transformers import pipeline

gen = pipeline("text-generation", model="gpt2")
```
- Imports the `pipeline` helper from Transformers.
- Creates a text-generation pipeline using the pretrained GPT-2 model.
- The model may be downloaded the first time this cell runs.

## 2. Generate text
```python
output = gen(
    "what is AI?, who is AI?",
    max_new_tokens=100,
    do_sample=True
)
```
- Sends the prompt to GPT-2.
- `max_new_tokens=100` limits the number of newly generated tokens.
- `do_sample=True` enables sampling, so generated wording can vary between runs.

## 3. Display the generated text
```python
print(output[0]["generated_text"])
```
Prints the generated text from the first result returned by the pipeline.

## 4. Load the GPT-2 tokenizer
```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
```
Loads the tokenizer associated with GPT-2. A tokenizer converts text into token IDs that the model can process.

## 5. Encode text into token IDs
```python
text = "Generative AI is Amazing!"
token_ids = tokenizer.encode(text)
```
Stores a sample sentence and converts it into a list of token IDs.

## 6. Convert token IDs into token strings
```python
tokenizer.convert_ids_to_tokens(token_ids)
```
Displays the token strings corresponding to the encoded IDs.

## 7. Inspect special-token attributes
```python
tokenizer.SPECIAL_TOKENS_ATTRIBUTES
```
Displays the names of special-token attributes supported by the tokenizer.

## 8. Final tokenization example
```python
text = "unknowingly"
tokenizer.encode(new_text)
```
The notebook assigns `"unknowingly"` to `text`, then attempts to encode `new_text`. This final line contains a variable-name bug because `new_text` has not been defined.

## Summary
The notebook covers two introductory NLP tasks:
- Text generation with the GPT-2 model.
- Tokenization: converting text to token IDs and token IDs back to token strings.

The final cell needs the variable-name correction documented in `02_bug_identification.md`.
