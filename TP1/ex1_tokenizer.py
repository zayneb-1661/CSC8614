from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
phrase = "Artificial intelligence is metamorphosing the world!"

# Question 2.a - Tokenization
tokens = tokenizer.tokenize(phrase)

print(tokens)

# Question 2.b - Token IDs
token_ids = tokenizer.encode(phrase)
print("Token IDs:", token_ids)

print("Token details:")

for tid in token_ids:
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))

# Question 2.d - Tokenization of a rare word
phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."

tokens2 = tokenizer.tokenize(phrase2)
print(tokens2)

long_word_tokens = tokenizer.tokenize(" antidisestablishmentarianism")

print("Long word tokens:", long_word_tokens)
print("Number of sub-tokens:", len(long_word_tokens))
