import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")

# Question 5.b - Greedy decoding
outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=False
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

# Question 5.c - Sampling
def generate_once(seed):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)

# Question 5.d - Repetition penalty
torch.manual_seed(3)

out_penalty = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=2.0
)

print("Without repetition penalty:")
print(generate_once(3))

print("With repetition penalty:")
print(tokenizer.decode(out_penalty[0], skip_special_tokens=True))

# Question 5.e - Temperature comparison
for temp in [0.1, 2.0]:
    torch.manual_seed(3)

    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temp,
        top_k=50,
        top_p=0.95
    )

    print("Temperature:", temp)
    print(tokenizer.decode(out[0], skip_special_tokens=True))

# Question 5.f - Beam search
out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True
)

txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)

print("Beam search:")
print(txt_beam)

# Question 5.g - Impact of the number of beams
import time

for beams in [5, 10, 20]:
    start = time.perf_counter()

    out = model.generate(
        **inputs,
        max_length=50,
        num_beams=beams,
        early_stopping=True
    )

    end = time.perf_counter()

    print("Number of beams:", beams)
    print("Generation time:", round(end - start, 3), "seconds")
