# Lab 1 - Language Models

**Student:** Zayneb Fathalli  
**Course:** CSC8614 - Language Models

## Exercise 1 - Experimental setup

I created a separate Conda environment on the Arcadia
cluster to keep the dependencies of this lab independent
from those of other courses.

### Environment installation

```bash
conda create -n csc8614 python=3.10 -y
conda activate csc8614
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r TP1/requirements.txt
```

### Software versions

| Component | Version |
|---|---|
| OS | Linux 7.0.14-31-pve x86_64 |
| Python | 3.10.22 |
| PyTorch | 2.14.1+cpu |
| Transformers | 5.20.2 |
| Plotly | 7.2.0 |
| Scikit-learn | 1.7.2 |

I installed the CPU version of PyTorch since this lab
uses a pretrained model without additional training.

## Exercise 2 - Exploring the GPT-2 tokenizer

### 2.a. Tokenization

Input sentence: Artificial intelligence is metamorphosing the world!

Output:

```python
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

The symbol `Ġ` represents a space before a token.
For example, `Ġintelligence` corresponds to the word
"intelligence" preceded by a space. GPT-2 keeps this
information during tokenization so that the original
sentence can be reconstructed correctly.

![Tokenizer execution](img/tokenizer.png)


### 2.b. Token IDs

| Token | Token ID | Decoded text | Observation |
|---|---:|---|---|
| `Art` | 8001 | `'Art'` | Part of "Artificial" |
| `ificial` | 9542 | `'ificial'` | Part of "Artificial" |
| `Ġintelligence` | 4430 | `' intelligence'` | Leading space |
| `Ġis` | 318 | `' is'` | Leading space |
| `Ġmet` | 1138 | `' met'` | Subword with a leading space |
| `amorph` | 37670 | `'amorph'` | Subword |
| `osing` | 2752 | `'osing'` | Subword |
| `Ġthe` | 262 | `' the'` | Leading space |
| `Ġworld` | 995 | `' world'` | Leading space |
| `!` | 0 | `'!'` | Punctuation |

A token is a piece of text, whereas a token ID is its
unique index in the vocabulary. These IDs are used
by the model to retrieve the corresponding embeddings.
By decoding each ID, we can also see how spaces are
preserved in the original text.


### 2.c. Observations

The original sentence contains six words but produces
ten tokens. From the output, I noticed that:

- Words such as "intelligence", "is" and "world" are
  represented by a single token each.
- "Artificial" is split into two tokens ("Art" and
  "ificial"), while "metamorphosing" is split into
  three tokens ("met", "amorph" and "osing").
- The exclamation mark is represented separately.
- Spaces are included in the following tokens, as
  confirmed by their decoded text.

This is consistent with the BPE method introduced
in the lecture. Instead of storing every possible
word, the tokenizer can represent words using
smaller, frequently occurring fragments.


### 2.d. Tokenization of a rare word

The word "antidisestablishmentarianism" is split into
the following tokens:

```python
['Ġant', 'idis', 'establishment', 'arian', 'ism']
```

Number of sub-tokens: 5.

We can see that the tokenizer keeps a relatively long
fragment such as "establishment" while splitting the
rest of the word into smaller units. This follows the
BPE principle studied in class: frequent fragments
are reused to represent less common words without
increasing the vocabulary size for every new word.


## Exercise 3 - Analysis of positional embeddings

### 3.a. Positional embedding matrix

The execution gives the following results:

```text
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

The matrix contains 1024 rows, one for each possible
token position, and 768 columns corresponding to the
embedding dimension.

As explained in the lecture, GPT-2 uses learned
positional embeddings to include information about
token order.

The parameter n_positions defines the maximum context
length of the model. GPT-2 can therefore process a
sequence of up to 1024 tokens within its context window.


### 3.b. PCA visualization of the first 50 positions

![PCA of the first 50 positions](img/positions_50.png)

The first thing I noticed is that position 0 is
clearly separated from the other positions.
The remaining points form a curved trajectory,
with consecutive positions generally close to each other.
The points also become more concentrated towards the
end of the curve.

This suggests that the learned positional embeddings
contain a structure related to the order of tokens.
The isolated position 0 might be explained by its
particular role at the beginning of a sequence.

PCA allows us to visualize the original 768-dimensional
vectors in two dimensions, while preserving as much
variance as possible.


### 3.c. PCA visualization of the first 200 positions

![PCA of the first 200 positions](img/positions_200.png)

Compared to the first plot, the trajectory is now
almost circular. Consecutive positions still appear
close to each other, and the points become more
concentrated towards the later positions.
Position 0 is still outside the main trajectory,
but it is less isolated than in the first plot.
The scale of the axes also changes because PCA
is fitted separately for each set of positions.

One possible explanation is that GPT-2 learns
positional representations that vary progressively
with the token position. The continuity observed
in both plots suggests that these representations
are not independent of each other.

However, since PCA reduces 768 dimensions to only
two, we cannot conclude that the original positional
embeddings have exactly the same shape.


## Exercise 4 - Probabilities and text generation

### 4.a. Conditional probabilities

Input sentence: Artificial intelligence is fascinating.

Output:

```text
1 'ificial'       1.920e-05
2 ' intelligence' 1.505e-01
3 ' is'           1.954e-01
4 ' fascinating'  6.504e-04
5 '.'             1.773e-01
```

The logits at position t-1 are used to calculate the
probability of token t because GPT-2 predicts the next
token based on the preceding tokens. This corresponds
to the causal decomposition.

For example, the probability of " intelligence" is
calculated from the logits at the previous position,
where the model has already seen "Art" and "ificial".

The first token is not evaluated because there is no
preceding context in this experiment.


### 4.b. Log-probability and perplexity

| Metric | Value |
|---|---:|
| Total log-probability | -23.45494 |
| Average negative log-probability | 4.69099 |
| Perplexity | 108.96075 |

Perplexity measures how difficult it is for the model
to predict the actual tokens in a sequence.
A lower perplexity means that the sequence is more
predictable for the model.

In our example, the relatively high perplexity can
partly be explained by the very low probabilities
assigned to "ificial" and "fascinating".

Unlike total log-probability, perplexity takes into
account the number of evaluated tokens, making
comparisons between sentences more meaningful.


### 4.c. Effect of word order

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Artificial intelligence is fascinating. | -23.45494 | 108.96 |
| Artificial fascinating intelligence is. | -42.16459 | 4595.90 |

The second sentence has a perplexity approximately
42 times higher than the first one, even though
both sentences contain the same words.

This can be explained by the causal nature of GPT-2:
each token is predicted using the preceding context.
Changing the word order therefore affects the
conditional probabilities.

The first sentence follows grammatical patterns that
are more common in the training data. This shows
that the model has learned statistical regularities
related to word order and sentence structure.


### 4.d. Comparison with a French sentence

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Artificial intelligence is fascinating. | -23.45494 | 108.96 |
| Artificial fascinating intelligence is. | -42.16459 | 4595.90 |
| L'intelligence artificielle est fascinante. | -59.48147 | 383.04 |

The French sentence has a higher perplexity than
the correct English sentence, but a much lower
perplexity than the incorrectly ordered one.

This may be explained by the fact that GPT-2 was
trained mainly on English text. French words may
also be split into less frequent subword units.

However, the French sentence still follows a
natural grammatical structure, which may explain
why it is more predictable than the second
English sentence.


### 4.e. Top 10 next-token predictions

Prefix: Artificial intelligence is

| Token | Probability |
|---|---:|
| `' a'` | 1.205e-01 |
| `' the'` | 5.254e-02 |
| `' not'` | 4.324e-02 |
| `' an'` | 3.092e-02 |
| `' now'` | 2.062e-02 |
| `' one'` | 1.890e-02 |
| `' also'` | 1.880e-02 |
| `' already'` | 1.716e-02 |
| `' becoming'` | 1.606e-02 |
| `' just'` | 1.422e-02 |

The predictions are plausible given the input prefix.
For example, "a" and "an" can introduce a noun, while
"not" can introduce a negation.

All ten decoded tokens contain a leading space,
which is consistent with our observations in Exercise 2.
No punctuation appears among these predictions.


## Exercise 5 - Text generation methods

### 5.a. Model initialization

Seed: 42

Prompt: The future of artificial intelligence is

I fixed the random seed to make the sampling
experiments reproducible. This allows me to compare
different generation parameters under the same
random initialization.


### 5.b. Greedy decoding

Maximum length: 50 tokens.

Generated text:

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

I obtained the same text after running the script three
more times. This is expected because greedy decoding
always selects the token with the highest probability
at each step, without random sampling.

![Greedy decoding execution](img/greedy.png)


### 5.c. Sampling

Parameters:

- Temperature: 0.7
- Top-k: 50
- Top-p: 0.95
- Maximum length: 50 tokens
- Seeds: 1, 2, 3, 4 and 5

Output with seed 3:

```text
The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.

The future of the Internet of Things, and the future of the Internet of Things industry
```

Output with seed 5:

```text
The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.

Advertisement

So what happens when artificial intelligence goes too far, and we get a good deal of
```

Unlike greedy decoding, I obtained different texts
when changing the seed. However, greater diversity
does not necessarily mean better coherence.
For instance, seed 3 repeatedly mentions the Internet
of Things, while seed 5 gives a more varied continuation
but unexpectedly introduces the word "Advertisement".
Sampling therefore provides more diversity, but
repetition and coherence remain limitations.

Temperature controls the shape of the probability
distribution. A temperature of 0.7 favors more
probable tokens. Top-k limits the selection to the
50 most probable tokens, while top-p retains the
most probable tokens needed to reach a cumulative
probability of 0.95.


### 5.d. Repetition penalty

Both generations use seed 3, temperature 0.7,
top-k 50, top-p 0.95 and a maximum length of 50 tokens.

Without repetition penalty (1.0):

```text
The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.

The future of the Internet of Things, and the future of the Internet of Things industry
```

With repetition penalty (2.0):

```text
The future of artificial intelligence is bright and exciting. We need a way to capture that information, but it has been very challenging for us," said James Pritchard from the University's Centre on Artificial Intelligence (CAI), who was not involved in
```

The difference is quite noticeable. Without the penalty,
the model repeatedly generates the same expressions.
With a penalty of 2.0, the vocabulary becomes more varied.

For example, "bright and bright" is replaced by
"bright and exciting". However, the second output
contains an unexpected quotation mark, showing that
reducing repetition does not necessarily improve
every aspect of text quality.


### 5.e. Effect of temperature

Both generations use seed 3, top-k 50, top-p 0.95
and a maximum length of 50 tokens.

Temperature = 0.1:

```text
The future of artificial intelligence is uncertain. The future of artificial intelligence is uncertain.

The future of artificial intelligence is uncertain. The future of artificial intelligence is uncertain.

The future of artificial intelligence is uncertain. The future of artificial intelligence is
```

Temperature = 2.0:

```text
The future of artificial intelligence is bright and diverse. That in a way could not occur, but what remains clear is that all these technologies must not fail without a corresponding revolution from a completely autonomous, controlled, well-grounded and autonomous body that can
```

With a temperature of 0.1, the model keeps repeating
the same sentence. The probability distribution is
more concentrated around the most likely tokens,
which explains the lack of diversity.

With a temperature of 2.0, the vocabulary is more
varied, but the text becomes harder to understand.

These results illustrate the trade-off between
coherence and diversity. A temperature that is too
low can lead to repetition, while a temperature
that is too high can reduce coherence.


### 5.f. Beam search

Parameters: num_beams = 5, max_length = 50,
early_stopping = True.

Generated text:

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Compared to greedy decoding, beam search explores
several candidate sequences to find a better overall
probability score.

However, in my experiment, the beam search output
is more repetitive than the greedy output.
Sampling produces more diverse continuations,
while beam search generates a more generic text.

This illustrates a limitation discussed in the
lecture: a higher probability does not necessarily
lead to better text quality.


### 5.g. Impact of the number of beams

The measurements were performed on CPU using the
same prompt, max_length = 50 and early_stopping = True.

| Number of beams | Generation time (s) |
|---:|---:|
| 5 | 1.760 |
| 10 | 2.438 |
| 20 | 2.693 |

As expected, the generation time increases with
the number of beams because the model has to
explore more candidate sequences at each step.

However, the increase is not proportional to the
number of beams. Going from 5 to 20 beams increases
the execution time by approximately 53%.

This may be explained by the fact that multiple
candidate sequences can be processed together.
The measurements are approximate since each
configuration was timed only once.


## Conclusion

This lab allowed me to understand how GPT-2 processes
text, represents token positions and predicts the
next token.

The perplexity experiments showed the importance of
word order and the influence of the training language.

What I found particularly interesting was that beam
search produced a more repetitive text than greedy
decoding, despite exploring more candidate sequences.
The sampling experiments also showed how generation
parameters affect diversity, repetition and coherence.

