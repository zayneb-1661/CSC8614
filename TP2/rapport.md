# CSC8614 - Language Models

## CI2 - Fine-tuning a language model for text classification

**Student:** Zayneb Fathalli

## 1. Experimental setup

The experiments were performed on the Arcadia Slurm
cluster using the corrected notebook provided by
the instructor on December 4, 2026.

### Environment

- Operating system: Linux
- GPU: NVIDIA L4
- Python: 3.11.18
- PyTorch: 2.9.1+cu128
- CUDA (PyTorch): 12.8
- Random seed: 123

### Environment installation and activation

```bash
conda create -n csc8614_tp2 python=3.11 pip -y
conda activate csc8614_tp2
python -m pip install -r requirements.txt
```

The environment created during the previous session
was reused for the corrected notebook.

### Library versions

| Library | Version |
|---|---|
| PyTorch | 2.9.1+cu128 |
| Tiktoken | 0.12.0 |
| Tqdm | 4.67.1 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.8 |
| TensorFlow | 2.20.0 |
| JupyterLab | 4.5.1 |


## 2. Analysis of settings

The settings object is a Python dictionary containing
five keys that describe the GPT-2 architecture.

| Key | Value | Description |
|---|---:|---|
| n_vocab | 50257 | Vocabulary size |
| n_ctx | 1024 | Maximum context length |
| n_embd | 768 | Embedding dimension |
| n_head | 12 | Number of attention heads |
| n_layer | 12 | Number of Transformer layers |

## 3. Analysis of params

The params object is a Python dictionary containing
the pre-trained model parameters.

| Key | Type | Shape or length |
|---|---|---|
| blocks | List | 12 elements |
| b | NumPy array | (768,) |
| g | NumPy array | (768,) |
| wpe | NumPy array | (1024, 768) |
| wte | NumPy array | (50257, 768) |

Each Transformer block contains four keys:
attn, ln_1, ln_2 and mlp.

The wte matrix contains token embeddings, while
wpe contains positional embeddings. The b and g
arrays correspond to the final layer normalization.

Unlike settings, which describes the model architecture,
params contains the weights learned during pre-training.


## 4. Model configuration

The keys from the OpenAI settings dictionary were
mapped to the keys expected by the GPTModel class.

| Parameter | Value |
|---|---:|
| vocab_size | 50257 |
| context_length | 1024 |
| emb_dim | 768 |
| n_heads | 12 |
| n_layers | 12 |
| drop_rate | 0.1 |
| qkv_bias | True |

The model was initialized using this configuration,
and the pre-trained weights were successfully loaded.

The model was then set to evaluation mode using
model.eval(), which disables dropout.


## 5. Data preparation

The dataset contains 5572 SMS messages.

- Training set: 4457 samples (80%)
- Test set: 1115 samples (20%)

### 5.1. Data shuffling

The sample(frac=1, random_state=123) instruction
randomly shuffles all the rows before splitting
the dataset into training and test sets.

This avoids potential biases related to the initial
order of the samples. The random state ensures
that the split is reproducible.

### 5.2. Class imbalance

| Class | Number of samples | Percentage |
|---|---:|---:|
| Ham | 3860 | 86.61% |
| Spam | 597 | 13.39% |
| Total | 4457 | 100% |

The training dataset is imbalanced, with approximately
6.47 ham messages for every spam message.

A model predicting only ham would achieve an accuracy
of 86.61% on the training set without detecting any spam.

Class weights can be used in the loss function
to give more importance to the minority class.


## 6. DataLoaders

Both DataLoaders use a batch size of 16.
Shuffling is enabled for training and disabled for testing.

The observed dimensions are:

- Input batch: torch.Size([16, 120])
- Target batch: torch.Size([16])

Each batch contains 16 SMS messages represented by
120 token IDs per message, with one label per SMS.

## 7. Number of batches

The training dataset contains 4457 samples.

Number of training batches = ceil(4457 / 16) = 279.

There are 278 complete batches of 16 samples
and one final batch of 9 samples.

The test dataset contains 1115 samples,
resulting in 70 batches.

No subsampling was performed because the NVIDIA L4
GPU allowed us to train on the complete dataset.

## 8. Model adaptation

### 8.1. Number of classes

The task is binary classification:

- Ham: 0
- Spam: 1

Therefore, num_classes = 2.

### 8.2. Output head replacement

Original output head:

Linear(in_features=768, out_features=50257, bias=False)

New output head:

Linear(in_features=768, out_features=2, bias=True)

The original language modeling head was replaced
with a classification head producing two logits,
one for each class.

### 8.3. Freezing the internal layers

Freezing the pre-trained parameters allows us to
preserve the knowledge acquired during pre-training,
reduce computational costs and limit overfitting.

Only the new classification head and the norm2
layer of the last Transformer block are trainable.

| Metric | Value |
|---|---:|
| Total parameters | 124441346 |
| Frozen parameters | 124438272 |
| Trainable parameters | 3074 |
| Trainable percentage | 0.00247% |


## 9. Fine-tuning

### Training configuration

| Hyperparameter | Value |
|---|---|
| GPU | NVIDIA L4 |
| Training samples | 4457 |
| Test samples | 1115 |
| Batch size | 16 |
| Number of epochs | 3 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.1 |
| Loss function | Weighted cross-entropy |
| Ham weight | 1.0 |
| Spam weight | 6.4657 |
| Trainable parameters | 3074 |

### Correction of the original notebook

In the original notebook, the classification logits
were extracted from the last position of the input
sequence, which could correspond to a padding token.

In the corrected version, a mask identifies the
non-padding tokens. The model then uses the logits
of the last real token of each SMS for classification.

This allows the classification head to use a more
relevant representation of the message.

### 9.1. Reset gradients

optimizer.zero_grad() clears the gradients from the
previous iteration before computing new ones.
Without this instruction, gradients would accumulate.

### 9.2. Cross-entropy loss

The weighted cross-entropy loss measures the difference
between the predicted logits and the actual labels.

Since the dataset is imbalanced, the spam class receives
a weight of 6.4657, while the ham class receives a weight
of 1.0. This penalizes spam classification errors more
strongly.

The loss is calculated using the logits of the last
non-padding token.

### 9.3. Backward pass

loss.backward() computes the gradients of the loss
with respect to the trainable parameters.

The frozen parameters are not updated.

### 9.4. Optimizer step

optimizer.step() updates the trainable parameters
using the gradients computed during the backward pass.

### 9.5. Accuracy calculation

The calc_accuracy() function evaluates the model on
both the training and test datasets.

The spam accuracy corresponds to the proportion of
actual spam messages correctly classified as spam.

| Epoch | Train accuracy | Test accuracy | Train spam recall | Test spam recall |
|---:|---:|---:|---:|---:|
| 1 | 72.74% | 73.18% | 69.85% | 72.67% |
| 2 | 91.70% | 92.91% | 78.56% | 80.67% |
| 3 | 95.00% | 95.52% | 88.78% | 90.67% |

## 10. Training results and loss analysis

The following table shows some of the recorded
training loss values.

| Epoch | Batch 0 | Batch 100 | Batch 200 | Batch 270 |
|---:|---:|---:|---:|---:|
| 1 | 4.4206 | 2.3257 | 2.1892 | 0.5789 |
| 2 | 1.0922 | 0.5151 | 0.4062 | 1.2228 |
| 3 | 1.4058 | 0.2829 | 0.4556 | 0.1618 |

The training loss generally decreases over the
three epochs, from 4.4206 at the first batch to
0.1618 at the last displayed batch.

The loss does not decrease continuously because
each batch contains different samples and different
proportions of spam and ham messages. Dropout also
introduces some variability during training.

The model is clearly learning, as both training
and test accuracies improve after each epoch.

The test accuracy increases from 73.18% to 95.52%,
while the test spam recall increases from 72.67%
to 90.67%.

The training and test accuracies remain close,
with no obvious sign of overfitting during these
three epochs.

What I found particularly interesting is that we
achieved good classification performance by training
only 3074 parameters, representing approximately
0.00247% of the entire model.


## 11. Additional experiment: number of epochs

I continued training the model obtained in Question 9
for two additional epochs, keeping the same optimizer,
learning rate, batch size and training dataset.

### Results

| Epoch | Train accuracy | Test accuracy | Train spam recall | Test spam recall |
|---:|---:|---:|---:|---:|
| 1 | 72.74% | 73.18% | 69.85% | 72.67% |
| 2 | 91.70% | 92.91% | 78.56% | 80.67% |
| 3 | 95.00% | 95.52% | 88.78% | 90.67% |
| 4 | 96.25% | 96.14% | 94.14% | 94.67% |
| 5 | 97.11% | 97.13% | 94.64% | 94.67% |

### Accuracy evolution

![Accuracy evolution](img/accuracy_evolution.png)

The largest improvement occurs during the first two
epochs. After that, the accuracy continues to increase,
but more slowly.

The test accuracy improves from 95.52% after three
epochs to 97.13% after five epochs, representing
an increase of 1.61 percentage points.

### Spam recall evolution

![Spam recall evolution](img/spam_recall_evolution.png)

The test spam recall increases from 90.67% to 94.67%,
representing an improvement of 4 percentage points.

However, it remains unchanged between epochs 4 and 5.

### Discussion

Training for two additional epochs improved both
overall accuracy and spam detection.

The training and test accuracies remain very close,
with no obvious sign of overfitting.

However, the improvements become smaller as the
number of epochs increases.

Since the test set was evaluated after each epoch,
this comparison remains exploratory rather than
an independent final evaluation.

## 12. Testing custom messages

I tested the final model, trained for five epochs,
on 12 additional messages that I created for this
experiment.

The examples include informal conversations,
student discussions, financial messages, fake
rewards and simulated phishing messages.

| Message | Expected class | Prediction |
|---|---|---|
| Congratulations! You have won a free iPhone. Claim your prize now! | Spam | Spam |
| Hi, are we still meeting tomorrow after class? | Ham | Ham |
| Hey, did you finish the lab? I'm still working on question 9. | Ham | Ham |
| I'm on the train rn, I'll call you when I get home. | Ham | Ham |
| Can u send me the slides from yesterday? I missed the class. | Ham | Ham |
| I just sent you the money, check your account. | Ham | Ham |
| Are you free tomorrow? We need to finish our presentation. | Ham | Ham |
| Congrats! You've been selected to receive a 500 euro gift card. Claim it today. | Spam | Spam |
| Your parcel could not be delivered. Pay 1.99 to reschedule delivery. | Spam | Spam |
| Earn 300 euros a day working from home. No experience required. Reply YES for details. | Spam | Spam |
| Your bank account has been temporarily blocked. Verify your details now. | Spam | Spam |
| You have an unclaimed reward waiting for you. Reply WIN to receive it. | Spam | Spam |

All 12 messages were correctly classified.

What I found particularly interesting was that
the message about sending money was classified
as ham, while the message asking to pay for
parcel delivery was classified as spam.

This suggests that the model considers the context
of the words rather than simply detecting specific
keywords such as "money", "free" or "account".

However, these 12 examples represent a very small
synthetic dataset and are not sufficient to evaluate
the generalization performance of the model.

## Conclusion

In this lab, I learned how to adapt a pre-trained
language model to a text classification task.

Instead of training GPT-2 from scratch, I replaced
its output head and froze almost all its parameters.

Despite training only 3074 parameters out of more
than 124 million, the model achieved the following
results after five epochs:

- Training accuracy: 97.11%
- Test accuracy: 97.13%
- Training spam recall: 94.64%
- Test spam recall: 94.67%

The weighted loss helped address the class imbalance,
while the corrected token selection ensured that
classification was based on the last real token
rather than a padding token.

This experiment helped me understand the advantages
of transfer learning and partial fine-tuning,
especially when working with limited training data
and computational resources.

