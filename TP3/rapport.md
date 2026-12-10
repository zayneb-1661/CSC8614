# CSC8614 - Language Models

## CI3 - Parameter-Efficient Fine-Tuning with LoRA

**Student:** Zayneb Fathalli

## 1. Experimental setup

The experiments were performed on the Arcadia
Slurm cluster.

The Conda environment from TP2 was reused, along
with the previously downloaded GPT-2 weights
and SMS Spam Collection dataset.

### Environment

- Operating system: Linux
- GPU: NVIDIA L4
- Python: 3.11.18
- PyTorch: 2.9.1+cu128
- CUDA (PyTorch): 12.8
- Random seed: 123
- Conda environment: csc8614_tp2

### Environment activation

    source ~/miniforge3/etc/profile.d/conda.sh
    conda activate csc8614_tp2

### Library versions

| Library | Version |
|---|---|
| torch | 2.9.1 |
| tiktoken | 0.12.0 |
| tqdm | 4.67.1 |
| pandas | 2.3.3 |
| matplotlib | 3.10.8 |
| tensorflow | 2.20.0 |
| jupyterlab | 4.5.1 |

TensorFlow 2.20.0 was retained from the previous lab
instead of installing the version specified in
the TP3 requirements (2.22.0).


## Exercise 1 - LoRALayer implementation

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.A = nn.Parameter(torch.empty(rank, in_dim))
        self.B = nn.Parameter(torch.empty(out_dim, rank))

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        result = self.scaling * (x @ self.A.T @ self.B.T)
        return result
```

Matrix A projects the input into a lower-dimensional
space of dimension rank. Matrix B projects it back
to the output dimension.

A is initialized using Kaiming uniform initialization,
while B is initialized with zeros. This ensures that
the initial LoRA contribution is zero.

The scaling factor alpha / rank controls the magnitude
of the LoRA update.

### Verification results

| Parameter | Result |
|---|---|
| Input dimension | 768 |
| Output dimension | 768 |
| Rank | 8 |
| Alpha | 16 |
| A shape | (8, 768) |
| B shape | (768, 8) |
| Scaling | 2.0 |
| Output shape | (1, 768) |
| Initial output is zero | True |
| Trainable parameters | 12288 |

For this example, LoRA introduces only 12288 trainable
parameters, compared to 589824 weights in the original
linear transformation. This represents 48 times fewer
parameters to train, excluding biases.


## Exercise 2 - LinearWithLoRA wrapper

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer

        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

The wrapper preserves the original linear layer and
adds a LoRA layer with the same input and output
dimensions.

The forward pass combines the original transformation
with the additional low-rank transformation.

### Verification result

Test Passed: Wrapper acts identically to original
layer at initialization.

Since matrix B is initialized with zeros, the initial
LoRA contribution is zero. Therefore, wrapping a
linear layer does not change its initial output.


## Exercise 3 - Recursive LoRA injection

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():

        if isinstance(module, nn.Linear):

            if name == "out_head":
                continue

            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer)

        else:
            replace_linear_with_lora(module, rank, alpha)
```

The function recursively explores the model's submodules
and replaces each linear layer with a LinearWithLoRA
wrapper.

The setattr() function allows us to replace a layer
using its name without hardcoding the model structure.

The output head is excluded because it will later
be replaced with a binary classification head.

### Verification results

I tested the function on a small nested Sequential model.

- Original linear layers: 3
- LinearWithLoRA layers after replacement: 3
- ReLU activation: unchanged

The test confirms that the recursive function correctly
replaces linear layers, including nested ones, while
preserving other types of modules.


## Exercise 4 - Freezing and counting parameters

```python
def freeze_and_activate_lora(model):
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True
```

I first froze all model parameters by setting
requires_grad to False.

Then, I iterated through the model's modules to
identify LinearWithLoRA layers and reactivate
only their A and B matrices.

This preserves the original pre-trained weights
while allowing the LoRA matrices to learn the
necessary adaptations during fine-tuning.

## Question 1 - Model structure comparison

Before LoRA injection, the attention and feed-forward
layers were standard Linear layers.

After injection, each of these layers was replaced
with a LinearWithLoRA wrapper containing the original
linear layer and a LoRALayer.

For example, before injection:

```text
(W_query): Linear(in_features=768, out_features=768, bias=True)
```

After injection:

```text
(W_query): LinearWithLoRA(
  (linear): Linear(in_features=768, out_features=768, bias=True)
  (lora): LoRALayer()
)
```

Each Transformer block contains six modified linear
layers: four attention projections and two
feed-forward linear layers.

Since GPT-2 contains 12 Transformer blocks,
72 linear layers were wrapped with LoRA.

The normalization layers, activation functions,
dropout layers and output head remain unchanged.

## Question 2 - Trainable parameters

The model was configured with rank = 8 and alpha = 16.

Observed output:

```text
trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%
```

| Metric | Value |
|---|---:|
| Total parameters | 164364288 |
| Frozen parameters | 163037184 |
| Trainable parameters | 1327104 |
| Trainable percentage | 0.81% |

For each linear layer, the number of additional
LoRA parameters is r * (in_dim + out_dim).

| Layer | LoRA parameters |
|---|---:|
| W_query | 12288 |
| W_key | 12288 |
| W_value | 12288 |
| out_proj | 12288 |
| Feed-forward layer 1 | 30720 |
| Feed-forward layer 2 | 30720 |
| Total per Transformer block | 110592 |

With 12 Transformer blocks:

Total LoRA parameters = 12 * 110592 = 1327104

The theoretical calculation matches the observed
result exactly.

LoRA allows us to adapt the model by training
less than 1% of its parameters, reducing the
memory required for gradients and optimizer states.


## Gradient verification

A forward and backward pass was performed using
dummy input and target tensors.

The following results were obtained:

| Metric | Value |
|---|---:|
| Parameter tensors with gradients | 144 |
| Frozen parameter tensors without gradients | 197 |
| Gradient verification | SUCCESS |

The 144 trainable parameter tensors correspond to
the A and B matrices of the 72 LoRA wrappers.

This confirms that gradients are correctly propagated
to the LoRA parameters while the original model
parameters remain frozen.

No optimizer step was performed during this test.


## Dataset preparation

The original SMS Spam Collection contains 5572 messages.

Unlike TP2, random undersampling was applied to the
majority class to obtain a balanced dataset of 1494
messages.

| Dataset | Ham | Spam | Total |
|---|---:|---:|---:|
| Balanced dataset | 747 | 747 | 1494 |
| Training set | 597 | 598 | 1195 |
| Test set | 150 | 149 | 299 |

Both datasets are almost perfectly balanced.

### DataLoaders

| Parameter | Value |
|---|---|
| Batch size | 8 |
| Maximum sequence length | 256 |
| Training batches | 149 |
| Test batches | 38 |
| Input batch shape | (8, 256) |
| Target batch shape | (8,) |

The training DataLoader uses drop_last=True,
which discards the incomplete final batch.

Undersampling reduces the training time but also
discards a significant number of normal messages.

## Question 3 - Classification head and trainable parameters

The original language modeling head was replaced
with a binary classification head:

    Linear(in_features=768, out_features=2, bias=True)

The following parameter counts were obtained:

| Metric | Before classification head | After classification head |
|---|---:|---:|
| Total parameters | 164364288 | 125768450 |
| Trainable parameters | 1327104 | 1328642 |
| Frozen parameters | 163037184 | 124439808 |
| Trainable percentage | 0.81% | 1.06% |

The original output head contained:

768 * 50257 = 38597376 parameters.

The new classification head contains:

768 * 2 + 2 = 1538 parameters.

The new head is trainable, so these 1538 parameters
are added to the existing LoRA parameters.

Total trainable parameters = 1327104 + 1538 = 1328642.

The trainable percentage increases because the new
output head significantly reduces the total model
size while adding a small number of trainable
parameters.

Compared with TP2, LoRA trains more parameters but
allows adaptation throughout the Transformer blocks
rather than only in the final normalization layer
and classification head.


## Question 4 - Training results and loss analysis

I trained the LoRA model for five epochs instead
of the default one epoch to observe the evolution
of the loss and accuracy.

### Training results

| Epoch | Average loss | Training accuracy | Time (s) |
|---:|---:|---:|---:|
| 1 | 0.1454 | 95.13% | 33.33 |
| 2 | 0.0547 | 98.32% | 26.50 |
| 3 | 0.0162 | 99.58% | 26.66 |
| 4 | 0.0084 | 99.75% | 26.80 |
| 5 | 0.0211 | 99.16% | 26.81 |

The total training time was 140.10 seconds,
with 149 optimization steps per epoch.

### Loss evolution

![Training loss](img/training_loss.png)

The average loss decreases significantly during
the first four epochs, from 0.1454 to 0.0084.

The individual batch losses fluctuate because
each batch contains different SMS messages.

During the fifth epoch, the average loss increases
to 0.0211. This could be related to batch variability,
dropout or the learning rate.

However, the training loss alone is not sufficient
to determine whether the model is overfitting.

### Accuracy evolution

![Training accuracy](img/training_accuracy.png)

The training accuracy improves from 95.13% after
the first epoch to 99.16% after the fifth epoch.

The highest observed training accuracy is 99.75%
during the fourth epoch.

These results are reasonable considering that GPT-2
is already pre-trained and that spam detection
is a binary classification task.

LoRA allows the model to adapt its internal
representations while keeping the original
pre-trained weights frozen.

The test set evaluation is necessary to determine
whether this performance generalizes to unseen SMS.


## Question 5 - Test accuracy

After five epochs of training, I obtained the
following results:

| Metric | Value |
|---|---:|
| Training accuracy (epoch 5) | 99.16% |
| Test accuracy | 97.32% |
| Accuracy difference | 1.84 percentage points |
| Correct test predictions | 291 |
| Incorrect test predictions | 8 |

The test accuracy is slightly lower than the
training accuracy, but the difference remains small.

This suggests that the model generalizes well to
unseen messages, with no strong evidence of
overfitting.

However, training accuracy was measured during
training, while test accuracy was measured using
the final model in evaluation mode.

The model achieves satisfactory performance
while training only 1.06% of its parameters.


## Question 6 - Testing custom messages

I tested the final LoRA model on eight messages,
including six examples previously used in TP2.

| Message | Prediction | Confidence |
|---|---|---:|
| There is a big cash prize for you, call immediately. | Spam | 0.99 |
| Hey, are we still meeting for lunch tomorrow? | Ham | 1.00 |
| Hey, did you finish the lab? I'm still working on question 9. | Ham | 1.00 |
| I just sent you the money, check your account. | Ham | 0.97 |
| Are you free tomorrow? We need to finish our presentation. | Ham | 0.87 |
| Congrats! You've been selected to receive a 500 euro gift card. Claim it today. | Spam | 1.00 |
| Your parcel could not be delivered. Pay 1.99 to reschedule delivery. | Spam | 1.00 |
| Your bank account has been temporarily blocked. Verify your details now. | Spam | 0.95 |

All eight messages were correctly classified.

The six messages reused from TP2 were also correctly
classified by both models.

I found it interesting that the model correctly
classified the messages containing words such as
"free", "money" and "account", depending on
their context.

The confidence scores are generally high, although
they do not guarantee that a prediction is correct.

These examples are useful for qualitative evaluation
but are too limited to measure generalization.

## Comparison with TP2

| Metric | TP2 | TP3 |
|---|---:|---:|
| Method | Partial fine-tuning | LoRA |
| Trainable parameters | 3074 | 1328642 |
| Trainable percentage | 0.00247% | 1.06% |
| Training samples | 4457 | 1195 |
| Test samples | 1115 | 299 |
| Batch size | 16 | 8 |
| Maximum sequence length | 120 | 256 |
| Learning rate | 5e-5 | 5e-4 |
| Loss | Weighted cross-entropy | Cross-entropy |
| Epochs | 5 | 5 |
| Reported training accuracy | 97.11% | 99.16% |
| Test accuracy | 97.13% | 97.32% |
| Common custom messages | 6/6 | 6/6 |

Both approaches achieved good classification results.

Unlike partial fine-tuning, LoRA introduces trainable
matrices throughout the Transformer blocks while
preserving the original pre-trained weights.

Although the test accuracy is slightly higher in TP3,
the comparison is not fully controlled because the
datasets and training configurations are different.

Therefore, these results are not sufficient to
conclude that one method is better than the other.

## Conclusion

In this lab, I implemented Low-Rank Adaptation
from scratch using PyTorch.

I learned how to introduce low-rank matrices into
existing linear layers, recursively modify a
Transformer model, freeze its original parameters
and verify gradient propagation.

After adapting GPT-2 for binary classification,
I trained only 1.06% of its parameters.

After five epochs, the model achieved 97.32%
test accuracy, with a total training time
of 140.10 seconds on an NVIDIA L4 GPU.

This experiment helped me understand how LoRA
can efficiently adapt a pre-trained language
model without updating all its original weights.

