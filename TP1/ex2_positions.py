from transformers import GPT2Model

model = GPT2Model.from_pretrained("gpt2")

# Question 3.a - Positional embeddings
position_embeddings = model.wpe.weight

print("Shape position embeddings:", position_embeddings.size())

print("n_embd:", model.config.n_embd)
print("n_positions:", model.config.n_positions)

# Question 3.b - PCA of the first 50 positions
import plotly.express as px
from sklearn.decomposition import PCA

positions = position_embeddings[:50].detach().cpu().numpy()

pca = PCA(n_components=2)
reduced = pca.fit_transform(positions)

fig = px.scatter(
    x=reduced[:, 0],
    y=reduced[:, 1],
    text=[str(i) for i in range(len(reduced))],
    color=list(range(len(reduced))),
    title="GPT-2 positional embeddings (PCA, first 50 positions)",
    labels={"x": "PCA 1", "y": "PCA 2"}
)

fig.write_html("TP1/positions_50.html")

# Question 3.c - PCA of the first 200 positions
positions = position_embeddings[:200].detach().cpu().numpy()

pca = PCA(n_components=2)
reduced = pca.fit_transform(positions)

fig = px.scatter(
    x=reduced[:, 0],
    y=reduced[:, 1],
    text=[str(i) for i in range(len(reduced))],
    color=list(range(len(reduced))),
    title="GPT-2 positional embeddings (PCA, first 200 positions)",
    labels={"x": "PCA 1", "y": "PCA 2"}
)

fig.write_html("TP1/positions_200.html")
