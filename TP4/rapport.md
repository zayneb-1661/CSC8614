# CSC 8614 - Language Models
## Lab 4 - Retrieval-Augmented Generation (RAG)

The goal of this lab is to build a RAG system using university emails and administrative documents from Télécom SudParis. The system retrieves relevant information from these documents and uses a language model to generate answers based on the available sources.

## Exercise 1 - Starting Ollama

### 1.1 Execution environment

I chose to run Ollama on the Télécom SudParis GPU cluster because it provides better resources for running language models.

The interactive Slurm session was allocated with the following resources:

- Compute node: `starfighter-slurm-node-02-1`
- GPU: NVIDIA L4
- CPUs: 4
- Memory: 16 GB
- Ollama version: 0.30.4

### 1.2 Ollama server and SSH tunnel

I started the Ollama server on the compute node using port `11551`.

```bash
export OLLAMA_PORT=11551
export OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT}

ollama serve &
```

To access the server from my Windows machine, I created an SSH tunnel:

```bash
ssh -J zfathalli@157.159.104.128 -N \
-L 11551:127.0.0.1:11551 \
zfathalli@starfighter-slurm-node-02-1
```

I checked the connection using:

```bash
curl http://127.0.0.1:11551
```

The server returned:

```text
Ollama is running
```

### 1.3 Models

I downloaded two models:

| Model | Purpose | Size |
|---|---|---:|
| qwen2.5:7b | Text generation | 4.7 GB |
| qwen3-embedding:0.6b | Text embeddings | 639 MB |

I tested the generation model with:

```bash
ollama run qwen2.5:7b \
"Réponds en français : donne 3 avantages du RAG."
```

The model successfully generated a response in French. It mentioned improved answer relevance, reduced training requirements and greater flexibility.

The embedding model was also downloaded successfully.

### 1.4 Screenshot

![Ollama server, models and generation test](img/Q1_ollama_setup.png)

---

## Exercise 2 - Dataset Preparation

### 2.1 Administrative documents

I selected four administrative PDFs from the Télécom SudParis eCampus:

- `2026-04-23-TSP-DAG-RS-FISA-VF.pdf`
- `2026-05-21-TSP-DAG-RI-VF.pdf`
- `2026-05-21-TSP-DAG-RS-FISE-VF.pdf`
- `Charte_IMT_IA_en_formation.pdf`

They cover academic regulations, internal regulations and the use of generative AI in education.

All four files were placed in `TP4/data/admin_pdfs/`.

### 2.2 Python environment and dependencies

I reused the existing Conda environment `csc8614_tp2` to avoid creating another environment.

The environment uses Python 3.11.18.

The following libraries were installed:

| Library | Version |
|---|---|
| LangChain | 1.6.0 |
| LangChain Community | 0.4.2 |
| LangChain Ollama | 1.2.0 |
| ChromaDB | 1.5.9 |
| LangChain Chroma | 1.2.0 |
| LangChain Text Splitters | 1.2.0 |
| PyPDF | 7.3.1 |
| Tqdm | 4.67.1 |

All required imports worked correctly, and `pip check` reported no broken requirements.

### 2.3 University email extraction

I used the provided `download_emails_imap.py` script to retrieve emails from the university mail server.

The connection used IMAP over SSL:

- Server: `z.imt.fr`
- Port: `993`
- Start date: 11 November 2026

The first extraction downloaded 240 emails.

During a subsequent run, the script found 242 emails in total. It downloaded two additional emails and skipped the 240 that were already present.

The final dataset therefore contained 242 Markdown email files.

| Metric | Result |
|---|---:|
| Initial emails downloaded | 240 |
| Additional emails downloaded | 2 |
| Final number of email files | 242 |
| Storage size | Approximately 2 MB |
| SQLite cache size | 76 KB |

Each email was saved as a separate Markdown file in `TP4/data/emails/`.

The SQLite cache was created in `TP4/data/cache/` to keep track of downloaded emails and avoid downloading them again.

### 2.4 Git privacy

I added the following directories to `.gitignore`:

- `TP4/data/emails/`
- `TP4/data/admin_pdfs/`
- `TP4/data/cache/`

This prevents private emails and administrative documents from being uploaded to the Git repository.

### 2.5 Screenshots

![Dataset preparation and dependency verification](img/Q2_dataset_verification.png)

![Email extraction, file count and email preview](img/Q2_email_extraction.png)

---

## Exercise 3 - Document Indexing

### 3.1 Indexing configuration

The next step was to process the emails and PDFs and store their embeddings in ChromaDB.

I completed the missing parameters in `build_index.py` using the following configuration:

| Parameter | Value |
|---|---|
| Embedding model | `qwen3-embedding:0.6b` |
| Ollama port | 11551 |
| Chunk size | 800 |
| Chunk overlap | 120 |
| Batch size | 8 |
| Chroma collection | `tp4_rag` |

The chunk size determines the maximum size of each text segment. The overlap keeps some text shared between consecutive chunks so that information is not lost at their boundaries.

### 3.2 Indexing execution

I executed the indexing script:

```bash
python -u TP4/build_index.py
```

The script loaded the emails and extracted the pages from the administrative PDFs.

The results were:

| Metric | Result |
|---|---:|
| Emails loaded | 240 |
| PDF pages loaded | 91 |
| Total raw documents | 331 |
| Total chunks generated | 2,918 |
| Embedding batches | 365 |
| Embedding time | 4 min 48 sec |

The script detected an existing ChromaDB directory, deleted it and rebuilt the index.

The embedding process reached 100%, and the script confirmed that the persistent index was created in:

`TP4/chroma_db/`

The execution finished successfully with exit code 0.

The index was built using the 240 emails available at that time. Two additional emails were downloaded afterwards, but I kept the existing index without rebuilding it.

### 3.3 Index verification

I checked that the ChromaDB directory was created and contained the expected files.

The directory contains:

- `chroma.sqlite3`
- A collection directory containing the indexed data.

The database file was approximately 19 MB.

### 3.4 Screenshots

![Indexing execution and results](img/Q3_indexing.png)

![ChromaDB directory verification](img/Q3_chromadb_files.png)

---

## Exercise 4 - Retrieval Testing and Analysis

### 4.1 Retrieval configuration

Before running the complete RAG pipeline, I tested the retrieval component independently using `test_retrieval.py`.

I used the same embedding model as in Exercise 3 and configured the retriever to return the five most relevant chunks for each question.

| Parameter | Value |
|---|---|
| Embedding model | `qwen3-embedding:0.6b` |
| TOP_K | 5 |
| Ollama port | 11551 |
| Vector database | ChromaDB |

### 4.2 Retrieval experiments

I tested the three reference questions provided in the assignment.

#### Question 1 - PFE topics

Question: Quels sont les sujets de PFE proposés ?

The first retrieved result is an email entitled `PRO8605 DESCRIPTIF DU PROJET PFE`, which is directly related to a PFE project.

However, the displayed excerpt does not contain enough information to identify the proposed topics. Some of the other retrieved results are unrelated administrative documents and emails.

The retriever identifies a potentially relevant source, but the returned information is not sufficient to answer the question completely.

![PFE retrieval results](img/Q4_retrieval_results1.png)

#### Question 2 - UE validation

Question: Comment valider une UE ?

The first retrieved result comes from the official FISE study regulations. It contains the rules concerning the validation of an Unité d'Enseignement.

The retrieved excerpt confirms that an UE is validated when its final grade is at least 10/20 and no ECUE final grade is strictly below 7/20.

The results are relevant, although some chunks are redundant and other results come from the FISA regulations rather than the FISE regulations.

![UE validation retrieval results](img/Q4_retrieval_results2.png)

#### Question 3 - Language Models exam

Question: What is the date of the exam of the Language Models course?

The first retrieved result is the professor's email concerning the CSC8614 course schedule, including the final exam date and lab report deadline.

This is the expected source for the question. However, the other retrieved results are less relevant and include unrelated university emails and administrative documents.

![Exam date retrieval results](img/Q4_retrieval_results3.png)

### 4.3 Retrieval analysis

The retrieval experiments show that the system can identify relevant sources for the three reference questions. However, the quality of the retrieved results varies.

| Question | First retrieved source | Observation |
|---|---|---|
| PFE topics | Relevant email | The excerpt does not contain enough details |
| UE validation | Official FISE regulations | Relevant information, with some redundancy |
| Exam date | Professor's email | Correct source, followed by less relevant results |

The main limitations are the presence of irrelevant documents, repeated chunks from the same source and occasional confusion between FISE and FISA regulations.

I kept the initial configuration with `TOP_K=5` for the next exercise to evaluate how the language model handles both relevant and insufficient retrieved context.

---

## Exercise 5 - RAG Answer Generation

### 5.1 RAG configuration

After testing retrieval independently, I completed `rag_answer.py` to connect the retriever to the language model.

The configuration used was:

| Parameter | Value |
|---|---|
| Embedding model | `qwen3-embedding:0.6b` |
| LLM model | `qwen2.5:7b` |
| TOP_K | 5 |
| Ollama port | 11551 |

The script retrieves the five most relevant chunks, builds a context with numbered document references and sends the question and context to the language model.

The prompt also includes two important rules: the answer must rely only on the retrieved context, and the model must return `Insufficient information.` when the available information is not sufficient.

### 5.2 PFE question

Question: Quels sont les sujets de PFE proposés ?

The system returned:

`Insufficient information.`

It explained that the retrieved documents mention a PFE project but do not provide enough details to identify the proposed subjects.

This result is appropriate because the retrieved email does not contain the necessary information.

![RAG answer for PFE question](img/Q5_PFE.png)

### 5.3 UE validation question

Question: Comment valider une UE ?

The system answered that an UE must have a final grade of at least 10/20 and that no ECUE final grade can be strictly below 7/20.

It also mentioned that if an UE is not validated, the student is allowed to retake the examinations of all ECUE components of that UE.

I checked the official FISE regulations (page 29). They confirm that the UE grade is calculated using the weighted average of its ECUE grades. It must be at least 10/20, and no ECUE final grade can be strictly below 7/20.

The answer is consistent with the official regulations and includes document citations.

![RAG answer for UE validation](img/Q5_UE.png)

### 5.4 Language Models exam date

Question: What is the date of the exam of the Language Models course?

The system returned:

Friday, February 5th, at 9:00 AM.

The answer included a citation to the retrieved email.

I checked the original email from the course instructor and confirmed that the date and time are correct.

![RAG answer for exam date](img/Q5_exam_date.png)

### 5.5 Robustness test

To test whether the system could avoid generating unsupported answers, I asked a question unrelated to the available documents.

Question: What will the weather be in Paris tomorrow?

The system returned:

`Insufficient information.`

It also identified the missing information and explained that the retrieved documents concern university emails and administrative regulations rather than weather forecasts.

The model did not invent a weather prediction.

This test confirms that the system can refuse to answer when the knowledge base does not contain relevant information.

![RAG robustness test](img/Q5_robustness.png)

### 5.6 Results

The tests show that the RAG pipeline can retrieve information from university documents and generate answers with source citations.

| Test | Result |
|---|---|
| PFE topics | Correct abstention |
| UE validation | Correct answer with citations |
| Exam date | Correct answer with citation |
| Weather question | Correct abstention |

The system successfully answered questions when relevant information was available and refused to answer when the retrieved context was insufficient.



## Exercise 6 - Evaluation and Error Analysis

### 6.1 Evaluation dataset

I created a dataset of 12 realistic questions in `TP4/eval/questions.json`.

The questions cover two types of information:

- 6 questions about university emails.
- 6 questions about administrative regulations.

Each question includes its expected document type. This allows me to check whether the retriever finds the appropriate source category.

![Evaluation questions dataset](img/Q6_dataset.png)

### 6.2 Retrieval evaluation

I completed `eval_recall.py` using the same embedding model as the indexing stage.

The evaluation uses TOP_K = 5. For each question, the script checks whether at least one retrieved document belongs to the expected category.

The latest execution gave the following result:

| Metric | Result |
|---|---:|
| Total questions | 12 |
| Correct retrievals | 11 |
| Incorrect retrievals | 1 |
| Hit@5 | 91.67% |

A previous execution gave 12/12, while the second execution gave 11/12. The difference concerned question Q10, for which no administrative PDF appeared in the five retrieved results during the latest run.

This evaluation measures whether the expected document type appears in the retrieved results. It does not directly measure the correctness of the generated answers.

![Retrieval evaluation results - first part](img/Q6_recall1.png)

![Retrieval evaluation results - second part](img/Q6_recall2.png)

### 6.3 Qualitative evaluation of generated answers

I selected three questions from the evaluation dataset and evaluated their generated answers.

| Question | Evaluation | Score |
|---|---|---:|
| PFE topics | The system correctly refused to invent information, but could not provide the requested subjects. | 1/2 |
| Language Models exam date | The answer correctly identified February 5th at 9:00 AM, with an email citation. | 2/2 |
| UE validation | The answer correctly explained the validation requirements and cited the official regulations. | 2/2 |

The total score is 5/6.

The results show that the system can provide accurate answers when relevant information is retrieved. It can also recognize when the available context is insufficient.

The corresponding RAG executions are shown in Section 5, with screenshots `Q5_PFE.png`, `Q5_exam_date.png` and `Q5_UE.png`.

### 6.4 Error analysis

I identified two limitations during the experiments.

**Failure 1 - Question Q10: UE not validated**

During the latest retrieval evaluation, the system returned five email documents instead of an administrative PDF.

The probable cause is that the relevant regulation was not included in the top five results.

A possible improvement would be to increase TOP_K or introduce a reranking step to improve the selection of relevant documents.

**Failure 2 - Question about PFE topics**

For the PFE question, the retriever identified an email related to a PFE project, but the retrieved excerpt did not contain enough information to identify the proposed subjects.

The RAG system therefore returned "Insufficient information."

This behaviour respects the instruction not to invent information, but it does not fully answer the question.

A possible improvement would be to retrieve more relevant chunks and improve the chunking strategy. If the original email does not contain the requested details, additional source documents would also be necessary.

### 6.5 Final conclusion

The RAG pipeline successfully indexed university emails and administrative documents and generated answers with source citations.

The latest retrieval evaluation achieved 91.67% Hit@5, although one question was not retrieved correctly.

The main limitation is the relevance of the retrieved context, which can affect the final answer.

The system also showed that it can avoid inventing information when the context is insufficient.

If I had to improve this system, I would prioritize better retrieval through metadata filtering and reranking.

