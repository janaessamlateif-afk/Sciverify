# Sciverify
AI-powered scientific claim verification system using RAG, FAISS, and Large Language Models.

## Demo


https://github.com/user-attachments/assets/abaff4dd-2b79-4182-a59f-7ca47d03de4b



##  Project Overview

SciVerify is an AI-powered scientific claim verification system designed to evaluate scientific statements using evidence retrieved from research papers.

The application combines Retrieval-Augmented Generation (RAG), semantic search, and a Large Language Model (LLM) to provide evidence-based verification results with supporting explanations and references.

##  Key Features

- **Scientific Claim Verification:** Analyzes scientific statements against research evidence.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from research papers.
- **Semantic Search:** Uses FAISS for efficient similarity-based retrieval.
- **Evidence Analysis:** Generates explanations based on retrieved scientific sources.
- **Source References:** Displays supporting research papers.
- **Input Validation:** Rejects non-scientific or irrelevant inputs.

##  Technologies Used

| Technology            | Purpose                   |
| --------------------- | ------------------------- |
| Python                | Core development          |
| Streamlit             | Interactive web interface |
| Qwen2.5-1.5B-Instruct | Language model            |
| Sentence Transformers | Text embeddings           |
| FAISS                 | Vector similarity search  |
| PyMuPDF               | PDF text extraction       |
| Hugging Face          | Model integration         |

##  Participant
| Field            | Value                                  |
| ---------------- | -------------------------------------- |
| Full Name        | Jana Essam Abdellateif                 |
| Project Name     | SciVerify                              |
| GitHub Username  | janaessamlateif-afk                    |
| Challenge Batch  | November–December 2026                 |
| Training Program | Large Language Models (LLMs) Program  |
| Organization     | [**Edrak for AI**](https://edrak4ai.com/en) |

##  How It Works

1. User enters a scientific claim.
2. The claim is converted into a semantic embedding.
3. FAISS retrieves the most relevant research paper chunks.
4. The retrieved evidence is passed to the LLM.
5. The model analyzes the evidence and generates a verification result.
6. SciVerify displays the verdict, explanation, and supporting sources.

##  Project Structure

```text
SciVerify/
├── sciverify.py
├── requirements.txt
├── chunks.json
├── faiss_index.bin
├── README.md
└── research_papers/
```

##  Installation

Clone the repository:

```bash
git clone https://github.com/janaessamlateif-afk/Sciverify.git
cd Sciverify
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run sciverify.py
```

##  Research Domain

**Health & Nutrition**

The knowledge base consists of scientific research papers related to health and nutrition.

##  Future Improvements

- Expand the scientific research knowledge base.
- Improve retrieval accuracy.
- Add more research domains.
- Enhance evaluation and evidence analysis.
