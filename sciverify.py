import os
os.environ["HF_HOME"] = r"D:\HuggingFaceCache"
os.environ["HF_HUB_CACHE"] = r"D:\HuggingFaceCache\hub"
import json
import re
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer




st.set_page_config(
    page_title="SciVerify",
    page_icon="🔬",
    layout="wide"
)


PROJECT_DIR = Path(__file__).resolve().parent

INDEX_PATH = PROJECT_DIR / "faiss_index.bin"
CHUNKS_PATH = PROJECT_DIR / "chunks.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"




@st.cache_resource(show_spinner="Loading SciVerify models and research database...")
def load_resources():

    
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index was not found: {INDEX_PATH}"
        )

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunks file was not found: {CHUNKS_PATH}"
        )

    
    faiss_index = faiss.read_index(str(INDEX_PATH))

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        research_chunks = json.load(file)

    if not research_chunks:
        raise ValueError("The research chunks file is empty.")

    if faiss_index.ntotal != len(research_chunks):
        raise ValueError(
            "The number of FAISS vectors does not match "
            "the number of research chunks."
        )

    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=device
    )

    
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_NAME
    )

   
    model_dtype = (
        torch.float16 if device == "cuda" else torch.float32
    )

    
    llm = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        torch_dtype=model_dtype
    )

   
    llm = llm.to(device)
    llm.eval()

    return (
        faiss_index,
        research_chunks,
        embedding_model,
        tokenizer,
        llm
    )




def is_reference_chunk(text):

    text = text.strip()

    heading = bool(
        re.search(
            r"(?i)^\s*(references|bibliography)\b",
            text[:300]
        )
    )

    numbered_entries = len(
        re.findall(
            r"(?m)^\s*(?:\[\d+\]|\d{1,3}[.)])\s+[A-Z]",
            text
        )
    )

    years = len(
        re.findall(r"\b(?:19|20)\d{2}\b", text)
    )

    dois = len(
        re.findall(
            r"\bdoi\b|doi\.org/",
            text,
            re.IGNORECASE
        )
    )

    return (
        heading
        or (numbered_entries >= 3 and years >= 2)
        or (dois >= 2 and years >= 2)
    )



def is_likely_not_a_claim(claim):

    text = claim.strip()
    lower_text = text.lower()

    if len(text.split()) < 5:
        return True

    non_claim_patterns = [
        r"^\s*(hi|hello|hey)\b",
        r"^\s*my name is\b",
        r"^\s*i am\b",
        r"^\s*i'm\b",
        r"^\s*how are you\b",
        r"^\s*thank you\b",
        r"^\s*good morning\b",
        r"^\s*good evening\b"
    ]

    return any(
        re.search(pattern, lower_text)
        for pattern in non_claim_patterns
    )




def retrieve_evidence(
    query,
    k,
    index,
    chunks_data,
    embedding_model
):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    search_count = min(30, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        search_count
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks_data[idx]

        if is_reference_chunk(chunk["text"]):
            continue

        results.append({
            "id": f"E{len(results) + 1}",
            "score": float(score),
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"]
        })

        if len(results) >= k:
            break

    return results




SYSTEM_PROMPT = """
You are SciVerify, a scientific evidence analysis assistant.

Analyze a scientific claim using ONLY the provided research passages.

For EACH evidence passage, determine:

1. Relevance:
   - Relevant: The passage discusses the same scientific topic
     or outcome as the claim.
   - Irrelevant: The passage does not meaningfully relate to the claim.

2. Stance:
   - Supports: The passage provides evidence directly in favor
     of the exact claim.
   - Contradicts: The passage provides evidence directly against
     the exact claim.
   - No Direct Evidence: The passage is related but does not
     establish support or contradiction.

SCIENTIFIC RULES:

- Evaluate the exact outcome stated in the claim.
- Improving blood glucose control does not mean curing diabetes.
- Diabetes management does not mean diabetes remission or cure.
- Evidence about mortality does not establish bone fracture prevention.
- Evidence about cholesterol does not establish an effect on fractures.
- Evidence about postprandial glucose can be relevant to blood glucose.
- An association does not automatically prove causation.
- A reference title or bibliography entry is not research evidence.
- Lack of evidence is not evidence of contradiction.
- Do not infer outcomes that are not stated in the passage.
- Do not treat general health benefits as direct evidence for a
  specific health outcome.
- A passage can be Relevant but have No Direct Evidence.
- Use No Direct Evidence when the passage discusses a related
  topic but does not answer the exact claim.
- If a claim says "no effect", evidence reporting a meaningful
  effect in the opposite direction contradicts that claim.
- Do not invent study findings.

For each passage, explain its classification using only its text.

Return ONLY valid JSON in this exact structure:

{
  "evidence_analysis": [
    {
      "evidence_id": "E1",
      "relevance": "Relevant",
      "stance": "Supports",
      "reason": "Explanation based on the passage"
    }
  ],
  "limitations": "Limitations of the retrieved evidence"
}

Allowed relevance values:
Relevant, Irrelevant

Allowed stance values:
Supports, Contradicts, No Direct Evidence

Do not return an overall verdict.
Do not add markdown fences or text outside the JSON.
"""




def analyze_evidence(
    claim,
    evidence,
    tokenizer,
    llm
):

    evidence_text = ""

    for item in evidence:

        evidence_text += f"""
Evidence ID: {item["id"]}
Source: {item["source"]}
Page: {item["page"]}
Text: {item["text"]}
"""

    user_prompt = f"""
Scientific Claim:
{claim}

Research Evidence:
{evidence_text}

Analyze every evidence passage independently.

Check whether each passage addresses the exact outcome
in the scientific claim.

Return the required JSON only.
"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(llm.device)

    with torch.no_grad():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=700,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[-1]:
    ]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )




def parse_evidence_analysis(response, evidence):

    try:

        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError("No JSON object found.")

        result = json.loads(response[start:end])

        if not isinstance(result.get("evidence_analysis"), list):
            raise ValueError("Invalid evidence_analysis.")

        valid_ids = {
            item["id"] for item in evidence
        }

        valid_relevance = {
            "Relevant",
            "Irrelevant"
        }

        valid_stances = {
            "Supports",
            "Contradicts",
            "No Direct Evidence"
        }

        analyzed_ids = set()

        for item in result["evidence_analysis"]:

            evidence_id = item["evidence_id"]

            if evidence_id not in valid_ids:
                raise ValueError("Unknown evidence ID.")

            if evidence_id in analyzed_ids:
                raise ValueError("Duplicate evidence ID.")

            if item["relevance"] not in valid_relevance:
                raise ValueError("Invalid relevance value.")

            if item["stance"] not in valid_stances:
                raise ValueError("Invalid stance value.")

            if (
                item["relevance"] == "Irrelevant"
                and item["stance"] != "No Direct Evidence"
            ):
                raise ValueError(
                    "Irrelevant evidence cannot have a stance."
                )

            if not isinstance(item.get("reason"), str):
                raise ValueError("Evidence reason must be text.")

            analyzed_ids.add(evidence_id)

        if analyzed_ids != valid_ids:
            raise ValueError(
                "Some evidence passages were not analyzed."
            )

        result.setdefault(
            "limitations",
            "Limitations were not provided."
        )

        return result

    except (
        json.JSONDecodeError,
        ValueError,
        KeyError,
        TypeError
    ) as error:

        return {
            "error": str(error),
            "raw_response": response
        }



def determine_verdict(analysis, claim, evidence):

    evidence_map = {
        item["id"]: item["text"].lower()
        for item in evidence
    }

    supporting = []
    contradicting = []

    claim_lower = claim.lower()

    claim_words = set(
        re.findall(r"\b[a-z]{4,}\b", claim_lower)
    )

    stop_words = {
        "that", "this", "with", "from", "have",
        "does", "doesnt", "than", "through",
        "their", "there", "which", "while",
        "about", "into", "regular"
    }

    claim_words -= stop_words

    for item in analysis["evidence_analysis"]:

        evidence_id = item["evidence_id"]

        source_text = evidence_map.get(
            evidence_id,
            ""
        )

        if item["relevance"] != "Relevant":
            continue

        if item["stance"] not in [
            "Supports",
            "Contradicts"
        ]:
            continue

        matched_words = [
            word for word in claim_words
            if re.search(
                r"\b" + re.escape(word) + r"\b",
                source_text
            )
        ]

        if len(matched_words) < 2:
            continue

        if item["stance"] == "Supports":
            supporting.append(evidence_id)

        elif item["stance"] == "Contradicts":
            contradicting.append(evidence_id)

    if supporting and contradicting:
        verdict = "Partially Supported"

    elif supporting:
        verdict = "Supported"

    elif contradicting:
        verdict = "Contradicted"

    else:
        verdict = "Insufficient Evidence"

    return {
        "verdict": verdict,
        "supporting_evidence_ids": supporting,
        "contradicting_evidence_ids": contradicting
    }




def verify_claim(
    claim,
    index,
    chunks_data,
    embedding_model,
    tokenizer,
    llm,
    k=5
):

    if is_likely_not_a_claim(claim):

        return {
            "claim": claim,
            "verdict": "Invalid Input",
            "explanation": (
                "The input does not appear to be a scientific claim."
            ),
            "evidence_analysis": [],
            "supporting_evidence_ids": [],
            "contradicting_evidence_ids": [],
            "limitations": "Please enter a scientific statement."
        }

    evidence = retrieve_evidence(
        claim,
        k,
        index,
        chunks_data,
        embedding_model
    )

    if not evidence:

        return {
            "claim": claim,
            "verdict": "Insufficient Evidence",
            "explanation": (
                "No usable research passages were retrieved."
            ),
            "evidence_analysis": [],
            "supporting_evidence_ids": [],
            "contradicting_evidence_ids": [],
            "limitations": "No usable evidence was retrieved.",
            "retrieved_evidence": []
        }

    response = analyze_evidence(
        claim,
        evidence,
        tokenizer,
        llm
    )

    analysis = parse_evidence_analysis(
        response,
        evidence
    )

    if "error" in analysis:

        return {
            "claim": claim,
            "error": analysis["error"],
            "raw_response": analysis["raw_response"]
        }

    decision = determine_verdict(
        analysis,
        claim,
        evidence
    )

    supporting = decision["supporting_evidence_ids"]
    contradicting = decision["contradicting_evidence_ids"]

    if supporting and contradicting:

        explanation = (
            "The retrieved evidence contains both supporting "
            "and contradicting findings."
        )

    elif supporting:

        explanation = (
            "Relevant retrieved evidence directly supports "
            "the scientific claim."
        )

    elif contradicting:

        explanation = (
            "Relevant retrieved evidence directly contradicts "
            "the scientific claim."
        )

    else:

        explanation = (
            "The retrieved evidence does not directly establish "
            "or contradict the scientific claim."
        )

    return {
        "claim": claim,
        "verdict": decision["verdict"],
        "explanation": explanation,
        "evidence_analysis": analysis["evidence_analysis"],
        "supporting_evidence_ids": supporting,
        "contradicting_evidence_ids": contradicting,
        "limitations": analysis.get(
            "limitations",
            "Limitations were not provided."
        ),
        "retrieved_evidence": evidence
    }




st.markdown(
    """
    <style>

    .stApp {
        background-color: #f4f7fb;
        color: #202938;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        color: #174ea6;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #526174;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #174ea6;
        font-size: 22px;
        font-weight: 700;
    }

    .result-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #dce4ef;
        margin-top: 15px;
        color: #202938;
        box-shadow: 0 2px 8px rgba(30, 50, 80, 0.05);
    }

    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #202938 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }

    .stTextArea textarea::placeholder {
        color: #7b8798 !important;
    }

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown label {
        color: #202938;
    }

    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #dce4ef;
        border-radius: 10px;
        margin-bottom: 10px;
    }

    div[data-testid="stExpander"] summary {
        color: #174ea6 !important;
    }

    .stButton button {
        background-color: #2563eb;
        color: #ffffff;
        border-radius: 9px;
        border: none;
        font-weight: 600;
        padding: 10px;
    }

    .stButton button:hover {
        background-color: #174ea6;
        color: #ffffff;
    }

    hr {
        border-color: #dce4ef !important;
    }

    .stSpinner p {
        color: #202938 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)




st.markdown(
    '<div class="main-title">🔬 SciVerify</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'LLM-Powered Scientific Claims Verification'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="result-card">
        <p style="color:#202938; text-align:center;">
            Verify scientific claims using evidence retrieved
            from scientific research papers.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

st.markdown(
    '<p class="section-title">📝 Enter Your Scientific Claim</p>',
    unsafe_allow_html=True
)

claim = st.text_area(
    "Write your claim below:",
    placeholder=(
        "Example: Dietary fiber improves blood glucose "
        "control in diabetic patients."
    ),
    height=120,
    label_visibility="collapsed"
)

verify_button = st.button(
    "🔍 Verify Claim",
    use_container_width=True,
    type="primary"
)




if verify_button:

    if not claim.strip():

        st.warning("Please enter a scientific claim.")

    else:

        try:

            with st.spinner(
                "Loading models and analyzing scientific evidence..."
            ):

                (
                    index,
                    chunks_data,
                    embedding_model,
                    tokenizer,
                    llm
                ) = load_resources()

                result = verify_claim(
                    claim,
                    index,
                    chunks_data,
                    embedding_model,
                    tokenizer,
                    llm
                )

            if "error" in result:

                st.error(
                    "An error occurred while analyzing the evidence."
                )

                st.write(
                    result.get(
                        "raw_response",
                        result["error"]
                    )
                )

            elif result["verdict"] == "Invalid Input":

                st.warning(
                    "⚠️ This does not appear to be a scientific claim."
                )

                st.info(
                    "Please enter a scientific statement related to "
                    "the research topics covered by SciVerify."
                )

            else:

                st.divider()

                st.markdown(
                    '<p class="section-title">'
                    '📊 Verification Result'
                    '</p>',
                    unsafe_allow_html=True
                )

                verdict = result["verdict"]

                if verdict == "Supported":
                    st.success("✅ Verdict: Supported")

                elif verdict == "Contradicted":
                    st.error("❌ Verdict: Contradicted")

                elif verdict == "Partially Supported":
                    st.warning("⚖️ Verdict: Partially Supported")

                else:
                    st.warning("ℹ️ Verdict: Insufficient Evidence")

                st.markdown("### 💡 Explanation")
                st.write(result["explanation"])

                st.divider()

                st.markdown(
                    '<p class="section-title">'
                    '🔬 Evidence Analysis'
                    '</p>',
                    unsafe_allow_html=True
                )

                for item in result.get("evidence_analysis", []):

                    with st.expander(item["evidence_id"]):

                        st.write(
                            "**Relevance:**",
                            item["relevance"]
                        )

                        st.write(
                            "**Stance:**",
                            item["stance"]
                        )

                        st.write(
                            "**Reason:**",
                            item["reason"]
                        )

                st.divider()

                st.markdown(
                    '<p class="section-title">'
                    '📚 Retrieved Sources'
                    '</p>',
                    unsafe_allow_html=True
                )

                for item in result.get("retrieved_evidence", []):

                    with st.expander(
                        f'{item["id"]} | {item["source"]} '
                        f'| Page {item["page"]}'
                    ):

                        st.write(
                            "**Similarity Score:**",
                            round(item["score"], 3)
                        )

                        st.write(item["text"])

                st.divider()

                st.markdown(
                    '<p class="section-title">'
                    '⚠️ Limitations'
                    '</p>',
                    unsafe_allow_html=True
                )

                st.info(
                    result.get(
                        "limitations",
                        "No limitations provided."
                    )
                )

        except Exception as error:

            st.error(
                "SciVerify could not complete the verification."
            )

            st.exception(error)
