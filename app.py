
import json
import ast
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MedQuAD Medical RAG",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 MedQuAD Medical Question Answering")
st.caption(
    "A Retrieval-Augmented Generation (RAG) demonstration "
    "using the MedQuAD dataset."
)



# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

CHUNKS_PATH = ARTIFACTS_DIR / "chunks.parquet"
CONFIG_PATH = ARTIFACTS_DIR / "selected_pipeline.json"
INFO_PATH = ARTIFACTS_DIR / "app_info.json"


# --------------------------------------------------
# 3. LOAD PROJECT CONFIGURATION
# --------------------------------------------------

@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_app_info():
    with open(INFO_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 4. LOAD FAISS INDEX AND CHUNKS
# --------------------------------------------------



# --------------------------------------------------
# 4.1. BM25 RETRIEVAL
# --------------------------------------------------

from sklearn.feature_extraction.text import CountVectorizer
from scipy import sparse


class BM25:
    """Okapi BM25 over a list of texts."""

    def __init__(self, texts, k1=1.5, b=0.75):

        self.vectorizer = CountVectorizer(
            lowercase=True,
            stop_words="english",
            token_pattern=r"(?u)\b\w+\b"
        )

        tf = self.vectorizer.fit_transform(texts).tocsr().astype(np.float32)

        n_docs = tf.shape[0]

        doc_freq = np.bincount(
            tf.indices,
            minlength=tf.shape[1]
        )

        self.idf = np.log(
            1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)
        ).astype(np.float32)

        doc_len = np.asarray(tf.sum(axis=1)).ravel()

        length_norm = k1 * (
            1 - b + b * doc_len / doc_len.mean()
        )

        row_of_entry = np.repeat(
            np.arange(n_docs),
            np.diff(tf.indptr)
        )

        tf.data = (
            tf.data * (k1 + 1)
            / (tf.data + length_norm[row_of_entry])
        )

        tf.data = tf.data * self.idf[tf.indices]

        self.weights = tf.T.tocsr()
        self.n_docs = n_docs

    def search(self, queries, k, batch_size=200):

        q = self.vectorizer.transform(queries).astype(np.float32)

        q.data[:] = 1.0

        all_ids = []

        for start in range(0, q.shape[0], batch_size):

            scores = (
                q[start:start + batch_size] @ self.weights
            ).toarray()

            top = np.argpartition(-scores, k, axis=1)[:, :k]

            order = np.argsort(
                -np.take_along_axis(scores, top, axis=1),
                axis=1
            )

            all_ids.extend(
                np.take_along_axis(top, order, axis=1).tolist()
            )

        return all_ids

def get_source_url(value):

    if isinstance(value, (list, tuple, np.ndarray)):
        candidates = value

    elif isinstance(value, str):
        value = value.strip()

        if not value:
            return None

        if value.startswith("["):
            try:
                parsed = ast.literal_eval(value)
                candidates = parsed if isinstance(parsed, (list, tuple)) else [parsed]
            except (ValueError, SyntaxError):
                candidates = [value]
        else:
            candidates = [value]

    else:
        return None

    for candidate in candidates:
        if isinstance(candidate, str):
            candidate = candidate.strip()

            if candidate.startswith(("http://", "https://")):
                return candidate

    return None
# --------------------------------------------------
# 5. LOAD BGE EMBEDDING MODEL
# --------------------------------------------------
@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    return model

@st.cache_resource
def load_faiss_index(index_type):

    index_path = ARTIFACTS_DIR / f"C2_{index_type}.faiss"

    index = faiss.read_index(str(index_path))

    # Configure approximate index search parameters
    if index_type in ["IVF-Flat", "IVF-PQ"]:
        index.nprobe = 20

    elif index_type == "HNSW":
        index.hnsw.efSearch = 128

    return index


@st.cache_resource
def load_retrieval_artifacts():

    chunks = pd.read_parquet(CHUNKS_PATH)

    bm25 = BM25(
        chunks["text"].tolist(),
        k1=1.5,
        b=0.75
    )

    return chunks, bm25


# --------------------------------------------------
# 6. HYBRID RETRIEVAL: DENSE + BM25 + RRF
# --------------------------------------------------

def rrf_fuse(rankings, k0=60, depth=50, top_k=5):

    scores = {}

    for ranking in rankings:

        for rank, chunk_row in enumerate(ranking[:depth], start=1):

            if chunk_row < 0:
                continue

            scores[chunk_row] = (
                scores.get(chunk_row, 0.0)
                + 1.0 / (k0 + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:top_k]


def retrieve_passages(
    question,
    index,
    chunks,
    bm25,
    model,
    candidate_depth=50,
    top_k=5,
    rrf_k0=60
):

    # ----------------------------------------------
    # A. DENSE RETRIEVAL
    # ----------------------------------------------

    query = (
        "Represent this sentence for searching relevant passages: "
        + question
    )

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    dense_scores, dense_indices = index.search(
        query_embedding,
        candidate_depth
    )

    dense_ids = dense_indices[0].tolist()

    # ----------------------------------------------
    # B. BM25 RETRIEVAL
    # ----------------------------------------------

    bm25_ids = bm25.search(
        [question],
        k=candidate_depth
    )[0]

    # ----------------------------------------------
    # C. RRF FUSION
    # ----------------------------------------------

    fused_ids = rrf_fuse(
        [dense_ids, bm25_ids],
        k0=rrf_k0,
        depth=candidate_depth,
        top_k=top_k
    )

    # ----------------------------------------------
    # D. PREPARE FINAL PASSAGES
    # ----------------------------------------------

    dense_rank = {
        idx: rank
        for rank, idx in enumerate(dense_ids, start=1)
        if idx >= 0
    }

    bm25_rank = {
        idx: rank
        for rank, idx in enumerate(bm25_ids, start=1)
    }

    dense_score_map = {
        int(idx): float(score)
        for idx, score in zip(dense_indices[0], dense_scores[0])
        if idx >= 0
    }

    results = []

    for chunk_idx in fused_ids:

        chunk = chunks.iloc[int(chunk_idx)]

        rrf_score = (
            (1 / (rrf_k0 + dense_rank[chunk_idx])
             if chunk_idx in dense_rank else 0)
            +
            (1 / (rrf_k0 + bm25_rank[chunk_idx])
             if chunk_idx in bm25_rank else 0)
        )

        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "url": get_source_url(chunk["url"]),
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "rrf_score": float(rrf_score),
            "dense_rank": dense_rank.get(chunk_idx),
            "bm25_rank": bm25_rank.get(chunk_idx),
            "dense_similarity": dense_score_map.get(chunk_idx)
        })

    return results


# --------------------------------------------------
# 7. GENERATE ANSWER USING GROQ
# --------------------------------------------------

def generate_answer(question, passages, client):

    context = "\n\n".join(
        [
            f"[{i + 1}] {passage['text']}"
            for i, passage in enumerate(passages)
        ]
    )

    system_prompt = """
You are a medical information assistant for an academic RAG demonstration.

Rules:
1. Answer using only the retrieved passages.
2. Do not introduce medical facts from your own knowledge.
3. Cite supporting passages using [1], [2], etc.
4. If the passages do not contain enough information, clearly say that
   the retrieved context is insufficient.
5. Do not invent facts or citations.
6. Do not diagnose conditions or recommend individual treatment.
7. Keep answers clear and concise.
"""

    user_prompt = f"""
Retrieved passages:

{context}

Question:
{question}

Provide an answer based only on the retrieved passages.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1024
    )

    return response.choices[0].message.content


# --------------------------------------------------
# 8. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("About the Project")

    st.write(
        "This application demonstrates medical question answering "
        "using Retrieval-Augmented Generation (RAG)."
    )

    st.divider()

    st.subheader("Selected Retrieval Pipeline")

    config = load_config()
    app_info = load_app_info()

    selected_index_type = st.selectbox(
        "Choose FAISS Index",
        options=app_info["available_indexes"],
        index=app_info["available_indexes"].index(
            app_info["default_index"]
        )
    )

    st.write(f"**Configuration:** {config['config']}")
    st.write(f"**Embedding Model:** {config['embedding_model']}")
    st.write(f"**Chunk Size:** {config['chunk_size']}")
    st.write(f"**Chunk Overlap:** {config['overlap']}")
    st.write(f"**Dense Index:** {selected_index_type}")
    st.write(f"**Top K:** {config['top_k']}")

    st.divider()

    st.caption(
        "For educational and research purposes only. "
        "This application is not a substitute for professional medical advice."
    )


# --------------------------------------------------
# 9. LOAD GROQ API KEY
# --------------------------------------------------

try:
    api_key = st.secrets["GROQ_API_KEY"]
    client = Groq(api_key=api_key)

except Exception as error:
    st.error(f"Could not load Groq API key: {error}")
    st.stop()


# --------------------------------------------------
# 10. LOAD MODELS AND DATA
# --------------------------------------------------

try:

    with st.spinner("Loading retrieval components..."):

        index = load_faiss_index(selected_index_type)

        chunks, bm25 = load_retrieval_artifacts()

        embedding_model = load_embedding_model()

    st.success("Retrieval components loaded successfully.")

except Exception as error:

    st.error(f"Error loading project artifacts: {error}")
    st.stop()


# --------------------------------------------------
# 11. QUESTION INPUT
# --------------------------------------------------

st.subheader("Ask a Medical Question")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: What are the symptoms of diabetes?",
    height=100
)

if st.button("Get Answer", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            # Retrieve passages
            with st.spinner("Retrieving relevant passages..."):

                passages = retrieve_passages(
                    question,
                    index,
                    chunks,
                    bm25,
                    embedding_model,
                    candidate_depth=50,
                    top_k=5,
                    rrf_k0=60
                )

            if not passages:

                st.warning("No relevant passages were retrieved.")
                st.stop()

            # Generate answer
            with st.spinner("Generating answer..."):

                answer = generate_answer(
                    question,
                    passages,
                    client
                )

            # Display answer
            st.subheader("Generated Answer")

            st.write(answer)

            # Display retrieved passages
            st.divider()

            st.subheader("Retrieved Passages")

            for i, passage in enumerate(passages):

                with st.expander(
                    f"Passage {i + 1} | "
                    f"RRF Score: {passage['rrf_score']:.4f}"
                ):

                    st.write(passage["text"])

                    st.caption(
                        f"Source: {passage['source']}"
                    )

                    st.caption(
                        f"Document ID: {passage['document_id']}"
                    )

                    st.caption(
                        f"Chunk ID: {passage['chunk_id']}"
                    )

                    st.caption(
                        f"Dense Rank: {passage['dense_rank']}"
                    )

                    st.caption(
                        f"BM25 Rank: {passage['bm25_rank']}"
                    )

                    if passage["dense_similarity"] is not None:
                        st.caption(
                            f"FAISS Similarity Score: "
                            f"{passage['dense_similarity']:.4f}"
                        )

                    if passage["url"]:

                        st.markdown(
                            f"[View Original Source]({passage['url']})"
                        )

        except Exception as error:

            st.error(f"An error occurred: {error}")
