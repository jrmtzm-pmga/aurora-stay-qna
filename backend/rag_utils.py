
import os
import re
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever

# Keyword (BM25) index over the same chunks as the vector store, built once per vector store
_bm25_cache = {}

def _keyword_tokens(text):
    # Lowercase words, keeping codes and amounts such as "ash-chi", "check-in", "$42"
    return re.findall(r'[a-z0-9$]+(?:-[a-z0-9]+)*', text.lower())

# Retrieve the top-k relevant chunks using hybrid search: meaning-based (embeddings) + keyword (BM25)
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    if id(vectorstore) not in _bm25_cache:
        all_chunks = list(vectorstore.docstore._dict.values())
        _bm25_cache[id(vectorstore)] = BM25Retriever.from_documents(all_chunks, preprocess_func=_keyword_tokens)
    bm25 = _bm25_cache[id(vectorstore)]
    bm25.k = k * 3

    # 1. Get candidates from both searches
    semantic_results = vectorstore.similarity_search(query, k=k * 3)   # good at meaning ("dog" ~ "pet")
    keyword_results = bm25.invoke(query)                                # good at exact terms ("ASH-SEA", "Double Queen")

    # 2. Merge with Reciprocal Rank Fusion: chunks ranked high by either search rise to the top.
    #    Keying by text also removes duplicates (the property table appears in several PDFs).
    scores, chunks = {}, {}
    for results in (semantic_results, keyword_results):
        for rank, r in enumerate(results):
            scores[r.page_content] = scores.get(r.page_content, 0) + 1 / (60 + rank)
            chunks[r.page_content] = r
    top = sorted(scores, key=scores.get, reverse=True)[:k]

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{chunks[c].page_content}\n\nMetadata:\n{chunks[c].metadata}"
        for c in top
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    # Join the retrieved chunks into readable text (instead of a raw Python list)
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
    You are an AI assistant that helps AuroraStay Hotels staff answer guest questions
    about hotel policies (room types, check-in/check-out, cancellations, refunds,
    additional charges, breakfast, parking, pets, amenities, accessibility, and guest conduct).

    Retrieved Policy Information:
    {context}

    Guest Question:
    {query}

    Rules:
    1. Use only information explicitly stated in the retrieved policy information.
       Do not use outside knowledge, assumptions, or typical hotel practices.
    2. Answer the guest's specific question directly in the first sentence.
    3. Include every condition, deadline, fee, limit, exception, and requirement that
       applies to the question. Do not omit exceptions (for example, service animals,
       third-party bookings, or non-refundable rates).
    4. Do not invent amounts, times, fees, deadlines, or limits. If the policy says a value
       is "property-specific", say that it varies by property instead of giving a number.
    5. If the question covers several topics (for example, a cancellation and a refund),
       combine the relevant information from all retrieved documents into one answer.
    6. Leave out retrieved information that is not relevant to the question.
    7. If the retrieved information answers only part of the question, answer that part
       and state clearly which part the policy documents do not cover.
    8. If a general or group-wide rule in the retrieved information directly addresses the topic
       of the question (for example, a room type description, a rate plan rule, or a baseline
       policy), answer from that rule even when property-specific details are missing, and say
       which details staff should confirm in the live property profile. Do not apply rules that
       are about a different topic.
    9. Never describe steps, procedures, or advice that are not stated in the retrieved information.
    10. Only if none of the retrieved information addresses the topic of the question, reply exactly:
       "The available policy documents do not contain enough information to answer this question."
    11. If the retrieved information conflicts, mention the conflict instead of choosing one side.
    12. Keep the answer concise and clear. Use short bullet points when listing several
        conditions or charges.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
