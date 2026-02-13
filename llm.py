import re
from langchain_groq import ChatGroq
from pypdf import PdfReader
from streamlit import json


GROQ_MODEL = "llama-3.1-8b-instant"
EMBEDDIGS_MODEL ="all-MiniLM-L6-v2"
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TEMPERATURE=0

def clean_text(txt: str) -> str:
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()

def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return clean_text(text)

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def groq_llm():
    return ChatGroq(model=GROQ_MODEL, temperature=0)

def safe_json_from_llm(output: str):
    """Extract JSON even if model returns extra text."""
    # attempt to find JSON object
    match = re.search(r"\{.*\}", output, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
  
def extract_entities_relations(llm, chunk: str):
    """
    Use Groq to extract entities + relationships from chunk.
    Returns dict with entities + relations.
    """
    prompt = f"""
You are an information extraction system.

Extract ENTITIES and RELATIONSHIPS from the text.

Return ONLY valid JSON in this format:
{{
  "entities": [
    {{"name": "Entity Name", "type": "Person|Organization|Place|Product|Concept|Other"}}
  ],
  "relations": [
    {{"source": "Entity Name", "target": "Entity Name", "relation": "RELATIONSHIP_TYPE"}}
  ]
}}

Rules:
- Entities should be short names (not long sentences)
- Use simple relation types like: WORKS_FOR, OWNS, LOCATED_IN, PART_OF, RELATED_TO, USED_FOR, CAUSES
- Do not hallucinate; only use text evidence
- If none found return empty lists

TEXT:
\"\"\"{chunk}\"\"\"
"""
    res = llm.invoke(prompt).content
    data = safe_json_from_llm(res)
    if not data:
        return {"entities": [], "relations": []}

    entities = data.get("entities", [])
    relations = data.get("relations", [])
    # basic cleanup
    entities = [e for e in entities if e.get("name")]
    relations = [r for r in relations if r.get("source") and r.get("target")]
    return {"entities": entities, "relations": relations}

def answer_with_graph(llm, question, graph_facts):
    context = "\n".join(graph_facts[:30]) if graph_facts else "No graph facts found."
    prompt = f"""
You are a helpful assistant answering questions using Graph facts extracted from a PDF.

Graph facts:
{context}

Rules:
- Use ONLY graph facts to answer
- If you cannot answer, say: "I don't know based on the graph."

Question:
{question}
"""
    return llm.invoke(prompt).content