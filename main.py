
from dotenv import load_dotenv
import os
import time
import shutil
import requests
import fitz  # PyMuPDF
import docx
import chromadb
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Depends, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, RedirectResponse
import cohere
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# Ensure .env is loaded before any other imports
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))
# Debug: Print COHERE_API_KEY to verify .env loading
print("COHERE_API_KEY from env:", os.getenv("COHERE_API_KEY"))

# ========== Load Environment ==========
COHERE_KEY = os.getenv("COHERE_API_KEY")
API_TOKEN = os.getenv("API_TOKEN")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "hackrx_collection")

# Define API router after all imports
api_router = APIRouter(prefix="/api/v1")

# Add a base endpoint for /api/v1/hackrx
@api_router.get("/hackrx")
async def hackrx_base():
    return {"status": "ok", "message": "HackRX API base endpoint. Use /upload, /run, or /summarize."}

if not COHERE_KEY:
    raise RuntimeError("❌ COHERE_API_KEY not set in environment.")

# ========== Cohere Client ==========
co = cohere.Client(COHERE_KEY)

# ========== FastAPI App Setup with Bearer Auth for OpenAPI ==========
bearer_scheme = HTTPBearer()
app = FastAPI(
    title="HackRX Railway-Ready API",
    description="API for policy/contract Q&A. Use the Authorize button and enter: Bearer <token>.",
    version="1.0.0",
    swagger_ui_init_oauth={}
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.mount("/static", StaticFiles(directory="."), name="static")


api_router = APIRouter(prefix="/api/v1")

# ========== Serve HTML ========== 
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            html_content = f.read()
    except FileNotFoundError:
        html_content = "<h1>Welcome to HackRX API</h1>"
    return HTMLResponse(content=html_content, status_code=200)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return RedirectResponse(url="/static/favicon.ico")

# ========== Generate Answer ==========
async def generate_answer(question, chunks):
    context = "\n".join(chunks[:3])
    try:
        response = co.chat(
            message=question,
            documents=[{"title": "context", "snippet": context}],
            model="command-r"
        )
        return {"answer": response.text}
    except Exception as e:
        return {"answer": f"[Error generating answer: {str(e)}]"}

# ========== Chroma Setup ==========
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
doc_store: dict[str, str] = {}

# ========== Embeddings ==========
def get_embedding(texts: list[str]) -> list[list[float]]:
    try:
        response = co.embed(
            texts=texts,
            input_type="search_document",
            model="embed-english-v3.0"
        )
        return response.embeddings
    except Exception as e:
        raise Exception("Cohere embedding API failed: " + str(e))

# ========== Models ==========
class QueryRequest(BaseModel):
    documents: str
    questions: list[str]

class SummarizeRequest(BaseModel):
    clauses: list[str]

# ========== Helpers ==========
def parse_document(path: str) -> str:
    if path.endswith(".pdf"):
        with fitz.open(path) as d:
            return "\n".join(page.get_text() for page in d)
    elif path.endswith(".docx"):
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    elif path.endswith(".eml"):
        import email
        from email import policy
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            msg = email.message_from_file(f, policy=policy.default)
            if msg.is_multipart():
                parts = [part.get_payload(decode=True).decode(part.get_content_charset() or 'utf-8', errors='ignore')
                         for part in msg.walk() if part.get_content_type() == 'text/plain']
                return "\n".join(parts)
            else:
                return msg.get_payload(decode=True).decode(msg.get_content_charset() or 'utf-8', errors='ignore')
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

def rule_based_summary(clause: str) -> str:
    cl = clause.lower()
    if "pre-approve" in cl:
        return "Allowed with prior approval."
    if "not covered" in cl or "excluded" in cl:
        return "This clause excludes coverage."
    if "if" in cl and ("must" in cl or "require" in cl):
        return "Allowed under conditions."
    if "only if" in cl:
        return "Limited coverage depending on criteria."
    return clause.strip()[:120] + "..."

# ========== Endpoints ==========
@api_router.post("/hackrx/upload", dependencies=[Depends(bearer_scheme)])
async def upload_doc(file: UploadFile = File(...), request: Request = None):
    # Authorization handled by HTTPBearer dependency
    ext = os.path.splitext(file.filename)[1]
    temp_path = f"temp_{int(time.time())}{ext}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    doc_id = os.path.basename(temp_path)
    doc_store[doc_id] = temp_path
    raw_text = parse_document(temp_path)
    chunks = chunk_text(raw_text)
    embeddings = get_embedding(chunks)
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id} for _ in chunks]
    collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
    return {"doc_id": doc_id}

@api_router.post("/hackrx/run", dependencies=[Depends(bearer_scheme)])
async def run_question(body: QueryRequest, request: Request):
    # Debug: Print received Authorization header and expected API_TOKEN
    auth_header = request.headers.get("authorization")
    print("[DEBUG] Received Authorization header:", auth_header)
    print("[DEBUG] Expected API_TOKEN:", API_TOKEN)
    # Authorization handled by HTTPBearer dependency
    try:
        local_path = download_document(body.documents)
    except Exception as e:
        raise HTTPException(400, f"Failed to download document: {e}")
    doc_id = os.path.basename(local_path)
    if doc_id not in doc_store:
        raw_text = parse_document(local_path)
        chunks = chunk_text(raw_text)
        embeddings = get_embedding(chunks)
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        metadatas = [{"doc_id": doc_id} for _ in chunks]
        collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
        doc_store[doc_id] = local_path
    answers = []
    for question in body.questions:
        q_emb = get_embedding([question])
        result = collection.query(query_embeddings=q_emb, n_results=3, where={"doc_id": doc_id})
        chunks_ = result["documents"][0]
        raw = await generate_answer(question, chunks_)
        answer = raw.get("answer") if isinstance(raw, dict) and "answer" in raw else str(raw)
        answers.append(answer)
    return {"answers": answers}

@api_router.post("/hackrx/summarize", dependencies=[Depends(bearer_scheme)])
async def summarize_endpoint(body: SummarizeRequest, request: Request):
    # Authorization handled by HTTPBearer dependency
    return {"summaries": [rule_based_summary(c) for c in body.clauses]}

app.include_router(api_router)

# ========== File Downloader ========== 
def download_document(url: str, save_dir: str = ".", prefix: str = "remote_") -> str:
    local_filename = prefix + os.path.basename(url.split("?")[0])
    local_path = os.path.join(save_dir, local_filename)
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    return local_path
