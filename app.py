# enhanced_app.py - Updated with SEC filing support
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from transformers import pipeline, AutoTokenizer
import PyPDF2
import io
import re
import os
from typing import Dict, Any, List
from bs4 import BeautifulSoup
import hashlib
import json
from pathlib import Path
from database import db_manager, get_db, create_tables, Company, Document
from data_fetcher import SECDataFetcher
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI(title="FinanceGPT Assistant", version="0.3.0") # Version updated
create_tables()

try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except:
    pass 

# Initialize AI models (cache them globally)
print("Loading AI models...")
qa_pipeline = pipeline(
    "question-answering", 
    model="distilbert-base-uncased-distilled-squad",
    handle_impossible_answer=True
)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2') 
model = OllamaLLM(model="llama3.2")
print("✅ Models loaded successfully!")

# Simple in-memory cache for demo purposes
document_indexes = {}
document_cache = {}
processed_docs = {}

class DocumentProcessor:
    @staticmethod
    def extract_text_from_pdf(file_content: bytes) -> str:
        """Extract text from PDF bytes"""
        pdf_file = io.BytesIO(file_content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        return text
    
    @staticmethod
    def extract_text_from_html(content: str) -> str:
        """Extract and clean text from SEC HTML filings"""
        soup = BeautifulSoup(content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text and clean it
        text = soup.get_text()
        
        # Clean up whitespace and formatting
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        # Remove common SEC filing artifacts
        text = re.sub(r'Table of Contents.*?(?=\n\n|\n[A-Z])', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        
        return text
    
    @staticmethod
    def chunk_text(text: str, max_length: int = 4000, overlap: int = 200) -> List[Dict]:
        """Split text into overlapping chunks with metadata"""
        sentences = text.split('. ')
        chunks = []
        current_chunk = ""
        chunk_id = 0
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip() + ". "
            
            if len(current_chunk + sentence) < max_length:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunks.append({
                        'id': chunk_id,
                        'text': current_chunk.strip(),
                        'start_sentence': max(0, i - len(current_chunk.split('. '))),
                        'end_sentence': i,
                        'length': len(current_chunk)
                    })
                    chunk_id += 1
                    
                    # Create overlap for better continuity
                    overlap_sentences = sentences[max(0, i-3):i]
                    current_chunk = '. '.join(overlap_sentences) + ". " + sentence
                else:
                    current_chunk = sentence
        
        # Add final chunk
        if current_chunk:
            chunks.append({
                'id': chunk_id,
                'text': current_chunk.strip(),
                'start_sentence': len(sentences) - len(current_chunk.split('. ')),
                'end_sentence': len(sentences),
                'length': len(current_chunk)
            })
        
        return chunks
    
    @staticmethod
    def extract_financial_entities(text: str) -> Dict[str, List[str]]:
        """Extract financial entities using regex patterns"""
        
        # Financial patterns
        revenue_pattern = r'(?:revenue|net sales|total revenue).*?\$?[\d,]+\.?\d*\s*(?:million|billion|thousand)?'
        profit_pattern = r'(?:net income|profit|earnings).*?\$?[\d,]+\.?\d*\s*(?:million|billion|thousand)?'
        risk_pattern = r'(?:risk factors?|risks?|challenges?).*?(?:\.|;)'
        
        entities = {
            'revenue_mentions': re.findall(revenue_pattern, text, re.IGNORECASE),
            'profit_mentions': re.findall(profit_pattern, text, re.IGNORECASE),
            'risk_mentions': re.findall(risk_pattern, text, re.IGNORECASE)[:10]  # Limit to first 10
        }
        
        return entities
    
# In-memory cache for active documents
active_documents = {}

@app.on_event("startup")
async def startup_event():
    """Initialize the database with sample companies"""
    print("🚀 Starting FinanceGPT Assistant...")
    await setup_sample_companies()
    print("✅ Database initialized!")

async def setup_sample_companies():
    """Add 100+ companies to the database"""
    
    # Sample S&P 500 companies with real data
    companies_data = [
        # Tech Giants
        {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology", "industry": "Consumer Electronics", "market_cap": "$3.0T"},
        {"ticker": "MSFT", "name": "Microsoft Corporation", "sector": "Technology", "industry": "Software", "market_cap": "$2.8T"},
        {"ticker": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology", "industry": "Internet Services", "market_cap": "$1.7T"},
        {"ticker": "AMZN", "name": "Amazon.com Inc.", "sector": "Consumer Discretionary", "industry": "E-commerce", "market_cap": "$1.5T"},
        {"ticker": "NVDA", "name": "NVIDIA Corporation", "sector": "Technology", "industry": "Semiconductors", "market_cap": "$1.8T"},
        {"ticker": "TSLA", "name": "Tesla Inc.", "sector": "Consumer Discretionary", "industry": "Electric Vehicles", "market_cap": "$800B"},
        {"ticker": "META", "name": "Meta Platforms Inc.", "sector": "Technology", "industry": "Social Media", "market_cap": "$750B"},
        {"ticker": "NFLX", "name": "Netflix Inc.", "sector": "Communication Services", "industry": "Streaming", "market_cap": "$180B"},
        
        # Financial Services
        {"ticker": "BRK-B", "name": "Berkshire Hathaway Inc.", "sector": "Financial Services", "industry": "Conglomerate", "market_cap": "$900B"},
        {"ticker": "JPM", "name": "JPMorgan Chase & Co.", "sector": "Financial Services", "industry": "Banking", "market_cap": "$450B"},
        {"ticker": "BAC", "name": "Bank of America Corp.", "sector": "Financial Services", "industry": "Banking", "market_cap": "$280B"},
        {"ticker": "WFC", "name": "Wells Fargo & Company", "sector": "Financial Services", "industry": "Banking", "market_cap": "$180B"},
        {"ticker": "GS", "name": "Goldman Sachs Group Inc.", "sector": "Financial Services", "industry": "Investment Banking", "market_cap": "$120B"},
        {"ticker": "MS", "name": "Morgan Stanley", "sector": "Financial Services", "industry": "Investment Banking", "market_cap": "$150B"},
        {"ticker": "AXP", "name": "American Express Company", "sector": "Financial Services", "industry": "Credit Services", "market_cap": "$120B"},
        {"ticker": "V", "name": "Visa Inc.", "sector": "Financial Services", "industry": "Payment Processing", "market_cap": "$500B"},
        {"ticker": "MA", "name": "Mastercard Incorporated", "sector": "Financial Services", "industry": "Payment Processing", "market_cap": "$400B"},
        
        # Healthcare & Pharmaceuticals
        {"ticker": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$450B"},
        {"ticker": "PFE", "name": "Pfizer Inc.", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$180B"},
        {"ticker": "ABT", "name": "Abbott Laboratories", "sector": "Healthcare", "industry": "Medical Devices", "market_cap": "$200B"},
        {"ticker": "TMO", "name": "Thermo Fisher Scientific", "sector": "Healthcare", "industry": "Life Sciences", "market_cap": "$220B"},
        {"ticker": "DHR", "name": "Danaher Corporation", "sector": "Healthcare", "industry": "Life Sciences", "market_cap": "$180B"},
        {"ticker": "BMY", "name": "Bristol Myers Squibb", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$100B"},
        {"ticker": "AMGN", "name": "Amgen Inc.", "sector": "Healthcare", "industry": "Biotechnology", "market_cap": "$140B"},
        {"ticker": "GILD", "name": "Gilead Sciences Inc.", "sector": "Healthcare", "industry": "Biotechnology", "market_cap": "$80B"},
        
        # Consumer & Retail
        {"ticker": "WMT", "name": "Walmart Inc.", "sector": "Consumer Staples", "industry": "Retail", "market_cap": "$450B"},
        {"ticker": "PG", "name": "Procter & Gamble Co.", "sector": "Consumer Staples", "industry": "Consumer Products", "market_cap": "$350B"},
        {"ticker": "KO", "name": "Coca-Cola Company", "sector": "Consumer Staples", "industry": "Beverages", "market_cap": "$260B"},
        {"ticker": "PEP", "name": "PepsiCo Inc.", "sector": "Consumer Staples", "industry": "Beverages", "market_cap": "$230B"},
        {"ticker": "COST", "name": "Costco Wholesale Corp.", "sector": "Consumer Staples", "industry": "Retail", "market_cap": "$220B"},
        {"ticker": "HD", "name": "Home Depot Inc.", "sector": "Consumer Discretionary", "industry": "Home Improvement", "market_cap": "$320B"},
        {"ticker": "MCD", "name": "McDonald's Corporation", "sector": "Consumer Discretionary", "industry": "Restaurants", "market_cap": "$200B"},
        {"ticker": "SBUX", "name": "Starbucks Corporation", "sector": "Consumer Discretionary", "industry": "Restaurants", "market_cap": "$110B"},
        {"ticker": "NKE", "name": "Nike Inc.", "sector": "Consumer Discretionary", "industry": "Apparel", "market_cap": "$160B"},
        
        # Industrial & Manufacturing
        {"ticker": "BA", "name": "Boeing Company", "sector": "Industrials", "industry": "Aerospace", "market_cap": "$120B"},
        {"ticker": "CAT", "name": "Caterpillar Inc.", "sector": "Industrials", "industry": "Heavy Machinery", "market_cap": "$140B"},
        {"ticker": "MMM", "name": "3M Company", "sector": "Industrials", "industry": "Conglomerate", "market_cap": "$70B"},
        {"ticker": "HON", "name": "Honeywell International", "sector": "Industrials", "industry": "Conglomerate", "market_cap": "$140B"},
        {"ticker": "UPS", "name": "United Parcel Service", "sector": "Industrials", "industry": "Logistics", "market_cap": "$120B"},
        {"ticker": "FDX", "name": "FedEx Corporation", "sector": "Industrials", "industry": "Logistics", "market_cap": "$60B"},
        {"ticker": "RTX", "name": "RTX Corporation", "sector": "Industrials", "industry": "Aerospace & Defense", "market_cap": "$120B"},
        {"ticker": "LMT", "name": "Lockheed Martin Corp.", "sector": "Industrials", "industry": "Aerospace & Defense", "market_cap": "$110B"},
        
        # Energy & Utilities
        {"ticker": "XOM", "name": "Exxon Mobil Corporation", "sector": "Energy", "industry": "Oil & Gas", "market_cap": "$450B"},
        {"ticker": "CVX", "name": "Chevron Corporation", "sector": "Energy", "industry": "Oil & Gas", "market_cap": "$280B"},
        {"ticker": "COP", "name": "ConocoPhillips", "sector": "Energy", "industry": "Oil & Gas", "market_cap": "$140B"},
        {"ticker": "SLB", "name": "Schlumberger NV", "sector": "Energy", "industry": "Oil Services", "market_cap": "$60B"},
        {"ticker": "NEE", "name": "NextEra Energy Inc.", "sector": "Utilities", "industry": "Electric Utilities", "market_cap": "$150B"},
        {"ticker": "DUK", "name": "Duke Energy Corporation", "sector": "Utilities", "industry": "Electric Utilities", "market_cap": "$80B"},
        
        # Communications & Media
        {"ticker": "VZ", "name": "Verizon Communications", "sector": "Communication Services", "industry": "Telecom", "market_cap": "$160B"},
        {"ticker": "T", "name": "AT&T Inc.", "sector": "Communication Services", "industry": "Telecom", "market_cap": "$120B"},
        {"ticker": "CMCSA", "name": "Comcast Corporation", "sector": "Communication Services", "industry": "Media", "market_cap": "$160B"},
        {"ticker": "DIS", "name": "Walt Disney Company", "sector": "Communication Services", "industry": "Entertainment", "market_cap": "$180B"},
        
        # Real Estate & REITs
        {"ticker": "AMT", "name": "American Tower Corp.", "sector": "Real Estate", "industry": "REITs", "market_cap": "$90B"},
        {"ticker": "PLD", "name": "Prologis Inc.", "sector": "Real Estate", "industry": "REITs", "market_cap": "$120B"},
        {"ticker": "CCI", "name": "Crown Castle Inc.", "sector": "Real Estate", "industry": "REITs", "market_cap": "$50B"},
        
        # Additional Tech Companies
        {"ticker": "CRM", "name": "Salesforce Inc.", "sector": "Technology", "industry": "Software", "market_cap": "$180B"},
        {"ticker": "ORCL", "name": "Oracle Corporation", "sector": "Technology", "industry": "Software", "market_cap": "$300B"},
        {"ticker": "ADBE", "name": "Adobe Inc.", "sector": "Technology", "industry": "Software", "market_cap": "$220B"},
        {"ticker": "NOW", "name": "ServiceNow Inc.", "sector": "Technology", "industry": "Software", "market_cap": "$140B"},
        {"ticker": "INTU", "name": "Intuit Inc.", "sector": "Technology", "industry": "Software", "market_cap": "$120B"},
        {"ticker": "IBM", "name": "International Business Machines", "sector": "Technology", "industry": "IT Services", "market_cap": "$130B"},
        {"ticker": "CSCO", "name": "Cisco Systems Inc.", "sector": "Technology", "industry": "Networking", "market_cap": "$200B"},
        {"ticker": "INTC", "name": "Intel Corporation", "sector": "Technology", "industry": "Semiconductors", "market_cap": "$200B"},
        {"ticker": "AMD", "name": "Advanced Micro Devices", "sector": "Technology", "industry": "Semiconductors", "market_cap": "$230B"},
        {"ticker": "QCOM", "name": "Qualcomm Inc.", "sector": "Technology", "industry": "Semiconductors", "market_cap": "$180B"},
        
        # Biotech & Healthcare
        {"ticker": "UNH", "name": "UnitedHealth Group Inc.", "sector": "Healthcare", "industry": "Health Insurance", "market_cap": "$500B"},
        {"ticker": "ABBV", "name": "AbbVie Inc.", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$280B"},
        {"ticker": "LLY", "name": "Eli Lilly and Company", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$550B"},
        {"ticker": "MRK", "name": "Merck & Co. Inc.", "sector": "Healthcare", "industry": "Pharmaceuticals", "market_cap": "$280B"},
        
        # Additional Financial
        {"ticker": "BLK", "name": "BlackRock Inc.", "sector": "Financial Services", "industry": "Asset Management", "market_cap": "$120B"},
        {"ticker": "SPGI", "name": "S&P Global Inc.", "sector": "Financial Services", "industry": "Financial Data", "market_cap": "$130B"},
        {"ticker": "CME", "name": "CME Group Inc.", "sector": "Financial Services", "industry": "Exchanges", "market_cap": "$80B"},
        
        # Materials & Chemicals
        {"ticker": "LIN", "name": "Linde plc", "sector": "Materials", "industry": "Industrial Gases", "market_cap": "$200B"},
        {"ticker": "APD", "name": "Air Products & Chemicals", "sector": "Materials", "industry": "Industrial Gases", "market_cap": "$60B"},
        {"ticker": "DOW", "name": "Dow Inc.", "sector": "Materials", "industry": "Chemicals", "market_cap": "$40B"},
        {"ticker": "DD", "name": "DuPont de Nemours Inc.", "sector": "Materials", "industry": "Chemicals", "market_cap": "$35B"},
        
        # Consumer Discretionary
        {"ticker": "LOW", "name": "Lowe's Companies Inc.", "sector": "Consumer Discretionary", "industry": "Home Improvement", "market_cap": "$140B"},
        {"ticker": "TJX", "name": "TJX Companies Inc.", "sector": "Consumer Discretionary", "industry": "Retail", "market_cap": "$110B"},
        {"ticker": "TGT", "name": "Target Corporation", "sector": "Consumer Discretionary", "industry": "Retail", "market_cap": "$70B"}
    ]
    
    # Add companies to database (only if they don't exist)
    existing_companies = set()
    try:
        existing = db_manager.get_companies(active_only=False)
        existing_companies = {comp["ticker"] for comp in existing}
    except:
        pass  # Database might be empty
        
    for company_data in companies_data:
        if company_data["ticker"] not in existing_companies:
            try:
                db_manager.add_company(**company_data)
            except Exception as e:
                print(f"Warning: Could not add {company_data['ticker']}: {e}")
                continue
    
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend interface"""
    
    frontend_html = """
    <!-- Your frontend HTML goes here - copy the entire HTML from the artifact above -->
    """
    
    # For now, let's create a simple way to serve it
    try:
        # Try to read from a static file if it exists
        with open("static/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        # Return embedded HTML (you'll paste the full HTML here)
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FinanceGPT Assistant</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
        .card { background: white; border-radius: 10px; padding: 30px; margin: 20px 0; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
        .btn { background: #667eea; color: white; border: none; padding: 12px 24px; border-radius: 8px; cursor: pointer; }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .question-input { width: 100%; padding: 12px; border: 2px solid #e5e7eb; border-radius: 8px; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>🤖 FinanceGPT Assistant</h1>
    <p>Professional interface loading... Please save the full HTML as static/index.html</p>
    <div class="card">
        <h3>Quick Setup Required:</h3>
        <ol>
            <li>Create a <code>static</code> folder in your project</li>
            <li>Save the full frontend HTML as <code>static/index.html</code></li>
            <li>Refresh this page</li>
        </ol>
        <p><strong>API Status:</strong> ✅ Backend running at <a href="/docs">/docs</a></p>
    </div>
</body>
</html>"""

@app.get("/")
async def root():
    return {"message": "FinanceGPT Assistant API v0.2", "status": "running", "models_loaded": True}

@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload and process a financial document (PDF or HTML)"""
    
    allowed_extensions = ['.pdf', '.html', '.htm']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Only PDF and HTML files are supported")
    
    try:
        # Read file content
        content = await file.read()
        
        # Extract text based on file type
        if file_ext == '.pdf':
            text = DocumentProcessor.extract_text_from_pdf(content)
        else:  # HTML
            text = DocumentProcessor.extract_text_from_html(content.decode('utf-8', errors='ignore'))
        
        # Create document ID
        doc_id = hashlib.md5((text[:1000] + file.filename).encode()).hexdigest()
        
        # Process document
        chunks = DocumentProcessor.chunk_text(text)
        entities = DocumentProcessor.extract_financial_entities(text)
        
        # Generate summary from first significant chunk
        summary_text = next((chunk['text'] for chunk in chunks if len(chunk['text']) > 500), text[:1000])
        
        try:
            # Limit summary input to avoid token limits
            summary_input = summary_text[:1000] if len(summary_text) > 1000 else summary_text
            summary = summarizer(summary_input, max_length=130, min_length=50, do_sample=False)[0]['summary_text']
        except Exception as e:
            summary = f"Summary generation failed: {str(e)}"
        
        # Cache the processed document
        processed_docs[doc_id] = {
            'filename': file.filename,
            'text': text,
            'chunks': chunks,
            'entities': entities,
            'processed_at': str(os.times())
        }
        
        return {
            "document_id": doc_id,
            "filename": file.filename,
            "text_length": len(text),
            "chunks_created": len(chunks),
            "summary": summary,
            "entities_found": {k: len(v) for k, v in entities.items()},
            "file_type": file_ext
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/ask-question")
async def ask_question(request: dict) -> Dict[str, Any]:
    """
    Asks a question using Retrieval-Augmented Generation (RAG):
    1. Retrieve relevant chunks using semantic search (FAISS).
    2. Generate a high-quality answer using a generative model (FLAN-T5).
    """
    question = request.get("question")
    document_id = request.get("document_id")

    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    if not document_id:
        raise HTTPException(status_code=400, detail="Document ID is required")

    try:
        # Check cache first (this will return the final, structured answer)
        cached_answer = db_manager.get_cached_answer(question, document_id)
        if cached_answer:
            cached_answer["source"] = "cache"
            return cached_answer

        doc_data = active_documents.get(document_id)
        if not doc_data:
            chunks = db_manager.get_cached_chunks(document_id)
            if not chunks:
                raise HTTPException(status_code=404, detail="Document not found or not loaded")
            doc_data = {"chunks": chunks, "filename": f"doc_{document_id}"}
            active_documents[document_id] = doc_data

        if document_id not in document_indexes:
            # On-the-fly index building if not in memory
            print(f"Index for {document_id} not in memory. Building now...")
            all_chunks_for_index = doc_data['chunks']
            chunk_texts = [chunk['text'] for chunk in all_chunks_for_index]
            chunk_embeddings = embedding_model.encode(chunk_texts, convert_to_tensor=False)
            index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
            index.add(chunk_embeddings)
            document_indexes[document_id] = index
            print(f"✅ Index built and cached for {document_id}.")

        index = document_indexes[document_id]
        all_chunks = doc_data['chunks']

        # 1. RETRIEVE: Find relevant chunks
        print(f"Semantically searching {len(all_chunks)} chunks for: '{question}'")
        question_embedding = embedding_model.encode([question])
        k = 5  # Retrieve top 5 chunks
        distances, indices = index.search(question_embedding, k)
        
        relevant_chunks_text = [all_chunks[i]['text'] for i in indices[0]]
        context = "\n\n".join(relevant_chunks_text) # Join with newlines for clarity
        source_chunk_id = int(indices[0][0])

        # 2. AUGMENT: Create a detailed prompt for the generative model
        template = f"""
        You are a highly skilled financial analyst AI. Your task is to answer a user's question based *only* on the provided context from a financial document.

        Provide a clear, concise, and structured answer. If the context does not contain the information needed to answer the question, you must state: "The provided context does not contain a specific answer to this question."

        CONTEXT FROM THE DOCUMENT:
        ---
        {context}
        ---

        QUESTION:
        "{question}"

        ANSWER:
        """

        # 3. GENERATE: Get the answer from the generative model
        print("Generating a structured answer with llama3.2...")
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | model
        generated_answer = chain.invoke({"context": context, "question": question})

        # Post-processing to ensure quality
        if "does not contain a specific answer" in generated_answer:
            generated_answer = "I couldn't find a specific answer in the document for your question. You could try rephrasing it."

        # Analyze sentiment of the generated answer
        sentiment_result = sentiment_analyzer(generated_answer)[0]

        response = {
            "question": question,
            "answer": generated_answer,
            # Confidence score is no longer applicable for generative models
            "confidence": 1.0, # We can set to 1.0 or remove it
            "source_chunk_id": source_chunk_id,
            "chunks_searched": len(all_chunks),
            "total_chunks": len(all_chunks),
            "sentiment": sentiment_result,
            "document_info": {
                "filename": doc_data.get("filename", "unknown"),
                "total_length": sum(len(chunk["text"]) for chunk in all_chunks)
            },
            "cached": False
        }

        # Cache the high-quality generated answer
        db_manager.cache_answer(
            question=question,
            document_id=document_id,
            answer=generated_answer,
            confidence=1.0, # Store a placeholder
            source_chunk_id=source_chunk_id,
            sentiment=sentiment_result,
            metadata={"retrieval_method": "rag_flan_t5"}
        )

        return response

    except Exception as e:
        print(f"An error occurred in ask_question: {repr(e)}")
        raise HTTPException(status_code=500, detail=f"Question processing failed: {str(e)}")

@app.post("/api/company/{ticker}/fetch-filing")
async def fetch_company_filing(ticker: str):
    """
    Fetches the latest 10-K filing. It checks if the exact filing already
    exists in the database before downloading from the SEC.
    """
    try:
        fetcher = SECDataFetcher()
        print(f"Checking database for latest 10-K for {ticker.upper()}...")

        # 1. Get the latest 10-K filing METADATA from the SEC first
        filings = fetcher.get_company_filings(ticker, "10-K", 1)
        if not filings:
            raise HTTPException(
                status_code=404,
                detail=f"No recent 10-K filings found for {ticker.upper()}."
            )
        latest_filing = filings[0]
        accession_num = latest_filing["accession_number"]

        # 2. Check if this EXACT filing (by accession_number) is already in our DB
        existing_doc = db_manager.get_document_by_accession_number(accession_num)
        if existing_doc:
            print(f"✅ Found exact document for {ticker.upper()} in database (Accession #: {accession_num}). Using cached version.")
            
            doc_id = existing_doc["document_id"]
            # Ensure the document is loaded into active memory and its index is built
            if doc_id not in document_indexes:
                chunks = db_manager.get_cached_chunks(doc_id)
                if chunks:
                    active_documents[doc_id] = {'filename': existing_doc["filename"], 'chunks': chunks}
                    
                    # Build index on-the-fly if it's not in memory
                    print(f"Building semantic index for {doc_id}...")
                    chunk_texts = [chunk['text'] for chunk in chunks]
                    chunk_embeddings = embedding_model.encode(chunk_texts, convert_to_tensor=False)
                    index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
                    index.add(chunk_embeddings)
                    document_indexes[doc_id] = index
                    print(f"✅ Index built and cached for {doc_id}.")
            
            return {
                "message": f"Successfully loaded existing 10-K for {ticker.upper()} from database.",
                "document_id": doc_id,
                "company": ticker.upper(),
                "filename": existing_doc["filename"],
                "chunks_created": existing_doc["chunk_count"],
                "summary": existing_doc["summary"],
                "filing_date": existing_doc["filing_date"],
                "cached": True
            }

        # 3. If not in DB, proceed with downloading and processing
        print(f"Document not found in DB. Fetching from SEC (Accession #: {accession_num})...")
        content = fetcher.download_filing_text(
            cik=latest_filing["cik"],
            accession_number=accession_num,
            primary_document=latest_filing["primary_document"]
        )
        if not content:
            raise HTTPException(status_code=500, detail="Failed to download filing content from the SEC.")

        # Process the downloaded HTML content
        filename = latest_filing["primary_document"]
        text = DocumentProcessor.extract_text_from_html(content)
        doc_id = hashlib.md5((text[:1000] + filename).encode()).hexdigest()
        chunks = DocumentProcessor.chunk_text(text)
        entities = DocumentProcessor.extract_financial_entities(text)
        
        # Generate summary
        summary_text = next((chunk['text'] for chunk in chunks if len(chunk['text']) > 500), text[:1000])
        try:
            summary_input = summary_text[:1000]
            summary = summarizer(summary_input, max_length=130, min_length=50, do_sample=False)[0]['summary_text']
        except Exception as e:
            summary = f"SEC 10-K filing for {ticker.upper()} filed on {latest_filing['filing_date']}"
        
        # Store in database, NOW INCLUDING THE ACCESSION NUMBER
        db_manager.add_document(
            document_id=doc_id,
            company_ticker=ticker.upper(),
            filename=filename,
            file_type="html",
            form_type="10-K",
            filing_date=latest_filing["filing_date"],
            text_length=len(text),
            chunk_count=len(chunks),
            summary=summary,
            entities=entities,
            accession_number=accession_num # <-- Pass the new field
        )
        db_manager.cache_chunks(doc_id, chunks)
        
        # Build and cache the Semantic Search Index
        print(f"Building semantic index for {doc_id}...")
        chunk_texts = [chunk['text'] for chunk in chunks]
        chunk_embeddings = embedding_model.encode(chunk_texts, convert_to_tensor=False)
        index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
        index.add(chunk_embeddings)
        document_indexes[doc_id] = index
        print(f"✅ Index built and cached for {doc_id}.")
        
        # Add to active documents for immediate querying
        active_documents[doc_id] = {
            'filename': filename, 'chunks': chunks
        }
        
        print(f"✅ Successfully fetched and processed {filename} for {ticker.upper()}")
        
        return {
            "message": f"Successfully fetched and processed the latest 10-K for {ticker.upper()}.",
            "document_id": doc_id,
            "company": ticker.upper(),
            "filename": filename,
            "text_length": len(text),
            "chunks_created": len(chunks),
            "summary": summary,
            "filing_date": latest_filing["filing_date"],
            "cached": False
        }
        
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        print(f"Error fetching filing for {ticker}: {repr(e)}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")

    
@app.post("/admin/process-sec-filing")
async def process_sec_filing(ticker: str, filename: str):
    """Admin endpoint to process SEC filings from demo_data folder"""
    try:
        demo_path = Path("demo_data") / filename
        
        if not demo_path.exists():
            raise HTTPException(status_code=404, detail="SEC filing not found")
        
        # Read and process the filing
        with open(demo_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Process like an uploaded document
        text = DocumentProcessor.extract_text_from_html(content)
        doc_id = hashlib.md5((text[:1000] + filename).encode()).hexdigest()
        
        chunks = DocumentProcessor.chunk_text(text)
        entities = DocumentProcessor.extract_financial_entities(text)
        
        # Generate summary
        summary_text = next((chunk['text'] for chunk in chunks if len(chunk['text']) > 500), text[:1000])
        try:
            summary_input = summary_text[:1000] if len(summary_text) > 1000 else summary_text
            summary = summarizer(summary_input, max_length=130, min_length=50, do_sample=False)[0]['summary_text']
        except:
            summary = f"SEC 10-K filing for {ticker.upper()}"
        
        # Extract filing date from filename (e.g., AAPL_10K_2024-11-01.html)
        filing_date = None
        try:
            date_part = filename.split('_')[-1].replace('.html', '')
            filing_date = date_part
        except:
            filing_date = "2024"
        
        # Store in database
        db_manager.add_document(
            document_id=doc_id,
            company_ticker=ticker.upper(),
            filename=filename,
            file_type="html",
            form_type="10-K",
            filing_date=filing_date,
            text_length=len(text),
            chunk_count=len(chunks),
            summary=summary,
            entities=entities
        )
        
        # Cache chunks
        db_manager.cache_chunks(doc_id, chunks)
        
        # Store in active documents
        active_documents[doc_id] = {
            'filename': filename,
            'text': text,
            'chunks': chunks,
            'entities': entities,
            'metadata': {
                'company_ticker': ticker.upper(),
                'form_type': '10-K',
                'filing_date': filing_date
            }
        }
        
        return {
            "document_id": doc_id,
            "company": ticker.upper(),
            "filename": filename,
            "text_length": len(text),
            "chunks_created": len(chunks),
            "summary": summary,
            "entities_found": {k: len(v) for k, v in entities.items()},
            "filing_date": filing_date,
            "cached": True
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process SEC filing: {str(e)}")
    
@app.get("/admin/process-all-demo-data")
async def process_all_demo_data():
    """Admin endpoint to process all files in demo_data folder"""
    try:
        demo_path = Path("demo_data")
        
        if not demo_path.exists():
            return {"message": "No demo_data folder found. Run python data_fetcher_fixed.py first.", "processed": 0}
        
        processed_files = []
        failed_files = []
        
        for file_path in demo_path.glob("*.html"):
            try:
                # Extract ticker from filename (e.g., AAPL_10K_2024-11-01.html -> AAPL)
                ticker = file_path.name.split("_")[0]
                
                # Check if already processed
                existing_docs = db_manager.get_company_documents(ticker)
                if any(doc['filename'] == file_path.name for doc in existing_docs):
                    print(f"Skipping {file_path.name} - already processed")
                    continue
                
                # Process the filing
                result = await process_sec_filing(ticker, file_path.name)
                processed_files.append({
                    "ticker": ticker,
                    "filename": file_path.name,
                    "document_id": result["document_id"]
                })
                
            except Exception as e:
                failed_files.append({
                    "filename": file_path.name,
                    "error": str(e)
                })
        
        return {
            "message": f"Processing complete. {len(processed_files)} files processed, {len(failed_files)} failed.",
            "processed": processed_files,
            "failed": failed_files,
            "total_processed": len(processed_files)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {str(e)}")
    
@app.get("/api/companies")
async def get_companies():
    """Get all available companies"""
    try:
        companies = db_manager.get_companies()
        
        # Group by sector for better organization
        sectors = {}
        for company in companies:
            sector = company.get("sector", "Other")
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(company)
        
        return {
            "companies": companies,
            "sectors": sectors,
            "total_count": len(companies)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch companies: {str(e)}")
    
@app.get("/api/company/{ticker}/documents")
async def get_company_documents(ticker: str):
    """Gets a list of all processed documents for a company from the database."""
    try:
        # Check the database for documents for this company
        cached_docs = db_manager.get_company_documents(ticker.upper())

        # If documents are found, load the latest one into memory for quick access
        if cached_docs:
            latest_doc = cached_docs[0]
            chunks = db_manager.get_cached_chunks(latest_doc["document_id"])
            if chunks:
                active_documents[latest_doc["document_id"]] = {
                    "filename": latest_doc["filename"],
                    "chunks": chunks,
                    "metadata": {
                        "company_ticker": ticker.upper(),
                        "form_type": latest_doc["form_type"],
                        "filing_date": latest_doc["filing_date"]
                    }
                }

        return {
            "documents": cached_docs,
            "message": f"Found {len(cached_docs)} processed documents for {ticker.upper()}."
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve documents for {ticker}: {str(e)}")

@app.get("/demo-documents")
async def list_demo_documents():
    """List available demo documents from the demo_data folder"""
    demo_path = Path("demo_data")
    
    if not demo_path.exists():
        return {"demo_documents": [], "message": "No demo data found. Run data_fetcher.py first."}
    
    demo_files = []
    for file_path in demo_path.glob("*.html"):
        demo_files.append({
            "filename": file_path.name,
            "company": file_path.name.split("_")[0],
            "size_mb": round(file_path.stat().st_size / (1024*1024), 2)
        })
    
    return {"demo_documents": demo_files}

@app.post("/load-demo-document/{filename}")
async def load_demo_document(filename: str):
    """Load a demo document from the demo_data folder"""
    demo_path = Path("demo_data") / filename
    
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail="Demo document not found")
    
    try:
        with open(demo_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Process like an uploaded document
        text = DocumentProcessor.extract_text_from_html(content)
        doc_id = hashlib.md5((text[:1000] + filename).encode()).hexdigest()
        
        chunks = DocumentProcessor.chunk_text(text)
        entities = DocumentProcessor.extract_financial_entities(text)
        
        # Generate summary
        summary_text = next((chunk['text'] for chunk in chunks if len(chunk['text']) > 500), text[:1000])
        try:
            summary_input = summary_text[:1000] if len(summary_text) > 1000 else summary_text
            summary = summarizer(summary_input, max_length=130, min_length=50, do_sample=False)[0]['summary_text']
        except:
            summary = "Pre-processed demo document - summary available on request"
        
        # Cache the document
        processed_docs[doc_id] = {
            'filename': filename,
            'text': text,
            'chunks': chunks,
            'entities': entities,
            'processed_at': "demo_load"
        }
        
        return {
            "document_id": doc_id,
            "filename": filename,
            "text_length": len(text),
            "chunks_created": len(chunks),
            "summary": summary,
            "entities_found": {k: len(v) for k, v in entities.items()},
            "file_type": "demo_html",
            "company": filename.split("_")[0]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load demo document: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Enhanced FinanceGPT Assistant v0.3...")
    print("📊 Database integrated with 70+ companies")
    print("⚡ Smart caching enabled")
    print("🌐 Visit http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)