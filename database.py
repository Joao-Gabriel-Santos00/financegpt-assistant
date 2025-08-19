# database.py - Database models and setup
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func
import os
from typing import Optional, List, Dict, Any
import json
import hashlib

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./financegpt.db")

# Handle Railway PostgreSQL URL format
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class Company(Base):
    __tablename__ = "companies"
    
    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(10), unique=True, index=True)
    name = Column(String(200), index=True)
    sector = Column(String(100))
    industry = Column(String(200))
    market_cap = Column(String(50))
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(String(64), unique=True, index=True)  # MD5 hash
    accession_number = Column(String(50), unique=True, index=True, nullable=True)
    company_ticker = Column(String(10), index=True)
    filename = Column(String(500))
    file_type = Column(String(20))
    form_type = Column(String(20))  # 10-K, 10-Q, etc.
    filing_date = Column(String(20))
    text_length = Column(Integer)
    chunk_count = Column(Integer)
    summary = Column(Text)
    entities = Column(JSON)  # Financial entities found
    processing_status = Column(String(20), default="pending")  # pending, processed, failed
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    processed_at = Column(DateTime(timezone=True))

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(String(64), index=True)
    chunk_id = Column(Integer)
    text = Column(Text)
    start_sentence = Column(Integer)
    end_sentence = Column(Integer)
    length = Column(Integer)
    embedding_hash = Column(String(64))  # For caching embeddings
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class QuestionCache(Base):
    __tablename__ = "question_cache"
    
    id = Column(Integer, primary_key=True, index=True)
    question_hash = Column(String(64), index=True)
    document_id = Column(String(64), index=True)
    question = Column(String(1000))
    answer = Column(Text)
    confidence = Column(Float)
    source_chunk_id = Column(Integer)
    sentiment = Column(JSON)
    metadata_json = Column("metadata", JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# Database functions
def create_tables():
    """Create all tables"""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class DatabaseManager:
    def __init__(self):
        self.engine = engine
        
    def create_tables(self):
        """Create all database tables"""
        Base.metadata.create_all(bind=self.engine)
        
    def get_session(self):
        """Get a new database session"""
        return SessionLocal()
        
    def add_company(self, ticker: str, name: str, sector: str = None, 
                   industry: str = None, market_cap: str = None, 
                   description: str = None):
        """Add a new company to the database"""
        db = self.get_session()
        try:
            company = Company(
                ticker=ticker,
                name=name,
                sector=sector,
                industry=industry,
                market_cap=market_cap,
                description=description
            )
            db.add(company)
            db.commit()
            db.refresh(company)
            return company
        finally:
            db.close()
            
    def get_companies(self, active_only: bool = True) -> List[Dict]:
        """Get all companies"""
        db = self.get_session()
        try:
            query = db.query(Company)
            if active_only:
                query = query.filter(Company.is_active == True)
                
            companies = query.order_by(Company.ticker).all()
            
            return [
                {
                    "ticker": company.ticker,
                    "name": company.name,
                    "sector": company.sector,
                    "industry": company.industry,
                    "market_cap": company.market_cap,
                    "description": company.description
                }
                for company in companies
            ]
        finally:
            db.close()
            
    def add_document(self, document_id: str, company_ticker: str, 
                    filename: str, file_type: str, form_type: str = None,
                    filing_date: str = None, text_length: int = None,
                    chunk_count: int = None, summary: str = None,
                    entities: dict = None,
                    accession_number: str = None):
        """Add a processed document"""
        db = self.get_session()
        try:
            document = Document(
                document_id=document_id,
                accession_number=accession_number,
                company_ticker=company_ticker,
                filename=filename,
                file_type=file_type,
                form_type=form_type,
                filing_date=filing_date,
                text_length=text_length,
                chunk_count=chunk_count,
                summary=summary,
                entities=entities,
                processing_status="processed",
                processed_at=func.now()
            )
            db.add(document)
            db.commit()
            db.refresh(document)
            return document
        finally:
            db.close()
            
    def get_company_documents(self, ticker: str) -> List[Dict]:
        """Get all documents for a company"""
        db = self.get_session()
        try:
            documents = db.query(Document).filter(
                Document.company_ticker == ticker.upper(),
                Document.processing_status == "processed"
            ).order_by(Document.filing_date.desc()).all()
            
            return [
                {
                    "document_id": doc.document_id,
                    "filename": doc.filename,
                    "form_type": doc.form_type,
                    "filing_date": doc.filing_date,
                    "summary": doc.summary,
                    "text_length": doc.text_length,
                    "chunk_count": doc.chunk_count
                }
                for doc in documents
            ]
        finally:
            db.close()
            
    def get_document_by_accession_number(self, accession_number: str) -> Optional[Dict]:
        """Get a single document by its SEC accession number"""
        db = self.get_session()
        try:
            doc = db.query(Document).filter(
                Document.accession_number == accession_number
            ).first()
            
            if doc:
                return {
                    "document_id": doc.document_id,
                    "company_ticker": doc.company_ticker,
                    "filename": doc.filename,
                    "form_type": doc.form_type,
                    "filing_date": doc.filing_date,
                    "summary": doc.summary,
                    "text_length": doc.text_length,
                    "chunk_count": doc.chunk_count
                }
            return None
        finally:
            db.close()
            
    def cache_chunks(self, document_id: str, chunks: List[Dict]):
        """Cache document chunks"""
        db = self.get_session()
        try:
            # Delete existing chunks
            db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).delete()
            
            # Add new chunks
            for chunk in chunks:
                db_chunk = DocumentChunk(
                    document_id=document_id,
                    chunk_id=chunk["id"],
                    text=chunk["text"],
                    start_sentence=chunk.get("start_sentence", 0),
                    end_sentence=chunk.get("end_sentence", 0),
                    length=chunk["length"]
                )
                db.add(db_chunk)
                
            db.commit()
        finally:
            db.close()
            
    def get_cached_chunks(self, document_id: str) -> List[Dict]:
        """Get cached chunks for a document"""
        db = self.get_session()
        try:
            chunks = db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).order_by(DocumentChunk.chunk_id).all()
            
            return [
                {
                    "id": chunk.chunk_id,
                    "text": chunk.text,
                    "start_sentence": chunk.start_sentence,
                    "end_sentence": chunk.end_sentence,
                    "length": chunk.length
                }
                for chunk in chunks
            ]
        finally:
            db.close()
            
    def cache_answer(self, question: str, document_id: str, answer: str,
                 confidence: float, source_chunk_id: int = None,
                 sentiment: dict = None, metadata: dict = None):
        """Cache a question-answer pair"""
        question_hash = hashlib.md5(f"{question.lower()}{document_id}".encode()).hexdigest()
        
        db = self.get_session()
        try:
            cached_answer = QuestionCache(
                question_hash=question_hash,
                document_id=document_id,
                question=question,
                answer=answer,
                confidence=confidence,
                source_chunk_id=source_chunk_id,
                sentiment=sentiment,
                metadata_json=metadata  # <- use the new attribute name here
            )
            db.add(cached_answer)
            db.commit()
            return cached_answer
        finally:
            db.close()

    def get_cached_answer(self, question: str, document_id: str) -> Optional[Dict]:
        """Get cached answer for a question"""
        question_hash = hashlib.md5(f"{question.lower()}{document_id}".encode()).hexdigest()
        
        db = self.get_session()
        try:
            cached = db.query(QuestionCache).filter(
                QuestionCache.question_hash == question_hash
            ).first()
            
            if cached:
                doc_info = db.query(Document).filter(
                    Document.document_id == document_id
                ).first()

                doc_filename = "N/A"
                doc_total_length = 0
                if doc_info:
                    doc_filename = doc_info.filename
                    doc_total_length = doc_info.text_length
                
                return {
                "question": cached.question,
                "answer": cached.answer,
                "confidence": cached.confidence,
                "source_chunk_id": cached.source_chunk_id,
                "sentiment": cached.sentiment,
                "cached": True,
                
                "document_info": {
                    "filename": doc_filename,
                    "total_length": doc_total_length
                },
                "chunks_searched": (cached.metadata_json or {}).get("chunks_searched", "cached"),
                "total_chunks": (cached.metadata_json or {}).get("total_chunks", "cached")
            }
            return None
        finally:
            db.close()


# Initialize database manager
db_manager = DatabaseManager()