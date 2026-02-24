# integrated_behavioral_chatbot.py - COMPLETE INTEGRATED VERSION
"""
COMPLETE INTEGRATED BEHAVIORAL PROFILING CHATBOT
================================================

This integrates:
1. Your trained DeBERTa model for behavioral marker detection
2. RAG-enhanced knowledge retrieval from PDFs
3. LLM-based response generation with crisis awareness
4. Web interface with session management
5. Comprehensive reporting and analysis

Features:
- DeBERTa model integration for precise marker detection
- PDF-based knowledge retrieval for expert insights
- Crisis detection and appropriate response protocols
- Session-based conversation management
- Comprehensive behavioral profiling reports
- Real-time analysis and response generation
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging
import traceback
import json
from pathlib import Path

# Core ML and NLP libraries
from langchain_community.vectorstores import FAISS, Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

# Transformers for DeBERTa model
from transformers import AutoTokenizer, AutoModel, AutoConfig
from sklearn.preprocessing import MultiLabelBinarizer
from pydantic import BaseModel

# Flask for web interface
from flask import Flask, render_template, request, jsonify, session
import uuid

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent


def _load_runtime_config() -> Dict[str, Any]:
    """Load runtime configuration from file with environment overrides."""
    config_path = Path(os.getenv("CHATBOT_CONFIG_PATH", BASE_DIR / "config.json"))
    default_config = {
        "deberta_model_path": str(BASE_DIR / "week3_fixed_transformer.pt"),
        "ollama_model": "llama3.2:latest",
        "pdf_directory": str(BASE_DIR / "pdfs"),
        "knowledge_directory": str(BASE_DIR / "knowledge_base"),
        "flask_config": {"host": "0.0.0.0", "port": 5000, "debug": False},
        "analysis_config": {
            "confidence_threshold": 0.5,
            "max_markers": 10,
            "enable_crisis_detection": True,
        },
        "rag_config": {"chunk_size": 1000, "chunk_overlap": 200, "max_documents_retrieved": 5},
    }

    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                file_config = json.load(f)
            default_config.update(file_config)
        except Exception as exc:
            logger.warning("Failed to parse config at %s: %s", config_path, exc)
    else:
        logger.warning("Config file not found at %s; using defaults", config_path)

    # Environment overrides for common deploy scenarios.
    if os.getenv("OLLAMA_MODEL"):
        default_config["ollama_model"] = os.getenv("OLLAMA_MODEL")
    if os.getenv("DEBERTA_MODEL_PATH"):
        default_config["deberta_model_path"] = os.getenv("DEBERTA_MODEL_PATH")
    if os.getenv("FLASK_HOST"):
        default_config["flask_config"]["host"] = os.getenv("FLASK_HOST")
    if os.getenv("FLASK_PORT"):
        default_config["flask_config"]["port"] = int(os.getenv("FLASK_PORT"))
    if os.getenv("FLASK_DEBUG"):
        default_config["flask_config"]["debug"] = os.getenv("FLASK_DEBUG").lower() in {"1", "true", "yes"}

    return default_config

class BehavioralMarker(BaseModel):
    """Enhanced behavioral marker with source attribution."""
    marker_type: str
    confidence: float  # 0.0 to 1.0
    evidence: str
    description: str
    source: str = "unknown"  # "deberta", "pattern", "llm"
    category: str = "general"
    severity: str = "low"  # "low", "medium", "high", "critical"

class ProfileReport(BaseModel):
    """Comprehensive behavioral profile report."""
    subject_id: str
    session_date: str
    markers: List[BehavioralMarker]
    risk_assessment: Dict[str, float]
    summary: str
    recommendations: List[str]
    knowledge_sources: List[str] = []
    confidence_score: float = 0.0
    session_metadata: Dict[str, Any] = {}

class DeBERTaTransformerModel(nn.Module):
    """Your trained DeBERTa model for behavioral marker detection."""
    
    def __init__(self, model_name: str, num_labels: int, dropout_rate: float = 0.1):
        super(DeBERTaTransformerModel, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        
        # Load transformer
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
        
        hidden_size = self.config.hidden_size
        
        # Architecture matching your trained model
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 4, num_labels)
        )
        
        self.attention_pooling = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Tanh()
        )
        
    def forward(self, input_ids, attention_mask, labels=None):
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = transformer_outputs.last_hidden_state
        
        # Attention pooling
        attention_weights = self.attention_pooling(sequence_output)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        attention_mask_expanded = attention_mask.unsqueeze(-1).float()
        attention_weights = attention_weights * attention_mask_expanded
        
        pooled_output = torch.sum(sequence_output * attention_weights, dim=1)
        pooled_output = self.layer_norm(pooled_output)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        outputs = {'logits': logits}
        
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            outputs['loss'] = loss
        
        return outputs

class DeBERTaAnalyzer:
    """Analyzer using your trained DeBERTa model."""
    
    def __init__(self, model_path: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Loading DeBERTa model from {model_path}")
        
        # Load the trained model
        try:
            if model_path.endswith('.pt'):
                model_package = torch.load(model_path, map_location=self.device, weights_only=False)
            else:
                with open(model_path, 'rb') as f:
                    model_package = pickle.load(f)
            
            # Extract model components
            self.model_config = model_package['model_config']
            self.label_binarizer = model_package['label_binarizer']
            self.label_names = model_package['label_names']
            
            # Load tokenizer
            tokenizer_name = model_package.get('tokenizer_name', 'microsoft/deberta-base')
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            
            # Create and load model
            self.model = DeBERTaTransformerModel(
                model_name=self.model_config['model_name'],
                num_labels=self.model_config['num_labels'],
                dropout_rate=self.model_config.get('dropout_rate', 0.1)
            )
            
            self.model.load_state_dict(model_package['model_state_dict'])
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"DeBERTa model loaded successfully")
            logger.info(f"Labels: {len(self.label_names)}")
            logger.info(f"Device: {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading DeBERTa model: {e}")
            raise RuntimeError(f"Failed to load DeBERTa model: {str(e)}")
    
    def analyze_text(self, text: str, confidence_threshold: float = 0.5) -> List[BehavioralMarker]:
        """Analyze text using the trained DeBERTa model."""
        try:
            # Tokenize text
            encoding = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs['logits']
                probabilities = torch.sigmoid(logits).cpu().numpy()[0]
            
            # Extract markers above threshold
            markers = []
            for i, (label, prob) in enumerate(zip(self.label_names, probabilities)):
                if prob >= confidence_threshold:
                    # Determine severity based on confidence and marker type
                    severity = self._determine_severity(label, prob)
                    category = self._determine_category(label)
                    
                    marker = BehavioralMarker(
                        marker_type=label,
                        confidence=float(prob),
                        evidence=f"DeBERTa detected '{label}' in: {text[:100]}...",
                        description=f"Neural model detected {label.replace('_', ' ')} with {prob:.2f} confidence",
                        source="deberta",
                        category=category,
                        severity=severity
                    )
                    markers.append(marker)
            
            return markers
            
        except Exception as e:
            logger.error(f"Error in DeBERTa analysis: {e}")
            return []
    
    def _determine_severity(self, label: str, confidence: float) -> str:
        """Determine severity level based on marker type and confidence."""
        critical_markers = ['violence_ideation', 'suicidality', 'self_harm', 'threat']
        high_markers = ['aggression', 'hostility', 'impulsivity', 'substance_abuse']
        
        label_lower = label.lower()
        
        if any(critical in label_lower for critical in critical_markers):
            return "critical"
        elif any(high in label_lower for high in high_markers) and confidence > 0.7:
            return "high"
        elif confidence > 0.8:
            return "high"
        elif confidence > 0.6:
            return "medium"
        else:
            return "low"
    
    def _determine_category(self, label: str) -> str:
        """Determine category based on marker type."""
        categories = {
            'deception': ['inconsistency', 'vague', 'distancing', 'evasive'],
            'emotional': ['anxiety', 'depression', 'anger', 'fear', 'shame'],
            'cognitive': ['rationalization', 'denial', 'projection', 'distortion'],
            'risk': ['violence', 'suicide', 'hostility', 'impulsivity', 'substance'],
            'personality': ['narcissism', 'psychopathy', 'antisocial'],
            'social': ['interpersonal', 'relationship', 'conflict', 'dependency']
        }
        
        label_lower = label.lower()
        for category, keywords in categories.items():
            if any(keyword in label_lower for keyword in keywords):
                return category
        
        return 'general'

class RAGKnowledgeManager:
    """Enhanced RAG knowledge manager with PDF support."""
    
    def __init__(self, knowledge_dir: str = "./knowledge_base", pdf_dir: str = "./pdfs"):
        self.knowledge_dir = knowledge_dir
        self.pdf_dir = pdf_dir
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize vector store
        self.vector_store = None
        self._setup_knowledge_base()
    
    def _setup_knowledge_base(self):
        """Setup knowledge base from PDFs and documents."""
        try:
            # Check for existing vector store
            chroma_path = os.path.join(self.knowledge_dir, "chroma_db")
            
            if os.path.exists(chroma_path):
                logger.info("Loading existing knowledge base...")
                self.vector_store = Chroma(
                    persist_directory=chroma_path,
                    embedding_function=self.embeddings
                )
                
                # Check if populated
                if self._is_knowledge_base_populated():
                    logger.info("Knowledge base loaded successfully")
                    return
            
            # Create new knowledge base
            logger.info("Creating new knowledge base...")
            documents = self._load_all_documents()
            
            if documents:
                os.makedirs(self.knowledge_dir, exist_ok=True)
                self.vector_store = Chroma.from_documents(
                    documents,
                    self.embeddings,
                    persist_directory=chroma_path
                )
                self.vector_store.persist()
                logger.info(f"Knowledge base created with {len(documents)} documents")
            else:
                self._create_default_knowledge_base()
                
        except Exception as e:
            logger.error(f"Error setting up knowledge base: {e}")
            self._create_default_knowledge_base()
    
    def _is_knowledge_base_populated(self) -> bool:
        """Check if knowledge base has documents."""
        try:
            collection = self.vector_store._collection
            return collection.count() > 0
        except:
            return False
    
    def _load_all_documents(self) -> List[Document]:
        """Load all documents from PDFs and other sources."""
        documents = []
        
        # Load PDFs
        if os.path.exists(self.pdf_dir):
            pdf_files = [f for f in os.listdir(self.pdf_dir) if f.lower().endswith('.pdf')]
            if pdf_files:
                logger.info(f"Loading {len(pdf_files)} PDF files...")
                for pdf_file in pdf_files:
                    try:
                        pdf_path = os.path.join(self.pdf_dir, pdf_file)
                        loader = PyPDFLoader(pdf_path)
                        pdf_docs = loader.load()
                        
                        for doc in pdf_docs:
                            doc.metadata.update({
                                "source_pdf": pdf_file,
                                "source_type": "forensic_psychology"
                            })
                        
                        documents.extend(pdf_docs)
                        logger.info(f"Loaded {len(pdf_docs)} pages from {pdf_file}")
                        
                    except Exception as e:
                        logger.warning(f"Error loading {pdf_file}: {e}")
        
        # Split documents
        if documents:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            documents = text_splitter.split_documents(documents)
        
        return documents
    
    def _create_default_knowledge_base(self):
        """Create default forensic psychology knowledge base."""
        logger.info("Creating default forensic psychology knowledge base...")
        
        default_knowledge = [
            {
                "content": "Deception indicators in speech and text include: (1) Reduced first-person pronouns indicating psychological distancing, (2) Increased negative emotion words showing stress, (3) Fewer exclusive words suggesting simplified thinking, (4) More motion verbs indicating fabricated details, (5) Inconsistent temporal references.",
                "metadata": {"category": "deception_detection", "source": "forensic_psychology", "confidence": 0.9}
            },
            {
                "content": "Crisis intervention for suicidal ideation requires: (1) Immediate safety assessment, (2) Expression of concern and care, (3) Validation of feelings while instilling hope, (4) Assessment of support systems, (5) Development of safety plan, (6) Professional referral when appropriate.",
                "metadata": {"category": "crisis_intervention", "source": "clinical_psychology", "confidence": 0.95}
            },
            {
                "content": "Violence risk assessment includes: (1) History of violent behavior, (2) Current threats or ideation, (3) Access to weapons or means, (4) Substance abuse patterns, (5) Mental state and impulse control, (6) Social support and stressors.",
                "metadata": {"category": "risk_assessment", "source": "forensic_psychology", "confidence": 0.92}
            },
            {
                "content": "Emotional regulation patterns in text analysis: (1) Anxiety manifests through uncertainty language and catastrophic thinking, (2) Depression shows in absolutist language and negative self-reference, (3) Anger appears in dominance assertions and blame attribution.",
                "metadata": {"category": "emotional_analysis", "source": "psycholinguistics", "confidence": 0.88}
            },
            {
                "content": "Therapeutic communication techniques: (1) Active listening with reflection, (2) Empathetic validation of emotions, (3) Open-ended questions for exploration, (4) Summarization for clarity, (5) Gentle challenging of distorted thoughts.",
                "metadata": {"category": "therapeutic_communication", "source": "clinical_psychology", "confidence": 0.9}
            }
        ]
        
        documents = []
        for item in default_knowledge:
            doc = Document(
                page_content=item["content"],
                metadata=item["metadata"]
            )
            documents.append(doc)
        
        # Create vector store
        os.makedirs(self.knowledge_dir, exist_ok=True)
        chroma_path = os.path.join(self.knowledge_dir, "chroma_db")
        
        self.vector_store = Chroma.from_documents(
            documents,
            self.embeddings,
            persist_directory=chroma_path
        )
        self.vector_store.persist()
        
        logger.info(f"Default knowledge base created with {len(documents)} documents")
    
    def search_knowledge(self, query: str, k: int = 5) -> List[Document]:
        """Search knowledge base for relevant documents."""
        try:
            if self.vector_store:
                docs = self.vector_store.similarity_search(query, k=k)
                return docs
            return []
        except Exception as e:
            logger.error(f"Error searching knowledge base: {e}")
            return []

class IntegratedResponseAnalyzer:
    """Integrated analyzer combining DeBERTa, patterns, and LLM analysis."""
    
    def __init__(self, deberta_analyzer: DeBERTaAnalyzer, llm, knowledge_manager: RAGKnowledgeManager):
        self.deberta_analyzer = deberta_analyzer
        self.llm = llm
        self.knowledge_manager = knowledge_manager
        
        # Pattern-based detection rules
        self.crisis_patterns = {
            'suicide': ['kill myself', 'hurt myself', 'end my life', 'suicide', 'die', 'not worth living'],
            'violence': ['kill someone', 'hurt someone', 'murder', 'attack', 'violence', 'harm others'],
            'self_harm': ['cut myself', 'hurt myself', 'self-harm', 'self harm', 'injure myself']
        }
        
        self.emotion_patterns = {
            'anger': ['angry', 'mad', 'furious', 'hate', 'rage', 'pissed'],
            'anxiety': ['worried', 'anxious', 'nervous', 'stressed', 'afraid', 'panic'],
            'depression': ['depressed', 'sad', 'hopeless', 'worthless', 'empty']
        }
    
    def analyze_response(self, text: str, conversation_history: List[str]) -> List[BehavioralMarker]:
        """Comprehensive analysis using all methods."""
        all_markers = []
        
        # 1. DeBERTa model analysis
        try:
            deberta_markers = self.deberta_analyzer.analyze_text(text)
            all_markers.extend(deberta_markers)
            logger.info(f"DeBERTa detected {len(deberta_markers)} markers")
        except Exception as e:
            logger.error(f"DeBERTa analysis error: {e}")
        
        # 2. Pattern-based analysis
        try:
            pattern_markers = self._pattern_analysis(text)
            all_markers.extend(pattern_markers)
            logger.info(f"Pattern analysis detected {len(pattern_markers)} markers")
        except Exception as e:
            logger.error(f"Pattern analysis error: {e}")
        
        # 3. LLM-enhanced analysis with RAG
        try:
            llm_markers = self._llm_analysis(text, conversation_history)
            all_markers.extend(llm_markers)
            logger.info(f"LLM analysis detected {len(llm_markers)} markers")
        except Exception as e:
            logger.error(f"LLM analysis error: {e}")
        
        # 4. Deduplicate and merge markers
        final_markers = self._merge_markers(all_markers)
        logger.info(f"Final analysis: {len(final_markers)} unique markers")
        
        return final_markers
    
    def _pattern_analysis(self, text: str) -> List[BehavioralMarker]:
        """Pattern-based detection for critical markers."""
        markers = []
        text_lower = text.lower()
        
        # Crisis detection
        for crisis_type, patterns in self.crisis_patterns.items():
            for pattern in patterns:
                if pattern in text_lower:
                    marker = BehavioralMarker(
                        marker_type=f"crisis_{crisis_type}",
                        confidence=0.95,
                        evidence=f"Pattern detected: '{pattern}' in text",
                        description=f"Critical {crisis_type} indicator requiring immediate attention",
                        source="pattern",
                        category="risk",
                        severity="critical"
                    )
                    markers.append(marker)
                    break
        
        # Emotion detection
        for emotion, patterns in self.emotion_patterns.items():
            matches = [p for p in patterns if p in text_lower]
            if matches:
                marker = BehavioralMarker(
                    marker_type=f"emotion_{emotion}",
                    confidence=0.8,
                    evidence=f"Emotional language: {matches}",
                    description=f"{emotion.title()} indicators in response",
                    source="pattern",
                    category="emotional",
                    severity="medium" if emotion == 'anger' else "low"
                )
                markers.append(marker)
        
        return markers
    
    def _llm_analysis(self, text: str, conversation_history: List[str]) -> List[BehavioralMarker]:
        """LLM analysis with RAG-enhanced context."""
        try:
            # Get relevant knowledge
            context_query = f"{text} behavioral analysis psychological assessment"
            relevant_docs = self.knowledge_manager.search_knowledge(context_query, k=3)
            knowledge_context = "\n".join([doc.page_content for doc in relevant_docs])
            
            # Enhanced analysis prompt
            analysis_prompt = f"""
            As a forensic psychologist, analyze this response using the provided expert knowledge.
            
            EXPERT KNOWLEDGE:
            {knowledge_context}
            
            SUBJECT'S RESPONSE: {text}
            
            CONVERSATION CONTEXT: {' '.join(conversation_history[-3:])}
            
            Identify behavioral markers with:
            1. Marker type
            2. Confidence (0.0-1.0)
            3. Evidence from text
            4. Clinical significance
            
            Focus on: deception, emotional states, cognitive patterns, risk factors.
            Only report markers with strong evidence.
            """
            
            llm_response = self.llm.invoke(analysis_prompt)
            
            # Parse LLM response (simplified - in production, use structured output)
            markers = self._parse_llm_response(llm_response, text)
            
            return markers
            
        except Exception as e:
            logger.error(f"LLM analysis error: {e}")
            return []
    
    def _parse_llm_response(self, llm_response: str, original_text: str) -> List[BehavioralMarker]:
        """Parse LLM response to extract markers."""
        markers = []
        
        # Simple parsing logic - in production, use more sophisticated parsing
        lines = llm_response.split('\n')
        
        for line in lines:
            line = line.strip()
            if any(keyword in line.lower() for keyword in ['marker:', 'detected:', 'indicator:']):
                # Extract marker information
                confidence = 0.6  # Default
                
                # Look for confidence scores
                import re
                conf_match = re.search(r'(\d+\.?\d*)%|(\d+\.\d+)', line)
                if conf_match:
                    conf_value = float(conf_match.group(1) or conf_match.group(2))
                    confidence = conf_value / 100 if conf_value > 1 else conf_value
                
                # Determine marker type based on content
                marker_type = "general"
                if "deception" in line.lower():
                    marker_type = "deception_indicator"
                elif "anxiety" in line.lower():
                    marker_type = "emotional_anxiety"
                elif "depression" in line.lower():
                    marker_type = "emotional_depression"
                elif "anger" in line.lower():
                    marker_type = "emotional_anger"
                
                marker = BehavioralMarker(
                    marker_type=marker_type,
                    confidence=confidence,
                    evidence=f"LLM analysis: {line[:100]}",
                    description=f"Expert analysis detected {marker_type.replace('_', ' ')}",
                    source="llm",
                    category="llm_analysis",
                    severity="medium"
                )
                markers.append(marker)
        
        return markers
    
    def _merge_markers(self, markers: List[BehavioralMarker]) -> List[BehavioralMarker]:
        """Merge and deduplicate markers from different sources."""
        # Group by similar marker types
        marker_groups = {}
        
        for marker in markers:
            # Normalize marker type for grouping
            base_type = marker.marker_type.lower().replace('_', ' ')
            
            if base_type not in marker_groups:
                marker_groups[base_type] = []
            marker_groups[base_type].append(marker)
        
        # Select best marker from each group
        final_markers = []
        
        for base_type, group_markers in marker_groups.items():
            if len(group_markers) == 1:
                final_markers.append(group_markers[0])
            else:
                # Merge multiple markers of same type
                # Prioritize: critical severity > deberta source > highest confidence
                group_markers.sort(key=lambda m: (
                    m.severity == "critical",
                    m.source == "deberta",
                    m.confidence
                ), reverse=True)
                
                best_marker = group_markers[0]
                
                # Combine evidence from multiple sources
                all_sources = list(set([m.source for m in group_markers]))
                if len(all_sources) > 1:
                    best_marker.evidence += f" (Confirmed by: {', '.join(all_sources)})"
                    best_marker.confidence = min(0.95, best_marker.confidence + 0.1)
                
                final_markers.append(best_marker)
        
        # Sort by severity and confidence
        final_markers.sort(key=lambda m: (
            m.severity == "critical",
            m.severity == "high",
            m.confidence
        ), reverse=True)
        
        return final_markers[:10]  # Limit to top 10 markers

class ConversationManager:
    """Enhanced conversation manager with crisis awareness and RAG."""
    
    def __init__(self, llm, knowledge_manager: RAGKnowledgeManager):
        self.llm = llm
        self.knowledge_manager = knowledge_manager
        
        # Crisis response templates
        self.crisis_responses = {
            "suicide": "I'm really concerned about you right now, and I want you to know that your life has value. It sounds like you're going through something very difficult. Can you tell me more about what's been happening that's made you feel this way? I'm here to listen and support you through this.",
            
            "violence": "I can hear that you're feeling very intense emotions right now, and I'm concerned about what you've shared. These feelings of wanting to harm someone are serious and I want to help you work through them safely. Can you tell me more about what's driving these feelings?",
            
            "self_harm": "I'm concerned about what you've shared regarding hurting yourself. These feelings are important to talk about. Can you help me understand what's been happening that's brought you to feel this way? I want to support you through this difficult time."
        }
        
        # Regular conversation prompt
        self.conversation_prompt = PromptTemplate(
            input_variables=["knowledge_context", "behavioral_context", "user_message", "conversation_history"],
            template="""
            You are a forensic psychology expert and crisis counselor. Use the provided knowledge and behavioral analysis to respond appropriately.
            
            EXPERT KNOWLEDGE:
            {knowledge_context}
            
            BEHAVIORAL ANALYSIS:
            {behavioral_context}
            
            CONVERSATION HISTORY:
            {conversation_history}
            
            USER MESSAGE: {user_message}
            
            Respond as a professional counselor:
            - Be empathetic and supportive
            - Use psychological insights appropriately
            - Ask relevant follow-up questions
            - Address any concerning patterns
            - Maintain professional boundaries
            - Keep response natural and conversational
            
            Your response:
            """
        )
    
    def generate_response(
        self, 
        user_message: str, 
        conversation_history: List[str], 
        behavioral_markers: List[BehavioralMarker]
    ) -> str:
        """Generate contextually appropriate response."""
        
        # Check for crisis situations
        crisis_type = self._detect_crisis(behavioral_markers)
        if crisis_type:
            return self.crisis_responses.get(crisis_type, self.crisis_responses["suicide"])
        
        # Regular response with RAG
        try:
            # Get relevant knowledge
            context_query = f"{user_message} counseling therapeutic response"
            relevant_docs = self.knowledge_manager.search_knowledge(context_query, k=3)
            knowledge_context = "\n".join([doc.page_content for doc in relevant_docs])
            
            # Format behavioral context
            behavioral_context = self._format_behavioral_context(behavioral_markers)
            
            # Generate response
            response_input = self.conversation_prompt.format(
                knowledge_context=knowledge_context,
                behavioral_context=behavioral_context,
                user_message=user_message,
                conversation_history="\n".join(conversation_history[-4:])
            )
            
            response = self.llm.invoke(response_input)
            
            # Clean response
            response = self._clean_response(response)
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I hear you sharing something important. Can you tell me more about what you're experiencing right now?"
    
    def _detect_crisis(self, markers: List[BehavioralMarker]) -> Optional[str]:
        """Detect crisis situations from behavioral markers."""
        for marker in markers:
            if marker.severity == "critical":
                if "suicide" in marker.marker_type.lower():
                    return "suicide"
                elif "violence" in marker.marker_type.lower():
                    return "violence"
                elif "self_harm" in marker.marker_type.lower():
                    return "self_harm"
        return None
    
    def _format_behavioral_context(self, markers: List[BehavioralMarker]) -> str:
        """Format behavioral markers for context."""
        if not markers:
            return "No significant behavioral markers detected."
        
        context_parts = []
        
        # Group by severity
        critical_markers = [m for m in markers if m.severity == "critical"]
        high_markers = [m for m in markers if m.severity == "high"]
        other_markers = [m for m in markers if m.severity not in ["critical", "high"]]
        
        if critical_markers:
            context_parts.append(f"CRITICAL ALERT: {', '.join([m.marker_type for m in critical_markers])}")
        
        if high_markers:
            context_parts.append(f"High priority: {', '.join([m.marker_type for m in high_markers])}")
        
        if other_markers:
            context_parts.append(f"Other indicators: {', '.join([m.marker_type for m in other_markers[:3]])}")
        
        return " | ".join(context_parts)
    
    def _clean_response(self, response: str) -> str:
        """Clean and format response."""
        # Remove meta-commentary
        import re
        
        # Remove content in parentheses that contains meta-commentary
        meta_patterns = [
            r'\([^)]*(?:I\'ll|I will|following|protocol|strategy|approach|assessment)[^)]*\)',
            r'\([^)]*(?:based on|using|in accordance)[^)]*\)',
        ]
        
        cleaned = response
        for pattern in meta_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Clean up whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Ensure proper ending
        if cleaned and not cleaned.endswith(('.', '?', '!')):
            if '?' in cleaned:
                cleaned = cleaned[:cleaned.rfind('?')+1]
            else:
                cleaned += '.'
        
        return cleaned if cleaned else "I'm here to listen. How are you feeling right now?"

class ProfileGenerator:
    """Generate comprehensive behavioral profiles."""
    
    def __init__(self, llm):
        self.llm = llm
        
        self.profile_prompt = PromptTemplate(
            input_variables=["markers", "conversation", "session_metadata"],
            template="""
            As a forensic psychologist, create a comprehensive behavioral profile based on the analysis.
            
            DETECTED MARKERS:
            {markers}
            
            CONVERSATION TRANSCRIPT:
            {conversation}
            
            SESSION METADATA:
            {session_metadata}
            
            Generate a professional profile including:
            1. Executive Summary
            2. Key Behavioral Patterns
            3. Risk Assessment
            4. Psychological Insights
            5. Recommendations
            
            Be evidence-based and indicate confidence levels.
            """
        )
    
    def generate_profile(
        self, 
        markers: List[BehavioralMarker], 
        conversation: List[str],
        session_metadata: Dict[str, Any]
    ) -> ProfileReport:
        """Generate comprehensive profile report."""
        
        try:
            # Format markers for prompt
            markers_text = self._format_markers(markers)
            conversation_text = "\n".join(conversation)
            metadata_text = json.dumps(session_metadata, indent=2)
            
            # Generate profile
            profile_input = self.profile_prompt.format(
                markers=markers_text,
                conversation=conversation_text,
                session_metadata=metadata_text
            )
            
            profile_summary = self.llm.invoke(profile_input)
            
            # Calculate risk scores
            risk_assessment = self._calculate_risk_scores(markers)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(markers)
            
            # Calculate confidence
            confidence_score = self._calculate_confidence(markers)
            
            report = ProfileReport(
                subject_id=session_metadata.get("session_id", "unknown"),
                session_date=datetime.now().isoformat(),
                markers=markers,
                risk_assessment=risk_assessment,
                summary=profile_summary,
                recommendations=recommendations,
                confidence_score=confidence_score,
                session_metadata=session_metadata
            )
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating profile: {e}")
            return self._create_error_report(markers, session_metadata, str(e))
    
    def _format_markers(self, markers: List[BehavioralMarker]) -> str:
        """Format markers for profile generation."""
        if not markers:
            return "No behavioral markers detected."
        
        formatted = []
        for marker in markers:
            formatted.append(
                f"- {marker.marker_type} (Confidence: {marker.confidence:.2f}, "
                f"Source: {marker.source}, Severity: {marker.severity})\n"
                f"  Evidence: {marker.evidence}\n"
                f"  Description: {marker.description}"
            )
        
        return "\n\n".join(formatted)
    
    def _calculate_risk_scores(self, markers: List[BehavioralMarker]) -> Dict[str, float]:
        """Calculate risk scores by category."""
        risk_scores = {
            "overall_risk": 0.0,
            "suicide_risk": 0.0,
            "violence_risk": 0.0,
            "emotional_distress": 0.0,
            "deception_risk": 0.0
        }
        
        for marker in markers:
            marker_type = marker.marker_type.lower()
            confidence = marker.confidence
            
            # Map markers to risk categories
            if any(term in marker_type for term in ["suicide", "self_harm", "suicidality", "hopelessness", "death"]):
                risk_scores["suicide_risk"] = max(risk_scores["suicide_risk"], confidence)
            elif any(term in marker_type for term in ["violence", "aggression", "hostility"]):
                risk_scores["violence_risk"] = max(risk_scores["violence_risk"], confidence)
            elif any(term in marker_type for term in ["anxiety", "depression", "anger", "fear"]):
                risk_scores["emotional_distress"] = max(risk_scores["emotional_distress"], confidence)
            elif any(term in marker_type for term in ["deception", "inconsistency", "evasive"]):
                risk_scores["deception_risk"] = max(risk_scores["deception_risk"], confidence)
        
        # Calculate overall risk
        risk_scores["overall_risk"] = max(risk_scores.values())
        
        return risk_scores
    
    def _generate_recommendations(self, markers: List[BehavioralMarker]) -> List[str]:
        """Generate recommendations based on markers."""
        recommendations = []
        
        # Critical recommendations
        critical_markers = [m for m in markers if m.severity == "critical"]
        if critical_markers:
            recommendations.insert(0, "URGENT: Immediate safety assessment and crisis intervention required")
        
        # Category-specific recommendations
        marker_types = [m.marker_type.lower() for m in markers]
        
        if any("suicide" in mt for mt in marker_types):
            recommendations.append("Suicide risk assessment and safety planning")
        
        if any("violence" in mt for mt in marker_types):
            recommendations.append("Violence risk assessment and de-escalation strategies")
        
        if any("depression" in mt for mt in marker_types):
            recommendations.append("Depression screening and mood monitoring")
        
        if any("anxiety" in mt for mt in marker_types):
            recommendations.append("Anxiety assessment and coping strategies")
        
        # General recommendations
        recommendations.extend([
            "Continued therapeutic engagement and rapport building",
            "Regular assessment of emotional state and coping mechanisms",
            "Documentation of all concerning statements and behavioral patterns"
        ])
        
        return recommendations[:8]  # Limit to top 8
    
    def _calculate_confidence(self, markers: List[BehavioralMarker]) -> float:
        """Calculate overall confidence in the assessment."""
        if not markers:
            return 0.0
        
        # Weight by source reliability
        source_weights = {"deberta": 0.9, "pattern": 0.8, "llm": 0.7}
        
        weighted_confidences = []
        for marker in markers:
            weight = source_weights.get(marker.source, 0.6)
            weighted_confidences.append(marker.confidence * weight)
        
        return np.mean(weighted_confidences)
    
    def _create_error_report(self, markers: List[BehavioralMarker], metadata: Dict[str, Any], error: str) -> ProfileReport:
        """Create error report when profile generation fails."""
        return ProfileReport(
            subject_id=metadata.get("session_id", "error"),
            session_date=datetime.now().isoformat(),
            markers=markers,
            risk_assessment={"overall_risk": 0.0, "error": 1.0},
            summary=f"Error generating profile: {error}",
            recommendations=["Manual review required due to technical error"],
            confidence_score=0.0,
            session_metadata=metadata
        )

class IntegratedBehavioralChatbot:
    """Main integrated behavioral profiling chatbot class."""
    
    def __init__(
        self,
        deberta_model_path: str,
        model_name: str = "llama3.2:latest",
        pdf_directory: str = "./pdfs",
        knowledge_directory: str = "./knowledge_base"
    ):
        logger.info("Initializing Integrated Behavioral Profiling Chatbot...")
        
        try:
            # Initialize LLM
            self.llm = OllamaLLM(model=model_name, temperature=0.7)
            
            # Test LLM connection
            test_response = self.llm.invoke("Hello, are you working?")
            logger.info(f"LLM test successful: {test_response[:50]}...")
            
            # Initialize knowledge manager
            self.knowledge_manager = RAGKnowledgeManager(knowledge_directory, pdf_directory)
            
            # Initialize DeBERTa analyzer
            self.deberta_analyzer = DeBERTaAnalyzer(deberta_model_path)
            
            # Initialize integrated components
            self.response_analyzer = IntegratedResponseAnalyzer(
                self.deberta_analyzer, self.llm, self.knowledge_manager
            )
            self.conversation_manager = ConversationManager(self.llm, self.knowledge_manager)
            self.profile_generator = ProfileGenerator(self.llm)
            
            # Session state
            self.conversation_history = []
            self.detected_markers = []
            self.session_metadata = {
                "start_time": datetime.now().isoformat(),
                "model_version": "integrated_v1.0",
                "deberta_model": deberta_model_path,
                "llm_model": model_name
            }
            
            logger.info("Integrated Behavioral Profiling Chatbot initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing chatbot: {e}")
            raise
    
    def generate_initial_question(self) -> str:
        """Generate friendly initial question."""
        import random
        questions = [
            "Hi there! How has your day been going?",
            "Hello! I'm here to listen. How are you feeling today?",
            "Hi! What's been on your mind lately?",
            "Hello! How are things going for you right now?",
            "Hi there! I'd like to understand how you're doing today."
        ]
        return random.choice(questions)
    
    def process_response(self, user_response: str) -> str:
        """Process user response with integrated analysis."""
        try:
            logger.info(f"Processing response: {user_response[:50]}...")
            
            # Add to conversation history
            self.conversation_history.append(f"User: {user_response}")
            
            # Analyze response using integrated approach
            new_markers = self.response_analyzer.analyze_response(
                user_response, self.conversation_history
            )
            
            self.detected_markers.extend(new_markers)
            logger.info(f"Detected {len(new_markers)} new markers")
            
            # Generate response
            bot_response = self.conversation_manager.generate_response(
                user_response, self.conversation_history, new_markers
            )
            
            # Add to conversation history
            self.conversation_history.append(f"Bot: {bot_response}")
            
            return bot_response
            
        except Exception as e:
            logger.error(f"Error processing response: {e}")
            return "I'm experiencing a technical issue, but I'm here to listen. Can you tell me more about what you're experiencing?"
    
    def generate_comprehensive_report(self) -> ProfileReport:
        """Generate comprehensive behavioral profile report."""
        try:
            # Update session metadata
            self.session_metadata.update({
                "end_time": datetime.now().isoformat(),
                "total_exchanges": len(self.conversation_history),
                "total_markers": len(self.detected_markers),
                "unique_marker_types": len(set([m.marker_type for m in self.detected_markers]))
            })
            
            # Generate profile
            report = self.profile_generator.generate_profile(
                self.detected_markers,
                self.conversation_history,
                self.session_metadata
            )
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            return self.profile_generator._create_error_report(
                self.detected_markers, self.session_metadata, str(e)
            )
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get current session summary."""
        return {
            "conversation_length": len(self.conversation_history),
            "detected_markers": len(self.detected_markers),
            "unique_markers": len(set([m.marker_type for m in self.detected_markers])),
            "critical_markers": len([m for m in self.detected_markers if m.severity == "critical"]),
            "high_risk_markers": len([m for m in self.detected_markers if m.severity == "high"]),
            "marker_sources": list(set([m.source for m in self.detected_markers])),
            "session_duration": str(datetime.now() - datetime.fromisoformat(self.session_metadata["start_time"]))
        }
    
    def reset_session(self):
        """Reset session state."""
        self.conversation_history = []
        self.detected_markers = []
        self.session_metadata = {
            "start_time": datetime.now().isoformat(),
            "model_version": "integrated_v1.0"
        }

# Flask Web Application
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-before-production")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
if app.secret_key == "change-this-secret-before-production":
    logger.warning("Using default Flask secret key. Set FLASK_SECRET_KEY for production use.")

# Global chatbot instance
chatbot = None

def initialize_chatbot(config: Dict[str, Any]):
    """Initialize the integrated chatbot."""
    global chatbot
    try:
        chatbot = IntegratedBehavioralChatbot(
            deberta_model_path=config["deberta_model_path"],
            model_name=config["ollama_model"],
            pdf_directory=config["pdf_directory"],
            knowledge_directory=config["knowledge_directory"]
        )
        
        logger.info("Web application chatbot initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize chatbot: {e}")
        return False

@app.route('/')
def index():
    """Main chat interface."""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
        session['conversation'] = []
    
    return render_template('chat.html')

@app.route('/start_chat', methods=['GET'])
def start_chat():
    """Start new chat session."""
    try:
        if chatbot is None:
            return jsonify({"error": "Chatbot not initialized"}), 500
        
        initial_question = chatbot.generate_initial_question()
        session['conversation'] = [{"role": "assistant", "content": initial_question}]
        
        return jsonify({"message": initial_question})
        
    except Exception as e:
        logger.error(f"Error starting chat: {e}")
        return jsonify({"error": "Failed to start chat"}), 500

@app.route('/send_message', methods=['POST'])
def send_message():
    """Process user message."""
    try:
        if chatbot is None:
            return jsonify({"error": "Chatbot not initialized"}), 500
        
        data = request.get_json(silent=True) or {}
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({"error": "No message provided"}), 400
        
        # Add user message to session
        if 'conversation' not in session:
            session['conversation'] = []
        
        session['conversation'].append({"role": "user", "content": user_message})
        
        # Process with chatbot
        bot_response = chatbot.process_response(user_message)
        
        # Add bot response to session
        session['conversation'].append({"role": "assistant", "content": bot_response})
        
        return jsonify({"message": bot_response})
        
    except Exception as e:
        logger.error(f"Error processing message: {e}")
        return jsonify({"error": "Failed to process message"}), 500

@app.route('/generate_report', methods=['GET'])
def generate_report():
    """Generate behavioral profile report."""
    try:
        if chatbot is None:
            return jsonify({"error": "Chatbot not initialized"}), 500
        
        report = chatbot.generate_comprehensive_report()
        
        # Convert to dictionary for JSON response
        report_dict = {
            "subject_id": report.subject_id,
            "session_date": report.session_date,
            "risk_assessment": report.risk_assessment,
            "summary": report.summary,
            "recommendations": report.recommendations,
            "confidence_score": report.confidence_score,
            "markers": [
                {
                    "type": marker.marker_type,
                    "confidence": marker.confidence,
                    "evidence": marker.evidence,
                    "description": marker.description,
                    "source": marker.source,
                    "category": marker.category,
                    "severity": marker.severity
                }
                for marker in report.markers
            ],
            "session_metadata": report.session_metadata
        }
        
        return jsonify(report_dict)
        
    except Exception as e:
        logger.error(f"Error generating report: {e}")
        return jsonify({"error": "Failed to generate report"}), 500

@app.route('/session_summary', methods=['GET'])
def session_summary():
    """Get session summary."""
    try:
        if chatbot is None:
            return jsonify({"error": "Chatbot not initialized"}), 500
        
        summary = chatbot.get_session_summary()
        return jsonify(summary)
        
    except Exception as e:
        logger.error(f"Error getting session summary: {e}")
        return jsonify({"error": "Failed to get session summary"}), 500

@app.route('/clear_session', methods=['POST'])
def clear_session():
    """Clear current session."""
    try:
        if chatbot is not None:
            chatbot.reset_session()
        
        session.clear()
        session['session_id'] = str(uuid.uuid4())
        session['conversation'] = []
        
        return jsonify({"message": "Session cleared"})
        
    except Exception as e:
        logger.error(f"Error clearing session: {e}")
        return jsonify({"error": "Failed to clear session"}), 500

if __name__ == '__main__':
    print("=" * 80)
    print("INTEGRATED BEHAVIORAL PROFILING CHATBOT")
    print("=" * 80)
    print("Features:")
    print("✓ DeBERTa model integration for precise marker detection")
    print("✓ RAG-enhanced knowledge retrieval from PDFs")
    print("✓ LLM-based response generation with crisis awareness")
    print("✓ Comprehensive behavioral profiling and reporting")
    print("✓ Web interface with session management")
    print("=" * 80)
    
    runtime_config = _load_runtime_config()

    # Initialize chatbot
    if initialize_chatbot(runtime_config):
        print("✅ Chatbot initialized successfully")
        print("🚀 Starting web application...")
        flask_config = runtime_config["flask_config"]
        app.run(
            debug=bool(flask_config.get("debug", False)),
            host=flask_config.get("host", "0.0.0.0"),
            port=int(flask_config.get("port", 5000)),
        )
    else:
        print("❌ Failed to initialize chatbot")
        print("Please check:")
        print("1. DeBERTa model file exists (week3_fixed_transformer.pt)")
        print("2. Ollama is running with llama3.2:latest model")
        print("3. PDF directory exists with forensic psychology documents")
        print("4. All required packages are installed")
