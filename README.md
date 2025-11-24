# 🎯 SHL Assessment Recommendation System

An intelligent AI-powered recommendation system that helps hiring managers and recruiters find the most relevant SHL assessments for their job requirements using Retrieval-Augmented Generation (RAG) and semantic search.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-green.svg)
![LangChain](https://img.shields.io/badge/LangChain-Enabled-yellow.svg)

## 🎯 Overview

This project addresses the challenge of finding appropriate SHL assessments for specific job roles. Traditional keyword-based searches are time-consuming and often miss relevant assessments. Our solution uses:

- **Semantic Search**: FAISS vector database with sentence-transformers for finding similar assessments
- **Query Expansion**: LLM-powered query enhancement using Groq API
- **RAG Pipeline**: Retrieval-Augmented Generation for intelligent recommendations
- **Web Scraping**: Automated catalog extraction from SHL website (377+ assessments)

## ✨ Features

- 🔍 **Smart Search**: Natural language query understanding
- 🌐 **Multiple Input Methods**: 
  - Natural language queries
  - Job description text
  - Job description URL extraction
- 📊 **Tabular Results**: Clean, organized display of 5-10 recommendations
- 🎯 **Balanced Recommendations**: Considers both hard and soft skills
- 📈 **Relevance Scoring**: Confidence scores for each recommendation
- 💾 **Export Results**: Download recommendations as CSV
- 🚀 **Fast Performance**: FAISS-powered sub-second search
- 🎨 **User-Friendly UI**: Streamlit-based interactive interface

## 🛠️ Technology Stack

### Core Technologies
- **Python 3.9+**
- **Streamlit**: Web application framework
- **FAISS**: Facebook AI Similarity Search for vector indexing
- **Sentence Transformers**: `all-mpnet-base-v2` (768-dimensional embeddings)
- **LangChain**: LLM orchestration framework
- **Groq**: LLM API (llama-3.1-70b-versatile)

### Data Processing
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **BeautifulSoup4**: Web scraping
- **Requests**: HTTP requests

### Machine Learning
- **Transformers**: HuggingFace transformers library
- **PyTorch**: Deep learning backend

## 📦 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- Git

### Step 1: Clone the Repository

git clone https://github.com/yourusername/shl-assessment-recommender.git
cd shl-assessment-recommender

### Step 2: Create Virtual Environment

Windows
python -m venv venv
venv\Scripts\activate

macOS/Linux
python3 -m venv venv
source venv/bin/activate

### Step 3: Install Dependencies

pip install -r requirements.txt

### Step 4: Set Up Configuration

Create a .env file for API keys
echo "GROQ_API_KEY=your_groq_api_key_here" > .env


### Step 5: Prepare Data Files
Ensure you have the following files in the project directory:
- `shl_catalog_with_descriptions.csv` - Scraped SHL catalog
- `faiss_index.idx` - Pre-built FAISS index
- `Gen_AI Dataset.xlsx` - Training/testing data

## 🚀 Usage

### Running the Streamlit App

streamlit run app.py
The app will open in your browser at `http://localhost:8501`

## 🤖 Model Details

### Embedding Model
- **Model**: `sentence-transformers/all-mpnet-base-v2`
- **Dimension**: 768
- **Max Sequence Length**: 384 tokens
- **Performance**: 
  - Speed: ~100 queries/sec
  - Accuracy: High semantic understanding

### LLM for Query Expansion
- **Model**: Llama 3.1 70B (Groq API)
- **Temperature**: 0.3
- **Purpose**: Query expansion and enrichment

### Vector Search
- **Index Type**: FAISS IndexFlatIP (Inner Product)
- **Similarity Metric**: Cosine similarity (L2-normalized)
- **Index Size**: 377+ vectors

## 📊 Evaluation Metrics

### Mean Recall@10
Measures how many relevant assessments appear in top 10 recommendations:


