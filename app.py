import streamlit as st
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain import LLMChain, PromptTemplate
from langchain_groq import ChatGroq
import requests
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="SHL Assessment Recommender",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
    .result-card {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== CONFIGURATION ====================
CATALOGUE_CSV = "shl_catalog_with_descriptions.csv"
FAISS_IDX_PATH = "faiss_index.idx"
GROQ_API_KEY = "YOUR_API_KEY_HERE"  # Replace with your key

# ==================== LOAD RESOURCES ====================
@st.cache_resource
def load_resources():
    """Load catalog, FAISS index, and models"""
    try:
        # Load catalog
        cat = pd.read_csv(CATALOGUE_CSV)
        
        # Load FAISS index
        index = faiss.read_index(FAISS_IDX_PATH)
        
        # Load embedding model
        embedding_model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
        
        # Initialize LLM
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama-3.1-70b-versatile",
            temperature=0.3
        )
        
        # Query expander
        query_expander_template = """You are an expert HR assistant specializing in SHL assessments.

Given a job requirement, expand it into a detailed search query that captures:
- Key skills and competencies
- Required assessment types (Cognitive, Behavioral, Personality, Skills, Knowledge)
- Job level and responsibilities

Original query: {query}

Expanded search query (single line, no extra commentary):"""
        
        query_expander_prompt = PromptTemplate(
            template=query_expander_template,
            input_variables=["query"]
        )
        
        query_expander = LLMChain(llm=llm, prompt=query_expander_prompt)
        
        return cat, index, embedding_model, query_expander
    
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None, None, None

# ==================== UTILITY FUNCTIONS ====================
def extract_text_from_url(url):
    """Extract job description text from URL"""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text
        text = soup.get_text(separator=' ', strip=True)
        
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text[:2000]  # Limit to first 2000 characters
    
    except Exception as e:
        st.error(f"Error extracting text from URL: {e}")
        return None

def unified_search(query, cat, index, embedding_model, query_expander, do_expand=True, topk=10):
    """
    Perform semantic search with optional query expansion
    
    Args:
        query: Job requirement text
        cat: Catalog DataFrame
        index: FAISS index
        embedding_model: SentenceTransformer model
        query_expander: LangChain query expander
        do_expand: Whether to expand query using LLM
        topk: Number of results to return
    
    Returns:
        expanded_query, results
    """
    # 1. Expand query using LLM (if requested)
    if do_expand:
        try:
            expanded_query = query_expander.invoke({"query": query})["text"].strip()
        except:
            expanded_query = query  # Fallback to original query
    else:
        expanded_query = query
    
    # 2. Get embedding using SentenceTransformer
    qemb = embedding_model.encode(expanded_query, convert_to_numpy=True)
    qemb = qemb.reshape(1, -1)  # Reshape from (768,) to (1, 768)
    faiss.normalize_L2(qemb)
    
    # 3. Search FAISS index
    D, I = index.search(qemb, topk)
    
    # 4. Build results with all required fields
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < len(cat):  # Safety check
            row = cat.iloc[idx]
            results.append({
                "Rank": len(results) + 1,
                "Assessment Name": row.get("title", ""),
                "URL": row.get("url", ""),
                "Test Type": row.get("test_type", ""),
                "Description": row.get("description", "")[:200] + "...",
                "Relevance Score": f"{float(score):.4f}"
            })
    
    return expanded_query, results

# ==================== MAIN APP ====================
def main():
    # Header
    st.markdown('<h1 class="main-header">📊 SHL Assessment Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Find the most relevant SHL assessments for your hiring needs</p>', unsafe_allow_html=True)
    
    # Load resources
    with st.spinner("Loading models and data..."):
        cat, index, embedding_model, query_expander = load_resources()
    
    if cat is None:
        st.error("Failed to load resources. Please check your files.")
        return
    
    st.success(f"✓ Loaded {len(cat)} SHL assessments from catalog")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    num_recommendations = st.sidebar.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=10,
        value=10,
        help="Select between 5-10 recommendations as per assignment requirements"
    )
    
    use_query_expansion = st.sidebar.checkbox(
        "Enable Query Expansion",
        value=True,
        help="Use LLM to expand and enrich your query for better results"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Test Type Legend")
    st.sidebar.markdown("""
    - **A**: Aptitude
    - **B**: Behavioral
    - **C**: Cognitive
    - **K**: Knowledge
    - **P**: Personality
    - **S**: Skills
    - **D**: Development/360
    """)
    
    # Main input section
    st.markdown("---")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Natural Language Query", "Job Description Text", "Job Description URL"],
        horizontal=True
    )
    
    query_text = None
    
    if input_method == "Natural Language Query":
        query_text = st.text_input(
            "Enter your query:",
            placeholder="e.g., Hiring account manager for B2B sales",
            help="Enter a natural language description of the role you're hiring for"
        )
    
    elif input_method == "Job Description Text":
        query_text = st.text_area(
            "Paste job description:",
            placeholder="Paste the complete job description here...",
            height=200,
            help="Paste the full job description text"
        )
    
    elif input_method == "Job Description URL":
        jd_url = st.text_input(
            "Enter job description URL:",
            placeholder="https://example.com/job-description",
            help="Enter the URL containing the job description"
        )
        
        if jd_url and st.button("Extract Text from URL"):
            with st.spinner("Extracting text from URL..."):
                extracted_text = extract_text_from_url(jd_url)
                if extracted_text:
                    query_text = extracted_text
                    st.success("✓ Text extracted successfully!")
                    with st.expander("View extracted text"):
                        st.text(extracted_text)
    
    # Search button
    if st.button("🔍 Get Recommendations", type="primary"):
        if not query_text or query_text.strip() == "":
            st.warning("⚠️ Please enter a query or job description.")
            return
        
        # Perform search
        with st.spinner("Searching for relevant assessments..."):
            try:
                expanded_query, results = unified_search(
                    query=query_text,
                    cat=cat,
                    index=index,
                    embedding_model=embedding_model,
                    query_expander=query_expander,
                    do_expand=use_query_expansion,
                    topk=num_recommendations
                )
                
                # Display results
                st.markdown("---")
                st.markdown("## 📋 Recommended Assessments")
                
                # Show expanded query if applicable
                if use_query_expansion and expanded_query != query_text:
                    with st.expander("🔄 View Expanded Query"):
                        st.info(f"**Original:** {query_text[:200]}...")
                        st.success(f"**Expanded:** {expanded_query}")
                
                # Display as table
                if results:
                    # Create DataFrame for display
                    results_df = pd.DataFrame(results)
                    
                    # Make URLs clickable
                    results_df['URL'] = results_df['URL'].apply(
                        lambda x: f'<a href="{x}" target="_blank">View Assessment</a>' if x else 'N/A'
                    )
                    
                    # Display table
                    st.markdown("### Top Recommendations")
                    st.markdown(results_df.to_html(escape=False, index=False), unsafe_allow_html=True)
                    
                    # Download option
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="shl_recommendations.csv",
                        mime="text/csv"
                    )
                    
                    # Display individual cards
                    st.markdown("---")
                    st.markdown("### Detailed View")
                    
                    for result in results:
                        with st.expander(f"#{result['Rank']}: {result['Assessment Name']} (Score: {result['Relevance Score']})"):
                            col1, col2 = st.columns([1, 3])
                            
                            with col1:
                                st.markdown(f"**Test Type:** {result['Test Type']}")
                                st.markdown(f"**Score:** {result['Relevance Score']}")
                            
                            with col2:
                                st.markdown(f"**Description:** {result['Description']}")
                                st.markdown(f"**URL:** [{result['URL']}]({result['URL']})")
                else:
                    st.warning("No recommendations found. Please try a different query.")
            
            except Exception as e:
                st.error(f"Error during search: {e}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <p>SHL Assessment Recommendation System | Powered by LangChain, FAISS & Groq</p>
        <p>Built for intelligent assessment matching using RAG and semantic search</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
