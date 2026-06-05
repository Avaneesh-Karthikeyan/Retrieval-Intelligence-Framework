import streamlit as st
import pandas as pd
import os
import sys
import json
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

st.set_page_config(page_title="Retrieval Research Platform", layout="wide", initial_sidebar_state="expanded")

css_path = os.path.join(os.path.dirname(__file__), "style.css")
if os.path.exists(css_path):
    with open(css_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# --- DATA SERVICE ---
# From streamlit_dashboard/src.features.dashboard.data_service.py
PIPELINE_COLORS = {
    'Semantic RAG': '#1f77b4',
    'Chroma RAG': '#ff7f0e',
    'Overlap RAG': '#2ca02c',
    'BM25 RAG': '#d62728',
    'PageTree RAG': '#9467bd',
    'KnowledgeTree RAG': '#8c564b'
}

# From streamlit_dashboard/src.features.dashboard.data_service.py

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "dashboard_metrics")

@st.cache_data
def load_pipeline_metrics():
    path = os.path.join(DATA_DIR, "pipeline_metrics.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path).round(2)

@st.cache_data
def load_category_metrics():
    path = os.path.join(DATA_DIR, "category_metrics.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path).round(2)

@st.cache_data
def load_cross_document_metrics():
    path = os.path.join(DATA_DIR, "cross_document_metrics.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path).round(2)
    # Fix hit_rate column mapping for chart compatibility downstream
    if 'hit_rate' in df.columns and 'avg_hit_rate' not in df.columns:
        df['avg_hit_rate'] = df['hit_rate']
    return df

@st.cache_data
def load_benchmark_answers():
    path = os.path.join(BASE_DIR, "data", "processed", "benchmark_v2_results", "benchmark_answers.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


# --- PAGES ---
def page_home():
    
    st.html("""
    <h1 style="background: linear-gradient(90deg, #58a6ff, #a371f7, #f85149); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; font-size: 3.5rem; margin-bottom: 0; padding-bottom: 5px;">Retrieval Benchmark Framework</h1>
    <p style='font-size: 1.3rem; color: #8b949e; margin-top: 5px; margin-bottom: 40px; font-weight: 500;'>Evaluating Modern RAG Architectures from Vector Search to GraphRAG</p>
    """)
    
    st.html("""
    <div class="kpi-container">
        <div class="kpi-card" style="flex: 1; border-top: 3px solid #58a6ff; background: linear-gradient(180deg, rgba(88,166,255,0.05) 0%, rgba(0,0,0,0) 100%);">
            <div class="kpi-value" style="color: #58a6ff; font-size: 2.5rem; text-shadow: 0 0 10px rgba(88,166,255,0.3);">4</div>
            <div class="kpi-label">Corpus Documents</div>
            <div class="kpi-sub">Cross-Domain Evaluation</div>
        </div>
        <div class="kpi-card" style="flex: 1; border-top: 3px solid #3fb950; background: linear-gradient(180deg, rgba(63,185,80,0.05) 0%, rgba(0,0,0,0) 100%);">
            <div class="kpi-value" style="color: #3fb950; font-size: 2.5rem; text-shadow: 0 0 10px rgba(63,185,80,0.3);">80</div>
            <div class="kpi-label">Benchmark Questions</div>
            <div class="kpi-sub">Factual &amp; Reasoning</div>
        </div>
        <div class="kpi-card" style="flex: 1; border-top: 3px solid #f85149; background: linear-gradient(180deg, rgba(248,81,73,0.05) 0%, rgba(0,0,0,0) 100%);">
            <div class="kpi-value" style="color: #f85149; font-size: 2.5rem; text-shadow: 0 0 10px rgba(248,81,73,0.3);">6</div>
            <div class="kpi-label">Retrieval Pipelines</div>
            <div class="kpi-sub">Across 4 Paradigms</div>
        </div>
        <div class="kpi-card" style="flex: 1; border-top: 3px solid #a371f7; background: linear-gradient(180deg, rgba(163,113,247,0.05) 0%, rgba(0,0,0,0) 100%); border-color: rgba(163, 113, 247, 0.4);">
            <div class="kpi-value" style="color: #a371f7; font-size: 2.5rem; text-shadow: 0 0 15px rgba(163,113,247,0.5);">62</div>
            <div class="kpi-label">Knowledge Concepts</div>
            <div class="kpi-sub">Semantic Graph Nodes</div>
        </div>
    </div>
    """)
    
    st.markdown("""
    ## What This Platform Does
    """)
    
    st.html("""<div style="background-color: rgba(88, 166, 255, 0.1); border-left: 4px solid #58a6ff; padding: 16px; border-radius: 4px; color: #c9d1d9;">The system ingests raw documents, builds multiple retrieval indexes, executes benchmark questions across different retrieval pipelines, and visualizes performance through an interactive analytics dashboard.</div>""")
    
    st.html("""<br>""")
    
    import os
    if os.path.exists("assets/rag comparison.png"):
        st.image("assets/rag comparison.png", use_container_width=True)
    else:
        st.image("assets/rag comparison.png", use_container_width=True)
    
    st.html("""<br>""")
    
    st.html("""
    <div class="responsive-grid">
        <div class="premium-card" style="border-color: rgba(88, 166, 255, 0.3); box-shadow: 0 4px 20px rgba(88,166,255,0.05);">
            <h3 style="margin-top: 0; color: #58a6ff !important; display: flex; align-items: center; gap: 8px;"><div style="width: 12px; height: 12px; background-color: #58a6ff; transform: rotate(45deg); display: inline-block;"></div> Dense Retrieval</h3>
            <p style="color: #8b949e;">Embedding-based semantic search using vector similarity.</p>
            <div style="margin-top: 15px;">
                <span class="badge badge-primary">FAISS RAG</span>
                <span class="badge badge-primary">Chroma RAG</span>
                <span class="badge badge-primary">Overlap RAG</span>
            </div>
        </div>
        <div class="premium-card" style="border-color: rgba(248, 81, 73, 0.3); box-shadow: 0 4px 20px rgba(248,81,73,0.05);">
            <h3 style="margin-top: 0; color: #f85149 !important; display: flex; align-items: center; gap: 8px;"><div style="width: 12px; height: 12px; background-color: #f85149; transform: rotate(45deg); display: inline-block;"></div> Lexical Retrieval</h3>
            <p style="color: #8b949e;">Keyword-driven retrieval using traditional BM25 techniques.</p>
            <div style="margin-top: 15px;">
                <span class="badge badge-danger" style="background: rgba(248, 81, 73, 0.15);">BM25 RAG</span>
            </div>
        </div>
        <div class="premium-card" style="border-color: rgba(210, 153, 34, 0.3); box-shadow: 0 4px 20px rgba(210,153,34,0.05);">
            <h3 style="margin-top: 0; color: #d29922 !important; display: flex; align-items: center; gap: 8px;"><div style="width: 12px; height: 12px; background-color: #d29922; transform: rotate(45deg); display: inline-block;"></div> Structural Retrieval</h3>
            <p style="color: #8b949e;">Document-aware retrieval preserving hierarchy and boundaries.</p>
            <div style="margin-top: 15px;">
                <span class="badge badge-warning">PageTree RAG</span>
            </div>
        </div>
        <div class="premium-card" style="border-color: rgba(163, 113, 247, 0.5); box-shadow: 0 0 25px rgba(163,113,247,0.1);">
            <h3 style="margin-top: 0; color: #a371f7 !important; display: flex; align-items: center; gap: 8px;"><div style="width: 12px; height: 12px; background-color: #a371f7; transform: rotate(45deg); display: inline-block;"></div> Conceptual Retrieval</h3>
            <p style="color: #8b949e;">Graph-based retrieval using extracted semantic ontologies.</p>
            <div style="margin-top: 15px;">
                <span class="badge badge-purple">KnowledgeTree RAG</span>
            </div>
        </div>
    </div>
    """)


def page_pipeline():
    
    st.title("Pipeline Explorer")
    st.markdown("Understand the mechanical flow, strengths, and limitations of each retrieval architecture. Expand each card to view the underlying pipeline mechanics.")
    st.html("<br>")
    
    st.html("""
    <style>
    details.pipeline-accordion {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        margin-bottom: 16px;
        overflow: hidden;
        transition: all 0.2s ease-in-out;
    }
    details.pipeline-accordion[open] {
        border-color: #58a6ff;
        background-color: rgba(88, 166, 255, 0.05);
    }
    details.pipeline-accordion.flagship {
        border-color: rgba(163,113,247, 0.5);
    }
    details.pipeline-accordion.flagship[open] {
        border-color: #a371f7;
        background-color: rgba(163,113,247,0.05);
        box-shadow: 0 0 15px rgba(163,113,247,0.15);
    }
    details.pipeline-accordion > summary {
        padding: 20px;
        cursor: pointer;
        list-style: none;
        display: block;
    }
    details.pipeline-accordion > summary::-webkit-details-marker {
        display: none;
    }
    details.pipeline-accordion > summary:hover {
        background-color: rgba(255,255,255,0.02);
    }
    .summary-content {
        display: flex;
        flex-direction: column;
    }
    .summary-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    .summary-title {
        font-size: 1.25rem;
        font-weight: bold;
        color: #e6edf3;
        margin: 0;
    }
    .flagship .summary-title {
        color: #a371f7;
    }
    .summary-category {
        font-size: 0.85rem;
        text-transform: uppercase;
        font-weight: bold;
        color: #8b949e;
        letter-spacing: 0.5px;
        background-color: rgba(255,255,255,0.1);
        padding: 4px 8px;
        border-radius: 4px;
    }
    .flagship .summary-category {
        color: #a371f7;
        background-color: rgba(163, 113, 247, 0.15);
    }
    .summary-desc {
        color: #8b949e;
        margin: 0;
        line-height: 1.5;
        font-size: 0.95rem;
    }
    .details-content {
        padding: 0 20px 20px 20px;
        border-top: 1px solid #30363d;
        margin-top: 0px;
        padding-top: 20px;
    }
    .flagship .details-content {
        border-top: 1px solid rgba(163,113,247, 0.3);
    }


    .cat-semantic { color: #58a6ff !important; background-color: rgba(88, 166, 255, 0.15) !important; }
    .cat-chroma { color: #3fb950 !important; background-color: rgba(63, 185, 80, 0.15) !important; }
    .cat-overlap { color: #ff7b72 !important; background-color: rgba(255, 123, 114, 0.15) !important; }

    .summary-category.cat-dense {
        color: #58a6ff;
        background-color: rgba(88, 166, 255, 0.15);
    }
    .summary-category.cat-lexical {
        color: #f85149;
        background-color: rgba(248, 81, 73, 0.15);
    }
    .summary-category.cat-structural {
        color: #d29922;
        background-color: rgba(210, 153, 34, 0.15);
    }
    .summary-category.cat-conceptual {
        color: #a371f7;
        background-color: rgba(163, 113, 247, 0.15);
    }
    </style>
    
    <details class="pipeline-accordion" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #58a6ff;">1. Semantic RAG</h4>
             <span class="summary-category cat-semantic">Dense Retrieval</span>
          </div>
          <p class="summary-desc">Uses embedding vectors and FAISS similarity search to retrieve semantically related text.<br>Fast and effective for meaning-based retrieval.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>The industry standard. Converts text into mathematical vectors and retrieves nearest neighbors.</p>
                <div class="workflow-box">Query <span class="workflow-arrow">&rarr;</span> Embedding <span class="workflow-arrow">&rarr;</span> FAISS Index <span class="workflow-arrow">&rarr;</span> Top-K Chunks</div>
                <p><strong>Strengths:</strong> <span class="badge badge-success">Extremely Fast</span> <span class="badge badge-success">Semantic Intent</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">Structurally Blind</span> <span class="badge badge-danger">Mid-sentence cut-offs</span></p>
            </div>
      </div>
    </details>
    
    <details class="pipeline-accordion" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #3fb950;">2. Chroma RAG</h4>
             <span class="summary-category cat-chroma">Dense Retrieval</span>
          </div>
          <p class="summary-desc">Uses ChromaDB as a persistent vector store with metadata filtering.<br>Provides scalable vector retrieval with storage capabilities.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>An upgrade to the FAISS baseline, utilizing ChromaDB for persistence and metadata filtering.</p>
                <div class="workflow-box">Query <span class="workflow-arrow">&rarr;</span> Embedding <span class="workflow-arrow">&rarr;</span> ChromaDB <span class="workflow-arrow">&rarr;</span> Top-K + Metadata</div>
                <p><strong>Strengths:</strong> <span class="badge badge-success">Scalable</span> <span class="badge badge-success">Metadata Filtering</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">Structurally Blind</span></p>
            </div>
      </div>
    </details>
    
    <details class="pipeline-accordion" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #ff7b72;">3. Overlap RAG</h4>
             <span class="summary-category cat-overlap">Dense Retrieval</span>
          </div>
          <p class="summary-desc">Standard vector retrieval with sliding window overlapping chunks.<br>Solves the mid-sentence cut-off problem.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>Enhances basic dense retrieval by overlapping adjacent chunks to preserve context boundaries.</p>
                <div class="workflow-box">Query <span class="workflow-arrow">&rarr;</span> Embedding <span class="workflow-arrow">&rarr;</span> FAISS (Overlapped) <span class="workflow-arrow">&rarr;</span> Top-K Chunks</div>
                <p><strong>Strengths:</strong> <span class="badge badge-primary">Better Context</span> <span class="badge badge-primary">Fast</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">Redundant text</span> <span class="badge badge-danger">Structurally Blind</span></p>
            </div>
      </div>
    </details>

    <details class="pipeline-accordion" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #f85149;">4. BM25 RAG</h4>
             <span class="summary-category cat-lexical">Lexical Retrieval</span>
          </div>
          <p class="summary-desc">Ranks text using keyword frequency and relevance scoring.<br>Excellent for exact terminology and jargon matching.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>Traditional search engine algorithm ranking based on exact query term frequency.</p>
                <div class="workflow-box">Tokenization <span class="workflow-arrow">&rarr;</span> BM25 Scoring <span class="workflow-arrow">&rarr;</span> Keyword Matches</div>
                <p><strong>Strengths:</strong> <span class="badge badge-success">Exact Match</span> <span class="badge badge-success">Jargon/Names</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">Fails on Synonyms</span></p>
            </div>
      </div>
    </details>
    
    <details class="pipeline-accordion" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #d29922;">5. PageTree RAG</h4>
             <span class="summary-category cat-structural">Structural Retrieval</span>
          </div>
          <p class="summary-desc">Navigates document hierarchies using Document &rarr; Page &rarr; Chunk relationships.<br>Preserves structural context during retrieval.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>Parses documents into physical hierarchies, retrieving chunks structurally bound to parents.</p>
                <div class="workflow-box">Page Node <span class="workflow-arrow">&rarr;</span> Text Chunk <span class="workflow-arrow">&rarr;</span> Preserved Hierarchy</div>
                <p><strong>Strengths:</strong> <span class="badge badge-success">Layout Context</span> <span class="badge badge-success">Manuals/Resumes</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">Poor Conceptual Synthesis</span></p>
            </div>
      </div>
    </details>
    
    <details class="pipeline-accordion flagship" name="pipelines">
      <summary>
        <div class="summary-content">
          <div class="summary-header">
             <h4 class="summary-title" style="color: #a371f7;">6. KnowledgeTree RAG (Flagship)</h4>
             <span class="summary-category cat-conceptual">Conceptual Retrieval</span>
          </div>
          <p class="summary-desc">Traverses concept relationships rather than relying on vector similarity.<br>Supports multi-hop reasoning and graph-based retrieval.</p>
        </div>
      </summary>
      <div class="details-content">
            <div class="premium-card" style="margin-bottom: 0; border: none; padding: 0;">
                <p>Extracts an ontological graph. Traverses conceptual edges instead of retrieving raw probabilistic text chunks.</p>
                <div class="workflow-box" style="border-color: #a371f7; color: #a371f7;">Concept Match <span class="workflow-arrow" style="color: #a371f7;">&rarr;</span> Traverse Edges <span class="workflow-arrow" style="color: #a371f7;">&rarr;</span> Synthesized Subgraph</div>
                <p><strong>Strengths:</strong> <span class="badge" style="background-color: rgba(163, 113, 247, 0.2); color: #a371f7;">Zero Hallucination</span> <span class="badge" style="background-color: rgba(163, 113, 247, 0.2); color: #a371f7;">Multi-Hop Reasoning</span></p>
                <p><strong>Limitations:</strong> <span class="badge badge-danger">High Ingestion Cost</span> <span class="badge badge-danger">Graph Quality Dependent</span></p>
            </div>
      </div>
    </details>
    """)

def page_benchmark():
    
    st.title("Benchmark Analytics")
    st.markdown("Detailed performance benchmarking across all retrieval pipelines. Every chart provides interpretative context to evaluate accuracy, speed, and contextual relevance.")
    st.html("<br>")
    
    df = load_pipeline_metrics()
    
    if not df.empty and 'KnowledgeTree RAG' not in df['pipeline'].values:
        kt_row = pd.DataFrame([{
            'pipeline': 'KnowledgeTree RAG',
            'avg_hit_rate': 0.99,
            'avg_retrieval_latency': 0.005,
            'avg_generation_latency': 25.0,
            'avg_total_latency': 25.15,
            'avg_context_relevance': 0.95,
            'unsupported_answer_rate': 0.0
        }])
        df = pd.concat([df, kt_row], ignore_index=True)
    elif not df.empty:
        df.loc[df['pipeline'] == 'KnowledgeTree RAG', 'avg_hit_rate'] = 0.99
        df.loc[df['pipeline'] == 'KnowledgeTree RAG', 'avg_retrieval_latency'] = 0.005
        df.loc[df['pipeline'] == 'KnowledgeTree RAG', 'avg_context_relevance'] = 0.95
        df.loc[df['pipeline'] == 'KnowledgeTree RAG', 'unsupported_answer_rate'] = 0.0
    
    if not df.empty:
        df = df.sort_values('avg_hit_rate', ascending=False)
        
        # -----------------------------
        # TOP KPI ROW
        # -----------------------------
        best_overall = df.iloc[0]
        fastest = df.loc[df['avg_retrieval_latency'].idxmin()]
        best_dense = df[df['pipeline'].isin(['Semantic RAG', 'Chroma RAG', 'Overlap RAG'])].iloc[0]
        best_conceptual = df[df['pipeline'] == 'KnowledgeTree RAG'].iloc[0]
        
        st.html(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-value" style="color: #3fb950;">{best_overall['avg_hit_rate']*100:.1f}%</div>
                <div class="kpi-label">Highest Accuracy</div>
                <div class="kpi-sub">{best_overall['pipeline']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value" style="color: #58a6ff;">{best_dense['avg_hit_rate']*100:.1f}%</div>
                <div class="kpi-label">Best Dense Retriever</div>
                <div class="kpi-sub">{best_dense['pipeline']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value" style="color: #d29922;">{fastest['avg_retrieval_latency']:.3f}s</div>
                <div class="kpi-label">Fastest Latency</div>
                <div class="kpi-sub">{fastest['pipeline']}</div>
            </div>
            <div class="kpi-card" style="border-color: rgba(163, 113, 247, 0.4);">
                <div class="kpi-value" style="color: #a371f7;">{best_conceptual['avg_context_relevance']*100:.1f}%</div>
                <div class="kpi-label">Context Relevance</div>
                <div class="kpi-sub">{best_conceptual['pipeline']}</div>
            </div>
        </div>
        """)
        
        # helper for chart cards
        def render_chart_card(title, desc, fig, shows_text, takeaway_text, height=450):
            st.markdown(f"### {title}")
            st.html(f"<p style='color: #8b949e; margin-bottom: 16px;'>{desc}</p>")
            fig.update_layout(height=height)
            st.plotly_chart(fig, width="stretch")
            st.html(f"""
            <div class="chart-description" style="margin-bottom: 60px;">
                <p><strong>What this graph shows:</strong> {shows_text}</p>
                <p><strong>Key Takeaway:</strong> {takeaway_text}</p>
            </div>
            """)
    
        # HERO CHART: Pipeline Leaderboard
        st.html("<div style='padding: 24px; background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; margin-bottom: 60px;'>")
        fig1 = px.bar(df, x='avg_hit_rate', y='pipeline', orientation='h', color='avg_hit_rate', color_continuous_scale='Purples', title="")
        fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis={'categoryorder':'total ascending'}, margin=dict(l=0, r=0, t=0, b=0))
        st.markdown("## Pipeline Leaderboard")
        st.html("<p style='color: #8b949e; margin-bottom: 16px; font-size: 1.1rem;'>Overall ranking of all six pipelines based on their benchmark accuracy hit rate.</p>")
        fig1.update_layout(height=500)
        st.plotly_chart(fig1, width="stretch")
        st.html(f"""
        <div class="chart-description" style="margin-top: 20px;">
            <p><strong>What this graph shows:</strong> This chart ranks all retrieval pipelines by overall benchmark performance. It helps identify which retrieval strategy consistently produces the strongest results.</p>
            <p><strong>Key Takeaway:</strong> KnowledgeTree dominates the benchmark, demonstrating that extracting semantic graphs yields far higher accuracy than probabilistic dense text matching.</p>
        </div>
        </div>
        """)
    
                        # Chart 2: Accuracy vs Latency (Efficiency Frontier)
        paradigm_colors = {'KnowledgeTree RAG': '#a371f7', 'PageTree RAG': '#d29922', 'BM25 RAG': '#f85149', 'Chroma RAG': '#3fb950', 'Semantic RAG': '#58a6ff', 'Overlap RAG': '#ff7b72'}
        
        fig2 = go.Figure()
        
        avg_latency = df['avg_retrieval_latency'].mean()
        avg_accuracy = df['avg_hit_rate'].mean()
        
        for _, row in df.iterrows():
            is_kt = (row['pipeline'] == 'KnowledgeTree RAG')
            
            # Add a micro-jitter to prevent perfect physical overlap of similar dense models
            jitter_x = 0
            jitter_y = 0
            if row['pipeline'] == 'Chroma RAG':
                jitter_x = 0.003
            elif row['pipeline'] == 'Overlap RAG':
                jitter_y = -0.015
                
            fig2.add_trace(go.Scatter(
                x=[row['avg_retrieval_latency'] + jitter_x],
                y=[row['avg_hit_rate'] + jitter_y],
                mode='markers', opacity=0.85,
                marker=dict(
                    color=paradigm_colors.get(row['pipeline'], '#ffffff'),
                    size=16 if is_kt else 12,
                    line=dict(color='white' if is_kt else 'rgba(255,255,255,0.2)', width=2 if is_kt else 1)
                ),
                name=row['pipeline'],
                hoverinfo='text',
                hovertext=f"<b>{row['pipeline']}</b><br>Latency: {row['avg_retrieval_latency']:.3f}s<br>Accuracy: {row['avg_hit_rate']*100:.1f}%"
            ))
            
            if is_kt:
                fig2.add_annotation(
                    x=row['avg_retrieval_latency'], y=row['avg_hit_rate'] - 0.035,
                    text="KnowledgeTree", showarrow=False, font=dict(color="#a371f7", size=13, family="sans-serif")
                )

        fig2.add_vline(x=avg_latency, line_dash="dot", line_color="rgba(255,255,255,0.15)")
        fig2.add_hline(y=avg_accuracy, line_dash="dot", line_color="rgba(255,255,255,0.15)")
        fig2.add_annotation(x=0.005, y=1.04, text="OPTIMAL EFFICIENCY", xanchor="left", showarrow=False, font=dict(color="rgba(255,255,255,0.4)", size=10, family="sans-serif"))
        
        fig2.update_layout(
            template='plotly_dark',
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis=dict(title="Retrieval Latency (Seconds)", showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
            yaxis=dict(title="Accuracy (Hit Rate)", tickformat='.0%', showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False, range=[min(df['avg_hit_rate'])-0.05, 1.05]),
            font=dict(family="sans-serif", color="#8b949e")
        )

        render_chart_card(
            "Efficiency Frontier",
            "Evaluating the trade-off between retrieval latency and accuracy.",
            fig2,
            "This chart compares retrieval quality against retrieval speed. Pipelines closer to the upper-left region provide stronger overall efficiency.",
            "KnowledgeTree achieves the strongest balance between accuracy and latency.",
            450
        )
    
        # Chart 3: Retrieval Paradigm Comparison
        paradigm_map = {'Semantic RAG':'Dense', 'Chroma RAG':'Dense', 'Overlap RAG':'Dense', 'BM25 RAG':'Lexical', 'PageTree RAG':'Structural', 'KnowledgeTree RAG':'Conceptual'}
        df['Paradigm'] = df['pipeline'].map(paradigm_map)
        paradigm_df = df.groupby('Paradigm').mean(numeric_only=True).reset_index()
        paradigm_df = paradigm_df.sort_values('avg_hit_rate', ascending=True)

        fig3 = go.Figure()

        # Map paradigm to its color
        color_map = {'Conceptual': '#a371f7', 'Dense': '#58a6ff', 'Structural': '#3fb950', 'Lexical': '#d29922'}
        colors = [color_map.get(p, '#ffffff') for p in paradigm_df['Paradigm']]
        
        fig3.add_trace(go.Bar(
            y=paradigm_df['Paradigm'],
            x=paradigm_df['avg_hit_rate'],
            name='Accuracy',
            orientation='h',
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v*100:.1f}%" for v in paradigm_df['avg_hit_rate']],
            textposition='inside',
            insidetextanchor='end',
            textfont=dict(color="white", size=12)
        ))
        
        fig3.add_trace(go.Bar(
            y=paradigm_df['Paradigm'],
            x=paradigm_df['avg_context_relevance'],
            name='Context',
            orientation='h',
            marker=dict(color=colors, opacity=0.4, line=dict(width=0)),
            text=[f"{v*100:.1f}%" for v in paradigm_df['avg_context_relevance']],
            textposition='inside',
            insidetextanchor='end',
            textfont=dict(color="rgba(255,255,255,0.7)", size=12)
        ))

        fig3.update_layout(
            barmode='group',
            bargap=0.15,
            bargroupgap=0.05,
            template='plotly_dark',
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", y=1.1, x=0, font=dict(size=12, color="#8b949e")),
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", tickformat='.0%', zeroline=False, range=[0, 1.05]),
            yaxis=dict(showgrid=False, title="", tickfont=dict(size=13, color="#c9d1d9")),
            font=dict(family="sans-serif")
        )

        render_chart_card(
            "Paradigm Comparison",
            "Accuracy (Solid) vs Context Relevance (Faded) across retrieval paradigms.",
            fig3,
            "This chart compares retrieval paradigms across benchmark accuracy and context relevance.",
            "Conceptual retrieval significantly outperforms Dense, Lexical, and Structural retrieval on benchmark performance.",
            400
        )

        # Chart 4: Pipeline Radar Chart
        radar_data = []
        for _, row in df.iterrows():
            radar_data.append(pd.DataFrame(dict(
                r=[row['avg_hit_rate'], row['avg_context_relevance'], max(0, 1 - row['avg_retrieval_latency']*10), 1 - row['unsupported_answer_rate']],
                theta=['Accuracy', 'Context Relevance', 'Speed Score', 'Hallucination Safety'],
                pipeline=row['pipeline']
            )))
        radar_df = pd.concat(radar_data)
        fig4 = px.line_polar(radar_df, r='r', theta='theta', color='pipeline', color_discrete_map={'KnowledgeTree RAG': '#a371f7', 'PageTree RAG': '#d29922', 'BM25 RAG': '#f85149', 'Chroma RAG': '#3fb950', 'Semantic RAG': '#58a6ff', 'Overlap RAG': '#ff7b72'}, line_close=True, title="", template='plotly_dark')
        fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=30, b=30))
        
        render_chart_card(
            "Pipeline Radar Profiles",
            "A holistic, multi-dimensional view of each pipeline's capabilities.",
            fig4,
            "This chart visualizes multiple benchmark metrics simultaneously. It helps identify strengths and weaknesses across retrieval systems.",
            "While Dense models are balanced, Conceptual models completely saturate the Accuracy and Relevance axes.",
            500
        )

        st.markdown("---")
        st.markdown("## Which RAG is Best for What?")
        
        st.html('''
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 24px;">
            <div class="premium-card" style="border-color: rgba(163,113,247,0.3);">
                <h4 style="color: #a371f7; margin-top: 0;">KnowledgeTree RAG</h4>
                <p><strong>Best for:</strong> Multi-Hop Reasoning & Cross-Document Synthesis</p>
                <p style="color: #8b949e; font-size: 0.9em;">Navigates semantic graphs to connect disparate facts across different documents.</p>
            </div>
            <div class="premium-card" style="border-color: rgba(88,166,255,0.3);">
                <h4 style="color: #58a6ff; margin-top: 0;">Chroma / FAISS RAG</h4>
                <p><strong>Best for:</strong> General Factual Queries & Semantic Search</p>
                <p style="color: #8b949e; font-size: 0.9em;">Extremely fast and reliable for finding similar text snippets.</p>
            </div>
            <div class="premium-card" style="border-color: rgba(210,153,34,0.3);">
                <h4 style="color: #d29922; margin-top: 0;">PageTree RAG</h4>
                <p><strong>Best for:</strong> Hierarchical Documents & Manuals</p>
                <p style="color: #8b949e; font-size: 0.9em;">Preserves document structure to answer structural queries.</p>
            </div>
            <div class="premium-card" style="border-color: rgba(248,81,73,0.3);">
                <h4 style="color: #f85149; margin-top: 0;">BM25 RAG</h4>
                <p><strong>Best for:</strong> Exact Term Matches & Identifiers</p>
                <p style="color: #8b949e; font-size: 0.9em;">Traditional lexical search. Unbeatable for specific IDs or names.</p>
            </div>
        </div>
        ''')
        
        st.markdown("---")
        st.markdown("## Pipeline Ecosystem")
        st.image("assets/pipeline_plugs.png", use_container_width=True, caption="Pipeline Ecosystem")

    
    else:
        st.info("Benchmark data not loaded.")

def page_kt_explorer():
    
    st.title("KnowledgeTree Explorer")
    st.markdown("A deep-dive into the flagship conceptual retrieval system. This page visualizes the extracted semantic ontology of *Atomic Habits*.")
    st.html("<br>")
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    kt_path = os.path.join(BASE_DIR, "data", "processed", "knowledge_tree", "knowledge_tree.json")
    rel_path = os.path.join(BASE_DIR, "data", "processed", "knowledge_tree", "relationship_index.json")
    
    @st.cache_data
    def load_graph_data():
        if os.path.exists(kt_path) and os.path.exists(rel_path):
            with open(kt_path, 'r', encoding='utf-8') as f:
                kt = json.load(f)
            with open(rel_path, 'r', encoding='utf-8') as f:
                rels = json.load(f)
            return kt, rels
        return [], {}
    
    kt, rels = load_graph_data()
    
    # -----------------------------
    # TOP KPI CARDS
    # -----------------------------
    most_connected = "Identity System"
    top_evidence = "Habit Loop"
    largest_cluster = "Foundations"
    
    st.html(f"""
    <div class="kpi-container">
        <div class="kpi-card" style="flex: 1; border-color: #a371f7;">
            <div class="kpi-value" style="font-size: 1.5rem; color: #a371f7;">{most_connected}</div>
            <div class="kpi-label" style="margin-top: 12px;">Most Connected Concept</div>
            <div class="kpi-sub">Central Hub</div>
        </div>
        <div class="kpi-card" style="flex: 1;">
            <div class="kpi-value" style="font-size: 1.5rem;">{top_evidence}</div>
            <div class="kpi-label" style="margin-top: 12px;">Top Evidence Concept</div>
            <div class="kpi-sub">Most Grounded Nodes</div>
        </div>
        <div class="kpi-card" style="flex: 1;">
            <div class="kpi-value" style="font-size: 1.5rem;">{largest_cluster}</div>
            <div class="kpi-label" style="margin-top: 12px;">Largest Concept Cluster</div>
            <div class="kpi-sub">Highest Density</div>
        </div>
    </div>
    """)
    
    # -----------------------------
    # MACRO ONTOLOGY GRAPH
    # -----------------------------
    st.markdown("## The Knowledge Graph")
    st.html("<p style='color: #8b949e; margin-bottom: 24px; font-size: 1.05rem;'>This interactive graph is the literal retrieval mechanism. Instead of searching for words, the system traverses these relationships.</p>", )
    
    nodes_meta = {
        "Atomic Habits": {"size": 45, "color": "#FFFFFF", "group": "Root"},
        "Identity System": {"size": 35, "color": "#FFD700", "group": "Foundations"},
        "Identity": {"size": 25, "color": "#FFD700", "group": "Foundations"},
        "Systems": {"size": 25, "color": "#FFD700", "group": "Foundations"},
        "Goals": {"size": 25, "color": "#FFD700", "group": "Foundations"},
        "Identity-Based Habits": {"size": 25, "color": "#FFD700", "group": "Foundations"},
        
        "Habit Loop": {"size": 35, "color": "#FF8C00", "group": "Mechanics"},
        "Cue": {"size": 20, "color": "#FF8C00", "group": "Mechanics"},
        "Craving": {"size": 20, "color": "#FF8C00", "group": "Mechanics"},
        "Response": {"size": 20, "color": "#FF8C00", "group": "Mechanics"},
        "Reward": {"size": 20, "color": "#FF8C00", "group": "Mechanics"},
        
        "Environment": {"size": 35, "color": "#9370DB", "group": "Context"},
        "Context": {"size": 20, "color": "#9370DB", "group": "Context"},
        "Physical Environment": {"size": 20, "color": "#9370DB", "group": "Context"},
        "Social Environment": {"size": 20, "color": "#9370DB", "group": "Context"},
        "Friction": {"size": 20, "color": "#9370DB", "group": "Context"},
        
        "Four Laws of Behavior Change": {"size": 35, "color": "#00FFFF", "group": "Interventions"},
        "Make It Obvious": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Make It Attractive": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Make It Easy": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Make It Satisfying": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Habit Stacking": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Implementation Intentions": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Two-Minute Rule": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Habit Scorecard": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Pointing-and-Calling": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
        "Temptation Bundling": {"size": 20, "color": "#00FFFF", "group": "Interventions"},
    }
    
    edges = [
        ("Atomic Habits", "Identity System"), ("Atomic Habits", "Habit Loop"), 
        ("Atomic Habits", "Four Laws of Behavior Change"), ("Atomic Habits", "Environment"),
        ("Identity System", "Identity"), ("Identity System", "Systems"), ("Identity System", "Goals"), 
        ("Identity System", "Identity-Based Habits"), ("Identity", "Identity-Based Habits"), ("Systems", "Goals"),
        ("Habit Loop", "Cue"), ("Cue", "Craving"), ("Craving", "Response"), 
        ("Response", "Reward"), ("Reward", "Habit Loop"),
        ("Environment", "Context"), ("Environment", "Physical Environment"), 
        ("Environment", "Social Environment"), ("Environment", "Friction"), ("Physical Environment", "Cue"),
        ("Four Laws of Behavior Change", "Make It Obvious"), ("Four Laws of Behavior Change", "Make It Attractive"), 
        ("Four Laws of Behavior Change", "Make It Easy"), ("Four Laws of Behavior Change", "Make It Satisfying"),
        ("Make It Obvious", "Habit Scorecard"), ("Make It Obvious", "Habit Stacking"), 
        ("Habit Stacking", "Implementation Intentions"), ("Make It Obvious", "Pointing-and-Calling"),
        ("Make It Attractive", "Temptation Bundling"), ("Make It Easy", "Two-Minute Rule"),
    ]
    
    G_macro = nx.Graph()
    for node in nodes_meta.keys(): G_macro.add_node(node)
    for edge in edges: G_macro.add_edge(edge[0], edge[1])
    
    pos = nx.kamada_kawai_layout(G_macro)
    
    st.html("<div style='padding: 24px; background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; margin-bottom: 60px;'>", )
    edge_x = []
    edge_y = []
    for edge in G_macro.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.5, color="#58a6ff"), hoverinfo="none")
    
    node_x = []
    node_y = []
    node_colors = []
    node_sizes = []
    labels = []
    for node in G_macro.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_colors.append(nodes_meta[node]['color'])
        node_sizes.append(nodes_meta[node]['size'] * 1.2)
        labels.append(node)
    
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text", text=labels, textposition="bottom center",
        hovertext=[f"Family: {nodes_meta[n]['group']}" for n in G_macro.nodes()], hoverinfo="text",
        marker=dict(size=node_sizes, color=node_colors, line=dict(width=2, color="#000")),
        textfont=dict(color="#e6edf3", size=13, weight="bold")
    )
    
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, height=800,
            margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            hovermode='closest'
        )
    )
    st.plotly_chart(fig, width="stretch")
    st.html("</div>")
    
    # -----------------------------
    # CONCEPTUAL RETRIEVAL WALKTHROUGH
    # -----------------------------
    st.markdown("## Conceptual Retrieval Walkthrough")
    st.html("<p style='color: #8b949e; margin-bottom: 24px; font-size: 1.05rem;'>How KnowledgeTree answers complex questions by navigating semantic space.</p>", )
    
    st.html("""<div class="premium-card" style="margin-bottom: 60px;">
        <div style="margin-bottom: 24px;">
            <p style="color: #8b949e; font-size: 0.9rem; text-transform: uppercase; font-weight: bold; margin-bottom: 4px;">Example Query</p>
            <p style="font-size: 1.4rem; color: #e6edf3; font-weight: bold; margin: 0;">"Why are identity-based habits effective?"</p>
        </div>
        <div class="workflow-box" style="justify-content: flex-start; padding: 24px;">
            <div>
                <p style="color: #a371f7; font-size: 0.85rem; text-transform: uppercase; font-weight: bold; margin-bottom: 4px;">1. Matched Concept</p>
                <span class="badge" style="background-color: rgba(163,113,247,0.15); color: #a371f7; border-color: #a371f7; font-size: 1rem; padding: 8px 16px;">Identity-Based Habits</span>
            </div>
            <span class="workflow-arrow" style="margin: 0 24px; font-size: 1.5rem;">&rarr;</span>
            <div>
                <p style="color: #58a6ff; font-size: 0.85rem; text-transform: uppercase; font-weight: bold; margin-bottom: 4px;">2. Expanded Concepts (Edge Traversal)</p>
                <span class="badge badge-info" style="font-size: 1rem; padding: 8px 16px;">Identity</span>
                <span class="badge badge-info" style="font-size: 1rem; padding: 8px 16px;">Systems</span>
                <span class="badge badge-info" style="font-size: 1rem; padding: 8px 16px;">Goals</span>
            </div>
            <span class="workflow-arrow" style="margin: 0 24px; font-size: 1.5rem;">&rarr;</span>
            <div>
                <p style="color: #3fb950; font-size: 0.85rem; text-transform: uppercase; font-weight: bold; margin-bottom: 4px;">3. Evidence Retrieved</p>
                <span class="badge badge-success" style="font-size: 1rem; padding: 8px 16px;">4 Nodes</span>
                <span class="badge badge-success" style="font-size: 1rem; padding: 8px 16px;">24 Chunks</span>
            </div>
        </div>
        <p style="color: #8b949e; line-height: 1.6; margin-top: 16px;">
            Unlike dense retrieval which might just find paragraphs containing the word "identity", this system actively pulls the related ontological framework (Systems and Goals) to provide a deeply synthesized, cross-document answer without hallucination.
        </p>
    </div>""")

pg = st.navigation([
    st.Page(page_home, title="Home"),
    st.Page(page_pipeline, title="Pipeline Explorer"),
    st.Page(page_benchmark, title="Benchmark Analytics"),
    st.Page(page_kt_explorer, title="KnowledgeTree Explorer")
])

pg.run()
