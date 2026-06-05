# Setup Guide

This document outlines the steps to configure and run the Retrieval Benchmark Framework locally.

## Prerequisites
* Python 3.9+
* Ollama installed locally (for local LLM generation)

## 1. Clone & Environment Setup
Clone the repository and create a clean Python virtual environment.

```bash
git clone https://github.com/Avaneesh-Karthikeyan/Retrieval-Intelligence-Framework.git
cd rag-benchmark
python -m venv venv
```

Activate the environment:
* **Windows (PowerShell):** `.\venv\Scripts\activate`
* **Mac/Linux:** `source venv/bin/activate`

## 2. Install Dependencies
Install all required packages for chunking, embeddings, retrieval, and the dashboard.

```bash
pip install -r requirements.txt
```

## 3. Pull the Local LLM
Ensure Ollama is running in the background, then pull the default model used for RAG generation.

```bash
ollama pull qwen2.5-coder:3b
ollama pull smallthinker:3b  # Alternative reasoning model
```
*(Note: You can update `configs/benchmark_config.yaml` to switch between models if desired)*

## 4. Launch the Dashboard
Run the interactive Streamlit dashboard to explore the benchmark results and architectural comparisons.

```bash
python -m streamlit run src/features/dashboard/app.py
```
This will automatically open the Retrieval Benchmark Framework in your default web browser at `http://localhost:8501`.
