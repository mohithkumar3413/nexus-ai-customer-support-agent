# Nexus AI - Customer Support Agent

## Overview
Nexus AI is an AI-powered customer support assistant that uses intelligent agent-based architecture to answer user queries, evaluate responses, and generate structured outputs like reports and CSV exports.

## Features
- AI Chat-based customer support system
- Intelligent agent processing (agent.py)
- Database storage for conversations (database.py)
- Confidence scoring system
- BLEU evaluation for response quality
- Export chat history as CSV report
- Simple web interface (app.py)

## Tech Stack
- Python
- Flask / Streamlit (if used)
- SQLite (support.db)
- AI/LLM based agent system

## Project Structure
- app.py → Main application
- agent.py → AI logic
- database.py → Database handling
- support.db → Local database (not required for GitHub)
- requirements.txt → Dependencies

## How to Run
```bash
pip install -r requirements.txt
python app.py