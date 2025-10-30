# Memory Chat System

AI chatbot with persistent memory using OpenAI API and Weaviate vector database.

## Setup

1. Start Weaviate:
   ```bash
   docker-compose up -d
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY='sk-your-key-here'
   ```

4. Run:
   ```bash
   python3 chat_openai.py
   ```

## Features

- Semantic memory search
- Episodic conversation history
- Automatic rate limiting
- Persistent storage across sessions
