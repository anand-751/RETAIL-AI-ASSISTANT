# Retail AI Assistant (Multi-Agent System)

An autonomous retail support system powered by **Gemini 1.5 Pro** and **LangChain**. This agent uses a **ReAct (Reasoning and Acting)** framework to provide zero-hallucination product recommendations based on real-time inventory data.

## 🚀 Key Features
* **Gemini-Powered Reasoning:** High-accuracy logic to eliminate hallucinations.
* **Multi-Agent Orchestration:** Specialized agents for Routing, Shopping, and Support.
* **Pre-computed Vector Indexes:** Includes pre-built FAISS embeddings for instant semantic search.
* **Deterministic Filtering:** Hard constraints on price, size, and stock availability.

## 🛠 Architecture & Data Flow
The system follows a **Think-Act-Observe** loop:
1.  **User Input:** Natural language query (e.g., "Lace dress under $100").
2.  **Intent Parsing:** The LLM identifies specific constraints (Size, Price, Category).
3.  **Tool Execution:** The `search_products` tool queries the FAISS index and filters the Pandas DataFrame.
4.  **Observation:** Real-world inventory data is fed back to the LLM.
5.  **Final Output:** A scannable, grounded recommendation.

## 📦 Installation & Setup

### 1. Clone the repository
```bash
git clone <your-repo-link>
cd retail-ai-assistant




----------------------------------------------


2. Set up a Virtual Environment

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt



3. Environment Variables
Create a .env file in the root directory:

Plaintext

GOOGLE_API_KEY=your_gemini_api_key_here



4. Run the Assistant
python agent.py