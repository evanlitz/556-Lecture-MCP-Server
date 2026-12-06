# Evan Litzer -- CSCI P 556 Assignment 3 Question 2


# CS P556 HW3 Q2: An LLM study bot for the course lectures

A study assistant for the CS P556 machine learning course, built on the course's own lecture slides. All three parts of the assignment use the same domain, so they can be compared directly:

- **RAG (Part 1):** retrieves the 3 most relevant slides for a question and has Qwen2.5-3B-Instruct answer from them, with lecture and page as sources.
- **LoRA fine-tuning (Part 2):** fine-tunes the same model on 297 Q&A pairs written from 11 of the lectures. Lectures 3, 7, 11 and 15 are held out for testing.
- **MCP server (Part 3):** exposes the slide search to any MCP client, plus a lecture list and an arXiv search tool. Tested with Claude Desktop.
- **Evaluation:** base vs RAG vs LoRA vs LoRA+RAG on 24 held-out questions.

**Main result:** RAG raised accuracy from 29% to 87.5%. LoRA changed how the model answers (short answers that cite a lecture) but not what it knows (33%), and its citations were made up. Combined with RAG, it cited the correct lecture every time retrieval worked.

| File | What it does |
|---|---|
| `00_setup_and_prep.ipynb` | Extracts the slide text into chunks, embeds them, and tests retrieval and the model |
| `01_rag.ipynb` | Part 1: RAG vs the base model |
| `02_finetune_lora.ipynb` | Part 2: LoRA training and base vs LoRA |
| `03_mcp.ipynb`, `mcp_server/` | Part 3: MCP server, test client, Claude Desktop screenshot |
| `04_evaluation.ipynb` | All four conditions on 24 held-out questions |
| `data/qa_pairs.jsonl` | LoRA training data |
| `data/eval_questions.json` | Evaluation questions with answer keywords |

## Setup

Tested on Windows 11 with an RTX 5070 Ti (16 GB), Python 3.12. Any NVIDIA GPU with about 12 GB of VRAM should work for the 3B model.

### 1. Clone and create the environment

```powershell
git clone https://github.com/<your-username>/556-Lecture-MCP-Server.git
cd 556-Lecture-MCP-Server

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 2. Install PyTorch first, then everything else

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name p556-hw3q2
```

PyTorch has to come from the CUDA 12.8 index, because RTX 50-series GPUs (Blackwell) don't work with older CUDA builds. If `torch.__version__` ends in `+cpu`, another package installed the CPU build. Uninstall torch and run the first command again.

### 3. Add the lecture slides

The slides are the instructor's material, so they are not in this repo. Put the lecture PDFs in `data/lectures/`. Any file name starting with `lecN_` works (for example `lec7_Logistic_Regression.pdf`).

### 4. Run the notebooks in order

Use the `p556-hw3q2` kernel, and shut down each notebook's kernel before starting the next, so two models don't share the GPU.

1. `00_setup_and_prep.ipynb` creates `data/processed/chunks.json` and `embeddings.npy`. The first run downloads the models (about 6 GB).
2. `01_rag.ipynb`
3. `02_finetune_lora.ipynb` trains the adapter into `checkpoints/lora_r8_3b` (about 5-10 minutes).
4. `04_evaluation.ipynb` needs the adapter from step 3.

### 5. MCP server

Test it from the project root:

```powershell
python mcp_server/test_client.py
```

It should list 3 tools and print a lecture list, a Lecture 15 slide and arXiv results. The first start takes 10-20 seconds while PyTorch loads.

To use it in **Claude Desktop**, add this to `%APPDATA%\Claude\claude_desktop_config.json` (inside the outer `{ }`, with full paths to this project), then fully quit Claude Desktop from the system tray and reopen it:

```json
"mcpServers": {
  "p556-lectures": {
    "command": "<project>\\.venv\\Scripts\\python.exe",
    "args": ["<project>\\mcp_server\\server.py"]
  }
}
```

Check that it connected: **+** below the chat box → **Connectors** should list `p556-lectures` with 3 tools. Then try: *"Using my p556-lectures tools: what does lecture 15 say about GRPO? Then find the original paper on arXiv."*

Gemini CLI was the suggested client, but its free "Sign in with Google" tier stopped working on June 18, 2026.


## Resources

- CSCI-P 556 lecture slides (Zoran Tiganj), especially lecture 15 (RAG, LoRA, instruction tuning, MCP)
- Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*
- Hugging Face Transformers, PEFT, TRL and sentence-transformers documentation
- Model Context Protocol Python SDK (v2) documentation; arXiv API
- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021 (arXiv 2106.09685)
- Claude Desktop: MCP client for testing the server
