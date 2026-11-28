# Mini Ollama Agent

A sleek, lightweight local developer agent tailored specifically for **2B - 4B local models** (such as `llama3.2:3b`, `qwen2.5:3b`, `deepseek-r1:1.5b`, `phi-3.5`). Built with a terminal UI inspired by **Antigravity CLI**, **Codex**, and **Claude Code**.

---

## ⚡ Key Improvements

### 1. 💭 Real-Time Thinking & Debugging Display
- **Live Status Spinner**: Clear visual indicators (`⠋ Thinking...`, `⠋ Step 2: Processing tool results...`).
- **Reasoning / Thought Panel**: Automatically extracts reasoning from `<think>...</think>` tags (or internal thought steps) and displays them in a distinct yellow thought panel.
- **Tool Execution Cards**: Displays tool calls with formatted parameters (`⚙ Calling Tool: read_file(...)`) and execution status badges (`✔ Tool Completed`, `✖ Tool Failed`).
- **Markdown Response Rendering**: Syntax-highlighted code blocks, formatted lists, tables, and rules.

### 2. 🧠 Smart Memory Management for 2B - 4B Models
Small models degrade rapidly when context windows get clogged with old messages and giant tool dumps. This agent introduces:
- **Sliding-Window Context**: Keeps active turns lean (default: 8 turns).
- **Auto-Compaction & Summarization**: Automatically rolls older conversation turns into a compact summary block so the agent maintains long-term context without blowing token limits.
- **Persistent Long-Term Memory (`memory.json`)**: Store key project details and preferences across sessions via `/remember <key>: <note>` or the agent's `remember_fact` tool.
- **Paging & Truncation Guards**: File reading and directory listing protect context by paging large outputs.

### 3. 💬 Chat & Session Management
- **Multi-Session Support**: Save and load conversation checkpoints with `/save <name>` and `/load <name>`.
- **Session Browser**: View all sessions with `/sessions`.
- **Context Controls**: `/clear` to start fresh (while keeping persistent notes) and `/compact` to force memory compaction.
- **Timeline & History**: Inspect message turns and token usage with `/history`.

### 4. 🛠️ Robust Developer Tools
- `list_files(directory)`: Lists workspace files with file sizes (filters out noisy `.venv`, `.git`, `__pycache__`).
- `read_file(filename, start_line, max_lines)`: Reads code and documents safely with line numbering and limits.
- `write_file(filename, content, overwrite)`: Creates or updates files with overwrite confirmation.
- `edit_file(filename, search_text, replace_text)`: Targeted find-and-replace so small models don't have to rewrite entire files.
- `run_command(command)`: Executes non-interactive shell commands (tests, builds, scripts) inside the workspace with a 15-second timeout.
- `remember_fact(key, fact)`: Agent can proactively save long-term knowledge.
- `recall_facts(query)`: Query persistent knowledge base.

---

## 🚀 Quickstart

### 1. Ensure Ollama is running
```bash
ollama run llama3.2:latest
```

### 2. Run the Agent
The script auto-detects its virtual environment:
```bash
./agent.py
```
Or explicitly with python:
```bash
.venv/bin/python agent.py
```

---

## ⌨️ Slash Commands

| Command | Description |
|---|---|
| `/help` | Show the commands overview |
| `/clear` | Clear current conversation history |
| `/compact` | Compress older turns into a rolling summary |
| `/history` | View message turns and history table |
| `/memory` | Inspect saved persistent notes |
| `/remember <key>: <fact>` | Save a persistent fact to memory |
| `/forget <key>` | Remove a fact from persistent memory |
| `/save [name]` | Save conversation session to `sessions/` |
| `/load [name]` | Load a saved conversation session |
| `/sessions` | List all saved sessions |
| `/model [name]` | View or switch active Ollama model |
| `/workspace [path]` | View or switch the active working directory |
| `/tools` | Inspect available tools and schemas |
| `/debug` | Toggle verbose tool and token debugging |
| `exit` / `quit` | Save state and exit |
