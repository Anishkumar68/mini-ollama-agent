
  🌟 What was improved?
  
  1. 💭 Real-Time Thinking & Debugging Display:
      • Live Progress: Animated status indicator (⠋ Thinking..., ⠋ Step 2: Processing tool results...).
      • Dedicated Reasoning Panel: Extracts and renders reasoning tags (<think>...</think>) into a styled 💭 Thinking / Reasoning box.
      • Visual Tool Execution: Tool calls are presented as structured cards (⚙ Calling Tool: read_file(...)) with completion status badges (✔ Tool Completed, ✖ Tool
      Failed).
      • Markdown Rendering: Code blocks have syntax highlighting, clean margins, and formatted lists.
  2. 🧠 Memory Management (Optimized for 2B - 4B Models):
      • Sliding-Window Context: Prevents context overflow and hallucinations on small models by keeping active turns lean (default: 8 turns).
      • Auto-Compaction & Summarization: Automatically condenses older turns into a rolling context summary so the agent retains historical context without filling the
      model's token limit.
      • Persistent Knowledge Base (memory.json): Store user preferences and project facts across sessions via /remember <key>: <note> or the agent's built-in
      remember_fact tool.
  3. 💬 Chat & Session Management:
      • Session Checkpoints: Save and load different conversations using /save <name> and /load <name> (stored in sessions/).
      • Context Commands: /clear to start fresh (keeps long-term facts), /compact to force memory compaction, and /history to view the turn log.
      • Dynamic Switching: Switch models on the fly with /model [name] or adjust active directories with /workspace [path].
  4. 🛠 Robust Developer Tools:
      • list_files(directory): Lists workspace files with file sizes (filters noisy directories like .venv, .git, __pycache__).
      • read_file(filename, start_line, max_lines): Line-numbered reads with paging guards (protects small models from huge files).
      • write_file(filename, content, overwrite): Creates or updates files safely.
      • edit_file(filename, search_text, replace_text): Surgical find-and-replace (avoids hallucinated rewrites).
      • run_command(command): Non-interactive shell command runner with a 15-second timeout and safety guards.
      • remember_fact / recall_facts: Direct memory access for the agent.

  ──────
  📁 Project Structure

  • agent.py: Main CLI application with prompt handling, tool execution, and auto-venv detection.
  • ui.py: Terminal styling, banners, spinners, thought panels, and Markdown rendering.
  • memory_manager.py: Sliding-window context, rolling summarizer, and session storage.
  • tools.py: Schema-compliant tools with input normalization and error handling.
  • README.md: Documentation and command reference.
  ──────
  🚀 How to Run
  
  You can launch it directly from the terminal (it automatically locates the virtual environment):
  
    cd /home/devak/Desktop/Every_day_challange/mini_ollama_agent
    ./agent.py
  
  Or explicitly with python:
  
    python agent.py
  
  Available Slash Commands
  
  • /help — View commands and tools list
  • /clear — Clear current chat turns
  • /compact — Compress conversation into a summary
  • /history — View conversation turns table
  • /memory — Inspect saved persistent notes
  • /remember <key>: <note> — Save a fact (e.g. /remember project: python cli agent)
  • /save [name] & /load [name] — Save or load chat sessions
  • /sessions — List all saved chat sessions
  • /model [name] — View or switch the active Ollama model
  • /workspace [path] — View or change current workspace directory
  • /debug — Toggle verbose tool and token output
  • exit or quit — Save and quit
