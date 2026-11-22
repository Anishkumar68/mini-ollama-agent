import json
from pathlib import Path
from ollama import chat

MODEL =input("Enter Model Name") or "llama3.2:latest"

BASE = Path(__file__).parent.resolve()
WORKSPACE = (BASE / "workspace").resolve()
MEMORY = BASE / "memory.json"

WORKSPACE.mkdir(exist_ok=True)

SYSTEM = """
you are a local linux Humanoid agent cum co-partner
you can:
1. read,write and list files. 
2. Remember conversation through memory file.

Use tools when file operations require or user asks. only work inside the workspace directory. Never claim a file was changed unless a toll confirm it. Ask before overwriting important existing content.
"""

# memory
def load_memory():
    if MEMORY.exists():
        return json.loads(MEMORY.read_text())
    return[]

def save_memory(messages):
    MEMORY.write_text(
        json.dumps(messages, indent = 2, ensure_ascii=False)
    )

# save file 
def safe_path(filename):
    path = (WORKSPACE / filename).resolve()
    if not path.is_relative_to(WORKSPACE):
        raise ValueError("Access outside workspace denied")

    return path

def list_files():
    return "\n".join(str(p.relative_to(WORKSPACE))for p in WORKSPACE.rglob("*")if p.is_file()) or "No files Found"

def read_files(filename:str):
    path = safe_path(filename)

    if not path.is_file():
        return "File not found"

    if path.suffix.lower() not in(".md",".txt",".json"):
        return "Only md, txt and json files are allowed"

    return path.read_text(encoding="utf-8")

def write_file(filename:str,content:str):
    path = safe_path(filename)
    if path.suffix.lower() not in(".md",".txt",".json"):
        return "File extension not allowed"

    if path.exists():
        return "File already exists. Ask user before overwriting."

    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content, encoding="utf-8")

    return f"Created successfully : {filename}"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List workspace files",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name":"read_files",
            "description" : "Read an existing workspace file",
            "parameters":{
                "type":"object",
                "properties":{
                    "filename" :{"type":"string"}
                },
                "required":["filename"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"write_files",
            "description":"Create a new workspace file",
            "paramerters" : {
                "filename":{"type":"string"},
                "content":{"type":"string"},

            },
            "required":["filename","content"]
        }
    }

]

FUNCTIONS = {
    "list_files":list_files,
    "read_files":read_files,
    "write_files":write_file,

}

# loop for agent

def run_agent(messages):
    for _ in range(5):
        response = chat(
            model = MODEL,
            messages = messages,
            tools = TOOLS,
        )

        msg = response.message

        messages.append(msg.model_dump(exclude_none= True))

        if not msg.tool_calls:
            return msg.content

        for call in msg.tool_calls:
            name=call.function.name
            args = call.function.arguments

            if name not in FUNCTIONS:
                result = "Unknown tool"
            else:
                try:
                    result=FUNCTIONS[name](**args)
                except Exception as e:
                    result = f"Error :{e}"

            messages.append({
                "role":"tool",
                 "tool_name":name,
                 "content":str(result)
            })

    return "Maximum tool calls reached."    


# main chat
def main():
    messages =load_memory()

    if not messages:
        messages = [
            {"role":"system","content":SYSTEM}
        ]

    print("\nMini Ollama Agent")
    print("Type exit to quit\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("exit", "quit"):
            save_memory(messages)
            print("Memory saved")
            break

        if not user_input:
            continue

        messages.append({
            "role":"user",
            "content":user_input
        })

        try:
            answer = run_agent(messages)
            print("\nAgent:", answer,"\n")
        except Exception as e:
            print("Agent error:", e)

        save_memory(messages)

if __name__ == "__main__":
    main()