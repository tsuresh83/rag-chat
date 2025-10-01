# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Retrieval-Augmented Generation (RAG)** chatbot system for querying course materials. It uses ChromaDB for vector storage, Anthropic's Claude API with tool calling, and FastAPI for the backend.

## Running the Application

**Quick start:**
```bash
./run.sh
```

**Manual start:**
```bash
cd backend
uv run uvicorn app:app --reload --port 8000
```

**Access:**
- Web interface: http://localhost:8000
- API docs: http://localhost:8000/docs

**Environment setup:**
Create `.env` in root with:
```
ANTHROPIC_API_KEY=your_key_here
```

## Architecture

The system follows a tool-based RAG pattern where Claude autonomously decides when to search the knowledge base.

### Core Components

**RAGSystem (backend/rag_system.py)** - Main orchestrator that coordinates all components:
- Connects DocumentProcessor, VectorStore, AIGenerator, SessionManager, and ToolManager
- `query()` method handles the complete user query flow
- `add_course_folder()` loads course documents on startup

**AIGenerator (backend/ai_generator.py)** - Claude API interface:
- Uses tool calling pattern (`tools` and `tool_choice` parameters)
- Two-step flow: (1) Initial request with tools → (2) If tool_use, execute tool → (3) Send results back for synthesis
- System prompt emphasizes brevity and instructs Claude when to search

**VectorStore (backend/vector_store.py)** - ChromaDB management with two collections:
- `course_catalog`: Stores course metadata (titles, instructors, lessons) for semantic course name resolution
- `course_content`: Stores chunked lesson content with metadata filters
- `search()` method: (1) Resolves fuzzy course names via semantic search, (2) Builds metadata filter, (3) Searches content chunks

**ToolManager & CourseSearchTool (backend/search_tools.py)** - Tool calling infrastructure:
- `CourseSearchTool` implements the search interface Claude can call
- Returns formatted results with course/lesson context
- Tracks sources for UI display via `last_sources` attribute

**DocumentProcessor (backend/document_processor.py)** - Parses structured course documents:
- Expected format: `Course Title: [title]` / `Course Link: [url]` / `Course Instructor: [name]` / `Lesson N: [title]`
- `chunk_text()`: Sentence-based chunking with configurable size/overlap
- Adds context prefix to chunks: "Course X Lesson Y content: ..."

**SessionManager (backend/session_manager.py)** - Maintains conversation history:
- Tracks last N exchanges per session (configured via `MAX_HISTORY` in config.py)
- Returns formatted history for Claude's context

**FastAPI app (backend/app.py)** - HTTP server:
- `/api/query`: Main endpoint that calls RAGSystem.query()
- `/api/courses`: Returns course statistics
- `startup_event()`: Auto-loads documents from `../docs` folder on startup

### Configuration (backend/config.py)

Key settings:
- `CHUNK_SIZE`: 800 chars (size of text chunks)
- `CHUNK_OVERLAP`: 100 chars
- `MAX_RESULTS`: 5 (top K chunks returned)
- `MAX_HISTORY`: 2 (conversation exchanges to remember)
- `ANTHROPIC_MODEL`: "claude-sonnet-4-20250514"
- `EMBEDDING_MODEL`: "all-MiniLM-L6-v2"

## Data Flow

1. User query → Frontend (`/api/query` POST)
2. FastAPI → RAGSystem.query()
3. RAGSystem → AIGenerator with tool definitions
4. AIGenerator → Claude API (decides: answer directly OR call search tool)
5. If tool requested → ToolManager.execute_tool() → CourseSearchTool.execute()
6. CourseSearchTool → VectorStore.search() (semantic course name match + content search)
7. Tool results → Back to Claude API for answer synthesis
8. Final answer + sources → Frontend display

## Adding Course Documents

Documents must be placed in the `docs/` folder with this format:

```
Course Title: [Title]
Course Link: [URL]
Course Instructor: [Name]

Lesson 0: [Lesson Title]
Lesson Link: [URL]
[Lesson content...]

Lesson 1: [Lesson Title]
Lesson Link: [URL]
[Lesson content...]
```

The system automatically loads all `.txt`, `.pdf`, and `.docx` files from `docs/` on startup.

## Key Technical Details

**Vector Search Strategy:**
- Course names are resolved semantically (e.g., "MCP" matches "Building Towards Computer Use with Anthropic")
- Search filters applied via ChromaDB's `where` parameter: `{"course_title": "...", "lesson_number": N}`
- Content chunks include context prefix for better retrieval

**Tool Calling Pattern:**
- Claude receives `search_course_content` tool definition with `query`, `course_name`, and `lesson_number` parameters
- Tool execution happens within `AIGenerator._handle_tool_execution()`
- Results formatted as `[Course Title - Lesson N]\n{content}`

**Session Management:**
- Sessions track conversation history to provide context
- History formatted as "User: ...\nAssistant: ..." for Claude's system prompt

**Chunk Processing:**
- Sentence-based splitting using regex to handle abbreviations
- Overlap ensures context continuity across chunks
- First chunk of each lesson gets "Lesson N content: " prefix

## Dependencies

Managed via `uv` (Python 3.13+):
- `chromadb==1.0.15` - Vector database
- `anthropic==0.58.2` - Claude API client
- `sentence-transformers==5.0.0` - Embedding model
- `fastapi==0.116.1` - Web framework
- `uvicorn==0.35.0` - ASGI server
- `python-dotenv==1.1.1` - Environment variables
- always use uv to run python and server code. never use pip directly