# RAG System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACE                                  │
│                         (frontend/script.js)                                 │
│                                                                               │
│  ┌──────────────┐         ┌─────────────────┐        ┌──────────────────┐  │
│  │  Chat Input  │────────▶│  Send Message   │───────▶│  Display Results │  │
│  └──────────────┘         └─────────────────┘        └──────────────────┘  │
└───────────────────────────────────┬──────────────────────────▲───────────────┘
                                    │                          │
                                    │ POST /api/query         │ JSON Response
                                    │ {query, session_id}     │ {answer, sources}
                                    ▼                          │
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FASTAPI SERVER                                     │
│                            (app.py)                                          │
│                                                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  /api/query endpoint                                                  │  │
│  │  • Receives user query                                                │  │
│  │  • Creates/retrieves session                                          │  │
│  │  • Calls RAG System                                                   │  │
│  └───────────────────────┬───────────────────────────────────────────────┘  │
└────────────────────────────────────┬──────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          RAG SYSTEM ORCHESTRATOR                             │
│                           (rag_system.py)                                    │
│                                                                               │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │  query(query, session_id)                                       │        │
│  │  1. Get conversation history from SessionManager               │        │
│  │  2. Pass to AIGenerator with tool definitions                  │        │
│  │  3. Collect sources from ToolManager                            │        │
│  │  4. Update conversation history                                 │        │
│  └──────────┬────────────────────────────────┬─────────────────────┘        │
│             │                                │                               │
│             │                                │                               │
│    ┌────────▼─────────┐          ┌──────────▼──────────┐                   │
│    │ SessionManager   │          │   ToolManager       │                   │
│    │ • Get history    │          │ • Tool definitions  │                   │
│    │ • Add exchange   │          │ • Execute tools     │                   │
│    └──────────────────┘          └─────────────────────┘                   │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AI GENERATOR                                        │
│                        (ai_generator.py)                                     │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │  generate_response(query, history, tools, tool_manager)           │     │
│  │                                                                    │     │
│  │  Step 1: Build system prompt with conversation history            │     │
│  │  Step 2: Call Claude API with tools                               │     │
│  │  ┌──────────────────────────────────────────────────────────┐    │     │
│  │  │  Anthropic API: claude-sonnet-4-20250514                 │    │     │
│  │  │  • System prompt + query                                 │    │     │
│  │  │  • Tool definitions available                            │    │     │
│  │  │  • Returns: text OR tool_use request                     │    │     │
│  │  └──────────────┬───────────────────────────────────────────┘    │     │
│  │                 │                                                 │     │
│  │                 ├─────────No tool needed─────▶ Return answer     │     │
│  │                 │                                                 │     │
│  │                 └─────────Tool use requested                      │     │
│  │                           │                                       │     │
│  │  Step 3: Execute tool(s)  ▼                                       │     │
│  │         via ToolManager                                           │     │
│  │  Step 4: Send tool results back to Claude                         │     │
│  │  Step 5: Get final synthesized answer                             │     │
│  └────────────────────────────────────────────────────────────────────┘     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │
                         Tool: search_course_content
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        COURSE SEARCH TOOL                                    │
│                       (search_tools.py)                                      │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │  execute(query, course_name, lesson_number)                        │     │
│  │  • Calls VectorStore.search()                                      │     │
│  │  • Formats results with course/lesson context                      │     │
│  │  • Stores sources for UI display                                   │     │
│  └──────────────────────────┬─────────────────────────────────────────┘     │
└─────────────────────────────┼──────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          VECTOR STORE                                        │
│                        (vector_store.py)                                     │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │  search(query, course_name, lesson_number)                         │     │
│  │                                                                     │     │
│  │  Step 1: Resolve course name (if provided)                         │     │
│  │  ┌──────────────────────────────────────────────────────────┐     │     │
│  │  │  Vector Search in 'course_catalog' collection            │     │     │
│  │  │  • Semantic match: "MCP" → "Introduction to MCP"         │     │     │
│  │  │  • Returns exact course title                            │     │     │
│  │  └──────────────────────────────────────────────────────────┘     │     │
│  │                                                                     │     │
│  │  Step 2: Build metadata filter                                     │     │
│  │  • course_title: exact match                                       │     │
│  │  • lesson_number: exact match (if provided)                        │     │
│  │                                                                     │     │
│  │  Step 3: Vector search in 'course_content' collection              │     │
│  │  ┌──────────────────────────────────────────────────────────┐     │     │
│  │  │  ChromaDB Query                                           │     │     │
│  │  │  • Query embedding: all-MiniLM-L6-v2                     │     │     │
│  │  │  • Cosine similarity search                               │     │     │
│  │  │  • Apply filters                                          │     │     │
│  │  │  • Return top 5 chunks with metadata                      │     │     │
│  │  └──────────────────────────────────────────────────────────┘     │     │
│  │                                                                     │     │
│  │  Returns: SearchResults(documents, metadata, distances)            │     │
│  └────────────────────────────────────────────────────────────────────┘     │
│                                                                               │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │                    CHROMADB STORAGE                             │        │
│  │                                                                 │        │
│  │  ┌──────────────────────┐      ┌────────────────────────────┐ │        │
│  │  │  course_catalog      │      │  course_content            │ │        │
│  │  │  ─────────────────   │      │  ────────────────────────  │ │        │
│  │  │  • Course titles     │      │  • Text chunks (~800 char) │ │        │
│  │  │  • Instructors       │      │  • course_title (metadata) │ │        │
│  │  │  • Course links      │      │  • lesson_number (metadata)│ │        │
│  │  │  • Lessons metadata  │      │  • chunk_index (metadata)  │ │        │
│  │  └──────────────────────┘      └────────────────────────────┘ │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                              ▲
                              │
                    Initial document loading
                              │
┌─────────────────────────────────────────────────────────────────────────────┐
│                      DOCUMENT PROCESSOR                                      │
│                    (document_processor.py)                                   │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │  process_course_document(file_path)                                │     │
│  │                                                                     │     │
│  │  1. Read file (txt/pdf/docx)                                       │     │
│  │  2. Extract metadata:                                              │     │
│  │     • Course Title: [title]                                        │     │
│  │     • Course Link: [url]                                           │     │
│  │     • Course Instructor: [name]                                    │     │
│  │  3. Parse lessons:                                                 │     │
│  │     • Lesson N: [title]                                            │     │
│  │     • Lesson Link: [url]                                           │     │
│  │     • Lesson content...                                            │     │
│  │  4. Chunk text:                                                    │     │
│  │     • Sentence-based chunking                                      │     │
│  │     • 800 char chunks with 100 char overlap                        │     │
│  │     • Add context: "Course X Lesson Y content: ..."               │     │
│  │  5. Return: Course object + List[CourseChunk]                      │     │
│  └────────────────────────────────────────────────────────────────────┘     │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │                    INPUT: docs/*.txt                               │     │
│  │  Course Title: Introduction to MCP                                 │     │
│  │  Course Link: https://example.com/mcp                              │     │
│  │  Course Instructor: John Doe                                       │     │
│  │                                                                     │     │
│  │  Lesson 0: Introduction                                            │     │
│  │  Lesson Link: https://example.com/lesson0                          │     │
│  │  This lesson covers the basics of MCP...                           │     │
│  └────────────────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════
                              DATA FLOW SUMMARY
═══════════════════════════════════════════════════════════════════════════════

1. USER QUERY ──▶ Frontend (script.js)
                  │
2. HTTP POST ─────▶ FastAPI (/api/query)
                  │
3. ORCHESTRATE ───▶ RAGSystem.query()
                  │
4. AI REQUEST ────▶ AIGenerator.generate_response()
                  │
5. CLAUDE API ────▶ Anthropic (decides: answer directly OR use tool)
                  │
                  ├─ Direct answer ──▶ Skip to step 10
                  │
6. TOOL CALL ─────▶ ToolManager.execute_tool()
                  │
7. SEARCH ────────▶ CourseSearchTool.execute()
                  │
8. VECTOR SEARCH ─▶ VectorStore.search()
                  │
                  ├─ Resolve course name (semantic search in catalog)
                  └─ Search content (vector search in chunks)
                  │
9. TOOL RESULTS ──▶ Back to Claude API (synthesize answer)
                  │
10. RESPONSE ─────▶ RAGSystem (collect answer + sources)
                  │
11. JSON RESPONSE ▶ FastAPI endpoint
                  │
12. DISPLAY ──────▶ Frontend (show answer + sources)


═══════════════════════════════════════════════════════════════════════════════
                              KEY COMPONENTS
═══════════════════════════════════════════════════════════════════════════════

• SessionManager: Maintains conversation history (last 2 exchanges)
• ToolManager: Registers tools and executes them when Claude requests
• CourseSearchTool: Implements search logic with course/lesson filtering
• VectorStore: Manages ChromaDB with semantic search and metadata filtering
• DocumentProcessor: Parses course documents and creates searchable chunks
• AIGenerator: Interfaces with Claude API using tool calling pattern

═══════════════════════════════════════════════════════════════════════════════
```