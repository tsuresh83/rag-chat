"""Tests for RAG system end-to-end query handling"""
import pytest
from unittest.mock import Mock, MagicMock, patch
from rag_system import RAGSystem
from vector_store import SearchResults


class TestRAGSystemQuery:
    """Test RAG system query handling"""

    def test_query_with_content_question_triggers_search(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final,
        sample_search_results
    ):
        """Test that content-related questions trigger the search tool"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store.search.return_value = sample_search_results
            mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.side_effect = [
                mock_anthropic_response_tool_use,
                mock_anthropic_response_final
            ]
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("What is linear regression in the ML course?")

            # Verify search was called
            mock_vector_store.search.assert_called_once_with(
                query="What is linear regression?",
                course_name="Machine Learning",
                lesson_number=None
            )

            # Verify response and sources
            assert "Linear regression" in response
            assert len(sources) == 2
            assert sources[0]["text"] == "Introduction to Machine Learning - Lesson 1"

    def test_query_with_general_question_no_search(self, mock_anthropic_response_direct):
        """Test that general knowledge questions don't trigger search"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client - returns direct answer (no tool use)
            mock_client = Mock()
            mock_client.messages.create.return_value = mock_anthropic_response_direct
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("What is 2 + 2?")

            # Verify search was NOT called
            mock_vector_store.search.assert_not_called()

            # Verify response and no sources
            assert response == "Machine learning is a branch of artificial intelligence."
            assert len(sources) == 0

    def test_query_returns_sources_from_search(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final,
        sample_search_results
    ):
        """Test that query returns sources from search results"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store.search.return_value = sample_search_results
            mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.side_effect = [
                mock_anthropic_response_tool_use,
                mock_anthropic_response_final
            ]
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("What is linear regression?")

            # Verify sources structure
            assert len(sources) == 2
            assert "text" in sources[0]
            assert "link" in sources[0]
            assert sources[0]["text"] == "Introduction to Machine Learning - Lesson 1"
            assert sources[0]["link"] == "https://example.com/ml-course/lesson-1"

    def test_query_resets_sources_after_retrieval(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final,
        sample_search_results
    ):
        """Test that sources are reset after each query"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store.search.return_value = sample_search_results
            mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.side_effect = [
                mock_anthropic_response_tool_use,
                mock_anthropic_response_final
            ]
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute first query
            response1, sources1 = rag_system.query("What is linear regression?")

            # Verify sources are returned
            assert len(sources1) == 2

            # Execute second query (direct answer, no search)
            # Reset side_effect and set single return value for second query
            mock_client.messages.create.side_effect = None
            mock_client.messages.create.return_value = Mock(
                content=[Mock(text="2+2=4")],
                stop_reason="end_turn"
            )

            response2, sources2 = rag_system.query("What is 2+2?")

            # Verify sources are empty for second query
            assert len(sources2) == 0

    def test_query_with_session_includes_history(
        self,
        mock_anthropic_response_direct
    ):
        """Test that query includes conversation history when session_id provided"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager') as mock_session_manager_class, \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock session manager
            mock_session_manager = Mock()
            mock_session_manager.get_conversation_history.return_value = "User: What is ML?\nAssistant: Machine learning is..."
            mock_session_manager_class.return_value = mock_session_manager

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.return_value = mock_anthropic_response_direct
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("Tell me more", session_id="test-session-123")

            # Verify history was retrieved
            mock_session_manager.get_conversation_history.assert_called_once_with("test-session-123")

            # Verify history was passed to AI generator
            call_args = mock_client.messages.create.call_args[1]
            assert "Previous conversation" in call_args["system"]
            assert "What is ML?" in call_args["system"]

    def test_query_updates_session_history(
        self,
        mock_anthropic_response_direct
    ):
        """Test that query updates session history after response"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager') as mock_session_manager_class, \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock session manager
            mock_session_manager = Mock()
            mock_session_manager.get_conversation_history.return_value = None
            mock_session_manager_class.return_value = mock_session_manager

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.return_value = mock_anthropic_response_direct
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            query_text = "What is AI?"
            response, sources = rag_system.query(query_text, session_id="test-session-123")

            # Verify session was updated
            mock_session_manager.add_exchange.assert_called_once_with(
                "test-session-123",
                query_text,
                "Machine learning is a branch of artificial intelligence."
            )

    def test_query_handles_empty_search_results(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final,
        empty_search_results
    ):
        """Test query handles empty search results gracefully"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store with empty results
            mock_vector_store = Mock()
            mock_vector_store.search.return_value = empty_search_results
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.side_effect = [
                mock_anthropic_response_tool_use,
                mock_anthropic_response_final
            ]
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("What is quantum computing?")

            # Verify empty sources
            assert len(sources) == 0

            # Verify response is still returned
            assert len(response) > 0

    def test_query_passes_tool_definitions_to_ai_generator(
        self,
        mock_anthropic_response_direct
    ):
        """Test that query passes tool definitions to AI generator"""
        # Setup
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store_class, \
             patch('rag_system.SessionManager'), \
             patch('ai_generator.anthropic.Anthropic') as mock_anthropic:

            # Setup mock vector store
            mock_vector_store = Mock()
            mock_vector_store_class.return_value = mock_vector_store

            # Setup mock Anthropic client
            mock_client = Mock()
            mock_client.messages.create.return_value = mock_anthropic_response_direct
            mock_anthropic.return_value = mock_client

            # Create mock config
            mock_config = Mock()
            mock_config.CHUNK_SIZE = 800
            mock_config.CHUNK_OVERLAP = 100
            mock_config.CHROMA_PATH = "./test_chroma"
            mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
            mock_config.MAX_RESULTS = 5
            mock_config.ANTHROPIC_API_KEY = "test-key"
            mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
            mock_config.MAX_HISTORY = 2

            # Create RAG system
            rag_system = RAGSystem(mock_config)
            rag_system.ai_generator.client = mock_client

            # Execute
            response, sources = rag_system.query("What is AI?")

            # Verify tools were included in API call
            call_args = mock_client.messages.create.call_args[1]
            assert "tools" in call_args
            assert len(call_args["tools"]) == 1
            assert call_args["tools"][0]["name"] == "search_course_content"
