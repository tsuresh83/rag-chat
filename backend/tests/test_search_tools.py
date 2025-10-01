"""Tests for CourseSearchTool.execute() method"""
import pytest
from unittest.mock import Mock, MagicMock
from search_tools import CourseSearchTool, ToolManager
from vector_store import SearchResults


class TestCourseSearchToolExecute:
    """Test suite for CourseSearchTool.execute() method"""

    def test_execute_query_only_returns_results(self, sample_search_results):
        """Test execute with query only (no filters)"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(query="What is linear regression?")

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query="What is linear regression?",
            course_name=None,
            lesson_number=None
        )

        # Check result format
        assert "[Introduction to Machine Learning - Lesson 1]" in result
        assert "Linear regression is a supervised learning algorithm" in result
        assert len(tool.last_sources) == 2
        assert tool.last_sources[0]["text"] == "Introduction to Machine Learning - Lesson 1"
        assert tool.last_sources[0]["link"] == "https://example.com/ml-course/lesson-1"

    def test_execute_with_course_name_filter(self, sample_search_results):
        """Test execute with course_name filter"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(
            query="What is linear regression?",
            course_name="Machine Learning"
        )

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query="What is linear regression?",
            course_name="Machine Learning",
            lesson_number=None
        )

        assert "Introduction to Machine Learning" in result

    def test_execute_with_lesson_number_filter(self, sample_search_results):
        """Test execute with lesson_number filter"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(
            query="What is linear regression?",
            lesson_number=1
        )

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query="What is linear regression?",
            course_name=None,
            lesson_number=1
        )

        assert "Lesson 1" in result

    def test_execute_with_both_filters(self, sample_search_results):
        """Test execute with both course_name and lesson_number"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(
            query="What is linear regression?",
            course_name="Machine Learning",
            lesson_number=1
        )

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query="What is linear regression?",
            course_name="Machine Learning",
            lesson_number=1
        )

        assert "Introduction to Machine Learning" in result
        assert "Lesson 1" in result

    def test_execute_handles_error_from_vector_store(self, error_search_results):
        """Test execute handles errors from vector store"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = error_search_results

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(query="What is AI?", course_name="NonexistentCourse")

        # Verify
        assert result == "No course found matching 'NonexistentCourse'"

    def test_execute_handles_no_results(self, empty_search_results):
        """Test execute handles empty results"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = empty_search_results

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(query="quantum computing")

        # Verify
        assert "No relevant content found" in result

    def test_execute_handles_no_results_with_filters(self, empty_search_results):
        """Test execute handles empty results with filters"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = empty_search_results

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(
            query="quantum computing",
            course_name="Physics",
            lesson_number=3
        )

        # Verify
        assert "No relevant content found" in result
        assert "in course 'Physics'" in result
        assert "in lesson 3" in result

    def test_execute_formats_results_correctly(self, sample_search_results):
        """Test that execute formats results with proper headers"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(query="linear regression")

        # Verify format
        lines = result.split("\n\n")
        assert len(lines) == 2  # Two search results

        # First result
        assert "[Introduction to Machine Learning - Lesson 1]" in lines[0]
        assert "Linear regression is a supervised learning algorithm" in lines[0]

        # Second result
        assert "[Introduction to Machine Learning - Lesson 1]" in lines[1]
        assert "cost function" in lines[1]

    def test_execute_tracks_sources(self, sample_search_results):
        """Test that execute properly tracks sources for UI display"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        tool.execute(query="linear regression")

        # Verify sources
        assert len(tool.last_sources) == 2

        # Check first source
        assert tool.last_sources[0]["text"] == "Introduction to Machine Learning - Lesson 1"
        assert tool.last_sources[0]["link"] == "https://example.com/ml-course/lesson-1"

        # Check second source
        assert tool.last_sources[1]["text"] == "Introduction to Machine Learning - Lesson 1"
        assert tool.last_sources[1]["link"] == "https://example.com/ml-course/lesson-1"

    def test_execute_handles_missing_lesson_link(self, sample_search_results):
        """Test execute when lesson link is not available"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = None  # No link available

        tool = CourseSearchTool(mock_vector_store)

        # Execute
        result = tool.execute(query="linear regression")

        # Verify sources still tracked but with None link
        assert len(tool.last_sources) == 2
        assert tool.last_sources[0]["link"] is None


class TestToolManager:
    """Test suite for ToolManager"""

    def test_register_tool(self):
        """Test that tools can be registered"""
        # Setup
        mock_vector_store = Mock()
        tool_manager = ToolManager()
        search_tool = CourseSearchTool(mock_vector_store)

        # Execute
        tool_manager.register_tool(search_tool)

        # Verify
        assert "search_course_content" in tool_manager.tools
        assert tool_manager.tools["search_course_content"] == search_tool

    def test_get_tool_definitions(self):
        """Test getting tool definitions for Anthropic API"""
        # Setup
        mock_vector_store = Mock()
        tool_manager = ToolManager()
        search_tool = CourseSearchTool(mock_vector_store)
        tool_manager.register_tool(search_tool)

        # Execute
        definitions = tool_manager.get_tool_definitions()

        # Verify
        assert len(definitions) == 1
        assert definitions[0]["name"] == "search_course_content"
        assert "input_schema" in definitions[0]
        assert "query" in definitions[0]["input_schema"]["properties"]

    def test_execute_tool(self, sample_search_results):
        """Test executing a tool by name"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool_manager = ToolManager()
        search_tool = CourseSearchTool(mock_vector_store)
        tool_manager.register_tool(search_tool)

        # Execute
        result = tool_manager.execute_tool(
            "search_course_content",
            query="linear regression",
            course_name="Machine Learning"
        )

        # Verify
        assert "Introduction to Machine Learning" in result

    def test_execute_tool_not_found(self):
        """Test executing a non-existent tool"""
        # Setup
        tool_manager = ToolManager()

        # Execute
        result = tool_manager.execute_tool("nonexistent_tool", query="test")

        # Verify
        assert "Tool 'nonexistent_tool' not found" in result

    def test_get_last_sources(self, sample_search_results):
        """Test retrieving sources from last search"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool_manager = ToolManager()
        search_tool = CourseSearchTool(mock_vector_store)
        tool_manager.register_tool(search_tool)

        # Execute search
        tool_manager.execute_tool("search_course_content", query="linear regression")

        # Get sources
        sources = tool_manager.get_last_sources()

        # Verify
        assert len(sources) == 2
        assert sources[0]["text"] == "Introduction to Machine Learning - Lesson 1"

    def test_reset_sources(self, sample_search_results):
        """Test resetting sources after retrieval"""
        # Setup
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = sample_search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/ml-course/lesson-1"

        tool_manager = ToolManager()
        search_tool = CourseSearchTool(mock_vector_store)
        tool_manager.register_tool(search_tool)

        # Execute search
        tool_manager.execute_tool("search_course_content", query="linear regression")

        # Reset sources
        tool_manager.reset_sources()

        # Verify sources are cleared
        sources = tool_manager.get_last_sources()
        assert len(sources) == 0
