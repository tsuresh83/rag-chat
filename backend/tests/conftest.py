"""Shared test fixtures for the RAG chatbot test suite"""
import pytest
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add backend directory to Python path so tests can import modules
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from models import Course, Lesson, CourseChunk
from vector_store import SearchResults


@pytest.fixture
def sample_course() -> Course:
    """Create a sample course with lessons for testing"""
    return Course(
        title="Introduction to Machine Learning",
        course_link="https://example.com/ml-course",
        instructor="Dr. Jane Smith",
        lessons=[
            Lesson(lesson_number=0, title="Course Overview", lesson_link="https://example.com/ml-course/lesson-0"),
            Lesson(lesson_number=1, title="Linear Regression", lesson_link="https://example.com/ml-course/lesson-1"),
            Lesson(lesson_number=2, title="Classification", lesson_link="https://example.com/ml-course/lesson-2"),
        ]
    )


@pytest.fixture
def sample_course_chunks() -> List[CourseChunk]:
    """Create sample course chunks for testing"""
    return [
        CourseChunk(
            content="Linear regression is a supervised learning algorithm used for predicting continuous values.",
            course_title="Introduction to Machine Learning",
            lesson_number=1,
            chunk_index=0
        ),
        CourseChunk(
            content="The cost function in linear regression measures the error between predicted and actual values.",
            course_title="Introduction to Machine Learning",
            lesson_number=1,
            chunk_index=1
        ),
        CourseChunk(
            content="Classification algorithms predict discrete categories or classes.",
            course_title="Introduction to Machine Learning",
            lesson_number=2,
            chunk_index=2
        ),
    ]


@pytest.fixture
def sample_search_results() -> SearchResults:
    """Create sample search results for testing"""
    return SearchResults(
        documents=[
            "Linear regression is a supervised learning algorithm used for predicting continuous values.",
            "The cost function in linear regression measures the error between predicted and actual values."
        ],
        metadata=[
            {"course_title": "Introduction to Machine Learning", "lesson_number": 1, "chunk_index": 0},
            {"course_title": "Introduction to Machine Learning", "lesson_number": 1, "chunk_index": 1}
        ],
        distances=[0.15, 0.23]
    )


@pytest.fixture
def empty_search_results() -> SearchResults:
    """Create empty search results for testing no-match scenarios"""
    return SearchResults(
        documents=[],
        metadata=[],
        distances=[],
        error=None
    )


@pytest.fixture
def error_search_results() -> SearchResults:
    """Create error search results for testing error scenarios"""
    return SearchResults.empty("No course found matching 'NonexistentCourse'")


@pytest.fixture
def mock_anthropic_response_direct():
    """Mock Anthropic response for direct answer (no tool use)"""
    class MockContent:
        def __init__(self):
            self.text = "Machine learning is a branch of artificial intelligence."

    class MockResponse:
        def __init__(self):
            self.content = [MockContent()]
            self.stop_reason = "end_turn"

    return MockResponse()


@pytest.fixture
def mock_anthropic_response_tool_use():
    """Mock Anthropic response that triggers tool use"""
    class MockToolUse:
        def __init__(self):
            self.type = "tool_use"
            self.id = "tool_123"
            self.name = "search_course_content"
            self.input = {
                "query": "What is linear regression?",
                "course_name": "Machine Learning"
            }

    class MockResponse:
        def __init__(self):
            self.content = [MockToolUse()]
            self.stop_reason = "tool_use"

    return MockResponse()


@pytest.fixture
def mock_anthropic_response_final():
    """Mock final Anthropic response after tool execution"""
    class MockContent:
        def __init__(self):
            self.text = "Linear regression is a supervised learning algorithm used for predicting continuous values."

    class MockResponse:
        def __init__(self):
            self.content = [MockContent()]
            self.stop_reason = "end_turn"

    return MockResponse()
