"""Tests for AIGenerator and its interaction with CourseSearchTool"""
import pytest
from unittest.mock import Mock, MagicMock, patch
from ai_generator import AIGenerator


class TestAIGeneratorDirectResponse:
    """Test AIGenerator for direct responses (no tool use)"""

    def test_generate_response_without_tools(self, mock_anthropic_response_direct):
        """Test generate_response without tools returns direct answer"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_direct

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            # Execute
            result = ai_gen.generate_response(query="What is machine learning?")

            # Verify
            assert result == "Machine learning is a branch of artificial intelligence."
            mock_client.messages.create.assert_called_once()

            # Check API parameters
            call_args = mock_client.messages.create.call_args[1]
            assert call_args["model"] == "claude-sonnet-4-20250514"
            assert call_args["temperature"] == 0
            assert call_args["max_tokens"] == 800
            assert len(call_args["messages"]) == 1
            assert call_args["messages"][0]["role"] == "user"

    def test_generate_response_includes_system_prompt(self, mock_anthropic_response_direct):
        """Test that generate_response includes system prompt"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_direct

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            # Execute
            result = ai_gen.generate_response(query="What is AI?")

            # Verify system prompt is included
            call_args = mock_client.messages.create.call_args[1]
            assert "system" in call_args
            assert "course materials" in call_args["system"]
            assert "search tool" in call_args["system"]

    def test_generate_response_with_conversation_history(self, mock_anthropic_response_direct):
        """Test generate_response includes conversation history in system prompt"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_direct

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            conversation_history = "User: What is ML?\nAssistant: Machine learning is..."

            # Execute
            result = ai_gen.generate_response(
                query="Tell me more",
                conversation_history=conversation_history
            )

            # Verify conversation history is in system prompt
            call_args = mock_client.messages.create.call_args[1]
            assert "Previous conversation" in call_args["system"]
            assert "What is ML?" in call_args["system"]


class TestAIGeneratorToolCalling:
    """Test AIGenerator's tool calling functionality"""

    def test_generate_response_with_tools_includes_tool_definitions(self, mock_anthropic_response_direct):
        """Test that tools are included in API call"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_direct

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            tool_definitions = [{
                "name": "search_course_content",
                "description": "Search course materials",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    }
                }
            }]

            # Execute
            result = ai_gen.generate_response(
                query="What is linear regression?",
                tools=tool_definitions
            )

            # Verify
            call_args = mock_client.messages.create.call_args[1]
            assert "tools" in call_args
            assert call_args["tools"] == tool_definitions
            assert "tool_choice" in call_args
            assert call_args["tool_choice"]["type"] == "auto"

    def test_generate_response_triggers_tool_execution(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final
    ):
        """Test that tool_use response triggers tool execution"""
        # Setup
        mock_client = Mock()
        # First call returns tool_use, second call returns final answer
        mock_client.messages.create.side_effect = [
            mock_anthropic_response_tool_use,
            mock_anthropic_response_final
        ]

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Linear regression is a supervised learning algorithm."

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            tool_definitions = [{
                "name": "search_course_content",
                "description": "Search course materials",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}
            }]

            # Execute
            result = ai_gen.generate_response(
                query="What is linear regression?",
                tools=tool_definitions,
                tool_manager=mock_tool_manager
            )

            # Verify tool was executed
            mock_tool_manager.execute_tool.assert_called_once_with(
                "search_course_content",
                query="What is linear regression?",
                course_name="Machine Learning"
            )

            # Verify final response is returned
            assert result == "Linear regression is a supervised learning algorithm used for predicting continuous values."

            # Verify two API calls were made
            assert mock_client.messages.create.call_count == 2

    def test_handle_tool_execution_builds_correct_messages(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final
    ):
        """Test that _handle_tool_execution builds correct message sequence"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_final

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result content"

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            base_params = {
                "messages": [{"role": "user", "content": "What is linear regression?"}],
                "system": "You are an AI assistant"
            }

            # Execute
            result = ai_gen._handle_tool_execution(
                mock_anthropic_response_tool_use,
                base_params,
                mock_tool_manager
            )

            # Verify message structure
            call_args = mock_client.messages.create.call_args[1]
            messages = call_args["messages"]

            # Should have 3 messages: user query, assistant tool_use, user tool_result
            assert len(messages) == 3

            # Check user message
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] == "What is linear regression?"

            # Check assistant tool_use message
            assert messages[1]["role"] == "assistant"
            assert messages[1]["content"] == mock_anthropic_response_tool_use.content

            # Check user tool_result message
            assert messages[2]["role"] == "user"
            assert isinstance(messages[2]["content"], list)
            assert messages[2]["content"][0]["type"] == "tool_result"
            assert messages[2]["content"][0]["tool_use_id"] == "tool_123"
            assert messages[2]["content"][0]["content"] == "Tool result content"

    def test_handle_tool_execution_does_not_include_tools_in_final_call(
        self,
        mock_anthropic_response_tool_use,
        mock_anthropic_response_final
    ):
        """Test that final API call after tool execution doesn't include tools"""
        # Setup
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_anthropic_response_final

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            base_params = {
                "messages": [{"role": "user", "content": "Query"}],
                "system": "System prompt"
            }

            # Execute
            result = ai_gen._handle_tool_execution(
                mock_anthropic_response_tool_use,
                base_params,
                mock_tool_manager
            )

            # Verify final call doesn't include tools
            call_args = mock_client.messages.create.call_args[1]
            assert "tools" not in call_args
            assert "tool_choice" not in call_args

    def test_handle_tool_execution_with_multiple_tool_calls(self):
        """Test handling multiple tool calls in one response"""
        # Setup
        class MockToolUse1:
            def __init__(self):
                self.type = "tool_use"
                self.id = "tool_1"
                self.name = "search_course_content"
                self.input = {"query": "linear regression"}

        class MockToolUse2:
            def __init__(self):
                self.type = "tool_use"
                self.id = "tool_2"
                self.name = "search_course_content"
                self.input = {"query": "classification"}

        class MockResponse:
            def __init__(self):
                self.content = [MockToolUse1(), MockToolUse2()]
                self.stop_reason = "tool_use"

        mock_response = MockResponse()
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Combined answer")]

        mock_client = Mock()
        mock_client.messages.create.return_value = mock_final_response

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = [
            "Result for linear regression",
            "Result for classification"
        ]

        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            mock_anthropic.return_value = mock_client
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
            ai_gen.client = mock_client

            base_params = {
                "messages": [{"role": "user", "content": "Query"}],
                "system": "System"
            }

            # Execute
            result = ai_gen._handle_tool_execution(mock_response, base_params, mock_tool_manager)

            # Verify both tools were executed
            assert mock_tool_manager.execute_tool.call_count == 2

            # Verify tool results message contains both results
            call_args = mock_client.messages.create.call_args[1]
            tool_results = call_args["messages"][2]["content"]
            assert len(tool_results) == 2
            assert tool_results[0]["tool_use_id"] == "tool_1"
            assert tool_results[1]["tool_use_id"] == "tool_2"


class TestAIGeneratorConfiguration:
    """Test AIGenerator configuration and initialization"""

    def test_initialization_sets_correct_parameters(self):
        """Test that AIGenerator initializes with correct parameters"""
        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            ai_gen = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")

            # Verify base parameters are set
            assert ai_gen.model == "claude-sonnet-4-20250514"
            assert ai_gen.base_params["model"] == "claude-sonnet-4-20250514"
            assert ai_gen.base_params["temperature"] == 0
            assert ai_gen.base_params["max_tokens"] == 800

    def test_system_prompt_is_static(self):
        """Test that system prompt is defined as class variable"""
        # Verify SYSTEM_PROMPT exists and contains key instructions
        assert hasattr(AIGenerator, 'SYSTEM_PROMPT')
        assert "course materials" in AIGenerator.SYSTEM_PROMPT
        assert "search tool" in AIGenerator.SYSTEM_PROMPT
        assert "One search per query maximum" in AIGenerator.SYSTEM_PROMPT
