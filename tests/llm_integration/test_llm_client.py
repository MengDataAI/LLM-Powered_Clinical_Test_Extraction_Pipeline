"""
Unit tests for the llm_client module.

This module contains tests for the LLMClient class and its subclasses
for interacting with different LLM providers.
"""

import pytest
import os
import json
from unittest.mock import patch, MagicMock

from src.llm_integration.llm_client import LLMClient, OpenAIClient, AnthropicClient


class TestLLMClient:
    """Test cases for the LLMClient abstract base class."""
    
    def test_llm_client_is_abstract(self):
        """Test that LLMClient cannot be instantiated directly."""
        with pytest.raises(TypeError):
            LLMClient("api_key")


class TestOpenAIClient:
    """Test cases for the OpenAIClient class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.api_key = "test_openai_api_key"
        self.client = OpenAIClient(api_key=self.api_key)
        
        # Sample prompt
        self.sample_prompt = "Extract medications from this clinical note: Patient is taking Lisinopril 10mg daily for hypertension."
    
    def test_initialization(self):
        """Test initialization of OpenAIClient."""
        assert self.client.api_key == self.api_key
        assert self.client.model == "gpt-4"
        assert self.client.max_tokens == 2000
        
        # Test with custom parameters
        custom_client = OpenAIClient(
            api_key=self.api_key,
            model="gpt-3.5-turbo",
            max_tokens=1000
        )
        assert custom_client.api_key == self.api_key
        assert custom_client.model == "gpt-3.5-turbo"
        assert custom_client.max_tokens == 1000
    
    @patch("requests.post")
    def test_query_success(self, mock_post):
        """Test successful query to OpenAI API."""
        # Mock response from OpenAI API
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "medications": [
                                {
                                    "name": "Lisinopril",
                                    "dosage": "10mg",
                                    "frequency": "daily",
                                    "indication": "hypertension"
                                }
                            ]
                        })
                    }
                }
            ]
        }
        mock_post.return_value = mock_response
        
        # Call the query method
        result = self.client.query(self.sample_prompt)
        
        # Verify the result
        assert isinstance(result, dict)
        assert "medications" in result
        assert len(result["medications"]) == 1
        assert result["medications"][0]["name"] == "Lisinopril"
        assert result["medications"][0]["dosage"] == "10mg"
        
        # Verify the API call
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == "https://api.openai.com/v1/chat/completions"
        assert kwargs["headers"]["Authorization"] == f"Bearer {self.api_key}"
        assert kwargs["json"]["model"] == "gpt-4"
        assert kwargs["json"]["messages"][0]["content"] == self.sample_prompt
    
    @patch("requests.post")
    def test_query_api_error(self, mock_post):
        """Test handling of API errors."""
        # Mock error response
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "error": {
                "message": "Invalid API key"
            }
        }
        mock_post.return_value = mock_response
        
        # Call the query method and expect an exception
        with pytest.raises(Exception) as excinfo:
            self.client.query(self.sample_prompt)
        
        # Verify the exception message
        assert "API request failed" in str(excinfo.value)
        assert "Invalid API key" in str(excinfo.value)
    
    @patch("requests.post")
    def test_query_invalid_json_response(self, mock_post):
        """Test handling of invalid JSON in response."""
        # Mock response with invalid JSON
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "This is not valid JSON"
                    }
                }
            ]
        }
        mock_post.return_value = mock_response
        
        # Call the query method and expect an exception
        with pytest.raises(Exception) as excinfo:
            self.client.query(self.sample_prompt)
        
        # Verify the exception message
        assert "Failed to parse response as JSON" in str(excinfo.value)
    
    @patch("requests.post")
    def test_query_with_retry(self, mock_post):
        """Test retry logic for API calls."""
        # Mock responses for first failure and then success
        error_response = MagicMock()
        error_response.status_code = 429  # Too Many Requests
        error_response.json.return_value = {
            "error": {
                "message": "Rate limit exceeded"
            }
        }
        
        success_response = MagicMock()
        success_response.status_code = 200
        success_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "medications": [
                                {
                                    "name": "Lisinopril",
                                    "dosage": "10mg",
                                    "frequency": "daily"
                                }
                            ]
                        })
                    }
                }
            ]
        }
        
        # Configure mock to return error first, then success
        mock_post.side_effect = [error_response, success_response]
        
        # Patch sleep to avoid waiting during test
        with patch("time.sleep"):
            # Call the query method
            result = self.client.query(self.sample_prompt)
        
        # Verify the result
        assert isinstance(result, dict)
        assert "medications" in result
        
        # Verify the API was called twice
        assert mock_post.call_count == 2


class TestAnthropicClient:
    """Test cases for the AnthropicClient class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.api_key = "test_anthropic_api_key"
        self.client = AnthropicClient(api_key=self.api_key)
        
        # Sample prompt
        self.sample_prompt = "Extract medications from this clinical note: Patient is taking Lisinopril 10mg daily for hypertension."
    
    def test_initialization(self):
        """Test initialization of AnthropicClient."""
        assert self.client.api_key == self.api_key
        assert self.client.model == "claude-3-opus-20240229"
        assert self.client.max_tokens == 2000
        
        # Test with custom parameters
        custom_client = AnthropicClient(
            api_key=self.api_key,
            model="claude-3-sonnet-20240229",
            max_tokens=1000
        )
        assert custom_client.api_key == self.api_key
        assert custom_client.model == "claude-3-sonnet-20240229"
        assert custom_client.max_tokens == 1000
    
    @patch("requests.post")
    def test_query_success(self, mock_post):
        """Test successful query to Anthropic API."""
        # Mock response from Anthropic API
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({
                        "medications": [
                            {
                                "name": "Lisinopril",
                                "dosage": "10mg",
                                "frequency": "daily",
                                "indication": "hypertension"
                            }
                        ]
                    })
                }
            ]
        }
        mock_post.return_value = mock_response
        
        # Call the query method
        result = self.client.query(self.sample_prompt)
        
        # Verify the result
        assert isinstance(result, dict)
        assert "medications" in result
        assert len(result["medications"]) == 1
        assert result["medications"][0]["name"] == "Lisinopril"
        assert result["medications"][0]["dosage"] == "10mg"
        
        # Verify the API call
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == "https://api.anthropic.com/v1/messages"
        assert kwargs["headers"]["x-api-key"] == self.api_key
        assert kwargs["headers"]["anthropic-version"] == "2023-06-01"
        assert kwargs["json"]["model"] == "claude-3-opus-20240229"
        assert kwargs["json"]["messages"][0]["content"] == self.sample_prompt
    
    @patch("requests.post")
    def test_query_api_error(self, mock_post):
        """Test handling of API errors."""
        # Mock error response
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "error": {
                "message": "Invalid API key"
            }
        }
        mock_post.return_value = mock_response
        
        # Call the query method and expect an exception
        with pytest.raises(Exception) as excinfo:
            self.client.query(self.sample_prompt)
        
        # Verify the exception message
        assert "API request failed" in str(excinfo.value)
        assert "Invalid API key" in str(excinfo.value)
    
    @patch("requests.post")
    def test_query_invalid_json_response(self, mock_post):
        """Test handling of invalid JSON in response."""
        # Mock response with invalid JSON
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [
                {
                    "type": "text",
                    "text": "This is not valid JSON"
                }
            ]
        }
        mock_post.return_value = mock_response
        
        # Call the query method and expect an exception
        with pytest.raises(Exception) as excinfo:
            self.client.query(self.sample_prompt)
        
        # Verify the exception message
        assert "Failed to parse response as JSON" in str(excinfo.value)
