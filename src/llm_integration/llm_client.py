"""
LLM client module for interacting with various language model providers.

This module provides a unified interface for interacting with different
large language model providers such as OpenAI and Anthropic.

Author: Nicole LeGuern (@CodeQueenie)
"""

import os
import json
import time
import logging
from typing import Dict, List, Any, Optional, Union
import requests
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


class LLMClient:
    """
    Base class for LLM API clients.
    
    This class provides common functionality for connecting to and
    querying LLM APIs.
    """
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize the LLM client.
        
        Args:
            api_key (str, optional): API key for authentication. If None, will try to
                load from environment variables. Defaults to None.
            model (str, optional): Model identifier to use. Defaults to None.
        
        Raises:
            ValueError: If API key is not provided and not found in environment variables.
        """
        self.api_key = api_key
        self.model = model
        self.max_retries = 3
        self.retry_delay = 2  # seconds
        
    def _handle_api_error(self, response: requests.Response) -> None:
        """
        Handle API error responses.
        
        Args:
            response (requests.Response): API response object.
            
        Raises:
            Exception: With details about the API error.
        """
        try:
            error_data = response.json()
            error_message = error_data.get("error", {}).get("message", "Unknown API error")
            error_type = error_data.get("error", {}).get("type", "unknown")
            logger.error(f"API Error ({error_type}): {error_message}")
            raise Exception(f"API Error ({error_type}): {error_message}")
        except json.JSONDecodeError:
            logger.error(f"API Error: {response.status_code} - {response.text}")
            raise Exception(f"API Error: {response.status_code} - {response.text}")
    
    def query(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Query the LLM API with a prompt.
        
        This is an abstract method that should be implemented by subclasses.
        
        Args:
            prompt (str): The prompt to send to the LLM.
            **kwargs: Additional arguments specific to the LLM API.
            
        Returns:
            Dict[str, Any]: The API response.
            
        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method")


class OpenAIClient(LLMClient):
    """
    Client for interacting with OpenAI's API.
    
    This class provides methods to connect to and query OpenAI's API
    for clinical information extraction.
    """
    
    def __init__(self, api_key: str = None, model: str = "gpt-4"):
        """
        Initialize the OpenAI client.
        
        Args:
            api_key (str, optional): OpenAI API key. If None, will try to load from
                environment variables. Defaults to None.
            model (str, optional): OpenAI model to use. Defaults to "gpt-4".
            
        Raises:
            ValueError: If API key is not provided and not found in environment variables.
        """
        # Load API key from environment if not provided
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided and not found in environment variables")
        
        super().__init__(api_key, model)
        self.api_url = "https://api.openai.com/v1/chat/completions"
        
    def query(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1000,
             system_message: str = None, **kwargs) -> Dict[str, Any]:
        """
        Query the OpenAI API with a prompt.
        
        Args:
            prompt (str): The prompt to send to the LLM.
            temperature (float, optional): Controls randomness in the response.
                Lower values make responses more deterministic. Defaults to 0.0.
            max_tokens (int, optional): Maximum number of tokens to generate.
                Defaults to 1000.
            system_message (str, optional): System message to provide context.
                Defaults to None.
            **kwargs: Additional arguments to pass to the OpenAI API.
            
        Returns:
            Dict[str, Any]: The API response.
            
        Raises:
            Exception: If the API request fails.
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        }
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    return response.json()
                else:
                    self._handle_api_error(response)
            except requests.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}/{self.max_retries}): {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff
                else:
                    raise Exception(f"Failed to query OpenAI API after {self.max_retries} attempts: {str(e)}")
        
        # This should not be reached due to the exception in the loop
        raise Exception("Failed to query OpenAI API")
    
    def extract_response_text(self, response: Dict[str, Any]) -> str:
        """
        Extract the text content from an OpenAI API response.
        
        Args:
            response (Dict[str, Any]): The API response.
            
        Returns:
            str: The extracted text content.
            
        Raises:
            KeyError: If the response format is unexpected.
        """
        try:
            return response["choices"][0]["message"]["content"]
        except KeyError as e:
            logger.error(f"Unexpected response format: {str(e)}")
            raise


class AnthropicClient(LLMClient):
    """
    Client for interacting with Anthropic's API.
    
    This class provides methods to connect to and query Anthropic's API
    for clinical information extraction.
    """
    
    def __init__(self, api_key: str = None, model: str = "claude-3-opus-20240229"):
        """
        Initialize the Anthropic client.
        
        Args:
            api_key (str, optional): Anthropic API key. If None, will try to load from
                environment variables. Defaults to None.
            model (str, optional): Anthropic model to use. Defaults to "claude-3-opus-20240229".
            
        Raises:
            ValueError: If API key is not provided and not found in environment variables.
        """
        # Load API key from environment if not provided
        if api_key is None:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("Anthropic API key not provided and not found in environment variables")
        
        super().__init__(api_key, model)
        self.api_url = "https://api.anthropic.com/v1/messages"
        
    def query(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1000,
             system_message: str = None, **kwargs) -> Dict[str, Any]:
        """
        Query the Anthropic API with a prompt.
        
        Args:
            prompt (str): The prompt to send to the LLM.
            temperature (float, optional): Controls randomness in the response.
                Lower values make responses more deterministic. Defaults to 0.0.
            max_tokens (int, optional): Maximum number of tokens to generate.
                Defaults to 1000.
            system_message (str, optional): System message to provide context.
                Defaults to None.
            **kwargs: Additional arguments to pass to the Anthropic API.
            
        Returns:
            Dict[str, Any]: The API response.
            
        Raises:
            Exception: If the API request fails.
        """
        headers = {
            "Content-Type": "application/json",
            "X-API-Key": self.api_key,
            "anthropic-version": "2023-06-01"
        }
        
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        }
        
        if system_message:
            data["system"] = system_message
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    return response.json()
                else:
                    self._handle_api_error(response)
            except requests.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}/{self.max_retries}): {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff
                else:
                    raise Exception(f"Failed to query Anthropic API after {self.max_retries} attempts: {str(e)}")
        
        # This should not be reached due to the exception in the loop
        raise Exception("Failed to query Anthropic API")
    
    def extract_response_text(self, response: Dict[str, Any]) -> str:
        """
        Extract the text content from an Anthropic API response.
        
        Args:
            response (Dict[str, Any]): The API response.
            
        Returns:
            str: The extracted text content.
            
        Raises:
            KeyError: If the response format is unexpected.
        """
        try:
            return response["content"][0]["text"]
        except KeyError as e:
            logger.error(f"Unexpected response format: {str(e)}")
            raise


def get_llm_client(provider: str = "openai", api_key: str = None, model: str = None) -> LLMClient:
    """
    Factory function to get an LLM client based on the provider.
    
    Args:
        provider (str, optional): LLM provider name. Defaults to "openai".
        api_key (str, optional): API key for the provider. Defaults to None.
        model (str, optional): Model identifier to use. Defaults to None.
        
    Returns:
        LLMClient: An instance of the appropriate LLM client.
        
    Raises:
        ValueError: If the provider is not supported.
    """
    provider = provider.lower()
    
    if provider == "openai":
        return OpenAIClient(api_key, model or "gpt-4")
    elif provider == "anthropic":
        return AnthropicClient(api_key, model or "claude-3-opus-20240229")
    elif provider == "mock":
        # Import here to avoid circular imports
        from src.llm_integration.mock_llm_client import MockLLMClient
        return MockLLMClient(provider="mock", api_key=api_key)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
