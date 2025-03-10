"""
Clinical data extraction module.

This module provides functionality for extracting structured clinical data
from medical notes using large language models.

Author: Nicole LeGuern (@CodeQueenie)
"""

import json
import logging
from typing import Dict, List, Any, Optional, Union

from src.llm_integration.llm_client import get_llm_client, LLMClient
from src.llm_integration.prompt_engineering import PromptTemplate

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ClinicalDataExtractor:
    """
    Class for extracting structured clinical data from medical notes using LLMs.
    
    This class combines the LLM client and prompt engineering components
    to extract structured clinical information from medical notes.
    """
    
    def __init__(self, llm_provider: str = "openai", api_key: str = None, 
                model: str = None, temperature: float = 0.0):
        """
        Initialize the ClinicalDataExtractor.
        
        Args:
            llm_provider (str, optional): LLM provider name. Defaults to "openai".
            api_key (str, optional): API key for the provider. Defaults to None.
            model (str, optional): Model identifier to use. Defaults to None.
            temperature (float, optional): Controls randomness in the response.
                Lower values make responses more deterministic. Defaults to 0.0.
                
        Raises:
            ValueError: If the LLM provider is not supported.
        """
        try:
            self.llm_client = get_llm_client(llm_provider, api_key, model)
            self.prompt_template = PromptTemplate()
            self.temperature = temperature
            logger.info(f"Initialized ClinicalDataExtractor with {llm_provider} provider")
        except Exception as e:
            logger.error(f"Error initializing ClinicalDataExtractor: {str(e)}")
            raise
    
    def extract_fields(self, clinical_note: str, fields: List[str]) -> Dict[str, Any]:
        """
        Extract specific fields from a clinical note.
        
        Args:
            clinical_note (str): The clinical note text.
            fields (List[str]): List of fields to extract.
            
        Returns:
            Dict[str, Any]: Extracted clinical data.
            
        Raises:
            Exception: If extraction fails.
        """
        try:
            # Create the prompt
            prompt_dict = self.prompt_template.create_extraction_prompt(
                clinical_note, fields
            )
            
            # Query the LLM
            response = self.llm_client.query(
                prompt=prompt_dict["user_prompt"],
                system_message=prompt_dict["system_message"],
                temperature=self.temperature
            )
            
            # Extract and parse the response
            response_text = self.llm_client.extract_response_text(response)
            extracted_data = self._parse_json_response(response_text)
            
            logger.info(f"Successfully extracted {len(extracted_data)} fields from clinical note")
            return extracted_data
        except Exception as e:
            logger.error(f"Error extracting fields from clinical note: {str(e)}")
            raise
    
    def extract_comprehensive(self, clinical_note: str) -> Dict[str, Any]:
        """
        Perform comprehensive extraction of clinical information.
        
        Args:
            clinical_note (str): The clinical note text.
            
        Returns:
            Dict[str, Any]: Comprehensive extracted clinical data.
            
        Raises:
            Exception: If extraction fails.
        """
        try:
            # Create the prompt
            prompt_dict = self.prompt_template.create_comprehensive_extraction_prompt(
                clinical_note
            )
            
            # Query the LLM
            response = self.llm_client.query(
                prompt=prompt_dict["user_prompt"],
                system_message=prompt_dict["system_message"],
                temperature=self.temperature,
                max_tokens=2000  # Increase token limit for comprehensive extraction
            )
            
            # Extract and parse the response
            response_text = self.llm_client.extract_response_text(response)
            extracted_data = self._parse_json_response(response_text)
            
            logger.info("Successfully performed comprehensive extraction from clinical note")
            return extracted_data
        except Exception as e:
            logger.error(f"Error performing comprehensive extraction: {str(e)}")
            raise
    
    def extract_category(self, clinical_note: str, category: str) -> Dict[str, Any]:
        """
        Extract information for a specific category from a clinical note.
        
        Args:
            clinical_note (str): The clinical note text.
            category (str): The category to focus extraction on
                (e.g., "medications", "diagnoses").
                
        Returns:
            Dict[str, Any]: Extracted category-specific data.
            
        Raises:
            ValueError: If the category is not supported.
            Exception: If extraction fails.
        """
        try:
            # Create the prompt
            prompt_dict = self.prompt_template.create_targeted_extraction_prompt(
                clinical_note, category
            )
            
            # Query the LLM
            response = self.llm_client.query(
                prompt=prompt_dict["user_prompt"],
                system_message=prompt_dict["system_message"],
                temperature=self.temperature
            )
            
            # Extract and parse the response
            response_text = self.llm_client.extract_response_text(response)
            extracted_data = self._parse_json_response(response_text)
            
            logger.info(f"Successfully extracted {category} information from clinical note")
            return extracted_data
        except ValueError as e:
            logger.error(str(e))
            raise
        except Exception as e:
            logger.error(f"Error extracting {category} information: {str(e)}")
            raise
    
    def compare_notes(self, current_note: str, previous_note: str, 
                    focus_areas: List[str] = None) -> Dict[str, Any]:
        """
        Compare current and previous clinical notes to identify changes.
        
        Args:
            current_note (str): The current clinical note text.
            previous_note (str): The previous clinical note text.
            focus_areas (List[str], optional): Specific areas to focus comparison on.
                Defaults to None.
                
        Returns:
            Dict[str, Any]: Comparison results.
            
        Raises:
            Exception: If comparison fails.
        """
        try:
            # Create the prompt
            prompt_dict = self.prompt_template.create_comparison_prompt(
                current_note, previous_note, focus_areas
            )
            
            # Query the LLM
            response = self.llm_client.query(
                prompt=prompt_dict["user_prompt"],
                system_message=prompt_dict["system_message"],
                temperature=self.temperature,
                max_tokens=1500  # Increase token limit for comparison
            )
            
            # Extract and parse the response
            response_text = self.llm_client.extract_response_text(response)
            comparison_results = self._parse_json_response(response_text)
            
            logger.info("Successfully compared clinical notes")
            return comparison_results
        except Exception as e:
            logger.error(f"Error comparing clinical notes: {str(e)}")
            raise
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse the JSON response from the LLM.
        
        Args:
            response_text (str): The response text from the LLM.
            
        Returns:
            Dict[str, Any]: Parsed JSON data.
            
        Raises:
            json.JSONDecodeError: If the response is not valid JSON.
        """
        try:
            # Find JSON content in the response (handle cases where the LLM adds extra text)
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            
            if json_start >= 0 and json_end > json_start:
                json_content = response_text[json_start:json_end]
                return json.loads(json_content)
            else:
                # Try to parse the entire response as JSON
                return json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {str(e)}")
            logger.error(f"Response text: {response_text}")
            raise
