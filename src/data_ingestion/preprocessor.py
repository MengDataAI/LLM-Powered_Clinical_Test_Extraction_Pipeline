"""
Module for preprocessing clinical notes.

This module provides functionality to clean and normalize clinical notes
by removing noise, standardizing format, and preparing text for LLM processing.
"""

import re
import logging
from typing import List, Dict, Union, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ClinicalNotePreprocessor:
    """
    Class for preprocessing clinical notes.
    
    This class provides methods to clean and normalize clinical notes
    by removing noise, standardizing format, and preparing text for LLM processing.
    """
    
    def __init__(self):
        """Initialize the ClinicalNotePreprocessor."""
        pass
        
    def clean_text(self, text: str) -> str:
        """
        Clean the text by removing extra whitespace and normalizing line breaks.
        
        Args:
            text (str): The raw clinical note text.
            
        Returns:
            str: Cleaned text.
        """
        try:
            # Replace multiple spaces with a single space
            cleaned_text = re.sub(r"\s+", " ", text)
            # Normalize line breaks
            cleaned_text = re.sub(r"\n+", "\n", cleaned_text)
            # Remove leading/trailing whitespace
            cleaned_text = cleaned_text.strip()
            
            return cleaned_text
        except Exception as e:
            logger.error(f"Error cleaning text: {str(e)}")
            raise
            
    def remove_identifiers(self, text: str) -> str:
        """
        Remove or mask potential patient identifiers that might have been missed in de-identification.
        
        Args:
            text (str): The clinical note text.
            
        Returns:
            str: Text with potential identifiers removed or masked.
        """
        try:
            # Replace potential phone numbers
            text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)
            
            # Replace potential dates (various formats)
            text = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "[DATE]", text)
            text = re.sub(r"\b\d{1,2}-\d{1,2}-\d{2,4}\b", "[DATE]", text)
            
            # Replace potential email addresses
            text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL]", text)
            
            # Replace potential URLs
            text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
            
            return text
        except Exception as e:
            logger.error(f"Error removing identifiers: {str(e)}")
            raise
            
    def standardize_section_headers(self, text: str) -> str:
        """
        Standardize section headers in clinical notes.
        
        Args:
            text (str): The clinical note text.
            
        Returns:
            str: Text with standardized section headers.
        """
        try:
            # Dictionary mapping variations of section headers to standardized forms
            header_map = {
                r"(?i)CHIEF\s*COMPLAINT\s*:?": "CHIEF COMPLAINT:",
                r"(?i)HISTORY\s*(?:OF)?\s*(?:PRESENT)?\s*ILLNESS\s*:?": "HISTORY OF PRESENT ILLNESS:",
                r"(?i)PAST\s*(?:MEDICAL)?\s*HISTORY\s*:?": "PAST MEDICAL HISTORY:",
                r"(?i)MEDICATIONS?\s*:?": "MEDICATIONS:",
                r"(?i)ALLERGIES\s*:?": "ALLERGIES:",
                r"(?i)PHYSICAL\s*(?:EXAM|EXAMINATION)\s*:?": "PHYSICAL EXAMINATION:",
                r"(?i)ASSESSMENT\s*:?": "ASSESSMENT:",
                r"(?i)PLAN\s*:?": "PLAN:",
                r"(?i)LABS?\s*(?:RESULTS?)?\s*:?": "LABORATORY RESULTS:",
                r"(?i)VITAL\s*SIGNS\s*:?": "VITAL SIGNS:",
                r"(?i)IMPRESSION\s*:?": "IMPRESSION:",
                r"(?i)DIAGNOSIS\s*:?": "DIAGNOSIS:",
                r"(?i)FOLLOW\s*(?:UP|UP)\s*:?": "FOLLOW-UP:"
            }
            
            # Replace each header variation with its standardized form
            standardized_text = text
            for pattern, replacement in header_map.items():
                standardized_text = re.sub(pattern, replacement, standardized_text)
                
            return standardized_text
        except Exception as e:
            logger.error(f"Error standardizing section headers: {str(e)}")
            raise
            
    def normalize_medical_terms(self, text: str) -> str:
        """
        Normalize common medical abbreviations and terms.
        
        Args:
            text (str): The clinical note text.
            
        Returns:
            str: Text with normalized medical terms.
        """
        try:
            # Dictionary mapping medical abbreviations to their expanded forms
            medical_abbr = {
                r"\bpt\b": "patient",
                r"\bPT\b": "Patient",
                r"\bDx\b": "diagnosis",
                r"\bRx\b": "prescription",
                r"\bTx\b": "treatment",
                r"\bHx\b": "history",
                r"\bFHx\b": "family history",
                r"\bSHx\b": "social history",
                r"\bPMH\b": "past medical history",
                r"\bHTN\b": "hypertension",
                r"\bDM\b": "diabetes mellitus",
                r"\bT2DM\b": "type 2 diabetes mellitus",
                r"\bCAD\b": "coronary artery disease",
                r"\bCHF\b": "congestive heart failure",
                r"\bCOPD\b": "chronic obstructive pulmonary disease",
                r"\bUTI\b": "urinary tract infection",
                r"\bURI\b": "upper respiratory infection",
                r"\bLRI\b": "lower respiratory infection",
                r"\bBID\b": "twice daily",
                r"\bTID\b": "three times daily",
                r"\bQID\b": "four times daily",
                r"\bPRN\b": "as needed",
                r"\bPO\b": "by mouth",
                r"\bIV\b": "intravenous",
                r"\bIM\b": "intramuscular",
                r"\bSC\b": "subcutaneous",
                r"\bq\s*(\d+)\s*h\b": r"every \1 hours"
            }
            
            # Replace each abbreviation with its expanded form
            normalized_text = text
            for pattern, replacement in medical_abbr.items():
                normalized_text = re.sub(pattern, replacement, normalized_text)
                
            return normalized_text
        except Exception as e:
            logger.error(f"Error normalizing medical terms: {str(e)}")
            raise
            
    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract different sections from the clinical note.
        
        Args:
            text (str): The clinical note text.
            
        Returns:
            Dict[str, str]: Dictionary with section names as keys and section content as values.
        """
        try:
            # First standardize the headers
            standardized_text = self.standardize_section_headers(text)
            
            # Common section headers in clinical notes
            sections = [
                "CHIEF COMPLAINT:",
                "HISTORY OF PRESENT ILLNESS:",
                "PAST MEDICAL HISTORY:",
                "MEDICATIONS:",
                "ALLERGIES:",
                "PHYSICAL EXAMINATION:",
                "LABORATORY RESULTS:",
                "ASSESSMENT:",
                "PLAN:",
                "FOLLOW-UP:"
            ]
            
            # Dictionary to store extracted sections
            extracted_sections = {}
            
            # Extract content between each section header and the next one
            for i, section in enumerate(sections):
                if section in standardized_text:
                    start_idx = standardized_text.find(section) + len(section)
                    
                    # Find the start of the next section (if any)
                    end_idx = float('inf')
                    for next_section in sections:
                        if next_section != section and next_section in standardized_text[start_idx:]:
                            section_idx = standardized_text[start_idx:].find(next_section) + start_idx
                            if section_idx < end_idx:
                                end_idx = section_idx
                    
                    # If no next section found, extract until the end
                    if end_idx == float('inf'):
                        section_content = standardized_text[start_idx:].strip()
                    else:
                        section_content = standardized_text[start_idx:end_idx].strip()
                    
                    # Store the extracted section
                    section_name = section.rstrip(":")
                    extracted_sections[section_name] = section_content
            
            return extracted_sections
        except Exception as e:
            logger.error(f"Error extracting sections: {str(e)}")
            raise
            
    def preprocess(self, text: str, remove_ids: bool = True, 
                  normalize_terms: bool = True) -> str:
        """
        Apply all preprocessing steps to the clinical note.
        
        Args:
            text (str): The raw clinical note text.
            remove_ids (bool, optional): Whether to remove potential identifiers.
                Defaults to True.
            normalize_terms (bool, optional): Whether to normalize medical terms.
                Defaults to True.
                
        Returns:
            str: Fully preprocessed text.
        """
        try:
            # Clean the text
            processed_text = self.clean_text(text)
            
            # Remove identifiers if requested
            if remove_ids:
                processed_text = self.remove_identifiers(processed_text)
            
            # Standardize section headers
            processed_text = self.standardize_section_headers(processed_text)
            
            # Normalize medical terms if requested
            if normalize_terms:
                processed_text = self.normalize_medical_terms(processed_text)
            
            logger.info("Successfully preprocessed clinical note")
            return processed_text
        except Exception as e:
            logger.error(f"Error preprocessing text: {str(e)}")
            raise
            
    def batch_preprocess(self, texts: List[str], remove_ids: bool = True,
                        normalize_terms: bool = True) -> List[str]:
        """
        Apply preprocessing to a batch of clinical notes.
        
        Args:
            texts (List[str]): List of raw clinical note texts.
            remove_ids (bool, optional): Whether to remove potential identifiers.
                Defaults to True.
            normalize_terms (bool, optional): Whether to normalize medical terms.
                Defaults to True.
                
        Returns:
            List[str]: List of preprocessed texts.
        """
        try:
            preprocessed_texts = []
            for i, text in enumerate(texts):
                try:
                    processed = self.preprocess(text, remove_ids, normalize_terms)
                    preprocessed_texts.append(processed)
                except Exception as e:
                    logger.error(f"Error preprocessing text at index {i}: {str(e)}")
                    # Append the original text to maintain list structure
                    preprocessed_texts.append(text)
            
            logger.info(f"Successfully preprocessed {len(preprocessed_texts)} clinical notes")
            return preprocessed_texts
        except Exception as e:
            logger.error(f"Error in batch preprocessing: {str(e)}")
            raise
