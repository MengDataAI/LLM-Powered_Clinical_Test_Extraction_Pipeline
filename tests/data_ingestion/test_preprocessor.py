"""
Unit tests for the preprocessor module.

This module contains tests for the ClinicalNotePreprocessor class
and its methods for preprocessing clinical notes.
"""

import pytest
from unittest.mock import patch

from src.data_ingestion.preprocessor import ClinicalNotePreprocessor


class TestClinicalNotePreprocessor:
    """Test cases for the ClinicalNotePreprocessor class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.preprocessor = ClinicalNotePreprocessor()
        
        # Sample clinical note text
        self.sample_note = (
            "PATIENT ENCOUNTER NOTE\n"
            "Date: 2025-01-15\n"
            "Patient ID: PT12345 (De-identified)\n"
            "MRN: 987654\n\n"
            "CHIEF COMPLAINT:\n"
            "Patient presents with persistent cough for 2 weeks, fatigue, and mild fever.\n\n"
            "VITAL SIGNS:\n"
            "BP: 138/85 mmHg\n"
            "HR: 88 bpm\n"
            "Temp: 100.2 F\n"
            "RR: 18/min\n"
            "SpO2: 96% on room air\n\n"
            "ASSESSMENT:\n"
            "1. Community-acquired pneumonia, right lower lobe\n"
            "2. Acute bronchitis with asthma exacerbation\n"
            "3. Hypertension, controlled"
        )
    
    def test_clean_text(self):
        """Test cleaning text of a clinical note."""
        # Create a note with extra whitespace and special characters
        dirty_note = (
            "PATIENT  ENCOUNTER  NOTE\n\n"
            "Date: 2025-01-15\r\n"
            "Patient ID: PT12345 (De-identified)\t\t\n"
            "MRN: 987654\n\n\n"
            "CHIEF COMPLAINT:   \n"
        )
        
        # Clean the note
        cleaned_note = self.preprocessor.clean_text(dirty_note)
        
        # Verify the cleaning
        assert "PATIENT ENCOUNTER NOTE" in cleaned_note
        assert "\r\n" not in cleaned_note
        assert "\t" not in cleaned_note
        assert "  " not in cleaned_note
        assert "CHIEF COMPLAINT:" in cleaned_note
    
    def test_remove_identifiers(self):
        """Test removing identifiers from a clinical note."""
        # Create a note with identifiers
        note_with_identifiers = (
            "Patient: John Doe\n"
            "DOB: 01/15/1975\n"
            "Phone: (555) 123-4567\n"
            "Email: john.doe@example.com\n"
            "SSN: 123-45-6789\n"
            "Address: 123 Main St, Anytown, USA 12345\n"
            "Dr. Jane Smith ordered the following tests."
        )
        
        # Remove identifiers
        deidentified_note = self.preprocessor.remove_identifiers(note_with_identifiers)
        
        # Verify identifiers were removed
        assert "John Doe" not in deidentified_note
        assert "01/15/1975" not in deidentified_note
        assert "(555) 123-4567" not in deidentified_note
        assert "john.doe@example.com" not in deidentified_note
        assert "123-45-6789" not in deidentified_note
        assert "123 Main St" not in deidentified_note
        assert "Jane Smith" not in deidentified_note
        
        # Verify medical content is preserved
        assert "ordered the following tests" in deidentified_note
    
    def test_standardize_section_headers(self):
        """Test standardizing section headers in a clinical note."""
        # Create a note with non-standard headers
        note_with_varied_headers = (
            "HPI:\n"
            "Patient reports symptoms started 2 weeks ago.\n\n"
            "Physical Examination:\n"
            "General: Alert and oriented.\n\n"
            "IMPRESSION:\n"
            "Pneumonia likely.\n\n"
            "RX:\n"
            "Amoxicillin 500mg TID for 10 days."
        )
        
        # Standardize headers
        standardized_note = self.preprocessor.standardize_section_headers(note_with_varied_headers)
        
        # Verify headers were standardized
        assert "HISTORY OF PRESENT ILLNESS:" in standardized_note
        assert "PHYSICAL EXAMINATION:" in standardized_note
        assert "ASSESSMENT:" in standardized_note
        assert "MEDICATIONS:" in standardized_note
        
        # Verify content is preserved
        assert "Patient reports symptoms started 2 weeks ago" in standardized_note
        assert "General: Alert and oriented" in standardized_note
        assert "Pneumonia likely" in standardized_note
        assert "Amoxicillin 500mg TID for 10 days" in standardized_note
    
    def test_normalize_medical_terms(self):
        """Test normalizing medical terms in a clinical note."""
        # Create a note with abbreviated medical terms
        note_with_abbreviations = (
            "Pt c/o SOB and CP.\n"
            "Hx of HTN and DM.\n"
            "O2 sat 95% on RA.\n"
            "Rx: ASA 81mg QD, Metformin 500mg BID."
        )
        
        # Normalize terms
        normalized_note = self.preprocessor.normalize_medical_terms(note_with_abbreviations)
        
        # Verify terms were normalized
        assert "Patient complains of shortness of breath and chest pain" in normalized_note
        assert "History of hypertension and diabetes mellitus" in normalized_note
        assert "Oxygen saturation 95% on room air" in normalized_note
        assert "Prescription: Aspirin 81mg daily, Metformin 500mg twice daily" in normalized_note
    
    def test_preprocess(self):
        """Test the full preprocessing pipeline."""
        # Create a note that needs preprocessing
        raw_note = (
            "PT ENCOUNTER NOTE\n\n"
            "Pt: Jane Smith\n"
            "DOB: 05/10/1980\n"
            "MRN: 123456\n\n"
            "CC:  \n"
            "Pt c/o fever and cough x 3 days.\n\n"
            "VS:\n"
            "BP 140/90, HR 92, T 101.2F, RR 20, O2 96%\n\n"
            "A/P:\n"
            "1. Acute bronchitis\n"
            "2. HTN - cont. meds\n\n"
            "Rx: Azithro 500mg QD x 3 days"
        )
        
        # Mock the individual preprocessing steps
        with patch.object(self.preprocessor, 'clean_text', return_value="CLEANED TEXT"), \
             patch.object(self.preprocessor, 'remove_identifiers', return_value="DEIDENTIFIED TEXT"), \
             patch.object(self.preprocessor, 'standardize_section_headers', return_value="STANDARDIZED TEXT"), \
             patch.object(self.preprocessor, 'normalize_medical_terms', return_value="NORMALIZED TEXT"):
            
            # Run the full preprocessing pipeline
            processed_note = self.preprocessor.preprocess(raw_note)
            
            # Verify all preprocessing steps were called in the correct order
            self.preprocessor.clean_text.assert_called_once_with(raw_note)
            self.preprocessor.remove_identifiers.assert_called_once_with("CLEANED TEXT")
            self.preprocessor.standardize_section_headers.assert_called_once_with("DEIDENTIFIED TEXT")
            self.preprocessor.normalize_medical_terms.assert_called_once_with("STANDARDIZED TEXT")
            
            # Verify the final result
            assert processed_note == "NORMALIZED TEXT"
    
    def test_extract_sections(self):
        """Test extracting sections from a clinical note."""
        # Create a note with clear sections
        sectioned_note = (
            "HISTORY OF PRESENT ILLNESS:\n"
            "Patient reports fever and cough for 3 days.\n\n"
            "PHYSICAL EXAMINATION:\n"
            "Lungs: Crackles in right lower lobe.\n\n"
            "ASSESSMENT:\n"
            "1. Pneumonia\n"
            "2. Hypertension\n\n"
            "PLAN:\n"
            "1. Antibiotics\n"
            "2. Follow-up in 1 week"
        )
        
        # Extract sections
        sections = self.preprocessor.extract_sections(sectioned_note)
        
        # Verify sections were extracted correctly
        assert len(sections) == 4
        assert "HISTORY OF PRESENT ILLNESS" in sections
        assert "PHYSICAL EXAMINATION" in sections
        assert "ASSESSMENT" in sections
        assert "PLAN" in sections
        
        # Verify section content
        assert "fever and cough for 3 days" in sections["HISTORY OF PRESENT ILLNESS"]
        assert "Crackles in right lower lobe" in sections["PHYSICAL EXAMINATION"]
        assert "Pneumonia" in sections["ASSESSMENT"]
        assert "Follow-up in 1 week" in sections["PLAN"]
