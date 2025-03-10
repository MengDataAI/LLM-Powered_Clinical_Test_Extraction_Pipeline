"""
Unit tests for the data_loader module.

This module contains tests for the ClinicalNoteLoader class
and its methods for loading clinical notes from various file formats.
"""

import os
import json
import pytest
import tempfile
from unittest.mock import patch, mock_open

from src.data_ingestion.data_loader import ClinicalNoteLoader


class TestClinicalNoteLoader:
    """Test cases for the ClinicalNoteLoader class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.loader = ClinicalNoteLoader()
        
        # Sample clinical note text
        self.sample_note = (
            "PATIENT ENCOUNTER NOTE\n"
            "Date: 2025-01-15\n"
            "Patient ID: PT12345 (De-identified)\n\n"
            "CHIEF COMPLAINT:\n"
            "Patient presents with persistent cough for 2 weeks, fatigue, and mild fever.\n\n"
            "ASSESSMENT:\n"
            "1. Community-acquired pneumonia, right lower lobe\n"
            "2. Acute bronchitis with asthma exacerbation\n"
            "3. Hypertension, controlled"
        )
    
    def test_load_from_txt(self):
        """Test loading a clinical note from a text file."""
        # Create a temporary file with sample content
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_file:
            temp_file.write(self.sample_note)
            temp_file_path = temp_file.name
        
        try:
            # Test loading the file
            loaded_note = self.loader.load_from_txt(temp_file_path)
            
            # Verify the content was loaded correctly
            assert loaded_note == self.sample_note
            assert "CHIEF COMPLAINT" in loaded_note
            assert "Community-acquired pneumonia" in loaded_note
        finally:
            # Clean up the temporary file
            os.unlink(temp_file_path)
    
    def test_load_from_txt_file_not_found(self):
        """Test loading a non-existent text file."""
        with pytest.raises(FileNotFoundError):
            self.loader.load_from_txt("non_existent_file.txt")
    
    def test_load_from_csv(self):
        """Test loading clinical notes from a CSV file."""
        # Mock pandas read_csv
        csv_data = {
            "note_text": [
                self.sample_note,
                "Another sample note"
            ]
        }
        
        with patch("pandas.read_csv") as mock_read_csv:
            # Configure the mock to return a DataFrame with our test data
            mock_read_csv.return_value = type("DataFrame", (), {
                "columns": ["note_text"],
                "note_text": type("Series", (), {
                    "tolist": lambda: csv_data["note_text"]
                })
            })
            
            # Test loading from CSV
            notes = self.loader.load_from_csv("test.csv", "note_text")
            
            # Verify the notes were loaded correctly
            assert len(notes) == 2
            assert notes[0] == self.sample_note
            assert notes[1] == "Another sample note"
            
            # Verify read_csv was called with the correct arguments
            mock_read_csv.assert_called_once_with("test.csv")
    
    def test_load_from_csv_column_not_found(self):
        """Test loading from CSV with a non-existent column."""
        with patch("pandas.read_csv") as mock_read_csv:
            # Configure the mock to return a DataFrame without our column
            mock_read_csv.return_value = type("DataFrame", (), {
                "columns": ["other_column"]
            })
            
            # Test loading with a non-existent column
            with pytest.raises(KeyError):
                self.loader.load_from_csv("test.csv", "note_text")
    
    def test_load_from_json_list(self):
        """Test loading clinical notes from a JSON file with a list structure."""
        json_data = [
            {"note": self.sample_note},
            {"note": "Another sample note"}
        ]
        
        # Mock open and json.load
        mock_file = mock_open()
        with patch("builtins.open", mock_file), \
             patch("json.load", return_value=json_data):
            
            # Test loading from JSON
            notes = self.loader.load_from_json("test.json")
            
            # Verify the notes were loaded correctly
            assert len(notes) == 2
            assert notes[0] == self.sample_note
            assert notes[1] == "Another sample note"
            
            # Verify open was called with the correct arguments
            mock_file.assert_called_once_with("test.json", "r", encoding="utf-8")
    
    def test_load_from_json_dict(self):
        """Test loading a clinical note from a JSON file with a dictionary structure."""
        json_data = {"note": self.sample_note}
        
        # Mock open and json.load
        mock_file = mock_open()
        with patch("builtins.open", mock_file), \
             patch("json.load", return_value=json_data):
            
            # Test loading from JSON
            notes = self.loader.load_from_json("test.json")
            
            # Verify the note was loaded correctly
            assert len(notes) == 1
            assert notes[0] == self.sample_note
            
            # Verify open was called with the correct arguments
            mock_file.assert_called_once_with("test.json", "r", encoding="utf-8")
    
    def test_load_from_json_key_not_found(self):
        """Test loading from JSON with a non-existent key."""
        json_data = [{"other_key": "value"}]
        
        # Mock open and json.load
        mock_file = mock_open()
        with patch("builtins.open", mock_file), \
             patch("json.load", return_value=json_data):
            
            # Test loading with a non-existent key
            with pytest.raises(KeyError):
                self.loader.load_from_json("test.json")
    
    def test_batch_load_txt(self):
        """Test batch loading clinical notes from text files."""
        # Create temporary files with sample content
        temp_files = []
        for i in range(2):
            with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_file:
                temp_file.write(f"{self.sample_note} {i}")
                temp_files.append(temp_file.name)
        
        try:
            # Test batch loading
            notes = self.loader.batch_load(temp_files, "txt")
            
            # Verify the notes were loaded correctly
            assert len(notes) == 2
            assert notes[0] == f"{self.sample_note} 0"
            assert notes[1] == f"{self.sample_note} 1"
        finally:
            # Clean up the temporary files
            for file_path in temp_files:
                os.unlink(file_path)
    
    def test_batch_load_unsupported_type(self):
        """Test batch loading with an unsupported file type."""
        with pytest.raises(ValueError):
            self.loader.batch_load(["test.xyz"], "xyz")
