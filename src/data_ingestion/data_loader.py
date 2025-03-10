"""
Module for loading and preprocessing clinical notes from various file formats.

This module provides functionality to read clinical notes from different file formats
(CSV, JSON, TXT) and preprocess them for further analysis.
"""

import os
import json
import csv
import logging
from typing import List, Dict, Union, Optional
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ClinicalNoteLoader:
    """
    Class for loading clinical notes from various file formats.
    
    This class provides methods to load clinical notes from CSV, JSON, and text files,
    and handles batch processing of multiple notes.
    """
    
    def __init__(self, data_dir: str = None):
        """
        Initialize the ClinicalNoteLoader.
        
        Args:
            data_dir (str, optional): Directory containing the clinical note files.
                Defaults to None.
        """
        self.data_dir = data_dir
        
    def load_from_txt(self, file_path: str) -> str:
        """
        Load clinical note from a text file.
        
        Args:
            file_path (str): Path to the text file.
            
        Returns:
            str: Content of the clinical note.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            IOError: If there is an error reading the file.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
            logger.info(f"Successfully loaded text file: {file_path}")
            return content
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except IOError as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            raise
            
    def load_from_csv(self, file_path: str, note_column: str) -> List[str]:
        """
        Load clinical notes from a CSV file.
        
        Args:
            file_path (str): Path to the CSV file.
            note_column (str): Name of the column containing the clinical notes.
            
        Returns:
            List[str]: List of clinical notes.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            KeyError: If the specified column does not exist.
            Exception: For other errors during loading.
        """
        try:
            df = pd.read_csv(file_path)
            if note_column not in df.columns:
                raise KeyError(f"Column '{note_column}' not found in CSV file")
            notes = df[note_column].tolist()
            logger.info(f"Successfully loaded {len(notes)} notes from CSV file: {file_path}")
            return notes
        except FileNotFoundError:
            logger.error(f"CSV file not found: {file_path}")
            raise
        except KeyError as e:
            logger.error(str(e))
            raise
        except Exception as e:
            logger.error(f"Error loading CSV file {file_path}: {str(e)}")
            raise
            
    def load_from_json(self, file_path: str, note_key: str = "note") -> List[str]:
        """
        Load clinical notes from a JSON file.
        
        Args:
            file_path (str): Path to the JSON file.
            note_key (str, optional): Key for accessing the note text. Defaults to "note".
            
        Returns:
            List[str]: List of clinical notes.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            KeyError: If the specified key does not exist.
            json.JSONDecodeError: If the JSON file is invalid.
            Exception: For other errors during loading.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
            
            notes = []
            if isinstance(data, list):
                for item in data:
                    if note_key in item:
                        notes.append(item[note_key])
                    else:
                        logger.warning(f"Key '{note_key}' not found in JSON item")
            elif isinstance(data, dict) and note_key in data:
                notes.append(data[note_key])
            else:
                raise KeyError(f"Key '{note_key}' not found in JSON data")
                
            logger.info(f"Successfully loaded {len(notes)} notes from JSON file: {file_path}")
            return notes
        except FileNotFoundError:
            logger.error(f"JSON file not found: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON file {file_path}: {str(e)}")
            raise
        except KeyError as e:
            logger.error(str(e))
            raise
        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {str(e)}")
            raise
            
    def batch_load(self, file_paths: List[str], file_type: str, 
                  column_or_key: str = None) -> List[str]:
        """
        Batch load clinical notes from multiple files.
        
        Args:
            file_paths (List[str]): List of file paths.
            file_type (str): Type of files ('txt', 'csv', or 'json').
            column_or_key (str, optional): Column name for CSV or key for JSON.
                Defaults to None.
                
        Returns:
            List[str]: List of all loaded clinical notes.
            
        Raises:
            ValueError: If an unsupported file type is provided.
            Exception: For errors during loading.
        """
        all_notes = []
        
        try:
            for file_path in file_paths:
                if file_type.lower() == "txt":
                    note = self.load_from_txt(file_path)
                    all_notes.append(note)
                elif file_type.lower() == "csv":
                    if not column_or_key:
                        raise ValueError("Column name must be provided for CSV files")
                    notes = self.load_from_csv(file_path, column_or_key)
                    all_notes.extend(notes)
                elif file_type.lower() == "json":
                    if not column_or_key:
                        column_or_key = "note"  # Default key
                    notes = self.load_from_json(file_path, column_or_key)
                    all_notes.extend(notes)
                else:
                    raise ValueError(f"Unsupported file type: {file_type}")
                    
            logger.info(f"Successfully loaded {len(all_notes)} notes from {len(file_paths)} files")
            return all_notes
        except Exception as e:
            logger.error(f"Error in batch loading: {str(e)}")
            raise
