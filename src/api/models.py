"""
Module defining data models for the API.

This module provides Pydantic models for request and response validation
in the FastAPI application.
"""

from typing import Dict, List, Any, Optional, Union
from pydantic import BaseModel, Field


class ClinicalNoteRequest(BaseModel):
    """Request model for submitting a clinical note for extraction."""
    
    note_text: str = Field(..., description="The text content of the clinical note")
    extraction_type: str = Field(
        "comprehensive", 
        description="Type of extraction to perform: 'comprehensive', 'targeted', or 'fields'"
    )
    target_category: Optional[str] = Field(
        None,
        description="Category to extract if extraction_type is 'targeted' (e.g., 'medications')"
    )
    fields: Optional[List[str]] = Field(
        None,
        description="List of fields to extract if extraction_type is 'fields'"
    )


class ComparisonRequest(BaseModel):
    """Request model for comparing two clinical notes."""
    
    current_note: str = Field(..., description="The current clinical note text")
    previous_note: str = Field(..., description="The previous clinical note text")
    focus_areas: Optional[List[str]] = Field(
        None,
        description="Specific areas to focus the comparison on"
    )


class ValidationRequest(BaseModel):
    """Request model for validating extracted clinical data."""
    
    extracted_data: Dict[str, Any] = Field(..., description="The extracted clinical data to validate")
    validation_type: str = Field(
        "comprehensive",
        description="Type of validation to perform: 'comprehensive', 'schema', or 'content'"
    )
    schema_name: Optional[str] = Field(
        None,
        description="Name of the schema to validate against if validation_type is 'schema'"
    )
    validation_fields: Optional[List[str]] = Field(
        None,
        description="Fields to validate if validation_type is 'content'"
    )


class ExtractionResponse(BaseModel):
    """Response model for extraction results."""
    
    extracted_data: Dict[str, Any] = Field(..., description="The extracted clinical data")
    extraction_type: str = Field(..., description="Type of extraction performed")
    validation_results: Optional[Dict[str, Any]] = Field(
        None,
        description="Results of automatic validation if performed"
    )


class ValidationResponse(BaseModel):
    """Response model for validation results."""
    
    is_valid: bool = Field(..., description="Whether the data is valid")
    validation_type: str = Field(..., description="Type of validation performed")
    issues: Dict[str, Any] = Field(
        {},
        description="Issues found during validation, grouped by category"
    )


class ComparisonResponse(BaseModel):
    """Response model for comparison results."""
    
    comparison_results: Dict[str, Any] = Field(..., description="Results of the comparison")
    focus_areas: List[str] = Field(..., description="Areas that were focused on for comparison")


class ErrorResponse(BaseModel):
    """Response model for API errors."""
    
    error: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Type of error")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
