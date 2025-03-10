"""
FastAPI application for clinical data extraction.

This module provides a RESTful API for extracting structured clinical data
from medical notes using LLMs.

Author: Nicole LeGuern (@CodeQueenie)
"""

import os
import json
import logging
import time
from typing import Dict, List, Any, Optional, Union
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from src.api.models import (
    ClinicalNoteRequest, ComparisonRequest, ValidationRequest,
    ExtractionResponse, ValidationResponse, ComparisonResponse, ErrorResponse
)
from src.data_ingestion.preprocessor import ClinicalNotePreprocessor
from src.llm_integration.clinical_extractor import ClinicalDataExtractor
from src.validation.data_validator import DataValidator
from src.validation.consistency_checker import ConsistencyChecker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize the FastAPI application
app = FastAPI(
    title="Clinical Data Extraction API",
    description="API for extracting structured clinical data from medical notes using LLMs",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
preprocessor = ClinicalNotePreprocessor()
data_validator = DataValidator()
consistency_checker = ConsistencyChecker()

# Cache for storing extraction results (simple in-memory cache for demo)
extraction_cache = {}


def get_llm_extractor():
    """
    Get an instance of the ClinicalDataExtractor.
    
    This function serves as a dependency for API endpoints that need
    to extract clinical data using an LLM.
    
    Returns:
        ClinicalDataExtractor: An instance of the clinical data extractor.
        
    Raises:
        HTTPException: If the LLM API key is not configured.
    """
    try:
        # Get API key from environment variables
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if api_key:
                provider = "anthropic"
            else:
                raise ValueError("No LLM API key found in environment variables")
        else:
            provider = "openai"
        
        # Create and return the extractor
        return ClinicalDataExtractor(
            llm_provider=provider,
            api_key=api_key,
            temperature=0.0
        )
    except Exception as e:
        logger.error(f"Error initializing LLM extractor: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error initializing LLM extractor: {str(e)}"
        )


@app.get("/", tags=["Health"])
async def root():
    """
    Root endpoint for API health check.
    
    Returns:
        dict: A simple message indicating the API is running.
    """
    return {"message": "Clinical Data Extraction API is running"}


@app.post(
    "/extract",
    response_model=ExtractionResponse,
    tags=["Extraction"],
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    }
)
async def extract_clinical_data(
    request: ClinicalNoteRequest,
    background_tasks: BackgroundTasks,
    extractor: ClinicalDataExtractor = Depends(get_llm_extractor)
):
    """
    Extract structured clinical data from a clinical note.
    
    Args:
        request (ClinicalNoteRequest): The request containing the clinical note
            and extraction parameters.
        background_tasks (BackgroundTasks): FastAPI background tasks.
        extractor (ClinicalDataExtractor): The clinical data extractor.
        
    Returns:
        ExtractionResponse: The extraction results.
        
    Raises:
        HTTPException: If an error occurs during extraction.
    """
    try:
        # Generate a cache key based on the request
        cache_key = f"{hash(request.note_text)}_{request.extraction_type}"
        if request.target_category:
            cache_key += f"_{request.target_category}"
        if request.fields:
            cache_key += f"_{','.join(sorted(request.fields))}"
        
        # Check if results are in cache
        if cache_key in extraction_cache:
            logger.info(f"Using cached extraction results for key: {cache_key}")
            return extraction_cache[cache_key]
        
        # Preprocess the clinical note
        preprocessed_note = preprocessor.preprocess(request.note_text)
        
        # Extract data based on extraction type
        if request.extraction_type == "comprehensive":
            extracted_data = extractor.extract_comprehensive(preprocessed_note)
        elif request.extraction_type == "targeted":
            if not request.target_category:
                raise HTTPException(
                    status_code=400,
                    detail="target_category is required for targeted extraction"
                )
            extracted_data = extractor.extract_category(preprocessed_note, request.target_category)
        elif request.extraction_type == "fields":
            if not request.fields:
                raise HTTPException(
                    status_code=400,
                    detail="fields is required for fields extraction"
                )
            extracted_data = extractor.extract_fields(preprocessed_note, request.fields)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported extraction_type: {request.extraction_type}"
            )
        
        # Validate the extracted data
        is_valid, validation_results = data_validator.validate_extraction(
            extracted_data,
            request.fields if request.extraction_type == "fields" else None
        )
        
        # Check consistency if comprehensive extraction
        if request.extraction_type == "comprehensive":
            is_consistent, inconsistencies = consistency_checker.check_consistency(extracted_data)
            if not is_consistent:
                validation_results["consistency_issues"] = inconsistencies
                validation_results["is_valid"] = False
        
        # Create the response
        response = ExtractionResponse(
            extracted_data=extracted_data,
            extraction_type=request.extraction_type,
            validation_results=validation_results
        )
        
        # Store in cache (with background task to expire after 1 hour)
        extraction_cache[cache_key] = response
        background_tasks.add_task(
            lambda key: extraction_cache.pop(key, None),
            cache_key,
            60 * 60  # 1 hour
        )
        
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error extracting clinical data: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error extracting clinical data: {str(e)}"
        )


@app.post(
    "/compare",
    response_model=ComparisonResponse,
    tags=["Comparison"],
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    }
)
async def compare_clinical_notes(
    request: ComparisonRequest,
    extractor: ClinicalDataExtractor = Depends(get_llm_extractor)
):
    """
    Compare two clinical notes to identify changes.
    
    Args:
        request (ComparisonRequest): The request containing the current and
            previous clinical notes.
        extractor (ClinicalDataExtractor): The clinical data extractor.
        
    Returns:
        ComparisonResponse: The comparison results.
        
    Raises:
        HTTPException: If an error occurs during comparison.
    """
    try:
        # Preprocess the clinical notes
        current_note = preprocessor.preprocess(request.current_note)
        previous_note = preprocessor.preprocess(request.previous_note)
        
        # Default focus areas if not provided
        focus_areas = request.focus_areas or ["medications", "symptoms", "vital_signs", "assessment", "plan"]
        
        # Compare the notes
        comparison_results = extractor.compare_notes(
            current_note,
            previous_note,
            focus_areas
        )
        
        return ComparisonResponse(
            comparison_results=comparison_results,
            focus_areas=focus_areas
        )
    except Exception as e:
        logger.error(f"Error comparing clinical notes: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error comparing clinical notes: {str(e)}"
        )


@app.post(
    "/validate",
    response_model=ValidationResponse,
    tags=["Validation"],
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    }
)
async def validate_clinical_data(request: ValidationRequest):
    """
    Validate extracted clinical data.
    
    Args:
        request (ValidationRequest): The request containing the extracted data
            and validation parameters.
        
    Returns:
        ValidationResponse: The validation results.
        
    Raises:
        HTTPException: If an error occurs during validation.
    """
    try:
        issues = {}
        is_valid = True
        
        # Validate based on validation type
        if request.validation_type == "comprehensive":
            # Schema validation
            schema_valid, schema_errors = data_validator.validate_schema(
                request.extracted_data,
                "comprehensive"
            )
            if not schema_valid:
                is_valid = False
                issues["schema"] = schema_errors
            
            # Content validation
            content_valid, content_errors = data_validator.validate_content(
                request.extracted_data
            )
            if not content_valid:
                is_valid = False
                issues["content"] = content_errors
            
            # Consistency checking
            consistent, inconsistencies = consistency_checker.check_consistency(
                request.extracted_data
            )
            if not consistent:
                is_valid = False
                issues["consistency"] = inconsistencies
        
        elif request.validation_type == "schema":
            if not request.schema_name:
                raise HTTPException(
                    status_code=400,
                    detail="schema_name is required for schema validation"
                )
            
            schema_valid, schema_errors = data_validator.validate_schema(
                request.extracted_data,
                request.schema_name
            )
            if not schema_valid:
                is_valid = False
                issues["schema"] = schema_errors
        
        elif request.validation_type == "content":
            content_valid, content_errors = data_validator.validate_content(
                request.extracted_data,
                request.validation_fields
            )
            if not content_valid:
                is_valid = False
                issues["content"] = content_errors
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported validation_type: {request.validation_type}"
            )
        
        return ValidationResponse(
            is_valid=is_valid,
            validation_type=request.validation_type,
            issues=issues
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error validating clinical data: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error validating clinical data: {str(e)}"
        )


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """
    Middleware to add processing time to response headers.
    
    Args:
        request (Request): The incoming request.
        call_next: The next middleware or route handler.
        
    Returns:
        Response: The response with added processing time header.
    """
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Exception handler for HTTP exceptions.
    
    Args:
        request (Request): The incoming request.
        exc (HTTPException): The exception.
        
    Returns:
        JSONResponse: A formatted error response.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_type="HTTPException",
            details={"status_code": exc.status_code}
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    Exception handler for general exceptions.
    
    Args:
        request (Request): The incoming request.
        exc (Exception): The exception.
        
    Returns:
        JSONResponse: A formatted error response.
    """
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="An unexpected error occurred",
            error_type=type(exc).__name__,
            details={"message": str(exc)}
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
