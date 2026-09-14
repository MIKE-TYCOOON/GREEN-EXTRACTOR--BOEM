[README_GREEN_EXTRACTOR.md](https://github.com/user-attachments/files/32191821/README_GREEN_EXTRACTOR.md)
# BOEM Green Bond Document Extraction System

> **Research Software --- Università della Svizzera italiana (USI)**
>
> **For review purposes only. This source code is part of ongoing USI
> research work and may not be used, copied, modified, redistributed, or
> incorporated into another project without authorization.**

## Overview

This repository contains a Python-based document extraction system
developed to automate the processing of BOEM financial and bond-related
PDF documents.

The objective was to replace a repetitive manual research workflow with
a reproducible pipeline capable of processing multiple source documents,
identifying relevant information, structuring extracted fields, and
preparing the resulting observations for subsequent research and
quantitative analysis.

The extraction workflow was developed in Python using JupyterLab and
subsequently integrated into an interactive Streamlit application.

## Problem

The source information is embedded in semi-structured PDF documents
rather than supplied as a clean, machine-readable dataset. Constructing
a research dataset manually requires opening individual documents,
locating relevant information, transcribing fields, checking
consistency, and consolidating observations.

This process is time-consuming, difficult to scale, and vulnerable to
transcription errors.

## Solution

**PDF documents → document processing → information extraction → field
structuring → review → research-ready output**

The system automates this document-to-dataset workflow and allows
multiple source documents to be processed through a consistent pipeline.

## Core Functionality

-   Multi-document PDF processing
-   Automated extraction of research-relevant information
-   Transformation of semi-structured content into structured
    observations
-   Standardization of extracted information across files
-   Processing-progress tracking
-   Interactive result visualization
-   Structured output for subsequent empirical analysis

## Architecture

### `extractor.py`

Core document-processing and extraction engine responsible for
transforming source documents into structured information.

### `app.py`

Streamlit application layer providing file upload, execution of the
extraction workflow, progress monitoring, result visualization, and
output handling.

### `requirements.txt`

Python dependencies required to reproduce the application environment.

### `packages.txt`

Additional system-level requirements used by the deployed application.

## Development Workflow

The project was developed iteratively in **Python using JupyterLab**.
GitHub was used for source-code management and as part of the Streamlit
deployment workflow.

The project therefore moves beyond an exploratory notebook or one-off
script and provides a reusable interface around the extraction engine.

## Research Value

The purpose of the project is not simply to read PDF files. Its main
function is to create a reproducible bridge between **unstructured
source documents and structured research data**.

Automating this stage reduces repetitive manual work, supports
larger-scale document processing, and provides a more consistent
foundation for subsequent empirical analysis.

## Technologies

Python · JupyterLab · Streamlit · PDF processing · Structured data
extraction · Data transformation · Git/GitHub · Research workflow
automation

## Repository Structure

``` text
GREEN-EXTRACTOR--BOEM/
├── GREEN EXTRACTOR V2/
├── app.py
├── extractor.py
├── packages.txt
└── requirements.txt
```

## Research Context

Developed by **Misha Lyashenko** as part of research assistance work at
**Università della Svizzera italiana (USI)**.

This repository is shared exclusively to demonstrate the technical and
data-processing work performed for the research project.

## Usage Notice

**This repository is provided for technical review only.**

Permission to inspect the source code does not constitute permission to
use, reproduce, modify, redistribute, or incorporate the code into
another project.
