"""
Airborne Radar Data AI Pipeline
================================

A comprehensive AI automation pipeline for ingesting, processing, and analyzing
airborne radar sortie files including IQ samples, signal processing data, and track metadata.

Components:
    - parsers: Modular file parsers for IQ, SP, and track formats
    - features: Feature extraction and engineering pipeline
    - synthetic: Synthetic data generation for testing
    - api_client: Client for external algorithm API integration
    - models: ML/DL model implementations (classical, CNN, RNN, GNN)
    - inference: REST API endpoint for model inference
"""

__version__ = "1.0.0"
__author__ = "Radar AI Pipeline Team"
