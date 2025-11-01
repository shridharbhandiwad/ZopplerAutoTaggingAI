#!/usr/bin/env python3
"""
Quick Start Example: End-to-End Radar Data Pipeline

This script demonstrates the complete pipeline from data generation to inference.

Usage:
    python examples/quickstart_example.py
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from radar_pipeline.synthetic import SyntheticDataGenerator, LabelGenerator
from radar_pipeline.parsers import IQParser, TrackParser
from radar_pipeline.features import FeatureExtractor, FeatureStore
from radar_pipeline.models.classical import RandomForestClassifier
from radar_pipeline.models.training import ModelTrainer, ModelEvaluator
from radar_pipeline.inference import ModelPredictor
from sklearn.model_selection import train_test_split


def main():
    print("=" * 60)
    print("Airborne Radar Data AI Pipeline - Quick Start")
    print("=" * 60)
    
    # Setup directories
    data_dir = Path('./data/quickstart')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Generate synthetic data
    print("\n[1/8] Generating synthetic radar data...")
    generator = SyntheticDataGenerator(data_dir)
    files = generator.generate_sortie('QS-001', num_targets=20, duration_sec=20.0)
    print(f"  ? Generated sortie files in {files['sortie_dir']}")
    
    # Step 2: Parse IQ data
    print("\n[2/8] Parsing IQ data...")
    iq_parser = IQParser()
    iq_data = iq_parser.parse(files['iq_file'])
    print(f"  ? Parsed {iq_data['num_samples']} IQ samples")
    
    # Step 3: Extract features
    print("\n[3/8] Extracting features...")
    feature_extractor = FeatureExtractor()
    windows = feature_extractor.segment_iq_data(iq_data['iq_samples'], window_size=256)
    samples = feature_extractor.extract_features_from_windows(windows[:100], sortie_id='QS-001')
    print(f"  ? Extracted features from {len(samples)} windows")
    
    # Step 4: Generate labels
    print("\n[4/8] Generating labels...")
    import json
    with open(files['ground_truth'], 'r') as f:
        ground_truth = json.load(f)
    
    label_generator = LabelGenerator()
    labeled_samples = label_generator.assign_labels_to_samples(
        samples, strategy='heuristic'
    )
    print(f"  ? Labeled {len(labeled_samples)} samples")
    
    # Step 5: Store features
    print("\n[5/8] Storing features...")
    feature_store = FeatureStore(data_dir / 'feature_store')
    feature_store.save_features(labeled_samples, dataset_name='quickstart')
    print(f"  ? Saved to feature store")
    
    # Step 6: Prepare training data
    print("\n[6/8] Preparing training data...")
    df = feature_store.load_features('quickstart')
    
    # Extract features and labels
    feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in feature_cols if c not in ['label']]
    
    X = df[feature_cols].fillna(0).values
    y = df['label'].values
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  ? Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Step 7: Train model
    print("\n[7/8] Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    trainer = ModelTrainer(model)
    trainer.train_sklearn(X_train, y_train, X_test, y_test, feature_names=feature_cols)
    print(f"  ? Model trained")
    
    # Step 8: Evaluate
    print("\n[8/8] Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    class_names = label_generator.get_label_schema()
    evaluator = ModelEvaluator(class_names)
    metrics = evaluator.evaluate(y_test, y_pred, y_prob)
    
    print(f"\n  Results:")
    print(f"    Accuracy: {metrics['accuracy']:.3f}")
    print(f"    Macro F1: {metrics['macro']['f1']:.3f}")
    
    # Inference demo
    print("\n" + "=" * 60)
    print("Inference Demo")
    print("=" * 60)
    
    predictor = ModelPredictor(model, class_names=class_names)
    test_sample = X_test[0]
    result = predictor.predict_single(test_sample, return_proba=True)
    
    print(f"\nSample prediction:")
    print(f"  Class: {result['class_name']}")
    print(f"  Confidence: {result['confidence']:.3f}")
    print(f"  Latency: {result['latency_ms']:.2f} ms")
    
    print("\n" + "=" * 60)
    print("Quick Start Complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Explore the demo notebook: notebooks/demo_notebook.ipynb")
    print(f"  2. Train deep learning models (CNN, RNN, Transformer)")
    print(f"  3. Deploy inference API: python -m radar_pipeline.inference.api_server")
    print(f"  4. See README.md for full documentation")


if __name__ == '__main__':
    main()
