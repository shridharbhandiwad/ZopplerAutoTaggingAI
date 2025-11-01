"""
Feature store for managing ML-ready radar data.

Stores features in Parquet/HDF5 format with lineage tracking.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Unified feature store for radar ML pipeline.
    
    Manages:
    - Feature storage in Parquet format
    - Metadata and lineage tracking
    - API intermediate output storage
    - Query and retrieval operations
    """
    
    def __init__(self, base_path: Path):
        """
        Initialize feature store.
        
        Args:
            base_path: Base directory for feature storage
        """
        self.base_path = Path(base_path)
        self.features_path = self.base_path / "features"
        self.metadata_path = self.base_path / "metadata"
        self.api_outputs_path = self.base_path / "api_outputs"
        
        # Create directories
        self.features_path.mkdir(parents=True, exist_ok=True)
        self.metadata_path.mkdir(parents=True, exist_ok=True)
        self.api_outputs_path.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initialized feature store at {base_path}")
    
    def save_features(self, samples: List[Dict[str, Any]],
                     dataset_name: str = "default",
                     partition_by: Optional[str] = None) -> Path:
        """
        Save feature samples to the store.
        
        Args:
            samples: List of ML sample dictionaries
            dataset_name: Name of the dataset
            partition_by: Field to partition data by (e.g., 'sortie_id')
            
        Returns:
            Path to saved features
        """
        if not samples:
            self.logger.warning("No samples to save")
            return None
        
        # Convert to DataFrame
        df = self._samples_to_dataframe(samples)
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset_name}_{timestamp}.parquet"
        output_path = self.features_path / filename
        
        # Save to Parquet
        if partition_by and partition_by in df.columns:
            # Partitioned write
            partition_path = self.features_path / dataset_name
            df.to_parquet(
                partition_path,
                partition_cols=[partition_by],
                engine='pyarrow',
                compression='snappy'
            )
            self.logger.info(f"Saved {len(df)} samples partitioned by {partition_by} to {partition_path}")
            output_path = partition_path
        else:
            # Single file
            df.to_parquet(output_path, engine='pyarrow', compression='snappy')
            self.logger.info(f"Saved {len(df)} samples to {output_path}")
        
        # Save metadata
        self._save_metadata(dataset_name, df, output_path)
        
        return output_path
    
    def _samples_to_dataframe(self, samples: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert list of sample dictionaries to DataFrame."""
        records = []
        
        for sample in samples:
            # Flatten features into main record
            record = {
                'sample_id': sample['sample_id'],
                'sortie_id': sample['sortie_id'],
                'timestamp': sample['timestamp'],
                'sensor_type': sample['sensor_type'],
                'label': sample.get('label'),
                'label_source': sample.get('label_source', 'unknown')
            }
            
            # Add features
            if 'features' in sample:
                for key, value in sample['features'].items():
                    # Handle nested structures
                    if isinstance(value, (dict, list)):
                        record[key] = json.dumps(value)
                    else:
                        record[key] = value
            
            # Add API outputs reference if exists
            if 'api_intermediate_output' in sample:
                record['api_output_ref'] = json.dumps(sample['api_intermediate_output'])
            
            # Add track_id if exists
            if 'track_id' in sample.get('features', {}):
                record['track_id'] = sample['features']['track_id']
            
            records.append(record)
        
        df = pd.DataFrame(records)
        return df
    
    def _save_metadata(self, dataset_name: str, df: pd.DataFrame, data_path: Path):
        """Save dataset metadata."""
        metadata = {
            'dataset_name': dataset_name,
            'num_samples': len(df),
            'num_features': len([c for c in df.columns if c not in ['sample_id', 'sortie_id', 'timestamp', 'label']]),
            'feature_names': df.columns.tolist(),
            'data_path': str(data_path),
            'created_at': datetime.now().isoformat(),
            'label_distribution': df['label'].value_counts().to_dict() if 'label' in df.columns else {}
        }
        
        metadata_file = self.metadata_path / f"{dataset_name}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Saved metadata to {metadata_file}")
    
    def load_features(self, dataset_name: Optional[str] = None,
                     filters: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        Load features from the store.
        
        Args:
            dataset_name: Specific dataset to load (loads all if None)
            filters: Filter conditions (e.g., {'sortie_id': 'SRT-001'})
            
        Returns:
            DataFrame of features
        """
        if dataset_name:
            # Load specific dataset
            pattern = f"{dataset_name}*.parquet"
        else:
            # Load all
            pattern = "*.parquet"
        
        parquet_files = list(self.features_path.glob(pattern))
        
        if not parquet_files:
            self.logger.warning(f"No feature files found matching {pattern}")
            return pd.DataFrame()
        
        # Load all matching files
        dfs = []
        for file in parquet_files:
            if file.is_file():
                df = pd.read_parquet(file)
                dfs.append(df)
            elif file.is_dir():
                # Partitioned dataset
                df = pd.read_parquet(file)
                dfs.append(df)
        
        # Combine
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # Apply filters
        if filters:
            for key, value in filters.items():
                if key in combined_df.columns:
                    combined_df = combined_df[combined_df[key] == value]
        
        self.logger.info(f"Loaded {len(combined_df)} samples")
        return combined_df
    
    def save_api_output(self, sample_id: str, api_response: Dict[str, Any]):
        """
        Save API intermediate output.
        
        Args:
            sample_id: Sample identifier
            api_response: API response dictionary
        """
        output_file = self.api_outputs_path / f"{sample_id}.json"
        
        with open(output_file, 'w') as f:
            json.dump(api_response, f, indent=2)
        
        self.logger.debug(f"Saved API output for {sample_id}")
    
    def load_api_output(self, sample_id: str) -> Optional[Dict[str, Any]]:
        """
        Load API intermediate output.
        
        Args:
            sample_id: Sample identifier
            
        Returns:
            API response dictionary or None
        """
        output_file = self.api_outputs_path / f"{sample_id}.json"
        
        if not output_file.exists():
            return None
        
        with open(output_file, 'r') as f:
            return json.load(f)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get feature store statistics.
        
        Returns:
            Dictionary of statistics
        """
        # Count files
        feature_files = list(self.features_path.glob("*.parquet"))
        api_files = list(self.api_outputs_path.glob("*.json"))
        
        # Load and compute stats
        stats = {
            'num_feature_files': len(feature_files),
            'num_api_outputs': len(api_files),
            'total_size_mb': sum(f.stat().st_size for f in feature_files) / (1024 * 1024)
        }
        
        # Try to load metadata
        metadata_files = list(self.metadata_path.glob("*_metadata.json"))
        if metadata_files:
            total_samples = 0
            for mf in metadata_files:
                with open(mf, 'r') as f:
                    meta = json.load(f)
                    total_samples += meta.get('num_samples', 0)
            stats['total_samples'] = total_samples
        
        return stats
    
    def query_by_label(self, label: str) -> pd.DataFrame:
        """Query features by label."""
        df = self.load_features()
        if 'label' in df.columns:
            return df[df['label'] == label]
        return pd.DataFrame()
    
    def query_by_sortie(self, sortie_id: str) -> pd.DataFrame:
        """Query features by sortie ID."""
        return self.load_features(filters={'sortie_id': sortie_id})
    
    def export_for_training(self, output_path: Path,
                           label_column: str = 'label',
                           feature_columns: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Export features and labels for model training.
        
        Args:
            output_path: Where to save exported data
            label_column: Name of label column
            feature_columns: Specific features to export (all numeric if None)
            
        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        # Load all features
        df = self.load_features()
        
        if df.empty:
            raise ValueError("No features available to export")
        
        # Extract labels
        if label_column not in df.columns:
            raise ValueError(f"Label column '{label_column}' not found")
        
        labels = df[label_column]
        
        # Select feature columns
        exclude_cols = ['sample_id', 'sortie_id', 'timestamp', 'sensor_type', 
                       label_column, 'label_source', 'track_id', 'api_output_ref']
        
        if feature_columns:
            feature_cols = [c for c in feature_columns if c in df.columns]
        else:
            feature_cols = [c for c in df.columns if c not in exclude_cols]
            # Keep only numeric
            feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        features = df[feature_cols]
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        features.to_csv(output_path / 'features.csv', index=False)
        labels.to_csv(output_path / 'labels.csv', index=False, header=['label'])
        
        self.logger.info(f"Exported {len(features)} samples with {len(feature_cols)} features")
        
        return features, labels
