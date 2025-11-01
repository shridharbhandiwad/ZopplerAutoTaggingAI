"""
Track data parser for radar target tracking information.

Handles track tables with time-stamped position, velocity, and metadata.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

from .base_parser import BaseParser, ParserConfig

logger = logging.getLogger(__name__)


class TrackParser(BaseParser):
    """
    Parser for radar track data files.
    
    Parses track tables containing:
    - Track IDs
    - Time stamps
    - Position (range, azimuth, elevation)
    - Velocity vectors
    - Track quality metrics
    - Association confidence
    """
    
    def __init__(self, config: Optional[ParserConfig] = None):
        super().__init__(config)
        self.time_column = self.config.custom_params.get('time_column', 'timestamp')
        self.track_id_column = self.config.custom_params.get('track_id_column', 'track_id')
        self.position_columns = self.config.custom_params.get(
            'position_columns', ['range', 'azimuth', 'elevation']
        )
        self.velocity_columns = self.config.custom_params.get(
            'velocity_columns', ['range_rate', 'azimuth_rate', 'elevation_rate']
        )
    
    def parse(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse track data file.
        
        Args:
            file_path: Path to track data file
            
        Returns:
            Dictionary containing track data and metadata
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Track file not found: {file_path}")
        
        self.logger.info(f"Parsing track file: {file_path.name}")
        
        # Load track data
        df = self._load_track_file(file_path)
        
        # Process tracks
        tracks = self._process_tracks(df)
        
        # Extract metadata
        num_tracks = len(tracks)
        total_detections = sum(len(track['detections']) for track in tracks.values())
        
        parsed_data = {
            'tracks': tracks,
            'track_dataframe': df,
            'num_tracks': num_tracks,
            'total_detections': total_detections,
            'file_path': str(file_path),
            'metadata': self._metadata
        }
        
        self._parsed_data = parsed_data
        self._log_parse_info(file_path, num_tracks)
        
        return parsed_data
    
    def _load_track_file(self, file_path: Path) -> pd.DataFrame:
        """Load track data from file into DataFrame."""
        ext = file_path.suffix.lower()
        
        if ext == '.csv':
            df = pd.read_csv(file_path)
        elif ext in ['.txt', '.dat']:
            # Try to read as whitespace-delimited
            df = pd.read_csv(file_path, delim_whitespace=True)
        elif ext == '.json':
            df = pd.read_json(file_path)
        else:
            # Default to CSV
            df = pd.read_csv(file_path)
        
        # Validate required columns
        if self.track_id_column not in df.columns:
            raise ValueError(f"Missing required column: {self.track_id_column}")
        
        return df
    
    def _process_tracks(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """
        Process DataFrame into track dictionary.
        
        Args:
            df: Track DataFrame
            
        Returns:
            Dictionary mapping track IDs to track data
        """
        tracks = {}
        
        for track_id, group in df.groupby(self.track_id_column):
            # Sort by time
            if self.time_column in group.columns:
                group = group.sort_values(self.time_column)
            
            # Extract track information
            track_data = {
                'track_id': track_id,
                'detections': group.to_dict(orient='records'),
                'num_detections': len(group),
                'start_time': group[self.time_column].iloc[0] if self.time_column in group.columns else None,
                'end_time': group[self.time_column].iloc[-1] if self.time_column in group.columns else None,
            }
            
            # Extract position history
            if all(col in group.columns for col in self.position_columns):
                track_data['position_history'] = group[self.position_columns].values
            
            # Extract velocity history
            if all(col in group.columns for col in self.velocity_columns):
                track_data['velocity_history'] = group[self.velocity_columns].values
            
            # Compute track statistics
            track_data['statistics'] = self._compute_track_stats(group)
            
            tracks[str(track_id)] = track_data
        
        return tracks
    
    def _compute_track_stats(self, track_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute statistics for a single track.
        
        Args:
            track_df: DataFrame for one track
            
        Returns:
            Dictionary of track statistics
        """
        stats = {}
        
        # Track length and duration
        stats['track_length'] = len(track_df)
        
        if self.time_column in track_df.columns:
            times = track_df[self.time_column].values
            stats['duration'] = float(times[-1] - times[0]) if len(times) > 1 else 0
        
        # Position statistics
        if all(col in track_df.columns for col in self.position_columns):
            for col in self.position_columns:
                values = track_df[col].values
                stats[f'{col}_mean'] = float(np.mean(values))
                stats[f'{col}_std'] = float(np.std(values))
                stats[f'{col}_min'] = float(np.min(values))
                stats[f'{col}_max'] = float(np.max(values))
        
        # Velocity statistics
        if all(col in track_df.columns for col in self.velocity_columns):
            velocities = track_df[self.velocity_columns].values
            speed = np.linalg.norm(velocities, axis=1)
            stats['mean_speed'] = float(np.mean(speed))
            stats['max_speed'] = float(np.max(speed))
        
        # SNR if available
        if 'snr' in track_df.columns:
            stats['mean_snr'] = float(track_df['snr'].mean())
            stats['min_snr'] = float(track_df['snr'].min())
        
        # RCS proxy if available
        if 'rcs' in track_df.columns:
            stats['mean_rcs'] = float(track_df['rcs'].mean())
        
        return stats
    
    def validate(self, data: Dict[str, Any]) -> bool:
        """
        Validate parsed track data.
        
        Args:
            data: Parsed track data dictionary
            
        Returns:
            True if valid, False otherwise
        """
        if 'tracks' not in data:
            self.logger.error("Missing 'tracks' field")
            return False
        
        if not data['tracks']:
            self.logger.warning("No tracks found")
            return False
        
        # Validate each track has required fields
        for track_id, track in data['tracks'].items():
            if 'detections' not in track or not track['detections']:
                self.logger.error(f"Track {track_id} has no detections")
                return False
        
        return True
    
    def get_track_by_id(self, track_id: str) -> Optional[Dict[str, Any]]:
        """
        Get specific track by ID.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Track data dictionary or None
        """
        if self._parsed_data is None:
            raise ValueError("No parsed data available")
        
        return self._parsed_data['tracks'].get(str(track_id))
    
    def filter_tracks_by_quality(self, min_detections: int = 5, 
                                  min_duration: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
        """
        Filter tracks by quality criteria.
        
        Args:
            min_detections: Minimum number of detections
            min_duration: Minimum track duration in seconds
            
        Returns:
            Filtered tracks dictionary
        """
        if self._parsed_data is None:
            raise ValueError("No parsed data available")
        
        filtered_tracks = {}
        
        for track_id, track in self._parsed_data['tracks'].items():
            # Check detection count
            if track['num_detections'] < min_detections:
                continue
            
            # Check duration
            if min_duration is not None:
                duration = track.get('statistics', {}).get('duration', 0)
                if duration < min_duration:
                    continue
            
            filtered_tracks[track_id] = track
        
        return filtered_tracks
