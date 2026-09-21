import numpy as np
from typing import Union, List, Tuple, Optional, Any
from pathlib import Path
import json
import logging
from datetime import datetime
from scipy.spatial import KDTree
from collections import defaultdict

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataValidationError(Exception):
    """Custom exception for data validation errors"""
    pass




class UnionFind:
    """
    A simple union-find (disjoint set) data structure for grouping node indices.
    """
    def __init__(self, n):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=int)

    def find(self, item):
        """
        Find the representative (root) of the set that 'item' belongs to.
        """
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])  # Path compression
        return self.parent[item]

    def union(self, a, b):
        """
        Union the sets containing 'a' and 'b'.
        """
        rootA = self.find(a)
        rootB = self.find(b)
        if rootA != rootB:
            # Union by rank
            if self.rank[rootA] < self.rank[rootB]:
                self.parent[rootA] = rootB
            elif self.rank[rootA] > self.rank[rootB]:
                self.parent[rootB] = rootA
            else:
                self.parent[rootB] = rootA
                self.rank[rootA] += 1




def setup_logger(name: str, log_file: str, level: int = logging.INFO) -> logging.Logger:
    """
    Creates a logging instance for tracking operations and debugging.

    Parameters
    ----------
    name : str
        Name of the logger instance
    log_file : str
        Path where log file will be stored
    level : int
        Logging level (default: logging.INFO)

    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

def validate_array_input(arr: np.ndarray,
                        expected_dims: Optional[Tuple[int, ...]] = None,
                        min_value: Optional[float] = None,
                        max_value: Optional[float] = None) -> bool:
    """
    Validates numpy array inputs based on specified criteria.

    Parameters
    ----------
    arr : np.ndarray
        Input array to validate
    expected_dims : tuple, optional
        Expected dimensions of the array
    min_value : float, optional
        Minimum allowed value in the array
    max_value : float, optional
        Maximum allowed value in the array

    Returns
    -------
    bool
        True if validation passes

    Raises
    ------
    DataValidationError
        If validation fails
    """
    if not isinstance(arr, np.ndarray):
        raise DataValidationError(f"Expected numpy array, got {type(arr)}")

    if expected_dims and arr.shape != expected_dims:
        raise DataValidationError(f"Expected shape {expected_dims}, got {arr.shape}")

    if min_value is not None and np.any(arr < min_value):
        raise DataValidationError(f"Values below minimum threshold {min_value}")

    if max_value is not None and np.any(arr > max_value):
        raise DataValidationError(f"Values above maximum threshold {max_value}")

    return True

def save_results(data: Any,
                filename: str,
                directory: Union[str, Path],
                timestamp: bool = True) -> Path:
    """
    Saves results to a JSON file with optional timestamp.

    Parameters
    ----------
    data : Any
        Data to save (must be JSON serializable)
    filename : str
        Name of the file
    directory : str or Path
        Directory to save the file in
    timestamp : bool
        Whether to append timestamp to filename

    Returns
    -------
    Path
        Path to the saved file
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    if timestamp:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{Path(filename).stem}_{timestamp_str}{Path(filename).suffix}"

    filepath = directory / filename

    try:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        logger.info(f"Successfully saved results to {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}")
        raise

def load_results(filepath: Union[str, Path]) -> Any:
    """
    Loads results from a JSON file.

    Parameters
    ----------
    filepath : str or Path
        Path to the JSON file

    Returns
    -------
    Any
        Loaded data
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        logger.info(f"Successfully loaded results from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Failed to load results: {str(e)}")
        raise

def compute_edge_statistics(edge_list: np.ndarray) -> dict:
    """
    Computes basic statistics for edge lengths in the network.

    Parameters
    ----------
    edge_list : np.ndarray
        Array of shape (M, 3) containing [node1, node2, length] for each edge

    Returns
    -------
    dict
        Dictionary containing edge statistics
    """
    if edge_list.shape[1] != 3:
        raise ValueError("Edge list must have shape (M, 3)")

    lengths = edge_list[:, 2]
    stats = {
        'mean_length': float(np.mean(lengths)),
        'std_length': float(np.std(lengths)),
        'min_length': float(np.min(lengths)),
        'max_length': float(np.max(lengths)),
        'total_edges': int(len(lengths)),
        'total_length': float(np.sum(lengths))
    }
    return stats

def ensure_directory_exists(directory: Union[str, Path]) -> Path:
    """
    Ensures a directory exists, creating it if necessary.

    Parameters
    ----------
    directory : str or Path
        Directory path

    Returns
    -------
    Path
        Path object for the directory
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory

def normalize_edge_weights(edge_list: np.ndarray) -> np.ndarray:
    """
    Normalizes edge weights to [0, 1] range.

    Parameters
    ----------
    edge_list : np.ndarray
        Array of shape (M, 3) containing [node1, node2, weight] for each edge

    Returns
    -------
    np.ndarray
        Edge list with normalized weights
    """
    result = edge_list.copy()
    weights = result[:, 2]
    min_weight = np.min(weights)
    max_weight = np.max(weights)

    if max_weight > min_weight:
        result[:, 2] = (weights - min_weight) / (max_weight - min_weight)

    return result

# Configuration management
class Config:
    """Configuration management class"""
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config_path = config_path
        self.config = {}
        if config_path:
            self.load_config()

    def load_config(self):
        """Loads configuration from JSON file"""
        try:
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {str(e)}")
            raise

    def save_config(self):
        """Saves current configuration to JSON file"""
        try:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save config: {str(e)}")
            raise

    def get(self, key: str, default: Any = None) -> Any:
        """Gets configuration value"""
        return self.config.get(key, default)

    def set(self, key: str, value: Any):
        """Sets configuration value"""
        self.config[key] = value
        if self.config_path:
            self.save_config()
