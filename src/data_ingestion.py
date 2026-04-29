import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
import logging
from logging_file import setup_logging

    
logger = setup_logging(log_file='data_ingestion.log', logger_name='data_ingestion')

#function to load parameters from yaml file
def load_params(config_path : str)-> dict:
    """Load parameters from a YAML configuration file."""
    try:
        with open(config_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug(f"Parameters loaded successfully from {config_path}")
        return params
    except FileNotFoundError:
        logger.error(f"Configuration file {config_path} not found.")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file {config_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading params from {config_path}: {e}")
        raise



 #function to load data from csv file which is present at git repo path
def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        data = pd.read_csv(file_path)
        logger.debug(f"Data loaded successfully from {file_path}")
        return data
    except FileNotFoundError:
        logger.error(f"Data file {file_path} not found.")
        raise
    except pd.errors.ParserError:
        logger.error(f"Error parsing CSV file {file_path}.")
        raise
    except pd.errors.EmptyDataError:
        logger.error(f"No data: {file_path} is empty.")
        raise
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        raise

#function to preprocess data
def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data by dropping rows with missing values."""
    try:
        preprocessed_data = data.dropna()
        preprocessed_data.rename(columns=lambda x: x.strip(), inplace=True)  # Strip whitespace from column names
        preprocessed_data.rename(columns=lambda x: x.lower(), inplace=True)  # Convert column names to lowercase
        preprocessed_data.rename(columns ={'v' : 'target', 'v2' : 'text'}, inplace=True) # Rename columns to match expected names
        logger.debug("Data preprocessing completed successfully.")
        return preprocessed_data
    except KeyError as e:
        logger.error(f"Missing expected column in data: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during data preprocessing: {e}")
        raise

#function to save data into ./data folder
def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, file_path: str) -> None:
    """Save the train and test data to CSV files."""
    try:
        raw_data_path = os.path.join(file_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)

        train_data.to_csv(os.path.join(raw_data_path, 'train.csv'), index=False)
        test_data.to_csv(os.path.join(raw_data_path, 'test.csv'), index=False)

        logger.debug(f"train and test data saved successfully to {raw_data_path}")
    except Exception as e:
        logger.error(f"Error saving data to {raw_data_path}: {e}")
        raise

#function to split data into train and test data
def split_data(data: pd.DataFrame, test_size: float, random_state: int) -> tuple:
    """Split the data into training and testing sets."""
    try:
        train_data, test_data = train_test_split(data, test_size=test_size, random_state=random_state)
        logger.debug(f"Data split into train and test sets with test size {test_size} and random state {random_state}.")
        return train_data, test_data
    except ValueError as e:
        logger.error(f"Invalid parameters for train_test_split: {e}")
        raise
    except Exception as e:
        logger.error(f"Error splitting data: {e}")
        raise

#main function to execute the data ingestion process
def main():
    try:
        params = load_params(config_path='params.yaml')
        data = load_data('https://raw.githubusercontent.com/vaibhavkorade/Dataset/refs/heads/main/spam.csv')
        preprocessed_data = preprocess_data(data)
        
        test_size = params['data_ingestion']['test_size']
        random_state = params['data_ingestion']['random_state']

        train_data, test_data = split_data(preprocessed_data, test_size=test_size, random_state=random_state)
        save_data(train_data, test_data, './data')
        
        logger.info("Data ingestion process completed successfully.")
    except Exception as e:
        logger.error(f"Data ingestion process failed: {e}")

#setup logger in constructor and call main function
if __name__ == "__main__":
    main()