import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from logging_file import setup_logging
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import string
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')


logger = setup_logging(log_file='data_preprocessing.log', logger_name='data_preprocessing')

#function to transform text data by removing stop words, punctuation and applying stemming
def transform_text(text: str) -> str:
    """Transform text data by removing stop words, punctuation and applying stemming."""
    try:
        # Initialize the Porter Stemmer
        porter_stemmer = PorterStemmer()
        
        # Convert text to lowercase
        text = text.lower()

        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Tokenize the text
        tokens = nltk.word_tokenize(text)

        #remove non-alphabetic tokens
        tokens = [word for word in tokens if word.isalpha()]
        
        # Remove stop words and apply stemming
        stop_words = set(stopwords.words('english'))
        transformed_tokens = [porter_stemmer.stem(word) for word in tokens if word.lower() not in stop_words]
        
        transformed_text = ' '.join(transformed_tokens)
        logger.debug("Text transformation completed successfully.")

        return transformed_text
    
    except Exception as e:
        logger.error(f"Error transforming text: {e}")
        raise

#function to encode target variable using label encoding
def encode_target(data: pd.DataFrame, target_column: str = 'target', text_column: str = 'text') -> pd.DataFrame:
    """Encode target variable using label encoding."""
    try:
        label_encoder = LabelEncoder()
        data[target_column] = label_encoder.fit_transform(data[target_column])
        logger.debug("Target variable encoding completed successfully.")

        #remove duplicate rows
        data.drop_duplicates(keep='first', inplace=True)
        logger.debug("Duplicate rows removed successfully.")

        #apply text transformation to the text column
        #data[text_column] = data[text_column].apply(transform_text)
        data.loc[:, text_column] = data[text_column].apply(transform_text)  

        logger.debug("Text transformation completed successfully.")
        return data
    
    except KeyError:
        logger.error(f"Target column '{target_column}' not found in the DataFrame.")
        raise
    except Exception as e:
        logger.error(f"Error encoding target variable: {e}")
        raise

#function to preprocess data by encoding target variable and transforming text data
def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data by encoding target variable and transforming text data."""
    try:
        preprocessed_data = encode_target(data)
        logger.debug("Data preprocessing completed successfully.")
        return preprocessed_data
    except Exception as e:
        logger.error(f"Error during data preprocessing: {e}")
        raise

#main function to preprocess data which will read train data and test data from ./data/raw folder, preprocess the data and save the preprocessed data into ./data/interim folder
def main():
    try:
        
        processed_data_path = os.path.join('./data/interim')
        os.makedirs(processed_data_path, exist_ok=True)

        train_data = pd.read_csv('./data/raw/train.csv')
        test_data = pd.read_csv('./data/raw/test.csv')

        preprocessed_train_data = preprocess_data(train_data)
        preprocessed_test_data = preprocess_data(test_data)

        preprocessed_train_data.to_csv(os.path.join(processed_data_path, 'preprocessed_train.csv'), index=False)
        preprocessed_test_data.to_csv(os.path.join(processed_data_path, 'preprocessed_test.csv'), index=False)

        logger.debug("Preprocessed data saved successfully.")
    except FileNotFoundError as e:
        logger.error(f"Data file not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in main function: {e}")
        raise

if __name__ == "__main__":
    main()