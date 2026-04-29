import logging
import os

# function to set up logging
def setup_logging(log_file='app.log', logger_name='data_ingestion') -> logging.Logger:
    
        #ensure the logs directory exists
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True)

        #logging configuration
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)

        #create console handler which logs even debug messages
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)

        #create file handler which logs even debug messages
        file_handler = logging.FileHandler(os.path.join(log_dir, log_file))
        file_handler.setLevel(logging.DEBUG)

        #create formatter and add it to the handlers
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        #add handlers to the logger
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        return logger