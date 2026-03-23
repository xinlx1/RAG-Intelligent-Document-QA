import logging
import os

def get_logger(name: str):
    """
    Configures a production-grade logger with both console (INFO) 
    and file (DEBUG) handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - [%(levelname)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Terminal Handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO) 
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # Local File Persistence
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True) 
        file_handler = logging.FileHandler(f'{log_dir}/app.log', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG) 
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.propagate = False

    return logger