import datetime
import functools
import logging
#import time

from pathlib import Path


NOTSET = logging.NOTSET
DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
CRITICAL = logging.CRITICAL


def getLogger(loggerStr, level=NOTSET, handlerLevel=NOTSET, setLevelName=False):
    logger = logging.getLogger(loggerStr.upper())

    logger.setLevel(level)
    setConsoleHandler(logger, handlerLevel, setLevelName)

    return logger

def setConsoleHandler(logger, level=NOTSET, setLevelName=False):
    console_handler = logging.StreamHandler()
    
    console_handler.setLevel(level)
    
    if setLevelName:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
    else:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


def generalLoggerSettings(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        out_dir = kwargs.get("out_dir", Path("./log/"))
        log_dir = out_dir / "log"
        #log_dir = Path("./log/")
        today = datetime.date.today()
        
        log_dir.mkdir(
                exist_ok=True,
                parents=True,)
        
        log = log_dir.joinpath(f"{today.year}-{today.month}-{today.day}.log")
        
        logging.basicConfig(
                filename    = str(log), 
                level       = INFO,
                format      = '%(asctime)s - %(levelname)s - %(message)s',
                datefmt     = '%Y-%m-%d %H:%M:%S',)
        
        return func(*args, **kwargs)
    return wrapper
        


def pipelineLoggerSettings(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        verbose = kwargs.get('verbose', False) 
        silent = not verbose
        pipelineLogger = logging.getLogger('PIPELINE')
        
        if silent:
            pipelineLogger.disabled = True
        else:   
            pipelineLogger.disabled = False

        try:
            result = func(*args, **kwargs)
        finally:
            pipelineLogger.disabled = False

        return result

    return wrapper

PipelineLogger = getLogger('pipeline', level=INFO)
DebugLogger = getLogger('debug', level=DEBUG, handlerLevel=DEBUG)

