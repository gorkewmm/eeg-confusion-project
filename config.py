# config.py

DATA_PATH      = "EEG_data.csv"
DEMO_PATH      = "demographic_info.csv"
MODEL_SAVE_DIR = "./"

TEST_SIZE    = 0.15
BATCH_SIZE   = 20
EPOCHS       = 100
LEARNING_RATE = 0.001
PATIENCE     = 10
INPUT_SHAPE  = (17, 1)