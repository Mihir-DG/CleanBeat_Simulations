import configparser
from pathlib import Path
import json


class DataPrep:
    def __init__(self, 
        config_path: Path = Path("testprep.cfg"),
        mitdb_path: Path = Path("~/CleanBeat_Simulations/mitdb-1.0.0")
        nstdb_path: Path = Path("~/CleanBeat_Simulations/nstdb-1.0.0")
        ):
        
        self.config_path = config_path
        self.mitdb_path = mitdb_path
        self.nstdb_path = nstdb_path
        
        self.FS: int | None = None
        self.LEAD: str | None = None
        self.WIN_SEC: int | None = None
        self.N_SAMPLES: int | None = None
        self.SNR_LEVELS_DB: list | None = None
        self.SOURCES: list | None = None
        self.NOISE_GAP_SEC: int | None = None
        self.CLEAR_SNR_MIN_DB: int | None = None
        self.MIN_BEATS: int | None = None
        self.QRS_HALF_MS: int | None = None
        self.BASE_SEED: int | None = None
        self.CONFIG_VERSION: str | None = None
        self.VALIDATION_SET: list | None = None
        self.TESTING_SET: list | None = None

        self.read_constants()
        self.load_data(self.validation_set)


    def read_constants(self):
        """ Read in config file """
        config = configparser.ConfigParser()
        config.read(self.config_path)
        
        self.FS = int(config['constants']['sampling_frequency']) # Hz
        self.LEAD = str(config['constants']['lead'])
        self.WIN_SEC = int(config['constants']['win_sec'])
        self.N_SAMPLES = int(self.FS * self.WIN_SEC)
        self.SNR_LEVELS_DB = json.loads(config['constants']['snr_levels'])
        self.SOURCES = json.loads(config['constants']['sources'])
        self.NOISE_GAP_SEC = int(config['constants']['noise_gap_sec'])
        self.CLEAR_SNR_MIN_DB = int(config['constants']['clear_snr_min_db'])
        self.MIN_BEATS = int(config['constants']['min_beats'])
        self.QRS_HALF_MS = int(config['constants']['qrs_half_ms'])
        self.CONFIG_VERSION = config['constants']['config_version']
        self.VALIDATION_SET = json.loads(config['test_split']['validation_set'])
        self.TESTING_SET = json.loads(config['test_split']['testing_set'])

        return None


    def load_data(dataset):
        pass



x = DataPrep("testprep.cfg")
print(vars(x))