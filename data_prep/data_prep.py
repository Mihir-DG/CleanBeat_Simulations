import configparser
from pathlib import Path
import json
import wfdb
from collections import Counter
import numpy as np

AAMI_MAP = {
    **dict.fromkeys(["N", "L", "R", "e", "j"], "N"),
    **dict.fromkeys(["A", "a", "J", "S"], "S"),
    **dict.fromkeys(["V", "E"], "V"),
    "F": "F",
    **dict.fromkeys(["/", "f", "Q"], "Q"),
}
AAMI_CLASSES = ("N", "S", "V", "F", "Q")
NON_BEAT_SYMBOLS = {"+", "~", "|", "[", "!", "]", "x", '"', "(", ")", "p", "t", "u"}

class DataPrep:
    def __init__(self, 
        config_path: Path = Path("testprep.cfg"),
        mitdb_path: Path = Path("~/CleanBeat_Simulations/mitdb-1.0.0"),
        nstdb_path: Path = Path("~/CleanBeat_Simulations/nstdb-1.0.0")
        ):
        
        self.config_path = config_path
        self.mitdb_path = mitdb_path.expanduser()
        self.nstdb_path = nstdb_path.expanduser()
        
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
        x = self.load_mitdb_data(self.VALIDATION_SET)
    def _record_path(self, rec: str) -> str:
        return str(self.mitdb_path / str(rec))

    def resolve_lead_channel(self, rec: str) -> tuple[int, wfdb.Record | wfdb.Header]:
        target = (self.LEAD or "").strip().strip('"').upper()
        hdr = wfdb.rdheader(self._record_path(rec))
        sig_names = [name.strip().upper() for name in hdr.sig_name]
        if target not in sig_names:
            raise ValueError(f"Record {rec} missing {target}: {hdr.sig_name}")
        return sig_names.index(target), hdr
    
    def count_aami_beats(self, rec: str) -> Counter:
        ann = wfdb.rdann(self._record_path(rec), "atr")  # full record for Step 1 balance
        counts = Counter()
        for sym in ann.symbol:
            if sym in NON_BEAT_SYMBOLS:
                continue
            aami = AAMI_MAP.get(sym)
            if aami is not None:
                counts[aami] += 1
        return counts

    def read_constants(self) -> None:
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


    def load_mitdb_data(
        self,
        dataset: list[str | int] | None,
        dur_s: float | None = None,
        ) -> dict[str, dict]:
        
        """ Load MIT-BIH records at native sampling rate 
        
        set dur_s to None to read full data recording
        """
        if not dataset:
            return {}

        loaded: dict[str, dict] = {}
        for raw_rec in dataset:
            rec = str(raw_rec)
            ch, hdr = self.resolve_lead_channel(rec)
            
            if dur_s:
                n_in = int(dur_s * hdr.fs)
            else:
                n_in = hdr.sig_len
            
            rec_data = wfdb.rdrecord(self._record_path(rec), sampto=n_in, channels=[ch])
            ann = wfdb.rdann(self._record_path(rec), "atr", sampto=n_in)
            ecg = rec_data.p_signal[:, 0].astype(np.float64)
            beats = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in AAMI_MAP], dtype=int,)
            beats = beats[(beats >= 0) & (beats < len(ecg))]

            loaded[rec] = {
                "ecg": ecg,
                "beats": beats,
                "fs": rec_data.fs,
                "ch": ch,
                "aami_counts": self.count_aami_beats(rec),
            }

        return loaded
    




x = DataPrep("testprep.cfg")
print(vars(x))