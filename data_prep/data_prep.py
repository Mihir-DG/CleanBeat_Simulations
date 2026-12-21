import configparser
from pathlib import Path
import json
import wfdb
from collections import Counter
import numpy as np
from matplotlib import pyplot as plt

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
        self.NOISE_SOURCE_RANGES: dict | None = None

        self.read_constants()
        validation_dataset = self.load_mitdb_data(self.VALIDATION_SET)
        testing_dataset = self.load_mitdb_data(self.TESTING_SET)
        self.generate_master_noise_source_ranges()
        #self.eval_noise_source_ranges()
        validation_windows = self.create_clean_candidate_windows(validation_dataset)
        self.gate_a(validation_windows)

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

    def rms(self, array):
        return np.sqrt(np.mean(np.square(array)))

    def _noise_record_path(self, rec: str) -> str:
        return str(self.nstdb_path / str(rec)) 

    def generate_noise_source_range(self, noise_source : str = "bw"):
        hdr = wfdb.rdheader(self._noise_record_path(noise_source))
        L = hdr.sig_len
        validation_end = int(0.5833 * L) # hardcoded to give 58.33% of noise samples to validation
        if hdr.fs != self.FS:
            raise ValueError("Noise sampling frequency and ECG sampling frequency are not equal")
        test_start = validation_end + self.NOISE_GAP_SEC * self.FS
        return [(0, validation_end), (test_start, L)]
    
    def generate_master_noise_source_ranges(self):
        noise_source_ranges = {}
        for source in self.SOURCES:
            if source == "hum":
                continue
            source_ranges = self.generate_noise_source_range(source)
            noise_source_ranges[source] = {
                "validation_start": source_ranges[0][0],
                "validation_end": source_ranges[0][1],
                "testing_start": source_ranges[1][0],
                "testing_end": source_ranges[1][1]
                }
        self.NOISE_SOURCE_RANGES = noise_source_ranges
        return noise_source_ranges
        
    def eval_noise_source_ranges(self):
        source_rms = {}
        for source in self.SOURCES:
            if source == "hum":
                continue
            source_path = self._noise_record_path(source)
            hdr = wfdb.rdheader(source_path)
            sig_names = hdr.sig_name
            L = hdr.sig_len
            rec_data_ch0 = wfdb.rdrecord(source_path, sampto=L, channels=[0])
            rec_data_ch1 = wfdb.rdrecord(source_path, sampto=L, channels=[1])
            ch0_data = rec_data_ch0.p_signal
            ch1_data = rec_data_ch1.p_signal

            validation_range = (self.NOISE_SOURCE_RANGES[source]["validation_start"],
                self.NOISE_SOURCE_RANGES[source]["validation_end"])
            testing_range = (self.NOISE_SOURCE_RANGES[source]["testing_start"],
                self.NOISE_SOURCE_RANGES[source]["testing_end"])
            
            ind_counter = validation_range[0]
            validation_windows = []
            while ind_counter <= validation_range[1] - self.WIN_SEC * self.FS:
                validation_windows.append([ind_counter, ind_counter + self.WIN_SEC * self.FS])
                ind_counter = validation_windows[-1][-1]
            
            ind_counter = testing_range[0]
            testing_windows = []
            while ind_counter <= testing_range[1] - self.WIN_SEC * self.FS:
                testing_windows.append([ind_counter, ind_counter + self.WIN_SEC * self.FS])
                ind_counter = testing_windows[-1][-1]

            validation_ch0_rms_profile = [self.rms(ch0_data[window[0]:window[1]]) for window in validation_windows]
            validation_ch1_rms_profile = [self.rms(ch1_data[window[0]:window[1]]) for window in validation_windows]
            testing_ch0_rms_profile = [self.rms(ch0_data[window[0]:window[1]]) for window in testing_windows]
            testing_ch1_rms_profile = [self.rms(ch1_data[window[0]:window[1]]) for window in testing_windows]

            source_rms[source] = {
                'validation_ch0':validation_ch0_rms_profile,
                'validation_ch1':validation_ch1_rms_profile,
                'testing_ch0':testing_ch0_rms_profile,
                'testing_ch1':testing_ch1_rms_profile
                }
        
        sources = [s for s in self.SOURCES if s != "hum"]
        panels = [
            ("validation_ch0", "Validation RMS — Ch 0"),
            ("validation_ch1", "Validation RMS — Ch 1"),
            ("testing_ch0", "Testing RMS — Ch 0"),
            ("testing_ch1", "Testing RMS — Ch 1"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        for ax, (key, subtitle) in zip(axes.flat, panels):
            for source in sources:
                profile = source_rms[source][key]
                ax.plot(range(len(profile)), profile, linewidth=1.2, label=source)
            ax.set_title(subtitle)
            ax.set_xlabel("10s Window Indices")
            ax.set_ylabel("RMS (mV)")
            ax.legend(loc="upper right", fontsize="small")
            ax.grid(True)
        fig.suptitle("NSTDB 10s RMS Profiles by Split & Channel")
        plt.savefig('noise_rms_evaluation')

        return source_rms

    def create_clean_candidate_windows(self, dataset):
        windows = []
        ctr = 0
        for record in dataset:
            record_windows = []
            record_ecg_data = dataset[record]['ecg']
            L = len(record_ecg_data)
            # create 10s window indices 
            window_indices = []
            ind_counter = 0
            while ind_counter <= L - self.WIN_SEC * self.FS:
                window_indices.append([ind_counter, ind_counter + self.WIN_SEC * self.FS])
                ind_counter = window_indices[-1][-1]
            ctr += len(window_indices)
            for window in window_indices:
                windows.append(
                    {"record" : record,
                    "indices" : window, 
                    "ecg" : record_ecg_data[window[0]:window[1]]}
                )
        if len(windows) != ctr:
            raise ValueError("some bullshit is happening")
        return windows
    
    def gate_a(self, window_dataset):
        pass
        


x = DataPrep("testprep.cfg")