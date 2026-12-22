import configparser
from pathlib import Path
import json
import wfdb
from collections import Counter
import numpy as np
from matplotlib import pyplot as plt
#from scipy.signal import medfilt
from scipy import signal, interpolate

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
        self.VALIDATION_NOISE_SPLIT: dict | None = None
        self.TESTING_NOISE_SPLIT: dict | None = None
        self.MAINS_HZ = 60

        self.read_constants()
        validation_dataset = self.load_mitdb_data(self.VALIDATION_SET)
        testing_dataset = self.load_mitdb_data(self.TESTING_SET)
        self.generate_master_noise_source_ranges()
        #self.eval_noise_source_ranges()
        """validation_windows = self.create_clean_candidate_windows(validation_dataset)
        validation_gate_a_passed = self.gate_a(validation_windows, validation_dataset)
        validation_gate_b_passed = self.gate_b(validation_gate_a_passed, validation_dataset)
        validation_gate_c_passed = self.gate_c(validation_gate_b_passed, validation_dataset)
        validation_qrs_measured_windows = self.measure_qrs_power(validation_gate_c_passed, validation_dataset)
        validation_gate_d_passed = self.gate_d(validation_qrs_measured_windows, validation_dataset)
        print(len(validation_windows), len(validation_gate_a_passed), len(validation_gate_b_passed), len(validation_gate_c_passed), len(validation_gate_d_passed))
        self.inspect_windows(validation_qrs_measured_windows, validation_dataset)        
        """
        #self.create_ecg_windows("testing", testing_dataset)
        self.prep_noise_splits()
        print(self.NOISE_SOURCE_RANGES)

    def _record_path(self, rec: str) -> str:
        return str(self.mitdb_path / str(rec))

    def _db_ratio(self, a, b, is_power: bool = True):
        if is_power:
            scale = 10
        else:
            scale = 20
        return scale * np.log10(a / b)

    def _power_to_db(power, eps: float = 1e-30):
        """Power ratio to decibels: 10 * log10(power)."""
        p = np.asarray(power, dtype=np.float64)
        return 10.0 * np.log10(np.maximum(p, eps))

    def _snr_db(signal_power, noise_power, eps: float = 1e-30):
        """SNR in dB from signal and noise powers."""
        s = np.asarray(signal_power, dtype=np.float64)
        n = np.asarray(noise_power, dtype=np.float64)
        return 10.0 * np.log10(np.maximum(s, eps) / np.maximum(n, eps))

    def resolve_lead_channel(self, rec: str) -> tuple[int, wfdb.Record | wfdb.Header]:
        target = (self.LEAD or "").strip().strip('"').upper()
        assert(target == "MLII")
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
    
    def _make_notch_filter(f0: float, fs: float, q: float = 30.0):
        """Return transfer-function coefficients (b, a) for a 2nd-order IIR notch."""
        return signal.iirnotch(w0=f0, Q=q, fs=fs)

    def _apply_zero_phase_notches(z, fs: float, freqs=[60.0, 120.0], q: float = 30.0):
        """Apply zero-phase IIR notch filters sequentially to a 1D float64 array."""
        y = z.copy()
        for f0 in freqs:
            b, a = make_notch_filter(f0, fs=fs, q=q)
            y = signal.filtfilt(b, a, y, padlen=min(len(y) - 1, 3 * max(len(a), len(b))))
        return y

    def prep_noise_splits(self):
        if self.NOISE_SOURCE_RANGES is None:
            self.generate_master_noise_source_ranges()

        validation_noise_split = {}
        testing_noise_split = {}
        nperseg = 1024
        search_range = 5  # Hz
        target_freqz = [self.MAINS_HZ, self.MAINS_HZ * 2]  # Hz
        for source in self.NOISE_SOURCE_RANGES:
            hdr = wfdb.rdheader(self._noise_record_path(source))
            sig_names = hdr.sig_name
            L = hdr.sig_len
            source_path = self._noise_record_path(source)
            rec_data_ch0 = wfdb.rdrecord(source_path, sampto=L, channels=[0])
            rec_data_ch1 = wfdb.rdrecord(source_path, sampto=L, channels=[1])
            ch0_raw = np.asarray(rec_data_ch0.p_signal, dtype=np.float64).flatten()
            ch1_raw = np.asarray(rec_data_ch1.p_signal, dtype=np.float64).flatten()
            splits = (
                (
                    "validation",
                    self.NOISE_SOURCE_RANGES[source]["validation_start"],
                    self.NOISE_SOURCE_RANGES[source]["validation_end"],
                    validation_noise_split,
                ),
                (
                    "test",
                    self.NOISE_SOURCE_RANGES[source]["testing_start"],
                    self.NOISE_SOURCE_RANGES[source]["testing_end"],
                    testing_noise_split,
                ),
            )
            for split_name, start_idx, end_idx, out_dict in splits:
                ch_data_arr = [ch0_raw[start_idx:end_idx].copy(), ch1_raw[start_idx:end_idx].copy(),]
                ch_out_data_arr = []
                notch_applied = []

                # remove powerline hum [60, 120 Hz spikes]
                for ch_data in ch_data_arr:
                    ch_f, ch_Pxx = signal.welch(ch_data, fs=self.FS, window="hann", nperseg=nperseg)
                    delta_f = self.FS / nperseg
                    applied_freqs = []
                    cur_ch_data = ch_data
                    for freq in target_freqz:
                        target_freq_ind = int(freq // delta_f)
                        search_offset_inds = int(search_range // delta_f)
                        lo = max(0, target_freq_ind - search_offset_inds)
                        hi = min(len(ch_Pxx), target_freq_ind + search_offset_inds)
                        local_idx = target_freq_ind - lo
                        Pxx_neighborhood = ch_Pxx[lo:hi]
                        neighborhood_median = np.median(np.delete(Pxx_neighborhood, local_idx))
                        assert ch_Pxx[target_freq_ind] == Pxx_neighborhood[local_idx]
                        prominence = self._db_ratio(ch_Pxx[target_freq_ind], neighborhood_median)
                        if prominence > 10:
                            cur_ch_data = self._apply_zero_phase_notches(cur_ch_data, fs=self.FS, freqs=[freq], q=30)
                            applied_freqs.append(freq)
                            print("alert: notch was applied ruh roh to remove powerline hum in noise prep (def prep_noise_splits)")
                    ch_out_data_arr.append(cur_ch_data)
                    notch_applied.append(applied_freqs)
                ch0_data, ch1_data = ch_out_data_arr[0], ch_out_data_arr[1]

                # removing mean (z <- z - mean(z))
                ch0_data = ch0_data - np.mean(ch0_data)
                ch1_data = ch1_data - np.mean(ch1_data)

                # RMS normalization (z <- z / rms(z))
                sigma_split_ch0 = self.rms(ch0_data)
                ch0_data = ch0_data / sigma_split_ch0
                sigma_split_ch1 = self.rms(ch1_data)
                ch1_data = ch1_data / sigma_split_ch1

                out_dict[source] = {
                    "bounds": (start_idx, end_idx),
                    "z_split": np.stack([ch0_data, ch1_data], axis=0),
                    "sigma_split": [sigma_split_ch0, sigma_split_ch1],
                    "notch_applied": notch_applied,
                }

        self.validation_noise_split = validation_noise_split
        self.testing_noise_split = testing_noise_split
        return validation_noise_split, testing_noise_split

    def draw_noise_piece(self, source: str, split_pool: dict, rms_floor: float = 0.25):

        N = int(round(self.WIN_SEC * self.FS))
        max_redraws = 20
        entry = split_pool[source]
        z_split = entry["z_split"] # (2, M), float64, unit-RMS per split
        a, b = entry["bounds"] # global [a, b)
        M = b - a

        if z_split.shape[1] != M:
            raise ValueError(f"Bounds mismatch for '{source}': bounds=({a}, {b}) -> {M}, " f"z_split has length {z_split.shape[1]}.")
        if M < N:
            raise ValueError(f"Noise split '{source}' too short ({M}) for window ({N}).")

        near_silent_fallback = False
        redraws = 0

        for attempt in range(max_redraws + 1):
            ch = int(np.random.Generator.integers(0, 2))
            start = int(np.random.Generator.integers(a, b - N + 1))  # inclusive upper bound
            local_start = start - a
            u = z_split[ch, local_start : local_start + N].copy()

            u_centered = u - np.mean(u)
            piece_rms = float(self.rms(u_centered))

            if piece_rms >= rms_floor and np.isfinite(u_centered).all():
                meta = {
                    "source": source,
                    "channel": ch,
                    "start": start,
                    "local_start": local_start,
                    "length": N,
                    "win_sec": float(self.WIN_SEC),
                    "piece_rms_pre_center": float(self.rms(u)),
                    "piece_rms_centered": piece_rms,
                    "redraws": redraws,
                    "near_silent_fallback": False,
                }
                return u_centered, meta

            if attempt < max_redraws:
                redraws += 1
            else:
                near_silent_fallback = True
                meta = {
                    "source": source,
                    "channel": ch,
                    "start": start,
                    "local_start": local_start,
                    "length": N,
                    "win_sec": float(self.WIN_SEC),
                    "piece_rms_pre_center": float(self.rms(u)),
                    "piece_rms_centered": piece_rms,
                    "redraws": redraws,
                    "near_silent_fallback": True,
                }
                return u_centered, meta
    
    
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

    def create_clean_candidate_windows(self, dataset) -> list:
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
                    "ecg" : record_ecg_data[window[0]:window[1]],
                    "ch" : dataset[record]['ch']}
                )
        if len(windows) != ctr:
            raise ValueError("some bullshit is happening")
        return windows
    
    def gate_a(self, window_dataset: list, record_dataset: dict) -> list:
        """Find where annotator explicitly flagged channel as noisy/unreadable."""
        bad_mask_cache: dict[tuple[str, int], np.ndarray] = {}
        clean_windows = []

        for window in window_dataset:
            record_name = window["record"]
            ch = window["ch"]
            assert 0 <= ch < 4, f"Invalid MLII channel {ch} for record {record_name}"

            cache_key = (record_name, ch)
            if cache_key not in bad_mask_cache:
                record_length = len(record_dataset[record_name]["ecg"])
                bad_mask = np.zeros(record_length, dtype=bool)
                prev = 0
                current_bad = False

                record_path = self._record_path(record_name)
                ann = wfdb.rdann(record_path, "atr")
                tilde_events = [
                    (int(sample), int(subtype) & 0xFF, aux)
                    for sample, sym, subtype, aux in zip(
                        ann.sample, ann.symbol, ann.subtype, ann.aux_note
                    )
                    if sym == "~"
                ]
                mask = (1 << ch) | (1 << (ch + 4))

                for sample, subtype_u8, _aux in sorted(tilde_events, key=lambda e: e[0]):
                    s = min(max(int(sample), 0), record_length)
                    if s > prev:
                        bad_mask[prev:s] = current_bad
                        prev = s
                    current_bad = (subtype_u8 & mask) != 0

                if prev < record_length:
                    bad_mask[prev:] = current_bad

                bad_mask_cache[cache_key] = bad_mask

            mask_arr = bad_mask_cache[cache_key]
            start = int(window["indices"][0])
            end = int(window["indices"][1])
            assert 0 <= start <= end <= len(mask_arr), (
                f"Window span [{start}, {end}) out of bounds for {record_name} (len={len(mask_arr)})"
            )

            gate_a_pass = not bool(mask_arr[start:end].any())
            window["gate_A"] = gate_a_pass
            if gate_a_pass:
                clean_windows.append(window)

        return clean_windows
            
    def gate_b(self, window_dataset: list, record_dataset: dict) -> list:
        """Reject windows overlapping VFL episodes or ! / | artifact annotations."""
        bad_mask_cache: dict[str, np.ndarray] = {}
        clean_windows = []

        for window in window_dataset:
            record_name = window["record"]

            if record_name not in bad_mask_cache:
                record_length = len(record_dataset[record_name]["ecg"])
                bad_mask = np.zeros(record_length, dtype=bool)

                ann = wfdb.rdann(self._record_path(record_name), "atr")
                events = sorted(
                    zip(ann.sample, ann.symbol, ann.aux_note),
                    key=lambda item: int(item[0]),
                )

                vfl_start: int | None = None
                vfl_source: str | None = None  # "bracket" or "plus"

                for sample, sym, aux in events:
                    s = min(max(int(sample), 0), record_length)
                    aux_str = (aux or "").strip()

                    if sym in ("!", "|") and s < record_length:
                        bad_mask[s] = True

                    elif sym == "[":
                        vfl_start = s
                        vfl_source = "bracket"

                    elif sym == "]":
                        if vfl_start is not None:
                            end_s = min(s + 1, record_length)
                            if end_s > vfl_start:
                                bad_mask[vfl_start:end_s] = True
                        vfl_start = None
                        vfl_source = None

                    elif sym == "+":
                        if aux_str.startswith("(VFL"):
                            if vfl_start is None:
                                vfl_start = s
                                vfl_source = "plus"
                        elif vfl_source == "plus" and vfl_start is not None:
                            if s > vfl_start:
                                bad_mask[vfl_start:s] = True
                            vfl_start = None
                            vfl_source = None

                if vfl_start is not None and vfl_start < record_length:
                    bad_mask[vfl_start:record_length] = True

                bad_mask_cache[record_name] = bad_mask

            mask_arr = bad_mask_cache[record_name]
            start = int(window["indices"][0])
            end = int(window["indices"][1])
            assert 0 <= start <= end <= len(mask_arr), (
                f"Window span [{start}, {end}) out of bounds for {record_name} (len={len(mask_arr)})"
            )

            gate_b_pass = not bool(mask_arr[start:end].any())
            window["gate_B"] = gate_b_pass
            if gate_b_pass:
                clean_windows.append(window)

        return clean_windows
        
    def gate_c(self, window_dataset: list, record_dataset: dict) -> list:
        """Count AAMI beats inside each window; reject if fewer than self.MIN_BEATS."""
        beat_cache: dict[str, np.ndarray] = {}
        clean_windows = []

        for window in window_dataset:
            record_name = window["record"]

            if record_name not in beat_cache:
                rec_entry = record_dataset[record_name]
                if "beats" in rec_entry:
                    beats = np.asarray(rec_entry["beats"], dtype=np.int64)
                else:
                    record_length = len(rec_entry["ecg"])
                    ann = wfdb.rdann(self._record_path(record_name), "atr")
                    beats = np.array(
                        [
                            int(s)
                            for s, sym in zip(ann.sample, ann.symbol)
                            if sym in AAMI_MAP and 0 <= int(s) < record_length
                        ],
                        dtype=np.int64,
                    )
                beats = np.sort(beats)
                beat_cache[record_name] = beats

            beats = beat_cache[record_name]
            start = int(window["indices"][0])
            end = int(window["indices"][1])

            left = int(np.searchsorted(beats, start, side="left"))
            right = int(np.searchsorted(beats, end, side="left"))
            beat_count = right - left

            gate_c_pass = beat_count >= self.MIN_BEATS
            window["beat_count"] = beat_count
            window["gate_C"] = gate_c_pass
            if gate_c_pass:
                clean_windows.append(window)

        return clean_windows

    def kernel_size_med_filt(self, time_period_ms, fs = None) -> int:
        # kernel size = round to odd( (duration(ms) / 1000) * fs )        
        if not fs:
            fs = self.FS
        sz = fs * time_period_ms / 1000
        if sz % 2 == 1:
            return int(sz)
        else:
            return int(sz + 1)

    def estimate_baseline(self, sample: np.ndarray, beats_pad: np.ndarray, kernel1_sz: int, kernel2_sz: int, pr_start_ms: float = 100.0, pr_end_ms: float = 60.0, lpf_hz: float = 0.7,) -> tuple[np.ndarray, str]:
        """Estimate baseline wander using a
         cubic spline through per-beat PR-segment
        isoelectric points (median of [r - 100 ms, r - 60 ms]). Falls back to a
        zero-phase 0.7 Hz low-passed 2-stage median filter if < 4 knots are available.
        """
        n = len(sample)
        lo_off = int(round(pr_start_ms / 1000.0 * self.FS))  # ~36 samples @ 360 Hz
        hi_off = int(round(pr_end_ms / 1000.0 * self.FS))    # ~22 samples @ 360 Hz

        knots_x = []
        knots_y = []
        for r in beats_pad:
            a = int(r - lo_off)
            b = int(r - hi_off) + 1
            if a >= 0 and b <= n and b > a:
                knots_x.append(0.5 * (a + b - 1))
                knots_y.append(float(np.median(sample[a:b])))

        if len(knots_x) >= 4:
            knots_x = np.asarray(knots_x, dtype=np.float64)
            knots_y = np.asarray(knots_y, dtype=np.float64)
            # Ensure strictly increasing knot positions
            order = np.argsort(knots_x)
            knots_x, knots_y = knots_x[order], knots_y[order]
            uniq_mask = np.concatenate(([True], np.diff(knots_x) > 0))
            knots_x, knots_y = knots_x[uniq_mask], knots_y[uniq_mask]

            if knots_x.size >= 4:
                cs = interpolate.CubicSpline(knots_x, knots_y, bc_type="natural", extrapolate=True)
                baseline = cs(np.arange(n, dtype=np.float64))
                # Clamp edge extrapolation so boundary segments can't blow up
                baseline = np.clip(baseline, float(np.min(knots_y)), float(np.max(knots_y)))
                return baseline, "pr_spline"

        # Fallback: 2-stage median smoothed by zero-phase 0.7 Hz Butterworth low-pass
        base = signal.medfilt(sample, kernel_size=kernel1_sz)
        base = signal.medfilt(base, kernel_size=kernel2_sz)
        sos_lp = signal.butter(N=2, Wn=lpf_hz, fs=self.FS, btype="lowpass", output="sos")
        return signal.sosfiltfilt(sos_lp, base), "medfilt_lpf"

    def gate_d(self, window_dataset: list, record_dataset: dict) -> list:
        """Filter windows using Step 4 QRS signal power P_s and HF+hum SNR (>= CLEAR_SNR_MIN_DB),
        plus a secondary baseline-wander SNR cap (>= 10 dB). Baseline wander (P_bw0) is
        retained for split-level top-5% outlier rejection after split assignment.
        """
        clean_windows = []
        PADDING_PERIOD = 2
        KERNEL1_PERIOD_MS = 200
        KERNEL2_PERIOD_MS = 600
        R_WINDOW_MS = 100  # 100 ms
        WANDER_SNR_MIN_DB = 10.0

        # kernel 1 - 200 ms, kernel 2 - 600 ms
        kernel1_sz = self.kernel_size_med_filt(KERNEL1_PERIOD_MS)
        kernel2_sz = self.kernel_size_med_filt(KERNEL2_PERIOD_MS)

        sos = signal.butter(N=4, Wn=40, fs=self.FS, btype="highpass", output="sos")

        sig_P_s = []
        sig_P_bw0 = []
        sig_P_hf0 = []
        sig_P_hum0 = []
        window_snrs = []

        for window in window_dataset:
            record_name = window["record"]
            record_length = len(record_dataset[record_name]["ecg"])

            if (
                window["indices"][0] < PADDING_PERIOD * self.FS
                or window["indices"][1] > record_length - PADDING_PERIOD * self.FS
            ):
                window["snr_self_db"] = np.nan
                window["wander_snr_db"] = np.nan
                window["gate_D_snr"] = False
                window["gate_D_wander_ratio"] = False
                window["gate_D"] = False
                continue

            padding_window = (
                window["indices"][0] - PADDING_PERIOD * self.FS,
                window["indices"][1] + PADDING_PERIOD * self.FS,
            )
            sample = record_dataset[record_name]["ecg"][padding_window[0] : padding_window[1]]
            crop_start = window["indices"][0] - padding_window[0]
            crop_end = crop_start + (window["indices"][1] - window["indices"][0])

            # P_bw0 = baseline wander power - 2 stage medfilt
            beats_all = np.asarray(record_dataset[record_name].get("beats", []), dtype=np.int64)
            lo_pad = np.searchsorted(beats_all, padding_window[0], side="left")
            hi_pad = np.searchsorted(beats_all, padding_window[1], side="right")
            beats_pad = beats_all[lo_pad:hi_pad] - padding_window[0]
            baseline_estimate, baseline_method = self.estimate_baseline(sample,beats_pad, kernel1_sz, kernel2_sz)
            window["baseline_method"] = baseline_method
            baseline_win = baseline_estimate[crop_start:crop_end]
            P_bw0 = float(np.var(baseline_win))

            # P_hf0 = high frequency power
            hf_signal = sample - baseline_estimate
            hf_signal = signal.sosfiltfilt(sos, hf_signal)
            hf_signal = hf_signal[crop_start:crop_end]

            # Mask out +/-100 ms around every R peak (including edge-adjacent peaks)
            peak_guard = int(round(R_WINDOW_MS / 1000 * self.FS))
            assert peak_guard == 36
            beats = np.asarray(record_dataset[record_name].get("beats", []), dtype=np.int64)
            lo = np.searchsorted(beats, window["indices"][0] - peak_guard, side="left")
            hi = np.searchsorted(beats, window["indices"][1] + peak_guard, side="right")
            local_beats = beats[lo:hi] - window["indices"][0]

            win_len = window["indices"][1] - window["indices"][0]
            hf_mask = np.ones(win_len, dtype=bool)
            if local_beats.size > 0:
                idx = np.arange(win_len, dtype=np.int64)
                near_peak = np.any(np.abs(idx[:, None] - local_beats[None, :]) <= peak_guard, axis=1)
                hf_mask = ~near_peak

            P_hf0 = float(np.mean(hf_signal[hf_mask] ** 2)) if np.any(hf_mask) else np.nan

            # P_hum0 = mains hum power (welch PSD over 59-61 Hz and 119-121 Hz)
            raw_win = sample[crop_start:crop_end]
            detrended_win = raw_win - baseline_win
            nperseg = min(1024, len(detrended_win))
            freqs, psd = signal.welch(detrended_win, fs=self.FS, window="hann", nperseg=nperseg)
            hum_mask = ((freqs >= 59.0) & (freqs <= 61.0)) | ((freqs >= 119.0) & (freqs <= 121.0))
            if np.any(hum_mask):
                P_hum0 = float(np.trapezoid(psd[hum_mask], freqs[hum_mask]))
            else:
                P_hum0 = 0.0

            # Final SNR calculation (Method 2: Step 4 P_s, HF + hum only)
            P_s = float(window["P_s"])
            noise_power = P_hf0 + P_hum0
            if (
                np.isfinite(P_s)
                and P_s > 0.0
                and np.isfinite(noise_power)
                and noise_power > 0.0
            ):
                window_snr = float(10.0 * np.log10(P_s / noise_power))
            else:
                window_snr = -np.inf

            # Secondary baseline-wander ratio check
            if np.isfinite(P_s) and P_s > 0.0 and np.isfinite(P_bw0) and P_bw0 > 0.0:
                wander_snr_db = float(10.0 * np.log10(P_s / P_bw0))
            else:
                wander_snr_db = -np.inf

            wander_ok = bool(wander_snr_db >= WANDER_SNR_MIN_DB)
            snr_ok = bool(window_snr >= self.CLEAR_SNR_MIN_DB)

            sig_P_s.append(P_s)
            sig_P_bw0.append(P_bw0)
            sig_P_hf0.append(P_hf0)
            sig_P_hum0.append(P_hum0)
            window_snrs.append(window_snr)

            window["ecg_raw"] = raw_win
            window["ecg_clean"] = detrended_win
            window["P_bw0"] = P_bw0
            window["P_hf0"] = P_hf0
            window["P_hum0"] = P_hum0
            window["snr_self_db"] = window_snr
            window["wander_snr_db"] = wander_snr_db
            window["gate_D_snr"] = snr_ok
            window["gate_D_wander_ratio"] = wander_ok
            window["beats_in_win"] = local_beats[(local_beats >= 0) & (local_beats < win_len)]
            window["n_beats_win"] = int(window["beats_in_win"].size)
            iqr_ratio = (
                float(window["amp_iqr_mv"]) / float(window["A_qrs_mv"])
                if window.get("A_qrs_mv", 0) and float(window["A_qrs_mv"]) > 0
                else np.nan
            )
            window["iqr_ratio"] = iqr_ratio
            window["gate_D"] = bool(snr_ok and wander_ok)

            if window["gate_D"]:
                clean_windows.append(window)

        if window_snrs:
            import matplotlib.pyplot as plt

            metrics = [
                ("P_s (Step 4 A^2/8)", sig_P_s, True),
                ("P_bw0 (baseline var)", sig_P_bw0, True),
                ("P_hf0 (HF >40 Hz power)", sig_P_hf0, True),
                ("P_hum0 (59-61 / 119-121 Hz)", sig_P_hum0, True),
                ("SNR_self HF+hum (dB)", window_snrs, False),
            ]

            fig, axes = plt.subplots(2, 3, figsize=(14, 7))
            axes = axes.ravel()

            for ax, (title, vals, use_log) in zip(axes, metrics):
                arr = np.asarray(vals, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if use_log:
                    arr = arr[arr > 0]
                    bins = (
                        np.logspace(np.log10(arr.min()), np.log10(arr.max()), 30)
                        if arr.size
                        else 30
                    )
                    ax.hist(arr, bins=bins)
                    ax.set_xscale("log")
                else:
                    ax.hist(arr, bins=30)
                    ax.axvline(self.CLEAR_SNR_MIN_DB, color="r", linestyle="--", label=f"{self.CLEAR_SNR_MIN_DB} dB gate")
                    ax.legend()
                ax.set_title(title)
                ax.set_ylabel("Windows")

            axes[-1].axis("off")
            fig.tight_layout()
            plt.savefig("histograms_gateD")

        return clean_windows

    def measure_qrs_power(
        self,
        window_dataset: list,
        record_dataset: dict,
        qrs_half_ms: float = 60.0,
        min_beats: int = 4,
        prefer_normal_beats: bool = False,
    ) -> list:
        """Measure per-window QRS peak-to-peak amplitude and signal power (P_s = A^2 / 8)
        on raw MLII signal x for windows passing Gates A-C, before Gate D.

        Also computes whole-window waveform power P_x = mean((x - mean(x))^2) and
        attaches audit metadata to each kept window.
        """
        normal_symbols = {"N", "L", "R", "e", "j"}

        h = int(round(qrs_half_ms * self.FS / 1000.0))
        kept_windows = []

        for window in window_dataset:
            start, end = int(window["indices"][0]), int(window["indices"][1])
            n_samples = end - start

            record_name = window["record"]
            rec = record_dataset[record_name]
            ecg = np.asarray(rec["ecg"], dtype=np.float64)

            if start < 0 or end > len(ecg) or n_samples <= 0:
                window["gate_C"] = False
                continue

            seg = ecg[start:end]
            p_x = float(np.mean((seg - np.mean(seg)) ** 2))

            beats = np.asarray(rec.get("beats", []), dtype=np.int64)
            symbols = rec.get("beat_symbols")

            # Keep beat indices strictly inside [start, end) with full +/-h support
            in_win = (beats >= start) & (beats < end)
            win_beats = beats[in_win]
            win_syms = (
                [symbols[i] for i in np.flatnonzero(in_win)]
                if symbols is not None
                else None
            )

            valid_mask = (win_beats - h >= start) & (win_beats + h < end)
            meas_beats = win_beats[valid_mask]
            meas_syms = (
                [win_syms[i] for i in np.flatnonzero(valid_mask)]
                if win_syms is not None
                else None
            )

            if prefer_normal_beats and meas_syms is not None:
                n_beats = np.array(
                    [r for r, s in zip(meas_beats, meas_syms) if s in normal_symbols],
                    dtype=np.int64,
                )
                if n_beats.size >= min_beats:
                    meas_beats = n_beats

            n_measured = int(meas_beats.size)
            if n_measured < min_beats:
                window["gate_C"] = False
                window["n_beats_measured"] = np.int16(n_measured)
                continue

            amps = np.empty(n_measured, dtype=np.float64)
            for idx, r in enumerate(meas_beats):
                lo = int(r - h)
                hi = int(r + h) + 1  # inclusive of r + h
                patch = ecg[lo:hi]
                amps[idx] = float(np.max(patch) - np.min(patch))

            a_qrs = float(np.median(amps))
            p_s = (a_qrs ** 2) / 8.0
            q75, q25 = np.percentile(amps, [75.0, 25.0])
            amp_iqr = float(q75 - q25)

            if not (0.2 <= a_qrs <= 5.0):
                window["qrs_amp_out_of_range"] = True

            window["A_qrs_mv"] = np.float32(a_qrs)
            window["P_s"] = np.float64(p_s)
            window["P_x"] = np.float64(p_x)
            window["n_beats_measured"] = np.int16(n_measured)
            window["amp_iqr_mv"] = np.float32(amp_iqr)
            window["iqr_ratio_flag"] = bool(a_qrs > 0 and (amp_iqr / a_qrs) > 0.5)

            kept_windows.append(window)

        return kept_windows

    def inspect_windows(self, window_dataset: list, record_dataset: dict, out_prefix: str = "gateD_audit", max_examples: int = 6, r_window_ms: float = 100.0, seed: int = 0, ) -> dict:
        """Inspect Gate D decisions, wander vs. HF+hum SNR, per-record pass rates,
        and sample 10 s traces for rejected and high-IQR-ratio windows.
        """
        if not window_dataset:
            return {"n_total": 0, "n_passed": 0, "n_rejected": 0}

        rng = np.random.default_rng(seed)
        peak_guard = int(round(r_window_ms / 1000.0 * self.FS))

        evaluated = [w for w in window_dataset if "snr_self_db" in w]
        passed = [w for w in evaluated if w.get("gate_D", False)]
        rejected = [w for w in evaluated if not w.get("gate_D", False)]

        # 1. Overview figure: SNR scatter + per-record pass rate
        fig, (ax_sc, ax_rec) = plt.subplots(1, 2, figsize=(14, 5))

        def _scatter_group(group, label, color, marker):
            if not group:
                return
            x = np.array([w.get("wander_snr_db", np.nan) for w in group], dtype=np.float64)
            y = np.array([w.get("snr_self_db", np.nan) for w in group], dtype=np.float64)
            m = np.isfinite(x) & np.isfinite(y)
            ax_sc.scatter(x[m], y[m], s=14, alpha=0.65, c=color, marker=marker, label=f"{label} (n={len(group)})")

        rej_snr_only = [w for w in rejected if not w.get("gate_D_snr", True)]
        rej_wander_only = [w for w in rejected if w.get("gate_D_snr", True) and not w.get("gate_D_wander_ratio", True)]
        seen_ids = {id(w) for w in rej_snr_only} | {id(w) for w in rej_wander_only}
        rej_other = [w for w in rejected if id(w) not in seen_ids]

        _scatter_group(passed, "Passed Gate D", "tab:green", "o")
        _scatter_group(rej_snr_only, "Failed HF+hum SNR", "tab:red", "x")
        _scatter_group(rej_wander_only, "Failed wander <10 dB", "tab:orange", "^")
        _scatter_group(rej_other, "Skipped / other", "0.5", "s")

        ax_sc.axhline(self.CLEAR_SNR_MIN_DB, color="tab:red", linestyle="--", linewidth=1.2, label=f"SNR gate ({self.CLEAR_SNR_MIN_DB} dB)")
        ax_sc.axvline(10.0, color="tab:orange", linestyle="--", linewidth=1.2, label="Wander cap (10 dB)")
        ax_sc.set_xlabel("Wander SNR: 10 log10(P_s / P_bw0) [dB]")
        ax_sc.set_ylabel("Gate SNR: 10 log10(P_s / (P_hf0 + P_hum0)) [dB]")
        ax_sc.set_title("Gate D Separation")
        ax_sc.legend(loc="lower right", fontsize=8)
        ax_sc.grid(True, alpha=0.25)

        by_rec = {}
        for w in evaluated:
            rec = w["record"]
            d = by_rec.setdefault(rec, [0, 0])
            d[1] += 1
            if w.get("gate_D", False):
                d[0] += 1

        recs = sorted(by_rec.keys())
        rates = [100.0 * by_rec[r][0] / max(by_rec[r][1], 1) for r in recs]
        ax_rec.barh(np.arange(len(recs)), rates, color="tab:blue", alpha=0.8)
        ax_rec.set_yticks(np.arange(len(recs)))
        ax_rec.set_yticklabels(recs, fontsize=8)
        ax_rec.set_xlim(0, 105)
        ax_rec.set_xlabel("Gate D pass rate (%)")
        ax_rec.set_title("Per-Record Pass Rate")
        ax_rec.grid(True, axis="x", alpha=0.25)

        fig.tight_layout()
        fig.savefig(f"{out_prefix}_overview.png", dpi=150)
        plt.close(fig)

        # Helper to render a contact sheet of 10 s traces
        def _plot_traces(windows_sub, title, filename):
            if not windows_sub:
                return
            n = min(len(windows_sub), max_examples)
            pick_idx = rng.choice(len(windows_sub), size=n, replace=False)
            chosen = [windows_sub[i] for i in pick_idx]

            fig, axes = plt.subplots(n, 1, figsize=(13, 2.4 * n), sharex=False)
            if n == 1:
                axes = [axes]

            for ax, w in zip(axes, chosen):
                rec_name = w["record"]
                start, end = int(w["indices"][0]), int(w["indices"][1])
                t = np.arange(end - start) / float(self.FS)

                raw = w.get("ecg_raw")
                clean = w.get("ecg_clean")
                if raw is None or clean is None:
                    raw = np.asarray(record_dataset[rec_name]["ecg"][start:end], dtype=np.float64)
                    clean = raw

                baseline = raw - clean
                ax.plot(t, raw, color="0.65", linewidth=0.8, label="raw")
                ax.plot(t, baseline, color="tab:orange", linewidth=1.0, linestyle="--", label="baseline")
                ax.plot(t, clean, color="tab:blue", linewidth=0.9, label="clean (detrended)")

                beats = w.get("beats_in_win")
                if beats is None:
                    all_beats = np.asarray(record_dataset[rec_name].get("beats", []), dtype=np.int64)
                    beats = all_beats[(all_beats >= start) & (all_beats < end)] - start
                beats = np.asarray(beats, dtype=np.int64)

                for b in beats:
                    lo = max(0.0, (b - peak_guard) / float(self.FS))
                    hi = min(t[-1] if len(t) else 0.0, (b + peak_guard) / float(self.FS))
                    ax.axvspan(lo, hi, color="tab:purple", alpha=0.12)
                if beats.size:
                    ax.scatter(beats / float(self.FS), clean[np.clip(beats, 0, len(clean) - 1)], s=16, color="tab:red", zorder=4, label="beats")

                iqr_ratio = w.get("iqr_ratio", np.nan)
                ax.set_title(
                    f"{rec_name} [{start}:{end}] | SNR={w.get('snr_self_db', np.nan):.1f} dB | "
                    f"W_SNR={w.get('wander_snr_db', np.nan):.1f} dB | P_bw0={w.get('P_bw0', np.nan):.2e} | "
                    f"P_hf0={w.get('P_hf0', np.nan):.2e} | P_hum0={w.get('P_hum0', np.nan):.2e} | "
                    f"IQR/A={iqr_ratio:.2f} | pass={w.get('gate_D')}",
                    fontsize=8.5,
                )
                ax.set_ylabel("mV")
                ax.grid(True, alpha=0.25)

            axes[0].legend(loc="upper right", ncol=4, fontsize=8)
            axes[-1].set_xlabel("Time within window (s)")
            fig.suptitle(title, fontsize=11)
            fig.tight_layout()
            fig.savefig(filename, dpi=150)
            plt.close(fig)

        # 2. Rejected windows trace sheet
        _plot_traces(rejected, "Rejected Gate D Windows (Sample)", f"{out_prefix}_rejected.png")

        # 3. Top IQR/A morphology outliers (across evaluated windows)
        ranked_iqr = sorted(
            [w for w in evaluated if np.isfinite(w.get("iqr_ratio", np.nan))],
            key=lambda w: w["iqr_ratio"],
            reverse=True,
        )
        _plot_traces(
            ranked_iqr[:max_examples],
            "Highest amp_iqr_mv / A_qrs_mv Windows",
            f"{out_prefix}_high_iqr.png",
        )

        return {
            "n_total": len(evaluated),
            "n_passed": len(passed),
            "n_rejected": len(rejected),
            "n_fail_snr": len(rej_snr_only),
            "n_fail_wander_ratio": len(rej_wander_only),
            "records_below_80pct": [r for r, rate in zip(recs, rates) if rate < 80.0],
        }

    def create_ecg_windows(self, split_name: str, dataset: dict,audit: bool = False) -> list[dict]:
        """Run the Step 3-4 pipeline for one split, stamp provenance,
        and return all Gate D survivors without capping per record.
        """
        windows = self.create_clean_candidate_windows(dataset)
        gate_a_passed = self.gate_a(windows, dataset)
        gate_b_passed = self.gate_b(gate_a_passed, dataset)
        gate_c_passed = self.gate_c(gate_b_passed, dataset)
        qrs_measured = self.measure_qrs_power(gate_c_passed, dataset)
        kept_windows = self.gate_d(qrs_measured, dataset)
        print(len(windows), len(gate_a_passed), len(gate_b_passed), len(gate_c_passed), len(kept_windows))

        for k, w in enumerate(kept_windows):
            w["split"] = split_name
            w["k"] = k
            w["start"] = int(w["indices"][0])
            w["kept"] = True

        if audit:
            self.inspect_windows(qrs_measured, dataset, out_prefix=f"gateD_audit_{split_name}")

        return kept_windows



x = DataPrep("testprep.cfg")