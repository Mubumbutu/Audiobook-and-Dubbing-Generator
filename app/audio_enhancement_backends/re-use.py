import json
import os
import sys
import traceback

import numpy as np
import soundfile as sf
import torch
import torchaudio


def status(message):
    print("[status] " + str(message), flush=True)


def progress(message):
    print("[progress] " + str(message), flush=True)


def make_even(value):
    value = int(round(value))
    return value if value % 2 == 0 else value + 1


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1, dtype=np.float32)
    return torch.from_numpy(mono).float().unsqueeze(0), int(sample_rate)


def prepare_stft(audio, sample_rate, cfg):
    from models.stfts import mag_phase_stft
    stft_cfg = cfg["stft_cfg"]
    model_cfg = cfg["model_cfg"]
    n_fft = make_even(stft_cfg["n_fft"] * sample_rate // stft_cfg["sampling_rate"])
    hop_size = make_even(stft_cfg["hop_size"] * sample_rate // stft_cfg["sampling_rate"])
    win_size = make_even(stft_cfg["win_size"] * sample_rate // stft_cfg["sampling_rate"])
    mag, phase, compressed = mag_phase_stft(
        audio, n_fft=n_fft, hop_size=hop_size, win_size=win_size,
        compress_factor=model_cfg["compress_factor"], center=True, addeps=False,
    )
    return mag, phase, (n_fft, hop_size, win_size, model_cfg["compress_factor"])


def inverse_stft(magnitude, phase, params):
    from models.stfts import mag_phase_istft
    n_fft, hop_size, win_size, compress_factor = params
    return mag_phase_istft(magnitude, phase, n_fft, hop_size, win_size, compress_factor)


def suppress_sweep_artifact(compressed_magnitude):
    linear_magnitude = torch.expm1(torch.relu(compressed_magnitude))
    zero_portion = torch.sum(linear_magnitude == 0, dim=1) / linear_magnitude.shape[1]
    silent_frames = (zero_portion > 0.5)[0]
    if torch.any(silent_frames):
        compressed_magnitude = compressed_magnitude.clone()
        compressed_magnitude[:, :, silent_frames] = 0
    return compressed_magnitude


def run_real_time(model, audio, sample_rate, cfg, options):
    mag, phase, params = prepare_stft(audio, sample_rate, cfg)
    with torch.inference_mode():
        enhanced_mag, enhanced_phase, _ = model(
            mag, phase,
            int(options.get("exit_layer", 6)),
            int(options.get("look_ahead_frames", 1)),
        )
        enhanced_mag = suppress_sweep_artifact(enhanced_mag)
        output = inverse_stft(enhanced_mag, enhanced_phase, params)
    if not torch.isfinite(output).all():
        raise RuntimeError("Real-time RE-USE produced non-finite audio samples.")
    return output


def run_nemotron(model, audio, sample_rate, cfg, options):
    mag, phase, params = prepare_stft(audio, sample_rate, cfg)
    with torch.inference_mode():
        enhanced_mag, enhanced_phase, _ = model(mag, phase)
        enhanced_mag = suppress_sweep_artifact(enhanced_mag)
        output = inverse_stft(enhanced_mag, enhanced_phase, params)
    if not torch.isfinite(output).all():
        raise RuntimeError("NemotronLabs RE-USE produced non-finite audio samples.")
    return output


def apply_bandwidth_extension(audio, source_rate, target_rate):
    target_rate = int(target_rate)

    allowed_rates = (
        8000,
        16000,
        22050,
        24000,
        32000,
        44100,
        48000,
    )

    if target_rate not in allowed_rates:
        raise ValueError(
            f"Unsupported Bandwidth Extension sample rate: {target_rate} Hz."
        )

    if int(source_rate) == target_rate:
        return audio, target_rate

    try:
        import librosa

        waveform = librosa.resample(
            audio.cpu().numpy(),
            orig_sr=int(source_rate),
            target_sr=target_rate,
            res_type="kaiser_best",
        )

        return (
            torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)),
            target_rate,
        )

    except Exception as librosa_error:
        try:
            resampled = torchaudio.functional.resample(
                audio.float(),
                int(source_rate),
                target_rate,
            )
            return resampled.float(), target_rate

        except Exception as fallback_error:
            raise RuntimeError(
                f"Bandwidth Extension failed. "
                f"librosa: {librosa_error}; "
                f"torchaudio: {fallback_error}"
            ) from fallback_error

def main(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    
    model_id = manifest["model_id"]
    model_dir = manifest["model_dir"]
    options = manifest.get("options", {})
    
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA RE-USE inference requires a CUDA-enabled NVIDIA GPU.")
    
    device = torch.device("cuda")
    sys.path.insert(0, model_dir)
    
    from utils.util import load_config, pad_or_trim_to_match
    config_path = os.path.join(model_dir, "config.json")
    cfg = load_config(config_path)
    
    if model_id == "nvidia/Real-time_RE-USE":
        from models.streaming_generator_SEMamba_time_d1_random_layer_ahead_sep_conv import SEMamba_decoder_list
        model = SEMamba_decoder_list.from_pretrained(model_dir, cfg=cfg).to(device)
        runner = run_real_time
    elif model_id == "nvidia/NVIDIA-NemotronLabs-RE-USE":
        from models.generator_SEMamba_time_d4 import SEMamba
        model = SEMamba.from_pretrained(model_dir, cfg=cfg).to(device)
        runner = run_nemotron
    else:
        raise ValueError("Unsupported NVIDIA RE-USE model: " + str(model_id))
    
    model.eval()
    status("NVIDIA model loaded. Processing input segments...")
    
    tasks = manifest.get("tasks", [])
    for position, task in enumerate(tasks, 1):
        try:
            audio, sample_rate = load_audio(task["input_path"])
            target_bwe_sr = options.get("bandwidth_extension_sr")
            
            if target_bwe_sr not in (None, ""):
                audio, sample_rate = apply_bandwidth_extension(
                    audio,
                    sample_rate,
                    target_bwe_sr,
                )
            
            enhanced = runner(
                model,
                audio.to(device),
                sample_rate,
                cfg,
                options,
            )
            
            enhanced = pad_or_trim_to_match(audio.to(device), enhanced, pad_value=1e-8)
            enhanced = enhanced.detach().float().cpu().squeeze(0).numpy()
            
            os.makedirs(os.path.dirname(task["output_path"]), exist_ok=True)
            sf.write(task["output_path"], enhanced, sample_rate, subtype="PCM_24")
            
        except Exception as exc:
            print(f"[error] Task {task.get('task_id', position)} failed: {exc}", file=sys.stderr, flush=True)
            
        progress(f"{position}/{len(tasks)} input segments processed")
        
    status("All chunks processed.")

if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:
        print("[error] " + str(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)
