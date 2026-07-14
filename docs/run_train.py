#!/usr/bin/env python3
import torch

# Допустимые гиперпараметры для конструктора VitsModel
valid_hparams = {
    'batch_size', 'sample_rate', 'num_symbols', 'num_speakers', 'resblock',
    'resblock_kernel_sizes', 'resblock_dilation_sizes', 'upsample_rates',
    'upsample_initial_channel', 'upsample_kernel_sizes', 'filter_length',
    'hop_length', 'win_length', 'mel_channels', 'mel_fmin', 'mel_fmax',
    'inter_channels', 'hidden_channels', 'filter_channels', 'n_heads',
    'n_layers', 'kernel_size', 'p_dropout', 'n_layers_q', 'use_spectral_norm',
    'gin_channels', 'use_sdp', 'segment_size', 'learning_rate', 'learning_rate_d',
    'betas', 'betas_d', 'eps', 'lr_decay', 'lr_decay_d', 'init_lr_ratio',
    'warmup_epochs', 'c_mel', 'c_kl', 'grad_clip', 'vocoder_warmstart_ckpt',
    'dataset'
}

# Сохраняем оригинальную функцию torch.load
_orig_load = torch.load

# Подменяем её, отключая weights_only и отфильтровывая старые hparams
def custom_load(*args, **kwargs):
    if 'weights_only' in kwargs:
        kwargs['weights_only'] = False
    
    ckpt = _orig_load(*args, **kwargs)
    
    # Если загружается чекпоинт, чистим его гиперпараметры от устаревших ключей
    if isinstance(ckpt, dict) and 'hyper_parameters' in ckpt:
        hparams = ckpt['hyper_parameters']
        if hasattr(hparams, 'keys'):
            keys_to_remove = [k for k in list(hparams.keys()) if k not in valid_hparams]
            for k in keys_to_remove:
                try:
                    del hparams[k]
                except Exception:
                    pass
                    
    return ckpt

torch.load = custom_load

# Запускаем оригинальный скрипт обучения Piper
from piper.train.__main__ import main

if __name__ == "__main__":
    main()
