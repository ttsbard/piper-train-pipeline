#!/usr/bin/env python3
"""Export a Piper checkpoint while applying the same legacy-checkpoint patch."""

import torch

VALID_HPARAMS = {
    'batch_size', 'sample_rate', 'num_symbols', 'num_speakers', 'resblock',
    'resblock_kernel_sizes', 'resblock_dilation_sizes', 'upsample_rates',
    'upsample_initial_channel', 'upsample_kernel_sizes', 'filter_length',
    'hop_length', 'win_length', 'mel_channels', 'mel_fmin', 'mel_fmax',
    'inter_channels', 'hidden_channels', 'filter_channels', 'n_heads',
    'n_layers', 'kernel_size', 'p_dropout', 'n_layers_q', 'use_spectral_norm',
    'gin_channels', 'use_sdp', 'segment_size', 'learning_rate',
    'learning_rate_d', 'betas', 'betas_d', 'eps', 'lr_decay', 'lr_decay_d',
    'init_lr_ratio', 'warmup_epochs', 'c_mel', 'c_kl', 'grad_clip',
    'vocoder_warmstart_ckpt', 'dataset'
}

original_load = torch.load


def patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    checkpoint = original_load(*args, **kwargs)
    if isinstance(checkpoint, dict) and isinstance(
        checkpoint.get('hyper_parameters'), dict
    ):
        hparams = checkpoint['hyper_parameters']
        for key in list(hparams):
            if key not in VALID_HPARAMS:
                del hparams[key]
    return checkpoint


torch.load = patched_load

from piper.train.export_onnx import main  # noqa: E402

if __name__ == '__main__':
    main()
