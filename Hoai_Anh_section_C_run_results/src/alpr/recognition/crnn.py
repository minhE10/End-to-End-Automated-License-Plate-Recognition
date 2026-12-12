"""CRNN and greedy decoder for the pinned CCPD charset."""
import itertools

import numpy as np
import torch
from torch import nn

from alpr.data.charset import TOKENS
from alpr.data.preprocessing import preprocess_crop


class CRNN(nn.Module):
    def __init__(self, batch_norm=False):
        super().__init__()
        layers = []
        channels = 1
        for width, pool in [(64, 2), (128, 2), (256, (2, 1)), (256, (2, 1))]:
            layers.append(nn.Conv2d(channels, width, 3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(width))
            layers.extend([nn.ReLU(), nn.MaxPool2d(pool)])
            channels = width
        layers.extend([nn.Conv2d(256, 256, (2, 1)), nn.ReLU()])
        self.cnn = nn.Sequential(*layers)
        self.sequence = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.head = nn.Linear(256, len(TOKENS))

    def inference_state(self):
        """Fold training-time normalization into Conv2d for the standard inference architecture."""
        if self.training:
            raise ValueError('Switch to eval mode before exporting')
        if not any(isinstance(layer, nn.BatchNorm2d) for layer in self.cnn):
            return self.state_dict()
        layers = []
        for layer in self.cnn:
            if isinstance(layer, nn.BatchNorm2d):
                layers[-1] = nn.utils.fuse_conv_bn_eval(layers[-1], layer)
            else:
                layers.append(layer)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith('cnn.')}
        state.update({'cnn.' + k: v for k, v in nn.Sequential(*layers).state_dict().items()})
        return state

    def forward(self, x):
        sequence = self.cnn(x).squeeze(2).transpose(1, 2)
        output, _ = self.sequence(sequence)
        return self.head(output).float().log_softmax(-1)


def decode(output):
    paths = output.argmax(-1).tolist()
    return [''.join(TOKENS[i] for i, _ in itertools.groupby(path) if i) for path in paths]


def crop_tensor(pixels, variant):
    if variant == 'clahe':
        import cv2
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        gray = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
        pixels = np.repeat(gray[:, :, None], 3, axis=2)
    return torch.from_numpy(preprocess_crop(pixels))
