import torch
import torch.nn as nn

class HouseNumberCNN(nn.Module):
    """
    Улучшенная архитектура CNN для SVHN как в Tensorflow-версии — глубже, шире, больше batchnorm и dropout.
    """
    def __init__(self, num_digits=5, input_channels=1):
        super().__init__()
        self.num_digits = num_digits

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 48, 5, padding=2),  # 64x64xC -> 64x64x48
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, padding=0),  # 64x64 -> 32x32

            nn.Conv2d(48, 64, 5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=1, padding=0),  # 32x32 -> 31x31

            nn.Conv2d(64, 128, 5, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, padding=0),  # 31x31 -> 15x15

            nn.Conv2d(128, 160, 5, padding=2),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=1, padding=0),  # 15x15 -> 14x14

            nn.Conv2d(160, 192, 5, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, padding=0),  # 14x14 -> 7x7

            nn.Conv2d(192, 192, 5, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=1, padding=0),  # 7x7 -> 6x6

            nn.Conv2d(192, 192, 5, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, padding=0),  # 6x6 -> 3x3
        )

        self.flatten_dim = 192 * 3 * 3
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_dim, 3072),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(3072, 3072),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

        self.length_head = nn.Linear(3072, 7)
        self.digit_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3072, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 10)
            ) for _ in range(num_digits)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h = self.features(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        length_logits = self.length_head(h)
        digit_logits = [head(h) for head in self.digit_heads]
        return length_logits, digit_logits
