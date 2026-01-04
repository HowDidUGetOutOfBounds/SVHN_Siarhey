import torch
import torch.nn as nn


class SequenceNLLLoss(nn.Module):
    """
    Отрицательный log-likelihood для модели:
    log P(L|X) + sum_{i=1..L} log P(S_i|X)

    - цифры после L не участвуют в loss
    - padding для digits = -1 полностью игнорируется
    """

    def __init__(self):
        super().__init__()
        # CrossEntropyLoss с reduction='sum' — потом усредним по количеству примеров
        self.ce = nn.CrossEntropyLoss(reduction='sum')

    def forward(self, length_logits, digit_logits, length_target, digits_target):
        """
        Args:
            length_logits: Tensor [B, 7]
            digit_logits: list из 5 Tensor [B, 10]
            length_target: LongTensor [B]
            digits_target: LongTensor [B, 5]
        Returns:
            loss: scalar Tensor
        """
        B = length_target.size(0)

        # --- loss for length ---
        loss = self.ce(length_logits, length_target)

        # --- loss for digits с маской padding ---
        total_digits = 0
        for i, logits in enumerate(digit_logits):
            # маска: длина > i и digits != -1
            mask = (length_target > i) & (digits_target[:, i] != -1)
            if mask.any():
                loss += self.ce(logits[mask], digits_target[mask, i])
                total_digits += mask.sum().item()

        # усредняем по количеству реальных элементов
        total_items = B + total_digits  # length + digits
        loss = loss / total_items

        return loss
