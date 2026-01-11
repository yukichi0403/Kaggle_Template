import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TeacherLogitsLoss(nn.Module):
    def __init__(self, teacher_model_temperature: float = 1.0,
                 use_kl_divergence: bool = False,
                 use_preds_as_teacher: bool = True,
                 reduction: str = "mean"):
        super().__init__()
        self.T = float(teacher_model_temperature)
        self.use_kl_divergence = use_kl_divergence
        self.use_preds_as_teacher = use_preds_as_teacher
        self.reduction = reduction
        # use_preds_as_teacher=True の場合のみ T==1.0 を要求
        assert (not use_preds_as_teacher) or (self.T == 1.0), \
            "When use_preds_as_teacher=True, teacher_model_temperature must be 1.0"

    def forward(self, student_logits: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """
        student_logits: [B, C]（生ロジット）
        teacher:
          - use_preds_as_teacher=True の場合: 既に確率 [B, C]
          - それ以外: ロジット [B, C] として渡し、内部で softmax(student/T) する
        """
        # 型を安定化（BF16環境のエラー回避）
        student_logits = student_logits.float()

        if self.use_preds_as_teacher:
            teacher_probs = teacher.float()
        else:
            teacher_probs = F.softmax(teacher.float() / self.T, dim=-1)

        # 数値安定（ゼロ割回避）
        teacher_probs = teacher_probs.clamp(min=1e-8)
        teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)

        if self.use_kl_divergence:
            # KL: 入力=log確率、ターゲット=確率。reduction='batchmean' 推奨
            student_log_probs = F.log_softmax(student_logits / self.T, dim=-1)
            loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (self.T ** 2)
        else:
            # ソフトターゲットCE
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            loss_vec = -(teacher_probs * student_log_probs).sum(dim=-1)  # [B]
            if self.reduction == "mean":
                loss = loss_vec.mean()
            elif self.reduction == "sum":
                loss = loss_vec.sum()
            else:
                loss = loss_vec  # 必要なら上位で平均
        return loss
    


def compute_map3(eval_pred, labels):
    logits = eval_pred
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    
    top3 = np.argsort(-probs, axis=1)[:, :3]  # Top 3 predictions
    match = (top3 == labels[:, None])

    # Compute MAP@3 manually
    map3 = 0
    for i in range(len(labels)):
        if match[i, 0]:
            map3 += 1.0
        elif match[i, 1]:
            map3 += 1.0 / 2
        elif match[i, 2]:
            map3 += 1.0 / 3
    return {"map@3": map3 / len(labels)}