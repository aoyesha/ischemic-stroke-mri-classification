"""Grad-CAM (Gradient-weighted Class Activation Mapping) for the
attention-gated 2D CNN (manuscript p.14-15, p.58-59).

Grad-CAM is hooked onto the output of the attention-gated model's final
Attention Gate (conv_blocks[-1].attention_gate) rather than the raw final
conv layer, so the resulting heatmap reflects the fully attention-modulated
features -- what the model is attending to *after* all three Attention
Gates have re-weighted the feature maps, not one step before the last gate
runs.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from stroke_classifier.config import CONFIG


class GradCAM:
    """Registers a forward hook on a target conv layer to capture its
    activations, then uses retain_grad() (not a backward hook) to capture
    the gradients flowing into that same tensor during backward().

    A backward hook is deliberately avoided here: this model's conv blocks
    apply an in-place ReLU immediately after the target conv layer, and
    PyTorch forbids combining register_full_backward_hook with an in-place
    op on the same tensor right after it (it wraps the tensor in a custom
    autograd Function that in-place logic can't safely see through).
    retain_grad() has no such conflict.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self._hooked_output: torch.Tensor | None = None

        target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output) -> None:
        # Clone+detach immediately: `output` itself is overwritten in place
        # by this block's ReLU right after this hook returns, so a live
        # reference (even detached) would end up holding post-ReLU values.
        self.activations = output.detach().clone()

        # Keep a reference to the *original* (still-in-graph) tensor and ask
        # autograd to retain its gradient during backward() -- this is what
        # lets us read its .grad afterwards despite it being an intermediate,
        # normally-freed tensor. Only do this if the tensor actually requires
        # grad: this same hook also fires on plain torch.no_grad() inference
        # passes (e.g. visualize.py's probability readout), where
        # output.requires_grad is False and retain_grad() would raise.
        if output.requires_grad:
            output.retain_grad()
        self._hooked_output = output

    def generate(self, image: torch.Tensor) -> np.ndarray:
        """Run one image through the model and return its Grad-CAM heatmap.

        image: a single preprocessed slice, shape (1, H, W) or (H, W) -- a
        batch dimension is added automatically. Returns a (H, W) float32
        array in [0, 1], upsampled to the input's spatial size.
        """

        self.model.eval()
        self.model.zero_grad()

        if image.dim() == 2:
            image = image.unsqueeze(0)          # (H, W) -> (1, H, W)
        image = image.unsqueeze(0)               # (1, H, W) -> (1, 1, H, W)
        image = image.to(next(self.model.parameters()).device)

        output = self.model(image)               # (1,) -- sigmoid probability
        score = output[0]
        score.backward()

        gradients = self._hooked_output.grad       # (1, C, h, w)
        activations = self.activations              # (1, C, h, w)

        # Global-average-pool the gradients per channel -> per-channel weight
        # (the "Grad" in Grad-CAM: how much each feature map contributed to
        # the predicted score).
        weights = gradients.mean(dim=(2, 3), keepdim=True)      # (1, C, 1, 1)
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)

        if CONFIG.gradcam.apply_relu:
            # p.59: "ReLU activation ... to retain only positive contributions"
            cam = F.relu(cam)

        if CONFIG.gradcam.upsample_to_input_size:
            target_size = CONFIG.preprocessing.image_size
            cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)

        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1] for visualization -- Grad-CAM heatmaps are only
        # meaningful in relative terms, so this rescale is standard practice.
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)


if __name__ == "__main__":
    from stroke_classifier.config import CHECKPOINT_DIR, DEVICE
    from stroke_classifier.data.dataset import StrokeSliceDataset
    from stroke_classifier.data.splits import make_patient_level_split
    from stroke_classifier.models.cnn import build_attention_gated_cnn

    model = build_attention_gated_cnn().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded attention checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)

    # Find a lesion-present sample so the heatmap has something to highlight.
    positive_index = next(i for i in range(len(val_ds)) if val_ds.labels[i] == 1)
    image, label = val_ds[positive_index]

    gradcam = GradCAM(model, model.conv_blocks[-1].attention_gate)
    heatmap = gradcam.generate(image)

    print(f"sample label: {label.item()}")
    print(f"heatmap shape: {heatmap.shape}, dtype: {heatmap.dtype}")
    print(f"heatmap range: [{heatmap.min():.3f}, {heatmap.max():.3f}]")
    print(f"heatmap has signal (max > 0): {heatmap.max() > 0}")