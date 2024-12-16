import torch
import torchvision
import torch.nn as nn


class ImageNetwork(nn.Module):
    def __init__(self, hparams, is_multimodal: bool = False):
        super(ImageNetwork, self).__init__()
        self.hparams = hparams
        self.is_multimodal = is_multimodal
        self.vision_backbone = getattr(torchvision.models, self.hparams.backbone)
        self.vision_backbone = self.vision_backbone(weights="DEFAULT")

        classifiers = ["classifier", "fc"]
        for classifier in classifiers:
            cls_layer = getattr(self.vision_backbone, classifier, None)
            if cls_layer is None:
                continue
            d_visual = cls_layer[0].in_features  # when cls_layer is Sequential()
            setattr(self.vision_backbone, classifier, nn.Identity(d_visual))
            break

        # self.bce_loss = torch.nn.BCELoss(reduction="mean")
        self.classifier = nn.Sequential(
            nn.Linear(d_visual, self.hparams.num_class)
        )
        self.hidden_feat_dim = d_visual

    def forward(self, x: torch.Tensor):
        """ torch vison backbone classifier feed-forward """

        visual_feats = self.vision_backbone(x)
        preds = self.classifier(visual_feats)
        preds = nn.Softmax(dim=1)(preds)

        if self.is_multimodal:
            return preds, visual_feats
        return preds
