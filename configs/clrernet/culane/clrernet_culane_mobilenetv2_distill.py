_base_ = "./clrernet_culane_dla34.py"

cfg_name = "clrernet_culane_mobilenetv2_distill.py"

teacher_model_cfg = dict(
    type="CLRerNet",
    backbone=dict(
        type="DLANet",
        dla="dla34",
        pretrained=True,
    ),
    neck=dict(
        type="CLRerNetFPN",
        in_channels=[128, 256, 512],
        out_channels=64,
        num_outs=3,
    ),
    bbox_head=dict(
        type="CLRerHead",
        anchor_generator=dict(
            type="CLRerNetAnchorGenerator",
            num_priors=192,
            num_points=72,
        ),
        img_w=800,
        img_h=320,
        prior_feat_channels=64,
        fc_hidden_dim=64,
        num_fc=2,
        refine_layers=3,
        sample_points=36,
        attention=dict(type="ROIGather"),
        loss_cls=dict(type="KorniaFocalLoss", alpha=0.25, gamma=2, loss_weight=2.0),
        loss_bbox=dict(type="SmoothL1Loss", reduction="none", loss_weight=0.2),
        loss_iou=dict(
            type="LaneIoULoss",
            lane_width=7.5 / 800,
            loss_weight=4.0,
        ),
        loss_seg=dict(
            type="CLRNetSegLoss",
            loss_weight=1.0,
            num_classes=5,
            ignore_label=255,
            bg_weight=0.4,
        ),
    )
)

model = dict(
    type="CLRerNet",
    backbone=dict(
        type="MobileNetV2",
        pretrained=True,
        out_indices=(3, 6, 13, 18),
    ),
    neck=dict(
        type="CLRerNetFPN",
        in_channels=[24, 32, 96, 1280],
        out_channels=64,
        num_outs=4,
    ),
    bbox_head=dict(
        type="CLRerHead",
        refine_layers=4,
        loss_distill=dict(type='DistillationLoss', loss_weight=0.5),
    ),
    distillation=dict(
        teacher_model=teacher_model_cfg,
        teacher_ckpt="<path_to_teacher_checkpoint.pth>",
    ),
)
